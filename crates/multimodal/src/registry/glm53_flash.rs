use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    media::FrameSampling,
    registry::{
        layouts::grid_patch_fields, MediaItemInfo, MediaPartOrder, ModelMetadata,
        ModelProcessorSpec, ModelRegistryError, RegistryResult,
    },
    types::{
        FieldLayout, Modality, PlaceholderRange, PromptReplacement, TokenId, VideoSamplingInfo,
    },
    vision::{Glm53FlashProcessor, PreProcessorConfig, VisionPreProcessor},
};

const IMAGE: &str = "<|image|>";
const VIDEO: &str = "<|video|>";
const BEGIN: &str = "<|begin_of_image|>";
const END: &str = "<|end_of_image|>";
/// The serving engine samples a clip of this family with the family's own
/// video loader, not its generic one: `trunc(duration x LOADER_FPS)` frames,
/// at most this many, by a walk at twice the rate re-spread evenly over the
/// clip; its processor then takes the frames as they come (and resamples a
/// clip the loader kept whole with the same rule, which changes nothing). A
/// clip costs on this path what it costs on the engine's own server only
/// when the frames are the same.
const LOADER_MAX_FRAMES: usize = 2048;
/// The rate the family's loader samples at: the default of its sampling
/// kwargs, which the servicer refuses to override for this family, never a
/// rate the processor config states (the reference video processor's own
/// `fps`, 2 on the released checkpoints, reaches only its own re-sample of a
/// clip the loader kept whole).
const LOADER_FPS: f64 = 2.0;
/// Frames per temporal group: the engine's timestamps take every second
/// sampled frame, whatever the configured temporal patch size; the loader's
/// walk is scaled by the same two.
const FRAMES_PER_GROUP: usize = 2;

/// `items` without their repeats, each where it first stands. The family's
/// loader hands its picks ascending, which one pass tells: nothing repeats
/// there. Any other order is sorted with its places, so that no item is
/// searched for among the ones kept before it.
fn first_occurrences<T: Copy + Ord>(items: &[T]) -> Vec<T> {
    if items.is_sorted_by(|before, after| before < after) {
        return items.to_vec();
    }
    let mut placed: Vec<(T, usize)> = items.iter().copied().zip(0..).collect();
    placed.sort_unstable();
    placed.dedup_by_key(|entry| entry.0);
    placed.sort_unstable_by_key(|entry| entry.1);
    placed.into_iter().map(|entry| entry.0).collect()
}

pub(super) struct Glm53FlashSpec;

impl Glm53FlashSpec {
    fn image_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }

    /// The timestamp the engine's own server writes before each temporal
    /// group of a clip its loader sampled: the whole second of the group's
    /// first frame, the groups being consecutive pairs of the distinct
    /// sampled frames with an odd last frame repeated. `None` when the
    /// decoder reported no usable sampling.
    fn group_seconds(sampling: &VideoSamplingInfo) -> Option<Vec<f64>> {
        if !(sampling.source_fps.is_finite() && sampling.source_fps > 0.0) {
            return None;
        }
        let mut distinct = first_occurrences(&sampling.frame_indices);
        let last = *distinct.last()?;
        if !distinct.len().is_multiple_of(FRAMES_PER_GROUP) {
            distinct.push(last);
        }
        Some(
            distinct
                .iter()
                .step_by(FRAMES_PER_GROUP)
                .map(|&index| (index as f64 / sampling.source_fps).floor())
                .collect(),
        )
    }

    /// One replacement per clip: `<|begin_of_image|>`, the group's image
    /// tokens, `<|end_of_image|>` and its timestamp, for every temporal
    /// group. A group's timestamp comes from `seconds` (the sampled frames'
    /// own seconds) when the clip has them, else from the clip's seconds per
    /// grid, as a clip sampled at the processor's own rate is stamped.
    fn video_replacements(
        metadata: &ModelMetadata,
        input: &PreprocessedEncoderInputs,
        seconds: &[Option<Vec<f64>>],
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let grids = Self::video_grid_t(input)?;
        if grids.len() != input.feature_token_counts.len() {
            return Err(ModelRegistryError::InvalidPreprocessedField {
                field: "video_grid_thw item count".to_string(),
            });
        }
        let image_id = Self::image_id(metadata)?;
        let begin = metadata.token_id(BEGIN)?;
        let end = metadata.token_id(END)?;
        // The paired vision processor always emits this; a missing or
        // wrongly-typed value means the pipeline is broken, and defaulting
        // would silently caption every frame with wrong timestamps while
        // the grid field next to it fails loudly.
        let per_grid_seconds = match input.model_specific.get("video_second_per_grid") {
            Some(ModelSpecificValue::Tensor { data, .. }) if !data.is_empty() => data[0],
            _ => {
                return Err(ModelRegistryError::InvalidPreprocessedField {
                    field: "video_second_per_grid".to_string(),
                })
            }
        };

        input
            .feature_token_counts
            .iter()
            .zip(grids)
            .enumerate()
            .map(|(item, (&count, grid_t))| {
                if grid_t == 0 || !count.is_multiple_of(grid_t) {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "video_grid_thw temporal token layout".to_string(),
                    });
                }
                let per_grid = count / grid_t;
                let sampled = seconds.get(item).and_then(|seconds| seconds.as_deref());
                let mut tokens = Vec::new();
                let mut ranges = Vec::with_capacity(grid_t);
                for index in 0..grid_t {
                    tokens.push(begin);
                    ranges.push(PlaceholderRange {
                        offset: tokens.len(),
                        length: per_grid,
                    });
                    tokens.extend(std::iter::repeat_n(image_id, per_grid));
                    tokens.push(end);
                    let second = sampled
                        .and_then(|seconds| seconds.get(index).copied())
                        .unwrap_or_else(|| f64::from(index as f32 * per_grid_seconds));
                    tokens.extend(
                        metadata.encode_plain("glm53_flash", &format!("{second:.1} seconds"))?,
                    );
                }
                Ok(PromptReplacement::sequence(Modality::Video, VIDEO, tokens)
                    .with_feature_ranges(ranges))
            })
            .collect()
    }

    fn video_grid_t(input: &PreprocessedEncoderInputs) -> RegistryResult<Vec<usize>> {
        let Some(ModelSpecificValue::IntTensor { data, shape }) =
            input.model_specific.get("video_grid_thw")
        else {
            return Err(ModelRegistryError::InvalidPreprocessedField {
                field: "video_grid_thw".to_string(),
            });
        };
        if shape.len() != 2 || shape[1] != 3 || data.len() != shape[0] * 3 {
            return Err(ModelRegistryError::InvalidPreprocessedField {
                field: "video_grid_thw".to_string(),
            });
        }
        data.as_chunks::<3>()
            .0
            .iter()
            .map(|row| {
                usize::try_from(row[0]).map_err(|_| ModelRegistryError::InvalidPreprocessedField {
                    field: "video_grid_thw".to_string(),
                })
            })
            .collect()
    }

    fn unsupported(modality: Modality) -> ModelRegistryError {
        ModelRegistryError::unsupported("glm53_flash", modality)
    }
}

impl ModelProcessorSpec for Glm53FlashSpec {
    fn name(&self) -> &'static str {
        "glm53_flash"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        let id = metadata.model_id.to_ascii_lowercase();
        matches!(
            metadata.config_model_type(),
            Some("glm53_flash" | "glm5_next")
        ) || ["glm-5.3-flash", "glm5.3-flash", "glm-5-next", "glm5-next"]
            .iter()
            .any(|name| id.contains(name))
    }

    fn media_part_order(&self) -> MediaPartOrder {
        MediaPartOrder::Authored
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(IMAGE.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::image_id(metadata)
    }

    fn placeholder_token_for(
        &self,
        _metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Image => Ok(IMAGE.to_string()),
            Modality::Video => Ok(VIDEO.to_string()),
            _ => Err(Self::unsupported(modality)),
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match modality {
            Modality::Image | Modality::Video => Self::image_id(metadata),
            _ => Err(Self::unsupported(modality)),
        }
    }

    /// `<|image|>` is the engine's single-token image target; video is not, its
    /// target is the three-token `<|begin_of_video|>…<|end_of_video|>` block.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn modality_limits(
        &self,
        metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        // Advertise only what the checkpoint can serve, so an incapable
        // derivative is rejected at validate_media_request instead of after
        // a full media fetch + preprocess. Images need the placeholder id;
        // video additionally splices <|begin_of_image|>/<|end_of_image|>
        // frame markers into the prompt.
        // The counts are the model's as the vendor's own API serves them (its
        // recorded answers take 64 images and two videos in one request) and
        // as the engine's own server accepts them; a worker that advertises
        // its own per-prompt limits still overrides them, and the
        // deployment-wide SMG_*_MAX_COUNT overrides still apply.
        let mut limits = HashMap::new();
        if Self::image_id(metadata).is_ok() {
            limits.insert(Modality::Image, 64);
            if metadata.token_id(BEGIN).is_ok() && metadata.token_id(END).is_ok() {
                limits.insert(Modality::Video, 2);
            }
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
            Modality::Image | Modality::Video => Ok(Box::new(
                Glm53FlashProcessor::from_config_for(preprocessor_config, modality).map_err(
                    |error| ModelRegistryError::InvalidPreprocessorConfig {
                        spec: self.name(),
                        modality,
                        reason: error.to_string(),
                    },
                )?,
            )),
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        input: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let id = Self::image_id(metadata)?;
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            IMAGE,
            id,
            &input.feature_token_counts,
        ))
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        input: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        if modality == Modality::Image {
            return self.prompt_replacements(metadata, input);
        }
        if modality != Modality::Video {
            return Err(Self::unsupported(modality));
        }
        Self::video_replacements(metadata, input, &[])
    }

    fn prompt_replacements_with_media(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
        media: &[MediaItemInfo],
        _preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        if modality != Modality::Video {
            return self.prompt_replacements_for(metadata, preprocessed, modality);
        }
        let seconds: Vec<Option<Vec<f64>>> = media
            .iter()
            .map(|item| item.video_sampling.as_ref().and_then(Self::group_seconds))
            .collect();
        Self::video_replacements(metadata, preprocessed, &seconds)
    }

    /// The engine's own server samples a clip of this family with the
    /// family's own loader: `trunc(duration x rate)` frames, at most
    /// `LOADER_MAX_FRAMES`, by a walk at twice the rate re-spread evenly, each
    /// distinct frame once; its processor takes them as they come.
    fn video_frame_sampling(&self) -> FrameSampling {
        FrameSampling::RateWalk {
            max_frames: LOADER_MAX_FRAMES,
            temporal_patch_size: FRAMES_PER_GROUP,
        }
    }

    /// The rate the family's loader samples at, whatever rate the processor
    /// config states.
    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(LOADER_FPS)
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        grid_patch_fields()
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["image_grid_thw".to_string(), "video_grid_thw".to_string()]
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, cmp::Ordering};

    use image::{DynamicImage, Rgb, RgbImage};
    use serde_json::json;

    use super::*;
    use crate::{
        registry::{layouts::grid_patch_fields, test_helpers::*, ModelRegistry},
        EncoderDtype,
    };

    const IMAGE_ID: u32 = 154854;
    const BEGIN_ID: u32 = 154830;
    const END_ID: u32 = 154831;
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[(IMAGE, IMAGE_ID), (BEGIN, BEGIN_ID), (END, END_ID)])
            .with_byte_encoder(1000)
    }

    /// A clip is sampled the way the engine's own loader samples it, and each
    /// temporal group is stamped with the whole second of its first sampled
    /// frame, as the engine's own server stamps a loader-sampled clip; a clip
    /// whose decoder reported no sampling keeps the per-grid stamps.
    #[test]
    fn video_sampling_and_timestamps_follow_the_engines_loader() {
        let tokenizer = tokenizer();
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        let metadata = ModelMetadata {
            model_id: "zai-org/GLM-5.3-Flash",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).unwrap();
        assert_eq!(
            spec.video_frame_sampling(),
            FrameSampling::RateWalk {
                max_frames: LOADER_MAX_FRAMES,
                temporal_patch_size: FRAMES_PER_GROUP,
            }
        );
        // The processor config's rate does not move the loader's walk.
        let video_config = PreProcessorConfig::from_value(json!({"fps": 1})).unwrap();
        assert_eq!(
            spec.default_video_sample_fps_with(&video_config),
            Some(LOADER_FPS)
        );
        assert_eq!(
            spec.default_video_sample_fps_with(&PreProcessorConfig::default()),
            Some(LOADER_FPS)
        );

        // Four temporal groups of two tokens each, from eight frames the
        // loader picked at 30 fps: the groups start at frames 0, 17, 35, 53.
        let mut input = test_preprocessed_with_tokens(&[], &[8]);
        input.model_specific.insert(
            "video_grid_thw".into(),
            ModelSpecificValue::int_2d(vec![4, 2, 4], 1, 3),
        );
        input.model_specific.insert(
            "video_second_per_grid".into(),
            ModelSpecificValue::Tensor {
                data: vec![1.0],
                shape: vec![1],
            },
        );
        let media = [MediaItemInfo {
            video_sampling: Some(VideoSamplingInfo {
                source_fps: 30.0,
                frame_indices: vec![0, 8, 17, 26, 35, 44, 53, 62],
            }),
        }];
        let group = |second: &str| -> Vec<TokenId> {
            [BEGIN_ID, IMAGE_ID, IMAGE_ID, END_ID]
                .into_iter()
                .map(|id| id as TokenId)
                .chain(
                    metadata
                        .encode_plain("glm53_flash", &format!("{second} seconds"))
                        .unwrap(),
                )
                .collect()
        };
        let stamped = spec
            .prompt_replacements_with_media(
                &metadata,
                &input,
                Modality::Video,
                &media,
                &PreProcessorConfig::default(),
            )
            .unwrap()
            .pop()
            .unwrap();
        let expected: Vec<TokenId> = ["0.0", "0.0", "1.0", "1.0"]
            .iter()
            .flat_map(|second| group(second))
            .collect();
        assert_eq!(stamped.tokens, expected);

        let unsampled = spec
            .prompt_replacements_with_media(
                &metadata,
                &input,
                Modality::Video,
                &[MediaItemInfo::default()],
                &PreProcessorConfig::default(),
            )
            .unwrap()
            .pop()
            .unwrap();
        let expected: Vec<TokenId> = ["0.0", "1.0", "2.0", "3.0"]
            .iter()
            .flat_map(|second| group(second))
            .collect();
        assert_eq!(unsampled.tokens, expected);
    }

    #[test]
    fn matches_names_and_builds_video_timestamps() {
        let tokenizer = tokenizer();
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        let metadata = ModelMetadata {
            model_id: "zai-org/GLM-5.3-Flash",
            tokenizer: &tokenizer,
            config: &config,
        };
        let mut input = test_preprocessed_with_tokens(&[], &[4]);
        input.model_specific.insert(
            "video_grid_thw".into(),
            ModelSpecificValue::int_2d(vec![2, 2, 4], 1, 3),
        );
        input.model_specific.insert(
            "video_second_per_grid".into(),
            ModelSpecificValue::Tensor {
                data: vec![1.0],
                shape: vec![1],
            },
        );
        let replacement = ModelRegistry::new()
            .lookup(&metadata)
            .unwrap()
            .prompt_replacements_for(&metadata, &input, Modality::Video)
            .unwrap()
            .pop()
            .unwrap();

        let ranges = replacement.feature_ranges.unwrap();
        assert_eq!(
            ranges
                .iter()
                .map(|range| (range.offset, range.length))
                .collect::<Vec<_>>(),
            vec![(1, 2), (16, 2)]
        );
        assert_eq!(replacement.tokens[0], BEGIN_ID as TokenId);
        assert_eq!(replacement.tokens[1], IMAGE_ID as TokenId);
        assert_eq!(replacement.tokens[3], END_ID as TokenId);
        let timestamp = metadata.encode_plain("glm53_flash", "0.0 seconds").unwrap();
        assert_eq!(&replacement.tokens[4..15], timestamp.as_slice());

        let legacy = json!({"model_type":"glm5_next"});
        assert!(Glm53FlashSpec.matches(&ModelMetadata {
            model_id: "legacy",
            tokenizer: &tokenizer,
            config: &legacy,
        }));
    }

    #[test]
    fn modality_adverts_follow_checkpoint_capability() {
        // Full capability: image placeholder id + frame-marker tokens.
        let full = tokenizer();
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        let limits = Glm53FlashSpec
            .modality_limits(&ModelMetadata {
                model_id: "capable",
                tokenizer: &full,
                config: &config,
            })
            .unwrap();
        assert_eq!(limits.get(&Modality::Image), Some(&64));
        assert_eq!(limits.get(&Modality::Video), Some(&2));

        // No frame markers in the vocab: image-only, video rejected up
        // front instead of after a full clip fetch + preprocess.
        let no_markers = TestTokenizer::new(&[(IMAGE, IMAGE_ID)]).with_byte_encoder(1000);
        let limits = Glm53FlashSpec
            .modality_limits(&ModelMetadata {
                model_id: "image-only",
                tokenizer: &no_markers,
                config: &config,
            })
            .unwrap();
        assert_eq!(limits.get(&Modality::Image), Some(&64));
        assert!(!limits.contains_key(&Modality::Video));

        // No image token id in the config: nothing advertised.
        let no_id = json!({"model_type":"glm53_flash"});
        let limits = Glm53FlashSpec
            .modality_limits(&ModelMetadata {
                model_id: "text-only",
                tokenizer: &full,
                config: &no_id,
            })
            .unwrap();
        assert!(limits.is_empty());
    }

    /// A normalization with no usable values is refused when the model
    /// loads, for image and video, as the registry's own error: where
    /// normalization is on, a mean or std of other than three channels, and
    /// a table with a value that is not finite (a zero std, a std too small,
    /// a mean past `f32`, a std whose divisor passes `f32`). Where
    /// normalization is off, a mean or std of any
    /// length loads, and an image's bytes are those of the same config
    /// without it.
    ///
    /// The same for a mean or std nested under `media_proc_cfg`, read where
    /// the top level has none: where normalization is on, a nested mean
    /// `[0.1, "bad", 0.3]` and a nested std that is a string, which cannot be
    /// read as lists of numbers, are refused, and where it is off both load.
    /// A usable nested mean and std are used: an image's bytes equal those of
    /// the same values at the top level and differ from the default's. A
    /// usable top-level mean beside a malformed nested one loads with the
    /// top-level values. Built by hand without the nested object applied
    /// (typed field empty, the nested value in `extra`), a nested list of
    /// numbers loads and an unreadable nested value is refused. The config
    /// an override of `null` makes beside a nested mean or std that reads
    /// also loads, for image and video: built by the steps the gateway lays
    /// an engine's processor kwargs over a config with (the parsed config
    /// serialized, the `null` laid over the key, the result read back
    /// without the nested object applied), it has the typed field empty
    /// beside the nested value.
    #[test]
    fn a_config_with_no_usable_normalization_is_refused_at_load() {
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        for (preprocessor, refusal) in [
            (
                json!({ "image_mean": [0.5, 0.5] }),
                "image_mean must give three channels",
            ),
            (
                json!({ "image_std": [0.5] }),
                "image_std must give three channels",
            ),
            (
                json!({ "image_mean": [0.5, 0.5, 0.5, 0.5] }),
                "image_mean must give three channels",
            ),
            (
                json!({ "image_std": [0.5, 0.0, 0.5] }),
                "invalid GLM pixel rescale or normalization values",
            ),
            (
                json!({ "image_std": [1e-40, 0.5, 0.5] }),
                "GLM pixel transform overflow",
            ),
            (
                json!({ "image_mean": [0.5, 1e39, 0.5] }),
                "GLM pixel transform overflow",
            ),
            (
                json!({ "image_std": [1e39, 0.5, 0.5] }),
                "GLM pixel transform overflow",
            ),
            (
                json!({ "media_proc_cfg": { "image_mean": [0.1, "bad", 0.3] } }),
                "media_proc_cfg.image_mean",
            ),
            (
                json!({ "media_proc_cfg": { "image_std": "0.5" } }),
                "media_proc_cfg.image_std",
            ),
        ] {
            let read = PreProcessorConfig::from_value(preprocessor.clone()).unwrap();
            for modality in [Modality::Image, Modality::Video] {
                assert!(
                    matches!(
                        Glm53FlashSpec.vision_processor(&config, &read, modality),
                        Err(ModelRegistryError::InvalidPreprocessorConfig {
                            spec: "glm53_flash",
                            modality: refused,
                            reason,
                        }) if refused == modality && reason.contains(refusal)
                    ),
                    "{preprocessor} {modality}"
                );
            }
        }
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(61, 47, |x, y| {
            Rgb([(x * 4) as u8, (y * 5) as u8, (x + y) as u8])
        }));
        let bytes = |preprocessor: Value, modality| {
            let read = PreProcessorConfig::from_value(preprocessor.clone()).unwrap();
            let processor = Glm53FlashSpec
                .vision_processor(&config, &read, modality)
                .unwrap_or_else(|error| panic!("{preprocessor} {modality}: {error}"));
            (modality == Modality::Image).then(|| {
                processor
                    .preprocess(&[&image])
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap()
            })
        };
        for modality in [Modality::Image, Modality::Video] {
            let without = bytes(json!({ "do_normalize": false }), modality);
            for preprocessor in [
                json!({ "do_normalize": false, "image_mean": [] }),
                json!({ "do_normalize": false, "image_std": [0.5] }),
                json!({ "do_normalize": false, "image_mean": [0.5, 0.5, 0.5, 0.5] }),
                json!({ "do_normalize": false, "media_proc_cfg": { "image_mean": [0.1, "bad", 0.3] } }),
                json!({ "do_normalize": false, "media_proc_cfg": { "image_std": "0.5" } }),
            ] {
                assert!(
                    bytes(preprocessor.clone(), modality) == without,
                    "{preprocessor}"
                );
            }
        }
        let (mean, std) = (json!([0.25, 0.5, 0.75]), json!([0.1, 0.2, 0.3]));
        let top = bytes(
            json!({ "image_mean": mean, "image_std": std }),
            Modality::Image,
        );
        let nested = json!({ "media_proc_cfg": { "image_mean": mean, "image_std": std } });
        assert!(
            bytes(nested, Modality::Image) == top,
            "a usable nested mean and std are used"
        );
        assert!(bytes(json!({}), Modality::Image) != top);
        let beside = json!({
            "image_mean": mean,
            "image_std": std,
            "media_proc_cfg": { "image_mean": [0.1, "bad", 0.3] },
        });
        for modality in [Modality::Image, Modality::Video] {
            let read = bytes(beside.clone(), modality);
            assert!(
                modality == Modality::Video || read == top,
                "the top level wins"
            );
        }
        for key in ["image_mean", "image_std"] {
            let by_hand = |nested: Value| {
                let mut read = PreProcessorConfig::default();
                read.extra
                    .insert("media_proc_cfg".to_string(), json!({ key: nested }));
                read
            };
            let readable = by_hand(json!([0.25, 0.5, 0.75]));
            let unreadable = by_hand(json!([0.1, "bad", 0.3]));
            for modality in [Modality::Image, Modality::Video] {
                assert!(
                    Glm53FlashSpec
                        .vision_processor(&config, &readable, modality)
                        .is_ok(),
                    "{key} {modality}: a nested list of numbers loads"
                );
                assert!(
                    matches!(
                        Glm53FlashSpec.vision_processor(&config, &unreadable, modality),
                        Err(ModelRegistryError::InvalidPreprocessorConfig { reason, .. })
                            if reason.contains("cannot be read as a list of numbers")
                    ),
                    "{key} {modality}"
                );
            }
        }
        let nested = PreProcessorConfig::from_value(json!({
            "media_proc_cfg": { "image_mean": [0.25, 0.5, 0.75], "image_std": [0.1, 0.2, 0.3] },
        }))
        .unwrap();
        for key in ["image_mean", "image_std"] {
            let mut laid = serde_json::to_value(&nested).unwrap();
            laid[key] = Value::Null;
            let read: PreProcessorConfig = serde_json::from_value(laid).unwrap();
            let typed = if key == "image_mean" {
                &read.image_mean
            } else {
                &read.image_std
            };
            assert!(
                typed.is_none() && read.extra.contains_key("media_proc_cfg"),
                "{key}: the override leaves the typed field empty beside the nested value"
            );
            for modality in [Modality::Image, Modality::Video] {
                assert!(
                    Glm53FlashSpec
                        .vision_processor(&config, &read, modality)
                        .is_ok(),
                    "{key} {modality}: a null laid over a nested value that reads loads"
                );
            }
        }
        // A std whose divisor (the std over the rescale factor) is just inside
        // `f32` loads.
        for modality in [Modality::Image, Modality::Video] {
            bytes(json!({ "image_std": [1e35, 0.5, 0.5] }), modality);
        }
        let usable = json!({ "image_mean": [0.25, 0.5, 0.75], "image_std": [0.1, 0.1, 0.1] });
        let usable: PreProcessorConfig = serde_json::from_value(usable).unwrap();
        for modality in [Modality::Image, Modality::Video] {
            assert!(Glm53FlashSpec
                .vision_processor(&config, &usable, modality)
                .is_ok());
        }
    }

    #[test]
    fn a_request_the_vendor_api_serves_passes_the_count_check() {
        // The vendor's API answers 16, 32 and 64 images and two videos in one
        // request; the spec must not refuse them before any media is fetched.
        let tokenizer = tokenizer();
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        let metadata = ModelMetadata {
            model_id: "capable",
            tokenizer: &tokenizer,
            config: &config,
        };
        for count in [16usize, 32, 64] {
            Glm53FlashSpec
                .validate_media_request(&metadata, &[(Modality::Image, count)])
                .unwrap_or_else(|e| panic!("{count} images refused: {e}"));
        }
        Glm53FlashSpec
            .validate_media_request(&metadata, &[(Modality::Video, 2)])
            .expect("two videos refused");
        assert!(Glm53FlashSpec
            .validate_media_request(&metadata, &[(Modality::Image, 65)])
            .is_err());
        assert!(Glm53FlashSpec
            .validate_media_request(&metadata, &[(Modality::Video, 3)])
            .is_err());
    }

    #[test]
    fn video_error_branches_fail_loudly() {
        let tokenizer = tokenizer();
        let config = json!({"model_type":"glm53_flash", "image_token_id":IMAGE_ID});
        let metadata = ModelMetadata {
            model_id: "zai-org/GLM-5.3-Flash",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = Glm53FlashSpec;

        // Missing video_second_per_grid: the paired processor always emits
        // it, so absence is a broken pipeline, not a 1.0 default.
        let mut input = test_preprocessed_with_tokens(&[], &[4]);
        input.model_specific.insert(
            "video_grid_thw".into(),
            ModelSpecificValue::int_2d(vec![2, 2, 4], 1, 3),
        );
        let err = spec
            .prompt_replacements_for(&metadata, &input, Modality::Video)
            .unwrap_err();
        assert!(matches!(
            err,
            ModelRegistryError::InvalidPreprocessedField { ref field }
                if field == "video_second_per_grid"
        ));

        // Wrong grid shape (row width != 3).
        let mut input = test_preprocessed_with_tokens(&[], &[4]);
        input.model_specific.insert(
            "video_grid_thw".into(),
            ModelSpecificValue::int_2d(vec![2, 2], 1, 2),
        );
        assert!(matches!(
            spec.prompt_replacements_for(&metadata, &input, Modality::Video),
            Err(ModelRegistryError::InvalidPreprocessedField { .. })
        ));

        // Token count not divisible by grid_t.
        let mut input = test_preprocessed_with_tokens(&[], &[5]);
        input.model_specific.insert(
            "video_grid_thw".into(),
            ModelSpecificValue::int_2d(vec![2, 2, 4], 1, 3),
        );
        input.model_specific.insert(
            "video_second_per_grid".into(),
            ModelSpecificValue::Tensor {
                data: vec![1.0],
                shape: vec![1],
            },
        );
        assert!(matches!(
            spec.prompt_replacements_for(&metadata, &input, Modality::Video),
            Err(ModelRegistryError::InvalidPreprocessedField { .. })
        ));
    }

    #[test]
    fn only_the_image_anchor_can_be_expanded_by_the_worker() {
        let spec = Glm53FlashSpec;
        assert!(spec.worker_expandable(Modality::Image));
        assert!(!spec.worker_expandable(Modality::Video));
        assert!(!spec.worker_expandable(Modality::Audio));
    }

    /// The entry's legacy field map is the grid-patch table: the pixels flat
    /// over `patches_per_image`, the image and video grids, counts and frame
    /// spacing one row per item. The engine slices a batch by this map, so an
    /// emptied map or another tower's table reads here, key for key against
    /// the shared table and against the rows themselves.
    #[test]
    fn the_field_map_is_the_grid_patch_table() {
        let fields = Glm53FlashSpec.field_layouts();
        assert_eq!(fields, grid_patch_fields());
        let mut keys: Vec<&str> = fields.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "image_grid_thw",
                "patches_per_image",
                "patches_per_video",
                "pixel_values",
                "video_grid_thw",
                "video_second_per_grid"
            ]
        );
        assert_eq!(
            fields["pixel_values"],
            FieldLayout::flat("patches_per_image")
        );
        assert!(fields
            .iter()
            .filter(|(key, _)| *key != "pixel_values")
            .all(|(_, layout)| *layout == FieldLayout::Batched));
    }

    /// The entry has no per-modality override, so a video batch takes the
    /// legacy map through `from_legacy_fields` too: its pixels are sliced by
    /// `patches_per_image`, the count the video processor writes beside
    /// `patches_per_video`. A tidy of either side that forgets the pair fails
    /// every clip at assembly; this pin and the processor's read it first.
    #[test]
    fn a_video_batch_is_sliced_by_the_image_patch_count() {
        let layouts = Glm53FlashSpec.encoder_field_layouts_for(Modality::Video);
        assert_eq!(
            layouts.encoder_input,
            FieldLayout::flat("patches_per_image")
        );
        assert_eq!(
            layouts.model_specific.get("patches_per_image"),
            Some(&FieldLayout::Batched)
        );
        assert!(!layouts.model_specific.contains_key("pixel_values"));
    }

    /// A frame index that counts every compare made on it.
    #[derive(Clone, Copy)]
    struct Counted<'a>(usize, &'a Cell<u64>);

    impl PartialEq for Counted<'_> {
        fn eq(&self, other: &Self) -> bool {
            self.cmp(other) == Ordering::Equal
        }
    }

    impl Eq for Counted<'_> {}

    impl PartialOrd for Counted<'_> {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for Counted<'_> {
        fn cmp(&self, other: &Self) -> Ordering {
            self.1.set(self.1.get() + 1);
            self.0.cmp(&other.0)
        }
    }

    /// The rule `first_occurrences` stands for: each item searched for among
    /// the ones kept before it.
    fn by_search<T: Copy + PartialEq>(items: &[T]) -> Vec<T> {
        let mut distinct = Vec::new();
        for &item in items {
            if !distinct.contains(&item) {
                distinct.push(item);
            }
        }
        distinct
    }

    /// Every list of up to six indices out of four, so ascending, repeating
    /// and out of order alike, keeps what the search keeps.
    #[test]
    fn first_occurrences_keep_what_a_search_keeps_in_every_small_layout() {
        let mut layouts = 0;
        for len in 0..=6u32 {
            for code in 0..4usize.pow(len) {
                let items: Vec<usize> =
                    (0..len).map(|place| code / 4usize.pow(place) % 4).collect();
                assert_eq!(first_occurrences(&items), by_search(&items), "{items:?}");
                layouts += 1;
            }
        }
        assert_eq!(layouts, 5461);
    }

    /// A repeated frame keeps its first place whatever the order, and the
    /// groups are the pairs of what is left, an odd last frame repeated.
    #[test]
    fn group_seconds_pair_the_distinct_frames_in_the_order_they_come() {
        let seconds = |frame_indices: Vec<usize>| {
            Glm53FlashSpec::group_seconds(&VideoSamplingInfo {
                source_fps: 30.0,
                frame_indices,
            })
        };
        assert_eq!(seconds(vec![30, 0, 30, 60, 0]), Some(vec![1.0, 2.0]));
        assert_eq!(seconds(vec![0, 0, 45, 45, 90]), Some(vec![0.0, 3.0]));
        assert_eq!(seconds(vec![0, 15, 30, 45]), Some(vec![0.0, 1.0]));
        assert_eq!(seconds(Vec::new()), None);
    }

    /// A clip at the loader's cap, its picks ascending as the loader hands
    /// them, is told distinct by one compare a frame.
    #[test]
    fn the_frames_of_a_clip_at_the_cap_are_told_distinct_in_one_pass() {
        let compares = Cell::new(0);
        let picks: Vec<usize> = (0..LOADER_MAX_FRAMES).map(|frame| frame * 3).collect();
        let counted: Vec<Counted<'_>> =
            picks.iter().map(|&pick| Counted(pick, &compares)).collect();
        let kept: Vec<usize> = first_occurrences(&counted)
            .iter()
            .map(|item| item.0)
            .collect();
        assert_eq!(kept, picks);
        assert_eq!(
            compares.get(),
            LOADER_MAX_FRAMES as u64 - 1,
            "compares for {LOADER_MAX_FRAMES} ascending frames"
        );
    }

    /// Frames out of order, every one of them named twice, cost a sort: a few
    /// compares a frame for each doubling of the list, never one for every
    /// frame kept before it.
    #[test]
    fn frames_out_of_order_are_told_distinct_without_a_search() {
        let compares = Cell::new(0);
        // 769 shares no factor with the cap, so the stride names every frame.
        let once: Vec<usize> = (0..LOADER_MAX_FRAMES)
            .map(|place| place * 769 % LOADER_MAX_FRAMES)
            .collect();
        let twice: Vec<usize> = once.iter().chain(&once).copied().collect();
        let counted: Vec<Counted<'_>> = twice
            .iter()
            .map(|&index| Counted(index, &compares))
            .collect();
        let kept: Vec<usize> = first_occurrences(&counted)
            .iter()
            .map(|item| item.0)
            .collect();
        assert_eq!(kept, once);
        let compares = compares.get();
        assert!(
            compares <= 64 * twice.len() as u64,
            "{compares} compares for {} frames out of order",
            twice.len()
        );
    }
}
