//! MiniMax-M3 preprocesses images the Qwen2-VL way despite LLaVA-NeXT-looking config keys, because
//! the engine's M3 vision tower consumes that patchified layout.

use std::{borrow::Cow, ops::Deref};

use image::DynamicImage;

use super::{
    qwen2_vl::{CLIP_MEAN, CLIP_STD},
    qwen_vl_base::{QwenVLConfig, QwenVLProcessorBase, QwenVideoResizeMode},
};
use crate::{
    minimax_resize::{self, IMAGE_MAX_TOTAL_PIXELS, RESIZED_KEY, SGLANG_RESIZE_KEY},
    types::RgbFrameRef,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{PreprocessedEncoderInputs, VideoClipOptions, VisionPreProcessor},
        transforms::{rgb_bytes, TransformError},
    },
    EncoderDtype,
};

#[path = "minimax_sglang_video.rs"]
mod sglang_video;

pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;

pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;

pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;

pub(crate) const DEFAULT_MIN_PIXELS: usize = 4 * 28 * 28;

/// 576 is the model's `image_seq_length`: at the bound an image occupies exactly that many tokens
/// after the 2x2 merge.
pub(crate) const DEFAULT_MAX_PIXELS: usize = 576 * 28 * 28;

/// Default maximum pixels per video frame (768 * 28 * 28 = 602,112), not per sampled volume.
pub(crate) const DEFAULT_VIDEO_MAX_PIXELS: usize = 768 * 28 * 28;

const COMPRESSION_CONFIG_KEY: &str = "img_token_compression_config";

/// MiniMax-M3 image/video processor.
#[derive(Clone)]
pub struct MiniMaxM3VisionProcessor {
    inner: QwenVLProcessorBase,
    /// Whether the config set `max_pixels`, which then bounds video frames
    /// by area in place of their aligned size.
    explicit_max_pixels: bool,
    explicit_min_pixels: bool,
    sglang_resize: bool,
}

impl Default for MiniMaxM3VisionProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl MiniMaxM3VisionProcessor {
    pub(crate) fn new() -> Self {
        Self::build(
            DEFAULT_PATCH_SIZE,
            DEFAULT_MERGE_SIZE,
            DEFAULT_TEMPORAL_PATCH_SIZE,
            DEFAULT_MIN_PIXELS,
            DEFAULT_MAX_PIXELS,
            DEFAULT_VIDEO_MAX_PIXELS,
        )
    }

    fn build(
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        video_max_pixels: usize,
    ) -> Self {
        Self {
            inner: QwenVLProcessorBase::new(QwenVLConfig {
                patch_size,
                merge_size,
                min_pixels,
                max_pixels,
                video_min_pixels: min_pixels,
                video_max_pixels,
                video_resize_mode: QwenVideoResizeMode::PerFrame,
                temporal_patch_size,
                mean: CLIP_MEAN,
                std: CLIP_STD,
                model_name: "minimax_m3",
            })
            .allow_video_dimensions_below_factor()
            .raise_rounded_sides_to_factor(),
            explicit_max_pixels: false,
            explicit_min_pixels: false,
            sglang_resize: false,
        }
    }

    /// Returns `Ok(None)` only when the key is absent; a present but malformed or zero value is an
    /// error, since defaulting would mismatch the checkpoint's tensor geometry.
    fn compression_usize(
        config: &PreProcessorConfig,
        key: &str,
    ) -> Result<Option<usize>, TransformError> {
        let Some(block) = config.extra.get(COMPRESSION_CONFIG_KEY) else {
            return Ok(None);
        };
        let Some(value) = block.get(key) else {
            return Ok(None);
        };
        match value.as_u64() {
            Some(parsed) if parsed > 0 => Ok(Some(parsed as usize)),
            _ => Err(TransformError::ShapeError(format!(
                "minimax_m3: {COMPRESSION_CONFIG_KEY}.{key} must be a positive integer, got {value}"
            ))),
        }
    }

    fn declared_temporal_patch_size(
        config: &PreProcessorConfig,
    ) -> Result<Option<usize>, TransformError> {
        let nested = Self::compression_usize(config, "temporal_patch_size")?;
        Ok(config
            .temporal_patch_size
            .filter(|&size| size > 0)
            .or(nested))
    }

    /// A present but unusable block value is an error, so a prompt's stamps are never paired by a
    /// default the same config's preprocessing refuses.
    pub(crate) fn temporal_patch_size_from(
        config: &PreProcessorConfig,
    ) -> Result<usize, TransformError> {
        Ok(Self::declared_temporal_patch_size(config)?.unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE))
    }

    /// Build a processor from a preprocessor config, falling back to MiniMax-M3's defaults for
    /// anything the config does not specify.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Result<Self, TransformError> {
        Self::new().layered_over(config)
    }

    fn layered_over(&self, config: &PreProcessorConfig) -> Result<Self, TransformError> {
        let merge_size = config
            .merge_size
            .or(Self::compression_usize(config, "spatial_merge_size")?)
            .unwrap_or_else(|| self.inner.merge_size());
        let temporal_patch_size = Self::declared_temporal_patch_size(config)?
            .unwrap_or_else(|| self.inner.temporal_patch_size());
        let source_resized = config.get_extra::<bool>(RESIZED_KEY).unwrap_or(false);
        if source_resized
            && config
                .get_patch_size(self.inner.patch_size())
                .checked_mul(merge_size)
                != Some(28)
        {
            return Err(TransformError::ShapeError(
                "M3 source resizing requires patch_size * merge_size = 28".into(),
            ));
        }
        // Source planning already aligned and checked the fixed image budget.
        let max_pixels = if source_resized {
            IMAGE_MAX_TOTAL_PIXELS as usize
        } else {
            config.max_pixels.unwrap_or_else(|| self.inner.max_pixels())
        };
        let min_pixels = if source_resized {
            28 * 28
        } else {
            config.min_pixels.unwrap_or_else(|| self.inner.min_pixels())
        };
        // Videos retain the explicit legacy area limit, even when image source
        // planning is enabled. Do not floor a lower video limit at the default.
        let video_max_pixels = config
            .max_pixels
            .unwrap_or_else(|| self.inner.video_max_pixels());

        let mut layered = Self::build(
            config.get_patch_size(self.inner.patch_size()),
            merge_size,
            temporal_patch_size,
            min_pixels,
            max_pixels,
            video_max_pixels,
        );
        layered.inner = layered.inner.with_preprocessor_config(config);
        layered.sglang_resize = config.get_extra::<bool>(SGLANG_RESIZE_KEY).unwrap_or(false);
        layered.explicit_max_pixels = self.explicit_max_pixels || config.max_pixels.is_some();
        layered.explicit_min_pixels = self.explicit_min_pixels || config.min_pixels.is_some();
        // The aligned size is cut to the 28-pixel grid: a config with another
        // grid keeps the pixel bounds, as does one that states them.
        if !source_resized
            && !layered.sglang_resize
            && !layered.explicit_max_pixels
            && !layered.explicit_min_pixels
            && layered.inner.resizes()
            && layered.inner.get_factor() == 28
        {
            layered.inner.aligned_image_long_side = Some(minimax_resize::IMAGE_DEFAULT_LONG_SIDE);
        }
        layered.inner.validate()?;
        Ok(layered)
    }

    fn for_clip(&self, clip: &VideoClipOptions, frame: Option<(u32, u32)>) -> Cow<'_, Self> {
        if self.explicit_max_pixels {
            return Cow::Borrowed(self);
        }
        let inner = match (frame, clip.max_long_side_pixel) {
            // The aligned size is cut to the 28-pixel grid: a config with another grid keeps the
            // budget, which rounds to its own.
            (Some((width, height)), tier)
                if !self.explicit_min_pixels
                    && self.inner.resizes()
                    && self.inner.get_factor() == 28
                    && width > 0
                    && height > 0 =>
            {
                let (width, height) = minimax_resize::clip_dimensions(width, height, tier);
                self.inner
                    .clone()
                    .with_video_frame_target(height as usize, width as usize)
            }
            (_, Some(tier)) => {
                let tier = tier as usize;
                let budget = tier.saturating_mul(tier).max(self.inner.min_pixels());
                self.inner.clone().with_video_max_pixels(budget)
            }
            _ => return Cow::Borrowed(self),
        };
        Cow::Owned(Self {
            inner,
            explicit_max_pixels: self.explicit_max_pixels,
            explicit_min_pixels: self.explicit_min_pixels,
            sglang_resize: self.sglang_resize,
        })
    }

    fn check_video_budget(
        &self,
        frame: Option<(u32, u32)>,
        frame_count: usize,
    ) -> Result<(), TransformError> {
        let Some((width, height)) = frame else {
            return Ok(());
        };
        if frame_count == 0 || width == 0 || height == 0 {
            return Ok(());
        }
        let (out_h, out_w) = if let Some(target) = self.inner.video_frame_target() {
            target
        } else if self.inner.resizes() {
            self.inner
                .smart_resize_video(frame_count, height as usize, width as usize)?
        } else {
            (height as usize, width as usize)
        };
        let (Ok(out_w), Ok(out_h)) = (u32::try_from(out_w), u32::try_from(out_h)) else {
            return Err(TransformError::ShapeError(format!(
                "video pixel count exceeds limit {}",
                minimax_resize::VIDEO_MAX_TOTAL_PIXELS
            )));
        };
        minimax_resize::check_video_pixel_budget(out_w, out_h, frame_count)
            .map_err(|error| TransformError::ShapeError(error.to_string()))
    }
}

impl Deref for MiniMaxM3VisionProcessor {
    type Target = QwenVLProcessorBase;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl VisionPreProcessor for MiniMaxM3VisionProcessor {
    fn supports_bf16_batch_cache(&self) -> bool {
        true
    }

    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        self.inner.default_mean()
    }

    fn default_std(&self) -> [f64; 3] {
        self.inner.default_std()
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.inner.preprocess(images)
    }

    /// Write multi-image BF16 batches in one pass. Single images fall back to
    /// neutral U8 pixels, which the gateway converts when filling its BF16 cache.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype != EncoderDtype::BFloat16 || images.len() < 2 {
            return None;
        }
        self.inner.preprocess_wire(images, dtype)
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if self.sglang_resize {
            let pixels: Vec<_> = frames.iter().map(|frame| rgb_bytes(frame).2).collect();
            let borrowed: Vec<_> = frames
                .iter()
                .zip(&pixels)
                .map(|(frame, data)| RgbFrameRef {
                    width: frame.width(),
                    height: frame.height(),
                    data,
                })
                .collect();
            return self.preprocess_sglang_video(&borrowed, clip);
        }
        let frame = frames.first().map(|frame| (frame.width(), frame.height()));
        let processor = self.for_clip(clip, frame);
        processor.check_video_budget(frame, frames.len())?;
        processor.inner.preprocess_video(frames, clip)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if self.sglang_resize {
            return self.preprocess_sglang_video(frames, clip);
        }
        let frame = frames.first().map(|frame| (frame.width, frame.height));
        let processor = self.for_clip(clip, frame);
        processor.check_video_budget(frame, frames.len())?;
        processor.inner.preprocess_video_rgb(frames, clip)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        self.inner.calculate_num_tokens(width, height)
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        self.inner.image_input_elements(width, height)
    }

    fn model_name(&self) -> &'static str {
        self.inner.model_name()
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        self.inner.get_processed_size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::preprocessor_config::PatchSize;

    fn m3_config() -> PreProcessorConfig {
        serde_json::from_str(
            r#"{
                "processor_class": "MiniMaxVLProcessor",
                "process_image_mode": "dynamic_res",
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "size": [672, 672],
                "patch_size": 14,
                "img_token_compression_config": {
                    "image_token_compression_threshold": 1.1,
                    "image_token_compression_method": "patch_merge",
                    "max_image_resolution": 1008,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2
                },
                "add_start_end_special_tokens": true
            }"#,
        )
        .expect("checkpoint preprocessor config parses")
    }

    #[test]
    fn bf16_wire_matches_neutral_pixels() {
        let images = [(56, 84), (700, 672), (112, 56)].map(|(w, h)| {
            DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| {
                image::Rgb([x as u8, y as u8, (x + y) as u8])
            }))
        });
        let mut resized = m3_config();
        resized
            .extra
            .insert(RESIZED_KEY.to_owned(), serde_json::json!(true));
        let mut unnormalized = m3_config();
        unnormalized.do_normalize = Some(false);
        for config in [
            PreProcessorConfig::default(),
            m3_config(),
            resized,
            unnormalized,
        ] {
            let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
            for refs in [
                vec![&images[0], &images[1]],
                vec![&images[2], &images[0], &images[1], &images[2]],
            ] {
                let neutral = processor.preprocess(&refs).unwrap();
                let elements: usize = refs
                    .iter()
                    .map(|image| {
                        processor
                            .image_input_elements(image.width(), image.height())
                            .unwrap()
                    })
                    .sum();
                assert_eq!(elements, neutral.encoder_input.len());
                let wire = processor
                    .preprocess_wire(&refs, EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                assert_eq!(wire.encoder_input_shape(), neutral.encoder_input_shape());
                assert_eq!(
                    wire.encoder_input.write_as(EncoderDtype::BFloat16),
                    neutral.encoder_input.write_as(EncoderDtype::BFloat16)
                );
                assert_eq!(wire.feature_token_counts, neutral.feature_token_counts);
                assert_eq!(wire.item_sizes, neutral.item_sizes);
                assert_eq!(wire.model_specific.len(), neutral.model_specific.len());
                for (key, value) in &neutral.model_specific {
                    assert_eq!(
                        format!("{value:?}"),
                        format!("{:?}", wire.model_specific[key])
                    );
                }
            }
            for refs in [vec![], vec![&images[0]]] {
                assert!(processor
                    .preprocess_wire(&refs, EncoderDtype::BFloat16)
                    .is_none());
            }
            let invalid = DynamicImage::new_rgb8(0, 0);
            assert!(processor
                .preprocess_wire(&[&invalid, &images[0]], EncoderDtype::BFloat16)
                .unwrap()
                .is_err());
            for dtype in [
                EncoderDtype::Float32,
                EncoderDtype::Float16,
                EncoderDtype::Uint8,
            ] {
                assert!(processor
                    .preprocess_wire(&[&images[0], &images[1]], dtype)
                    .is_none());
            }
            assert!(processor.supports_bf16_batch_cache());
            assert!(!processor.supports_per_image_preprocessing());
        }
    }

    #[test]
    fn defaults_match_the_checkpoint() {
        let processor = MiniMaxM3VisionProcessor::new();
        assert_eq!(processor.patch_size(), 14);
        assert_eq!(processor.merge_size(), 2);
        assert_eq!(processor.temporal_patch_size(), 2);
        assert_eq!(processor.min_pixels(), 3136);
        assert_eq!(processor.max_pixels(), 451_584);
        assert_eq!(processor.model_name(), "minimax_m3");
    }

    #[test]
    fn max_pixels_matches_image_seq_length() {
        let processor = MiniMaxM3VisionProcessor::new();
        let factor = processor.patch_size() * processor.merge_size();
        assert_eq!(processor.max_pixels() / (factor * factor), 576);
    }

    #[test]
    fn reads_merge_params_from_the_nested_compression_block() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config())
            .expect("checkpoint config is valid");

        assert_eq!(processor.merge_size(), 2);
        assert_eq!(processor.temporal_patch_size(), 2);
        assert_eq!(processor.patch_size(), 14);
    }

    #[test]
    fn checkpoint_config_keeps_m3_pixel_bounds() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config())
            .expect("checkpoint config is valid");
        assert_eq!(processor.min_pixels(), 3136);
        assert_eq!(processor.max_pixels(), 451_584);
    }

    #[test]
    fn explicit_flat_keys_win_over_the_nested_block() {
        let mut config = m3_config();
        config.merge_size = Some(4);
        config.temporal_patch_size = Some(1);

        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config)
            .expect("checkpoint config is valid");
        assert_eq!(processor.merge_size(), 4);
        assert_eq!(processor.temporal_patch_size(), 1);
    }

    #[test]
    fn token_count_follows_the_merged_grid() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();

        assert_eq!(processor.calculate_num_tokens(448, 448).unwrap(), 256);
    }

    #[test]
    fn built_settings_survive_request_layering() {
        let processor = MiniMaxM3VisionProcessor::build(14, 2, 2, 3136, 200_704, 200_704);
        let mut config = m3_config();
        config.max_pixels = None;
        config.min_pixels = None;

        let layered = processor.layered_over(&config).unwrap();
        assert_eq!(layered.max_pixels(), 200_704);
        assert_eq!(layered.min_pixels(), 3136);
    }

    #[test]
    fn lowering_max_pixels_also_lowers_the_video_budget() {
        let processor = MiniMaxM3VisionProcessor::new();
        let mut config = m3_config();
        config.max_pixels = Some(100_352);

        let layered = processor.layered_over(&config).unwrap();
        assert_eq!(layered.max_pixels(), 100_352);
        assert_eq!(layered.video_max_pixels(), 100_352);
    }

    #[test]
    fn a_video_tier_sets_the_frame_budget() {
        let mut config = m3_config();
        config.do_resize = Some(false);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: Some(2016),
        };
        let frame = Some((2016, 1134));

        let layered = processor.for_clip(&clip, frame);
        assert_eq!(layered.video_max_pixels(), 2016 * 2016);
        assert_eq!(layered.max_pixels(), DEFAULT_MAX_PIXELS);

        let mut config = m3_config();
        config.max_pixels = Some(100_352);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let layered = processor.for_clip(&clip, frame);
        assert_eq!(layered.video_max_pixels(), 100_352);
    }

    #[test]
    fn a_tier_budget_never_drops_below_the_frame_minimum() {
        let mut config = m3_config();
        config.do_resize = Some(false);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: Some(28),
        };

        let layered = processor.for_clip(&clip, Some((28, 28)));
        assert_eq!(layered.video_max_pixels(), layered.min_pixels());
    }

    #[test]
    fn video_tiers_change_the_token_count() {
        use crate::vision::processor::VisionPreProcessor;

        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let tokens = |width: u32, height: u32, tier: Option<u32>| {
            let clip = VideoClipOptions {
                sample_fps: 2.0,
                max_long_side_pixel: tier,
            };
            let frames = vec![DynamicImage::new_rgb8(width, height); 4];
            processor
                .preprocess_video(&frames, &clip)
                .unwrap()
                .feature_token_counts[0]
        };

        let low = tokens(504, 284, Some(504));
        let mid = tokens(1008, 567, Some(1008));
        let high = tokens(2016, 1134, Some(2016));
        assert!(
            low < mid && mid < high,
            "tiers must order the token count: {low} < {mid} < {high}"
        );

        assert_eq!(tokens(2016, 1134, None), tokens(1008, 567, None));
        assert!(tokens(1008, 567, None) < mid);
    }

    #[test]
    fn malformed_compression_values_are_rejected() {
        for bad in ["\"two\"", "0", "2.5", "null"] {
            let raw = format!(
                r#"{{"patch_size": 14,
                     "img_token_compression_config": {{"spatial_merge_size": {bad}}}}}"#
            );
            let config: PreProcessorConfig = serde_json::from_str(&raw).unwrap();
            let err = MiniMaxM3VisionProcessor::new().layered_over(&config);
            assert!(
                err.is_err(),
                "a present but malformed spatial_merge_size ({bad}) must fail loudly"
            );
        }
    }

    #[test]
    fn absent_compression_block_uses_defaults() {
        let config: PreProcessorConfig = serde_json::from_str(r#"{"patch_size": 14}"#).unwrap();
        let layered = MiniMaxM3VisionProcessor::new()
            .layered_over(&config)
            .unwrap();
        assert_eq!(layered.merge_size(), DEFAULT_MERGE_SIZE);
        assert_eq!(layered.temporal_patch_size(), DEFAULT_TEMPORAL_PATCH_SIZE);
    }

    #[test]
    fn temporal_patch_size_from_follows_the_layering_precedence() {
        let mut config = m3_config();
        assert_eq!(
            MiniMaxM3VisionProcessor::temporal_patch_size_from(&config).unwrap(),
            2
        );
        config.temporal_patch_size = Some(4);
        assert_eq!(
            MiniMaxM3VisionProcessor::temporal_patch_size_from(&config).unwrap(),
            4
        );
        assert_eq!(
            MiniMaxM3VisionProcessor::temporal_patch_size_from(&PreProcessorConfig::default())
                .unwrap(),
            DEFAULT_TEMPORAL_PATCH_SIZE
        );
    }

    #[test]
    fn temporal_patch_size_from_rejects_unusable_block_values() {
        let mut config = m3_config();
        config.temporal_patch_size = Some(0);
        assert_eq!(
            MiniMaxM3VisionProcessor::temporal_patch_size_from(&config).unwrap(),
            2
        );
        for bad in ["0", "-1", "2.5", "\"two\"", "null"] {
            let raw =
                format!(r#"{{"img_token_compression_config": {{"temporal_patch_size": {bad}}}}}"#);
            let config: PreProcessorConfig = serde_json::from_str(&raw).unwrap();
            let error = MiniMaxM3VisionProcessor::temporal_patch_size_from(&config)
                .unwrap_err()
                .to_string();
            assert!(error.contains("temporal_patch_size"), "{error}");
            let constructed = MiniMaxM3VisionProcessor::from_preprocessor_config(&config)
                .err()
                .unwrap()
                .to_string();
            assert_eq!(
                error, constructed,
                "temporal_patch_size {bad}: one reader, one error"
            );
        }
    }

    #[test]
    fn layering_pairs_frames_by_the_temporal_patch_size_the_lookup_reports() {
        let mut flat = m3_config();
        flat.temporal_patch_size = Some(4);
        let mut zero_flat = m3_config();
        zero_flat.temporal_patch_size = Some(0);
        let nested: PreProcessorConfig =
            serde_json::from_str(r#"{"img_token_compression_config": {"temporal_patch_size": 3}}"#)
                .unwrap();

        for config in [
            m3_config(),
            flat,
            zero_flat,
            nested,
            PreProcessorConfig::default(),
        ] {
            let layered = MiniMaxM3VisionProcessor::new()
                .layered_over(&config)
                .unwrap();
            assert_eq!(
                layered.temporal_patch_size(),
                MiniMaxM3VisionProcessor::temporal_patch_size_from(&config).unwrap()
            );
        }
    }

    #[test]
    fn from_preprocessor_config_rejects_a_malformed_compression_block() {
        let config: PreProcessorConfig = serde_json::from_str(
            r#"{"patch_size": 14,
                 "img_token_compression_config": {"spatial_merge_size": "two"}}"#,
        )
        .unwrap();
        assert!(MiniMaxM3VisionProcessor::from_preprocessor_config(&config).is_err());
    }

    #[test]
    fn video_preprocessing_is_supported() {
        use crate::vision::processor::VisionPreProcessor;

        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let frames = vec![
            DynamicImage::new_rgb8(224, 224),
            DynamicImage::new_rgb8(224, 224),
        ];

        let out = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .expect("M3 supports video preprocessing");
        assert!(!out.feature_token_counts.is_empty());
    }

    #[test]
    fn narrow_video_matches_minimax_reference() {
        use crate::vision::processor::ModelSpecificValue;

        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/golden/minimax_narrow_video.json"
        ))
        .unwrap();
        let config = PreProcessorConfig {
            max_pixels: Some(DEFAULT_VIDEO_MAX_PIXELS),
            ..Default::default()
        };
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let width = case["width"].as_u64().unwrap() as u32;
            let height = case["height"].as_u64().unwrap() as u32;
            let frames = fixture["colors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|color| {
                    DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                        width,
                        height,
                        image::Rgb(std::array::from_fn(|i| color[i].as_u64().unwrap() as u8)),
                    ))
                })
                .collect::<Vec<_>>();
            let output = processor
                .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
                .unwrap();
            let shape = case["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect::<Vec<_>>();
            assert_eq!(output.encoder_input.shape(), shape);
            assert_eq!(output.feature_token_counts, vec![shape[0] / 4]);
            let expected_grid = case["grid"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect::<Vec<_>>();
            assert!(matches!(
                output.model_specific.get("video_grid_thw"),
                Some(ModelSpecificValue::IntTensor { data, shape })
                    if data == &expected_grid && shape == &[1, 3]
            ));
            for (index, &value) in output.encoder_input.as_f32().iter().enumerate() {
                let expected = case["channel_frame_values"][(index % 1176) / 196]
                    .as_f64()
                    .unwrap() as f32;
                assert!(
                    (value - expected).abs() < 1e-6,
                    "{width}x{height} patch value {index}: {value} != {expected}"
                );
            }
        }
    }

    #[test]
    fn video_zero_dimensions_are_rejected() {
        let processor = MiniMaxM3VisionProcessor::new();
        for (width, height) in [(0, 100), (100, 0), (0, 0)] {
            let frames = vec![DynamicImage::new_rgb8(width, height); 2];
            assert!(processor
                .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
                .is_err());
        }
    }

    fn image_grid_thw(out: &PreprocessedEncoderInputs) -> Vec<i64> {
        let crate::ModelSpecificValue::IntTensor { data, .. } =
            &out.model_specific["image_grid_thw"]
        else {
            panic!("image_grid_thw is an int tensor");
        };
        data.clone()
    }

    /// The checkpoint processor's pixel bounds, stated.
    fn stated_bounds() -> PreProcessorConfig {
        PreProcessorConfig {
            min_pixels: Some(DEFAULT_MIN_PIXELS),
            max_pixels: Some(DEFAULT_MAX_PIXELS),
            ..m3_config()
        }
    }

    #[test]
    fn images_not_resized_at_the_source_take_the_aligned_size() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        for (width, height, grid, tokens) in [
            (1, 1, [1, 12, 12], 36),
            (333, 1000, [1, 72, 24], 432),
            (512, 384, [1, 28, 38], 266),
            (640, 480, [1, 36, 46], 414),
            (1920, 1080, [1, 78, 138], 2691),
            (2000, 40, [1, 4, 144], 144),
            (4096, 4096, [1, 144, 144], 5184),
        ] {
            let out = processor
                .preprocess(&[&DynamicImage::new_rgb8(width, height)])
                .unwrap();
            assert_eq!(image_grid_thw(&out), grid, "{width}x{height}");
            assert_eq!(out.feature_token_counts, [tokens]);
            assert_eq!(out.item_sizes, [(width, height)]);
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                tokens
            );
        }
    }

    #[test]
    fn an_aligned_size_whose_tensor_passes_the_allocation_limit_is_refused() {
        let mut config = m3_config();
        config.temporal_patch_size = Some(128);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        assert!(processor.calculate_num_tokens(4096, 4096).is_err());
    }

    #[test]
    fn tiny_and_extreme_aspect_images_take_the_checkpoint_processors_grid() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let processor = processor.layered_over(&stated_bounds()).unwrap();
        for (width, height, grid, tokens) in [
            (1, 1, [1, 4, 4], 4),
            (2, 2, [1, 4, 4], 4),
            (7, 5, [1, 4, 6], 6),
            (16, 16, [1, 4, 4], 4),
            (64, 64, [1, 4, 4], 4),
            (128, 96, [1, 6, 10], 15),
            (2000, 40, [1, 2, 142], 71),
            (40, 2000, [1, 142, 2], 71),
            (1024, 768, [1, 40, 54], 540),
            (1920, 1080, [1, 36, 64], 576),
        ] {
            let out = processor
                .preprocess(&[&DynamicImage::new_rgb8(width, height)])
                .unwrap_or_else(|err| panic!("{width}x{height}: {err}"));
            assert_eq!(image_grid_thw(&out), grid, "{width}x{height} grid");
            assert_eq!(
                out.feature_token_counts,
                vec![tokens],
                "{width}x{height} tokens"
            );
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                tokens,
                "{width}x{height} count"
            );
            assert_eq!(
                out.item_sizes,
                vec![(width, height)],
                "{width}x{height} size"
            );
        }
    }

    #[test]
    fn thin_images_within_the_aspect_limit_preprocess_and_count_alike() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let processor = processor.layered_over(&stated_bounds()).unwrap();
        for (width, height, tokens) in [
            (672, 4, 24),
            (1008, 6, 36),
            (4000, 24, 143),
            (150, 1, 5),
            (200, 1, 7),
        ] {
            let out = processor
                .preprocess(&[&DynamicImage::new_rgb8(width, height)])
                .unwrap_or_else(|err| panic!("{width}x{height}: {err}"));
            assert_eq!(out.feature_token_counts, vec![tokens], "{width}x{height}");
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                tokens,
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn off_contract_aspect_ratios_are_rejected_with_the_callers_dimensions() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        for (width, height) in [(201, 1), (2, 500), (30_000, 100)] {
            let err = processor
                .preprocess(&[&DynamicImage::new_rgb8(width, height)])
                .expect_err("aspect ratio above 200:1 is rejected");
            let TransformError::InvalidShape { actual, .. } = err else {
                panic!("{width}x{height}: {err}");
            };
            assert_eq!(actual, vec![height as usize, width as usize]);
        }
    }

    #[test]
    fn a_mixed_batch_with_an_off_contract_image_is_rejected_as_a_whole() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let images = [
            DynamicImage::new_rgb8(112, 30_000),
            DynamicImage::new_rgb8(50, 50),
        ];
        let err = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .expect_err("rejected");
        let TransformError::InvalidShape { actual, .. } = err else {
            panic!("{err}");
        };
        assert_eq!(actual, vec![30_000, 112]);
    }

    #[test]
    fn token_count_matches_preprocess_under_pixel_overrides() {
        let mut config = m3_config();
        config.max_pixels = Some(100_352);
        config.min_pixels = Some(50_176);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        for (width, height) in [(400, 40), (50, 50), (672, 4), (300, 80), (400, 3)] {
            let out = processor
                .preprocess(&[&DynamicImage::new_rgb8(width, height)])
                .unwrap();
            assert_eq!(
                out.feature_token_counts,
                vec![processor.calculate_num_tokens(width, height).unwrap()],
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn mixed_batches_keep_their_order() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let images = [
            DynamicImage::new_rgb8(224, 224),
            DynamicImage::new_rgb8(400, 40),
            DynamicImage::new_rgb8(224, 224),
        ];
        let out = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(out.feature_token_counts, vec![64, 360, 64]);
    }

    #[test]
    fn item_sizes_report_the_callers_dimensions() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let images = [
            DynamicImage::new_rgb8(400, 40),
            DynamicImage::new_rgb8(224, 224),
        ];
        let out = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(out.item_sizes, vec![(400, 40), (224, 224)]);
    }

    #[test]
    fn images_and_video_frames_take_the_same_grid_rule() {
        let mut config = m3_config();
        config.max_pixels = Some(DEFAULT_MAX_PIXELS);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let image = processor
            .preprocess(&[&DynamicImage::new_rgb8(400, 40)])
            .unwrap();
        assert_eq!(image.feature_token_counts, vec![14]);
        let frames = vec![DynamicImage::new_rgb8(400, 40); 2];
        let clip = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        assert_eq!(clip.feature_token_counts, vec![14]);
    }

    fn video_grid_thw(out: &PreprocessedEncoderInputs) -> Vec<i64> {
        let crate::ModelSpecificValue::IntTensor { data, .. } =
            &out.model_specific["video_grid_thw"]
        else {
            panic!("video_grid_thw is an int tensor");
        };
        data.clone()
    }

    #[test]
    fn the_video_budget_bounds_each_frame_not_the_sampled_volume() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        assert_eq!(processor.video_resize_mode(), QwenVideoResizeMode::PerFrame);
        assert_eq!(processor.video_max_pixels(), 602_112);
        assert_eq!(
            processor.smart_resize_video(2, 720, 1280).unwrap(),
            (560, 1008)
        );
        assert_eq!(
            processor.smart_resize_video(16, 720, 1280).unwrap(),
            (560, 1008)
        );
        let mut config = m3_config();
        config.max_pixels = Some(DEFAULT_VIDEO_MAX_PIXELS);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let out = processor
            .preprocess_video(
                &vec![DynamicImage::new_rgb8(1280, 720); 2],
                &VideoClipOptions::sampled_at(2.0),
            )
            .unwrap();
        assert_eq!(video_grid_thw(&out), vec![1, 40, 72]);
        assert_eq!(out.feature_token_counts, vec![720]);

        let out = processor
            .preprocess_video(
                &vec![DynamicImage::new_rgb8(1280, 720); 16],
                &VideoClipOptions::sampled_at(2.0),
            )
            .unwrap();
        assert_eq!(video_grid_thw(&out), vec![8, 40, 72]);
        assert_eq!(out.feature_token_counts, vec![5760]);
    }

    #[test]
    fn video_frames_take_the_model_processors_aligned_size() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        for ((width, height, tier), (sized_width, sized_height)) in [
            ((504, 504, None), (504, 504)),
            ((816, 720, None), (672, 588)),
            ((400, 300, None), (420, 308)),
            ((816, 1104, None), (504, 672)),
            ((1080, 1486, None), (504, 672)),
            ((1920, 1080, None), (672, 392)),
            ((100, 20, None), (672, 168)),
            ((20, 100, None), (168, 672)),
            ((1, 1, None), (168, 168)),
            ((28, 28, None), (168, 168)),
            ((100, 100, None), (168, 168)),
            ((504, 284, Some(504)), (504, 308)),
            ((1008, 567, Some(1008)), (1008, 588)),
            ((2016, 1134, Some(2016)), (2016, 1148)),
            ((5572, 28, Some(5640)), (5628, 28)),
        ] {
            let clip = VideoClipOptions {
                sample_fps: 2.0,
                max_long_side_pixel: tier,
            };
            let frames = vec![DynamicImage::new_rgb8(width, height); 2];
            let out = processor.preprocess_video(&frames, &clip).unwrap();
            assert_eq!(
                video_grid_thw(&out),
                vec![1, sized_height / 14, sized_width / 14],
                "{width}x{height} frames under {tier:?}"
            );
            assert_eq!(
                out.feature_token_counts,
                vec![(sized_width / 28 * (sized_height / 28)) as usize]
            );
        }
    }

    #[test]
    fn an_explicit_minimum_keeps_the_area_budget_of_video_frames() {
        let mut config = m3_config();
        config.min_pixels = Some(336 * 336);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let frames = vec![DynamicImage::new_rgb8(28, 28); 2];
        let bytes = vec![0; 28 * 28 * 3];
        let rgb = [0; 2].map(|_| RgbFrameRef {
            width: 28,
            height: 28,
            data: &bytes,
        });
        for tier in [None, Some(504)] {
            let clip = VideoClipOptions {
                sample_fps: 2.0,
                max_long_side_pixel: tier,
            };
            for out in [
                processor.preprocess_video(&frames, &clip).unwrap(),
                processor.preprocess_video_rgb(&rgb, &clip).unwrap(),
            ] {
                assert_eq!(video_grid_thw(&out), [1, 24, 24], "under {tier:?}");
                assert_eq!(out.feature_token_counts, vec![144]);
            }
        }
    }

    #[test]
    fn a_config_off_the_28_pixel_grid_keeps_the_video_budget() {
        let mut merge_four = m3_config();
        merge_four.merge_size = Some(4);
        let mut patch_sixteen = m3_config();
        patch_sixteen.patch_size = Some(PatchSize {
            height: Some(16),
            width: Some(16),
        });
        for (config, (width, height, tier), grid, tokens) in [
            (&merge_four, (400, 300, None), [1, 20, 28], 35),
            (&merge_four, (1920, 1080, Some(1008)), [1, 52, 96], 312),
            (&patch_sixteen, (400, 300, None), [1, 18, 24], 108),
            (&patch_sixteen, (1920, 1080, Some(1008)), [1, 46, 84], 966),
        ] {
            let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(config).unwrap();
            let clip = VideoClipOptions {
                sample_fps: 2.0,
                max_long_side_pixel: tier,
            };
            let frames = vec![DynamicImage::new_rgb8(width, height); 2];
            let bytes = vec![0; (width * height * 3) as usize];
            let rgb = [0; 2].map(|_| RgbFrameRef {
                width,
                height,
                data: &bytes,
            });
            for out in [
                processor.preprocess_video(&frames, &clip).unwrap(),
                processor.preprocess_video_rgb(&rgb, &clip).unwrap(),
            ] {
                assert_eq!(
                    video_grid_thw(&out),
                    grid,
                    "{width}x{height} frames under {tier:?}"
                );
                assert_eq!(out.feature_token_counts, vec![tokens]);
            }
        }
    }

    #[test]
    fn large_images_are_bounded_by_max_pixels() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let processor = processor.layered_over(&stated_bounds()).unwrap();

        let tokens = processor.calculate_num_tokens(4096, 4096).unwrap();
        assert!(
            tokens <= 576,
            "expected at most image_seq_length (576) tokens, got {tokens}"
        );
    }

    #[test]
    fn smart_resize_floors_a_side_that_rounds_to_zero_like_the_reference() {
        let processor = MiniMaxM3VisionProcessor::new();
        assert_eq!(processor.inner.smart_resize(1, 100).unwrap(), (28, 112));
        assert_eq!(processor.inner.smart_resize(100, 1).unwrap(), (112, 28));
    }

    #[test]
    fn aligned_video_rejects_excess_temporal_pixel_budget() {
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&m3_config()).unwrap();
        let clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: Some(1288),
        };
        // 1288x1288 * ceil(364 / 2) = 301,927,808 > 301,056,000.
        let one_frame = vec![0u8; 1288 * 1288 * 3];
        let rgb = vec![
            RgbFrameRef {
                width: 1288,
                height: 1288,
                data: &one_frame,
            };
            364
        ];
        let err = processor
            .preprocess_video_rgb(&rgb, &clip)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("301056000"),
            "expected video pixel budget refusal, got: {err}"
        );

        let mut bounded_config = m3_config();
        bounded_config.max_pixels = Some(3_136);
        let bounded = MiniMaxM3VisionProcessor::from_preprocessor_config(&bounded_config).unwrap();
        let small_frame = vec![0u8; 400 * 40 * 3];
        let small_rgb = vec![
            RgbFrameRef {
                width: 400,
                height: 40,
                data: &small_frame,
            };
            4
        ];
        // aligned(400, 40, 1288) = 1288x140 (301,134,400 > 301,056,000), but explicit
        // max_pixels=3136 shrinks each frame to 168x28 (7,855,680).
        let for_bounded = bounded.for_clip(&clip, Some((400, 40)));
        assert!(for_bounded
            .check_video_budget(Some((400, 40)), 3340)
            .is_ok());
        assert!(bounded.preprocess_video_rgb(&small_rgb, &clip).is_ok());
    }

    #[test]
    fn a_pixel_budget_past_the_image_decoders_allocation_limit_is_refused_on_the_plan() {
        let config =
            PreProcessorConfig::from_json(r#"{"min_pixels":268435456,"max_pixels":268435456}"#)
                .unwrap();
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        assert!(processor.calculate_num_tokens(640, 480).is_err());
        let within =
            MiniMaxM3VisionProcessor::from_preprocessor_config(&PreProcessorConfig::default())
                .unwrap();
        assert!(within.calculate_num_tokens(640, 480).is_ok());
    }
}
