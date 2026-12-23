//! Qwen3-VL image processors: the shared `QwenVLProcessorBase` with patch size 16, factor 32 and
//! [0.5, 0.5, 0.5] mean/std.

use std::ops::Deref;

use image::DynamicImage;

use super::qwen_vl_base::{QwenVLConfig, QwenVLProcessorBase, QwenVideoResizeMode};
use crate::{
    encoder_inputs::EncoderDtype,
    types::{Modality, RgbFrameRef},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{PreprocessedEncoderInputs, VideoClipOptions, VisionPreProcessor},
        transforms::TransformError,
    },
};

pub(crate) const QWEN3_MEAN: [f64; 3] = [0.5, 0.5, 0.5];

pub(crate) const QWEN3_STD: [f64; 3] = [0.5, 0.5, 0.5];

/// Matches shortest_edge = 65536 from the HF config.
pub(crate) const DEFAULT_MIN_PIXELS: usize = 65536;

/// Matches longest_edge = 16777216 from the HF config.
pub(crate) const DEFAULT_MAX_PIXELS: usize = 16777216;

/// Covers a whole video volume; matches shortest_edge = 4096 from the HF video config.
pub(crate) const DEFAULT_VIDEO_MIN_PIXELS: usize = 4096;

/// Covers a whole video volume; matches longest_edge = 25165824 from the HF video config.
pub(crate) const DEFAULT_VIDEO_MAX_PIXELS: usize = 25165824;

pub(crate) const DEFAULT_PATCH_SIZE: usize = 16;

pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;

pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;

/// Qwen3-VL image processor.
#[derive(Debug, Clone)]
pub struct Qwen3VLProcessor {
    inner: QwenVLProcessorBase,
}

impl Default for Qwen3VLProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen3VLProcessor {
    /// Create a new Qwen3-VL processor with default settings.
    pub fn new() -> Self {
        Self::with_limits(
            DEFAULT_MIN_PIXELS,
            DEFAULT_MAX_PIXELS,
            DEFAULT_VIDEO_MIN_PIXELS,
            DEFAULT_VIDEO_MAX_PIXELS,
            DEFAULT_PATCH_SIZE,
            DEFAULT_MERGE_SIZE,
            DEFAULT_TEMPORAL_PATCH_SIZE,
        )
    }

    fn with_limits(
        image_min_pixels: usize,
        image_max_pixels: usize,
        video_min_pixels: usize,
        video_max_pixels: usize,
        patch_size: usize,
        merge_size: usize,
        temporal_patch_size: usize,
    ) -> Self {
        Self {
            inner: QwenVLProcessorBase::new(QwenVLConfig {
                patch_size,
                merge_size,
                min_pixels: image_min_pixels,
                max_pixels: image_max_pixels,
                video_min_pixels,
                video_max_pixels,
                video_resize_mode: QwenVideoResizeMode::TotalVolume,
                temporal_patch_size,
                mean: QWEN3_MEAN,
                std: QWEN3_STD,
                model_name: "qwen3-vl",
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_config(
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        temporal_patch_size: usize,
    ) -> Self {
        Self::with_limits(
            min_pixels,
            max_pixels,
            min_pixels,
            max_pixels,
            patch_size,
            merge_size,
            temporal_patch_size,
        )
    }

    /// Shared image-only configs keep the model family's separate video pixel budgets, matching the
    /// HF processor's defaults.
    pub fn from_config_for(config: &PreProcessorConfig, modality: Modality) -> Self {
        if modality == Modality::Video && !config.is_image_only_processor_type() {
            Self::from_video_preprocessor_config(config)
        } else {
            Self::from_image_preprocessor_config(config)
        }
    }

    fn with_transform_config(mut self, config: &PreProcessorConfig) -> Self {
        self.inner = self.inner.with_preprocessor_config(config);
        self
    }

    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let configured_min = config.min_pixels.or_else(|| config.get_shortest_edge());
        let configured_max = config.max_pixels.or_else(|| config.get_longest_edge());
        let min_pixels = configured_min.unwrap_or(DEFAULT_MIN_PIXELS);
        let max_pixels = configured_max.unwrap_or(DEFAULT_MAX_PIXELS);
        Self::with_limits(
            min_pixels,
            max_pixels,
            min_pixels,
            max_pixels,
            config.get_patch_size(DEFAULT_PATCH_SIZE),
            config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE),
            config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE),
        )
        .with_transform_config(config)
    }

    fn from_image_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let configured_min = config.min_pixels.or_else(|| config.get_shortest_edge());
        let configured_max = config.max_pixels.or_else(|| config.get_longest_edge());
        Self::with_limits(
            configured_min.unwrap_or(DEFAULT_MIN_PIXELS),
            configured_max.unwrap_or(DEFAULT_MAX_PIXELS),
            DEFAULT_VIDEO_MIN_PIXELS,
            DEFAULT_VIDEO_MAX_PIXELS,
            config.get_patch_size(DEFAULT_PATCH_SIZE),
            config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE),
            config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE),
        )
        .with_transform_config(config)
    }

    fn from_video_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let configured_min = config.min_pixels.or_else(|| config.get_shortest_edge());
        let configured_max = config.max_pixels.or_else(|| config.get_longest_edge());
        Self::with_limits(
            DEFAULT_MIN_PIXELS,
            DEFAULT_MAX_PIXELS,
            configured_min.unwrap_or(DEFAULT_VIDEO_MIN_PIXELS),
            configured_max.unwrap_or(DEFAULT_VIDEO_MAX_PIXELS),
            config.get_patch_size(DEFAULT_PATCH_SIZE),
            config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE),
            config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE),
        )
        .with_transform_config(config)
    }

    /// The `(height, width)` an image is resized to: sides multiples of `get_factor`, area within
    /// the pixel bounds; an error for a zero side or an aspect ratio past 200:1.
    pub fn smart_resize(
        &self,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize), TransformError> {
        self.inner.smart_resize(height, width)
    }
}

impl Deref for Qwen3VLProcessor {
    type Target = QwenVLProcessorBase;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl VisionPreProcessor for Qwen3VLProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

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

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        self.inner.preprocess_wire(images, dtype)
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.inner.preprocess_video(frames, clip)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.inner.preprocess_video_rgb(frames, clip)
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
    use std::collections::HashMap;

    use image::{Rgb, RgbImage};

    use super::*;
    use crate::{
        test_support::{assert_two_image_batch, create_test_image},
        vision::{preprocessor_config::PatchSize, processor::ModelSpecificValue},
    };

    #[test]
    fn test_qwen3_vl_processor_default() {
        let processor = Qwen3VLProcessor::new();
        assert_eq!(processor.patch_size(), 16);
        assert_eq!(processor.merge_size(), 2);
        assert_eq!(processor.min_pixels(), DEFAULT_MIN_PIXELS);
        assert_eq!(processor.max_pixels(), DEFAULT_MAX_PIXELS);
        assert_eq!(processor.inner.video_min_pixels(), DEFAULT_VIDEO_MIN_PIXELS);
        assert_eq!(processor.inner.video_max_pixels(), DEFAULT_VIDEO_MAX_PIXELS);
        assert_eq!(processor.get_factor(), 32); // 16 * 2
    }

    #[test]
    fn test_with_config_preserves_shared_image_and_video_limits() {
        let processor = Qwen3VLProcessor::with_config(16, 2, 8192, 1_048_576, 2);

        assert_eq!(processor.min_pixels(), 8192);
        assert_eq!(processor.max_pixels(), 1_048_576);
        assert_eq!(processor.inner.video_min_pixels(), 8192);
        assert_eq!(processor.inner.video_max_pixels(), 1_048_576);
    }

    #[test]
    fn test_smart_resize_within_bounds() {
        let processor = Qwen3VLProcessor::new();

        let (h, w) = processor.smart_resize(500, 500).unwrap();

        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);

        assert!(h * w >= processor.min_pixels());
        assert!(h * w <= processor.max_pixels());
    }

    #[test]
    fn test_smart_resize_aspect_ratio_preserved() {
        let processor = Qwen3VLProcessor::new();

        let (h, w) = processor.smart_resize(400, 800).unwrap();

        let original_ratio = 800.0 / 400.0;
        let new_ratio = w as f64 / h as f64;
        assert!((new_ratio - original_ratio).abs() < 0.5);
    }

    #[test]
    fn test_smart_resize_extreme_aspect_ratio_error() {
        let processor = Qwen3VLProcessor::new();

        let result = processor.smart_resize(100, 30000);
        assert!(result.is_err());
    }

    #[test]
    fn test_smart_resize_small_dimension_clamps_to_factor() {
        let processor = Qwen3VLProcessor::new();

        let (h, w) = processor.smart_resize(10, 100).unwrap();
        assert!(h >= 32);
        assert!(w >= 32);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
    }

    #[test]
    fn test_calculate_grid_thw_image() {
        let processor = Qwen3VLProcessor::new();

        let (t, h, w) = processor.calculate_grid_thw(480, 640, 1);

        assert_eq!(t, 1); // Single image
        assert_eq!(h, 480 / 16); // 30
        assert_eq!(w, 640 / 16); // 40
    }

    #[test]
    fn test_calculate_tokens() {
        let processor = Qwen3VLProcessor::new();

        let tokens = processor.calculate_tokens_from_grid(1, 30, 40);
        assert_eq!(tokens, (30 * 40) / 4); // 300
    }

    #[test]
    fn test_qwen3_vl_preprocess() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_normalize: Some(true),
            image_mean: Some(QWEN3_MEAN.to_vec()),
            image_std: Some(QWEN3_STD.to_vec()),
            patch_size: Some(PatchSize {
                height: Some(16),
                width: Some(16),
            }),
            merge_size: Some(2),
            min_pixels: Some(DEFAULT_MIN_PIXELS),
            max_pixels: Some(DEFAULT_MAX_PIXELS),
            ..Default::default()
        };
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Image);

        let image = create_test_image(640, 480, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.ndim(), 2);
        assert!(result.encoder_input.shape()[0] > 0); // total_patches > 0

        let flat = result.encoder_input_flat();
        assert!(flat.iter().all(|&v| (-1.5..=1.5).contains(&v)));

        assert!(result.model_specific.contains_key("image_grid_thw"));
        assert!(result.model_specific.contains_key("patches_per_image"));

        assert!(result.feature_token_counts[0] > 0);
    }

    #[test]
    fn test_qwen3_vl_preprocess_multiple() {
        let config = PreProcessorConfig {
            image_mean: Some(QWEN3_MEAN.to_vec()),
            image_std: Some(QWEN3_STD.to_vec()),
            ..Default::default()
        };
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Image);

        let images = [
            create_test_image(640, 480, Rgb([100, 100, 100])),
            create_test_image(480, 640, Rgb([150, 150, 150])),
        ];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_two_image_batch(&result);
    }

    // Guards the gateway pixel cache, which stores one entry per image and is only sound if
    // preprocessing image i is independent of the other images in the batch.
    #[test]
    fn per_image_preprocess_equals_batched_slices() {
        let config = PreProcessorConfig {
            image_mean: Some(QWEN3_MEAN.to_vec()),
            image_std: Some(QWEN3_STD.to_vec()),
            ..Default::default()
        };
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Image);

        let image_a = create_test_image(640, 480, Rgb([100, 110, 120]));
        let image_b = create_test_image(420, 560, Rgb([10, 200, 90]));

        let batched = processor.preprocess(&[&image_a, &image_b]).unwrap();
        let single_a = processor.preprocess(&[&image_a]).unwrap();
        let single_b = processor.preprocess(&[&image_b]).unwrap();

        assert_eq!(
            batched.feature_token_counts,
            vec![
                single_a.feature_token_counts[0],
                single_b.feature_token_counts[0]
            ]
        );

        let pa = single_a.encoder_input.shape()[0];
        let pb = single_b.encoder_input.shape()[0];
        assert_eq!(batched.encoder_input.shape()[0], pa + pb);
        assert_eq!(
            batched.encoder_input.slice_axis0(0, pa).unwrap(),
            single_a.encoder_input
        );
        assert_eq!(
            batched.encoder_input.slice_axis0(pa, pb).unwrap(),
            single_b.encoder_input
        );

        let grid = |inputs: &PreprocessedEncoderInputs| match inputs
            .model_specific
            .get("image_grid_thw")
        {
            Some(ModelSpecificValue::IntTensor { data, .. }) => data.clone(),
            other => panic!("expected image_grid_thw IntTensor, got {other:?}"),
        };
        let mut expected_grid = grid(&single_a);
        expected_grid.extend(grid(&single_b));
        assert_eq!(grid(&batched), expected_grid);
    }

    /// The reference tests a clip's volume with the frame count rounded half to even to the
    /// temporal patch, so 5, 9, 13, 17 and 25 frames count as 4, 8, 12, 16 and 24; sizes are the
    /// reference's `smart_resize`.
    #[test]
    fn a_frame_count_one_above_a_multiple_of_four_takes_the_references_volume() {
        let processor = Qwen3VLProcessor::new();
        for (frames, height, width, expected) in [
            (13, 1080, 1920, (1088, 1920)),
            (9, 1440, 2048, (1440, 2048)),
            (25, 800, 1280, (800, 1280)),
            (17, 1080, 1440, (1088, 1440)),
            (7, 1080, 1920, (1088, 1920)),
            (17, 1080, 1920, (896, 1600)),
        ] {
            assert_eq!(
                processor
                    .inner
                    .smart_resize_video(frames, height, width)
                    .unwrap(),
                expected,
                "{frames} frames of {width} x {height}"
            );
        }

        let config = PreProcessorConfig::from_value(serde_json::json!({
            "size": {"shortest_edge": 4096, "longest_edge": 400_000}
        }))
        .unwrap();
        let named = Qwen3VLProcessor::from_config_for(&config, Modality::Video);
        assert_eq!(
            named.inner.smart_resize_video(5, 240, 320).unwrap(),
            (256, 320)
        );
    }

    /// The reference scales a clip with a side under the factor, both sides by the larger of
    /// `factor / height` and `factor / width`, truncated; sizes are the reference's own
    /// `smart_resize`.
    #[test]
    fn a_clip_with_a_side_under_the_factor_takes_the_references_size() {
        let processor = Qwen3VLProcessor::new();
        for (frames, height, width, expected) in [
            (4, 12, 20, (32, 64)),
            (4, 31, 31, (32, 32)),
            (4, 640, 16, (1280, 32)),
            (4, 20, 100, (32, 160)),
            (4, 7, 1300, (32, 5952)),
            (2, 1, 1, (64, 64)),
            (4, 31, 6200, (32, 6400)),
        ] {
            assert_eq!(
                processor
                    .inner
                    .smart_resize_video(frames, height, width)
                    .unwrap(),
                expected,
                "{frames} frames of {width} x {height}"
            );
        }
        for (height, width) in [(2, 401), (31, 6201)] {
            assert!(
                matches!(
                    processor.inner.smart_resize_video(4, height, width),
                    Err(TransformError::InvalidShape { expected, actual })
                        if expected.contains("aspect ratio") && actual == [height, width]
                ),
                "{width} x {height}"
            );
        }

        let config = PreProcessorConfig::default();
        let video = Qwen3VLProcessor::from_config_for(&config, Modality::Video);
        let frames: Vec<_> = (0..4)
            .map(|level| create_test_image(20, 12, Rgb([60 * level + 30; 3])))
            .collect();
        let result = video
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        assert!(matches!(
            result.model_specific.get("video_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data == &vec![2, 2, 4] && shape == &vec![1, 3]
        ));
    }

    #[test]
    fn test_qwen3_vl_preprocess_video() {
        let config = PreProcessorConfig {
            image_mean: Some(QWEN3_MEAN.to_vec()),
            image_std: Some(QWEN3_STD.to_vec()),
            ..Default::default()
        };
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);

        let frames = vec![
            create_test_image(640, 480, Rgb([100, 100, 100])),
            create_test_image(640, 480, Rgb([150, 150, 150])),
            create_test_image(640, 480, Rgb([200, 200, 200])),
        ];

        let result = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        assert_eq!(result.encoder_input.ndim(), 2);
        assert_eq!(result.feature_token_counts.len(), 1);
        assert!(result.model_specific.contains_key("video_grid_thw"));

        if let Some(ModelSpecificValue::IntTensor { data, shape }) =
            result.model_specific.get("video_grid_thw")
        {
            assert_eq!(shape, &[1, 3]);
            assert_eq!(data[0], 2); // 3 frames padded to 4, temporal_patch_size=2
        } else {
            panic!("Expected video_grid_thw to be IntTensor");
        }
        assert!(matches!(
            result.model_specific.get("video_second_per_grid"),
            Some(ModelSpecificValue::Tensor { data, shape })
                if data == &vec![1.0] && shape == &vec![1]
        ));
    }

    #[test]
    fn test_qwen3_vl_preprocess_video_rgb_applies_config() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(8),
                width: Some(8),
            }),
            merge_size: Some(1),
            temporal_patch_size: Some(4),
            min_pixels: Some(1),
            max_pixels: Some(4096),
            ..Default::default()
        };
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);

        let frames = vec![
            create_test_image(32, 32, Rgb([100, 100, 100])),
            create_test_image(32, 32, Rgb([150, 150, 150])),
            create_test_image(32, 32, Rgb([200, 200, 200])),
        ];
        let rgb_images: Vec<RgbImage> = frames.iter().map(|frame| frame.to_rgb8()).collect();
        let rgb_frames: Vec<RgbFrameRef<'_>> = rgb_images
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect();

        let dynamic = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();
        let rgb = processor
            .preprocess_video_rgb(&rgb_frames, &VideoClipOptions::sampled_at(2.0))
            .unwrap();

        assert_eq!(rgb.encoder_input.shape(), dynamic.encoder_input.shape());
        assert_eq!(rgb.feature_token_counts, dynamic.feature_token_counts);
        let Some(ModelSpecificValue::IntTensor {
            data: rgb_grid,
            shape: rgb_shape,
        }) = rgb.model_specific.get("video_grid_thw")
        else {
            panic!("Expected RGB video_grid_thw to be IntTensor");
        };
        let Some(ModelSpecificValue::IntTensor {
            data: dynamic_grid,
            shape: dynamic_shape,
        }) = dynamic.model_specific.get("video_grid_thw")
        else {
            panic!("Expected dynamic video_grid_thw to be IntTensor");
        };
        assert_eq!(rgb_shape, dynamic_shape);
        assert_eq!(rgb_grid, dynamic_grid);
    }

    #[test]
    fn test_qwen3_vl_from_config() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(16),
                width: Some(16),
            }),
            merge_size: Some(4),
            min_pixels: Some(100000),
            max_pixels: Some(500000),
            temporal_patch_size: Some(4),
            ..Default::default()
        };

        let processor = Qwen3VLProcessor::from_preprocessor_config(&config);

        assert_eq!(processor.patch_size(), 16);
        assert_eq!(processor.merge_size(), 4);
        assert_eq!(processor.min_pixels(), 100000);
        assert_eq!(processor.max_pixels(), 500000);
        assert_eq!(processor.temporal_patch_size(), 4);
        assert_eq!(processor.inner.video_min_pixels(), 100000);
        assert_eq!(processor.inner.video_max_pixels(), 500000);
    }

    #[test]
    fn test_qwen3_vl_video_config_uses_size_edges() {
        let config = PreProcessorConfig {
            size: Some(HashMap::from([
                ("shortest_edge".to_string(), 4096),
                ("longest_edge".to_string(), 25165824),
            ])),
            ..Default::default()
        };

        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);

        assert_eq!(processor.min_pixels(), DEFAULT_MIN_PIXELS);
        assert_eq!(processor.max_pixels(), DEFAULT_MAX_PIXELS);
        assert_eq!(processor.inner.video_min_pixels(), 4096);
        assert_eq!(processor.inner.video_max_pixels(), 25165824);
        assert_eq!(
            processor.inner.smart_resize_video(239, 720, 1280).unwrap(),
            (224, 416)
        );
    }

    #[test]
    fn test_qwen3_vl_image_config_keeps_video_defaults() {
        let config = PreProcessorConfig {
            image_processor_type: Some("Qwen3VLImageProcessor".to_string()),
            min_pixels: Some(100000),
            max_pixels: Some(500000),
            ..Default::default()
        };

        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Video);

        assert_eq!(processor.min_pixels(), 100000);
        assert_eq!(processor.max_pixels(), 500000);
        assert_eq!(processor.inner.video_min_pixels(), DEFAULT_VIDEO_MIN_PIXELS);
        assert_eq!(processor.inner.video_max_pixels(), DEFAULT_VIDEO_MAX_PIXELS);
    }

    #[test]
    fn test_model_name() {
        let processor = Qwen3VLProcessor::new();
        assert_eq!(processor.model_name(), "qwen3-vl");
    }

    #[test]
    fn test_default_mean_std() {
        let processor = Qwen3VLProcessor::new();
        assert_eq!(processor.default_mean(), QWEN3_MEAN);
        assert_eq!(processor.default_std(), QWEN3_STD);
    }

    #[test]
    fn test_qwen3_vs_qwen2_differences() {
        let processor = Qwen3VLProcessor::new();

        assert_eq!(processor.patch_size(), 16);

        assert_eq!(processor.get_factor(), 32);

        assert_eq!(processor.default_mean(), [0.5, 0.5, 0.5]);
        assert_eq!(processor.default_std(), [0.5, 0.5, 0.5]);
    }

    #[test]
    fn test_smart_resize_grayscale_400x300() {
        // 400/32 = 12.5 rounds to 12 (banker's rounding) -> 384; 300/32 = 9.375 -> 9 -> 288.
        let processor = Qwen3VLProcessor::new();

        let (h, w) = processor.smart_resize(300, 400).unwrap();

        assert_eq!(h, 288, "Height should be 288");
        assert_eq!(w, 384, "Width should be 384");
    }

    #[test]
    fn a_pixel_budget_past_the_image_decoders_allocation_limit_is_refused_on_the_plan() {
        // This pixel floor plans an ordinary image past the image decoder's allocation limit; only
        // the plan is read, no buffer is built.
        let config =
            PreProcessorConfig::from_json(r#"{"min_pixels":268435456,"max_pixels":268435456}"#)
                .unwrap();
        let processor = Qwen3VLProcessor::from_config_for(&config, Modality::Image);
        assert!(processor.calculate_num_tokens(640, 480).is_err());
        let within =
            Qwen3VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Image);
        assert!(within.calculate_num_tokens(640, 480).is_ok());
    }
}
