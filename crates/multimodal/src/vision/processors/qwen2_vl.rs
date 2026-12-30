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

pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// The reference image processor's own default minimum pixels.
pub(crate) const DEFAULT_MIN_PIXELS: usize = 56 * 56;

pub(crate) const DEFAULT_MAX_PIXELS: usize = 1280 * 28 * 28;

pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;

pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;

pub(crate) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;

/// The video processor's own minimum pixels per frame, for a config that
/// names none (128 * 28 * 28 = 100,352).
pub(crate) const DEFAULT_VIDEO_MIN_PIXELS: usize = 128 * 28 * 28;

/// The video processor's own maximum pixels per frame, for a config that
/// names none (768 * 28 * 28 = 602,112).
pub(crate) const DEFAULT_VIDEO_MAX_PIXELS: usize = 768 * 28 * 28;

/// Clip volume minimum for the image-built processor when the config names none; the reference
/// reads a clip through its video processor alone, so no reference default covers it.
const DEFAULT_CLIP_VOLUME_MIN_PIXELS: usize = 256 * 28 * 28;

/// Still-image minimum for the clip-built processor when the config names none; the reference reads
/// a still through its image processor alone, so no reference default covers it.
const DEFAULT_CLIP_FORM_IMAGE_MIN_PIXELS: usize = 256 * 28 * 28;

/// Qwen2-VL image processor.
#[derive(Debug, Clone)]
pub struct Qwen2VLProcessor {
    inner: QwenVLProcessorBase,
}

impl Default for Qwen2VLProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen2VLProcessor {
    /// Create a new Qwen2-VL processor with default settings.
    pub fn new() -> Self {
        Self {
            inner: QwenVLProcessorBase::new(QwenVLConfig {
                patch_size: DEFAULT_PATCH_SIZE,
                merge_size: DEFAULT_MERGE_SIZE,
                min_pixels: DEFAULT_MIN_PIXELS,
                max_pixels: DEFAULT_MAX_PIXELS,
                video_min_pixels: DEFAULT_CLIP_VOLUME_MIN_PIXELS,
                video_max_pixels: DEFAULT_MAX_PIXELS,
                video_resize_mode: QwenVideoResizeMode::TotalVolume,
                temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
                mean: CLIP_MEAN,
                std: CLIP_STD,
                model_name: "qwen2-vl",
            }),
        }
    }

    #[cfg(test)]
    fn with_config(
        patch_size: usize,
        merge_size: usize,
        min_pixels: usize,
        max_pixels: usize,
        temporal_patch_size: usize,
    ) -> Self {
        Self {
            inner: QwenVLProcessorBase::new(QwenVLConfig {
                patch_size,
                merge_size,
                min_pixels,
                max_pixels,
                video_min_pixels: min_pixels,
                video_max_pixels: max_pixels,
                video_resize_mode: QwenVideoResizeMode::TotalVolume,
                temporal_patch_size,
                mean: CLIP_MEAN,
                std: CLIP_STD,
                model_name: "qwen2-vl",
            }),
        }
    }

    /// The pixel bounds are `min_pixels` / `max_pixels`, else the `size` edges the reference saves
    /// them under today.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let named_min = config.min_pixels.or_else(|| config.get_shortest_edge());
        let max_pixels = config
            .max_pixels
            .or_else(|| config.get_longest_edge())
            .unwrap_or(DEFAULT_MAX_PIXELS);
        Self {
            inner: QwenVLProcessorBase::from_configs(
                QwenVLConfig {
                    patch_size: config.get_patch_size(DEFAULT_PATCH_SIZE),
                    merge_size: config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE),
                    min_pixels: named_min.unwrap_or(DEFAULT_MIN_PIXELS),
                    max_pixels,
                    video_min_pixels: named_min.unwrap_or(DEFAULT_CLIP_VOLUME_MIN_PIXELS),
                    video_max_pixels: max_pixels,
                    video_resize_mode: QwenVideoResizeMode::TotalVolume,
                    temporal_patch_size: config
                        .temporal_patch_size
                        .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE),
                    mean: CLIP_MEAN,
                    std: CLIP_STD,
                    model_name: "qwen2-vl",
                },
                config,
            ),
        }
    }

    pub(crate) fn from_config_for(config: &PreProcessorConfig, modality: Modality) -> Self {
        if modality == Modality::Video {
            Self::from_video_preprocessor_config(config)
        } else {
            Self::from_preprocessor_config(config)
        }
    }

    fn from_video_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let video_min_pixels = config
            .min_pixels
            .or_else(|| config.get_shortest_edge())
            .unwrap_or(DEFAULT_VIDEO_MIN_PIXELS);
        let video_max_pixels = config
            .max_pixels
            .or_else(|| config.get_longest_edge())
            .unwrap_or(DEFAULT_VIDEO_MAX_PIXELS);
        Self {
            inner: QwenVLProcessorBase::from_configs(
                QwenVLConfig {
                    patch_size: config.get_patch_size(DEFAULT_PATCH_SIZE),
                    merge_size: config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE),
                    min_pixels: config
                        .min_pixels
                        .unwrap_or(DEFAULT_CLIP_FORM_IMAGE_MIN_PIXELS),
                    max_pixels: config.max_pixels.unwrap_or(DEFAULT_MAX_PIXELS),
                    video_min_pixels,
                    video_max_pixels,
                    // Each frame is sized within the video bounds on its own, as the
                    // family's own video processor sizes it; the clip's total is not capped.
                    video_resize_mode: QwenVideoResizeMode::PerFrame,
                    temporal_patch_size: config
                        .temporal_patch_size
                        .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE),
                    mean: CLIP_MEAN,
                    std: CLIP_STD,
                    model_name: "qwen2-vl",
                },
                config,
            ),
        }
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

impl Deref for Qwen2VLProcessor {
    type Target = QwenVLProcessorBase;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl VisionPreProcessor for Qwen2VLProcessor {
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn supports_bf16_batch_cache(&self) -> bool {
        true
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        self.inner.image_input_elements(width, height)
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

    fn model_name(&self) -> &'static str {
        self.inner.model_name()
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        self.inner.get_processed_size()
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;
    use crate::{
        test_support::{assert_two_image_batch, create_test_image, lcg_rgb_image},
        vision::{
            preprocessor_config::PatchSize, processor::ModelSpecificValue,
            transforms::TENSOR_PIXEL_BYTES,
        },
    };

    #[test]
    fn test_qwen2_vl_processor_default() {
        let processor = Qwen2VLProcessor::new();
        assert_eq!(processor.patch_size(), 14);
        assert_eq!(processor.merge_size(), 2);
        assert_eq!(processor.min_pixels(), DEFAULT_MIN_PIXELS);
        assert_eq!(processor.max_pixels(), DEFAULT_MAX_PIXELS);
        assert_eq!(processor.get_factor(), 28); // 14 * 2
    }

    #[test]
    fn video_frames_preprocess_through_the_shared_pipeline() {
        let processor = Qwen2VLProcessor::with_config(14, 2, 56 * 56, 56 * 56 * 4, 2);
        let frames: Vec<DynamicImage> = (0..4).map(|_| DynamicImage::new_rgb8(56, 56)).collect();
        let clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: None,
        };
        let inputs = processor.preprocess_video(&frames, &clip).expect("a clip");
        assert_eq!(inputs.feature_token_counts, vec![8]);
        for key in [
            "video_grid_thw",
            "patches_per_video",
            "video_second_per_grid",
        ] {
            assert!(inputs.model_specific.contains_key(key), "{key}");
        }
        let config = PreProcessorConfig {
            min_pixels: Some(3136),
            max_pixels: Some(12_845_056),
            ..PreProcessorConfig::default()
        };
        let from_config = Qwen2VLProcessor::from_config_for(&config, Modality::Video);
        assert_eq!(from_config.video_min_pixels(), 3136);
        assert_eq!(from_config.video_max_pixels(), 12_845_056);
        let bare =
            Qwen2VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
        assert_eq!(bare.video_min_pixels(), DEFAULT_VIDEO_MIN_PIXELS);
        assert_eq!(bare.video_max_pixels(), DEFAULT_VIDEO_MAX_PIXELS);
        let image = Qwen2VLProcessor::from_config_for(&config, Modality::Image);
        assert_eq!(image.min_pixels(), 3136);
    }

    #[test]
    fn test_smart_resize_within_bounds() {
        let processor = Qwen2VLProcessor::new();

        let (h, w) = processor.smart_resize(500, 500).unwrap();

        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);

        assert!(h * w >= processor.min_pixels());
        assert!(h * w <= processor.max_pixels());
    }

    #[test]
    fn test_smart_resize_too_large() {
        let processor = Qwen2VLProcessor::new();

        let (h, w) = processor.smart_resize(3000, 3000).unwrap();

        assert!(h * w <= processor.max_pixels());
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
    }

    #[test]
    fn test_smart_resize_too_small() {
        let processor = Qwen2VLProcessor::new();

        let (h, w) = processor.smart_resize(20, 50).unwrap();

        assert_eq!((h, w), (56, 112));
        assert!(h * w >= processor.min_pixels());
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
    }

    #[test]
    fn test_smart_resize_aspect_ratio_preserved() {
        let processor = Qwen2VLProcessor::new();

        let (h, w) = processor.smart_resize(400, 800).unwrap();

        let original_ratio = 800.0 / 400.0;
        let new_ratio = w as f64 / h as f64;
        assert!((new_ratio - original_ratio).abs() < 0.5);
    }

    #[test]
    fn test_smart_resize_extreme_aspect_ratio_error() {
        let processor = Qwen2VLProcessor::new();

        // 300:1 aspect ratio - should fail
        let result = processor.smart_resize(100, 30000);
        assert!(result.is_err());
    }

    #[test]
    fn test_smart_resize_small_dimension_clamps_to_factor() {
        let processor = Qwen2VLProcessor::new();

        let (h, w) = processor.smart_resize(10, 100).unwrap();
        assert!(h >= 28);
        assert!(w >= 28);
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
    }

    #[test]
    fn test_calculate_grid_thw_image() {
        let processor = Qwen2VLProcessor::new();

        let (t, h, w) = processor.calculate_grid_thw(448, 448, 1);

        assert_eq!(t, 1); // Single image
        assert_eq!(h, 448 / 14); // 32
        assert_eq!(w, 448 / 14); // 32
    }

    #[test]
    fn test_calculate_tokens() {
        let processor = Qwen2VLProcessor::new();

        let tokens = processor.calculate_tokens_from_grid(1, 32, 32);
        assert_eq!(tokens, (32 * 32) / 4); // 256
    }

    #[test]
    fn test_qwen2_vl_preprocess() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_normalize: Some(true),
            image_mean: Some(CLIP_MEAN.to_vec()),
            image_std: Some(CLIP_STD.to_vec()),
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            merge_size: Some(2),
            min_pixels: Some(DEFAULT_MIN_PIXELS),
            max_pixels: Some(DEFAULT_MAX_PIXELS),
            ..Default::default()
        };
        let processor = Qwen2VLProcessor::from_preprocessor_config(&config);

        let image = create_test_image(600, 400, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.ndim(), 2);
        assert!(result.encoder_input.shape()[0] > 0); // total_patches > 0

        let flat = result.encoder_input_flat();
        assert!(flat.iter().all(|&v| v.abs() < 1.0)); // Should be normalized

        assert!(result.model_specific.contains_key("image_grid_thw"));
        assert!(result.model_specific.contains_key("patches_per_image"));

        assert!(result.feature_token_counts[0] > 0);
    }

    /// `do_rescale=false, do_normalize=false` is the raw-pixel contract of an engine that rescales
    /// and normalizes on device.
    #[test]
    fn test_qwen2_vl_preprocess_raw_pixels() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_rescale: Some(false),
            do_normalize: Some(false),
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            merge_size: Some(2),
            min_pixels: Some(DEFAULT_MIN_PIXELS),
            max_pixels: Some(DEFAULT_MAX_PIXELS),
            ..Default::default()
        };
        let processor = Qwen2VLProcessor::from_preprocessor_config(&config);
        let image = create_test_image(600, 400, Rgb([17, 128, 255]));
        let result = processor.preprocess(&[&image]).unwrap();
        let flat = result.encoder_input_flat();
        assert!(!flat.is_empty());
        assert!(flat
            .iter()
            .all(|&v| v == v.round() && (0.0..=255.0).contains(&v)));
        let mut seen: Vec<i32> = flat.iter().map(|&v| v as i32).collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen, vec![17, 128, 255]);
    }

    #[test]
    fn test_qwen2_vl_preprocess_multiple() {
        let processor = Qwen2VLProcessor::new();
        let images = [
            create_test_image(600, 400, Rgb([100, 100, 100])),
            create_test_image(400, 600, Rgb([150, 150, 150])),
        ];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_two_image_batch(&result);
    }

    #[test]
    fn test_qwen2_vl_from_config() {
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

        let processor = Qwen2VLProcessor::from_preprocessor_config(&config);

        assert_eq!(processor.patch_size(), 16);
        assert_eq!(processor.merge_size(), 4);
        assert_eq!(processor.min_pixels(), 100000);
        assert_eq!(processor.max_pixels(), 500000);
        assert_eq!(processor.temporal_patch_size(), 4);
    }

    #[test]
    fn size_edges_bound_an_image_without_the_pixel_keys() {
        let config = PreProcessorConfig::from_json(
            r#"{"size": {"shortest_edge": 3136, "longest_edge": 12845056}}"#,
        )
        .unwrap();
        let processor = Qwen2VLProcessor::from_preprocessor_config(&config);

        assert_eq!(processor.smart_resize(64, 64).unwrap(), (56, 56));
        assert_eq!(processor.smart_resize(3000, 4000).unwrap(), (2996, 4004));
    }

    #[test]
    fn token_count_refuses_the_aspect_ratio_the_resize_refuses() {
        let processor = Qwen2VLProcessor::new();
        let error = processor
            .calculate_num_tokens(4000, 10)
            .unwrap_err()
            .to_string();
        assert!(error.contains("aspect ratio"), "{error}");
    }

    #[test]
    fn test_calculate_num_tokens_honors_config_max_pixels() {
        let processor = Qwen2VLProcessor::new();

        let default_tokens = processor.calculate_num_tokens(1400, 1400).unwrap();
        assert_eq!(default_tokens, 1225); // resized to 980x980 -> (70*70)/4

        let config = PreProcessorConfig {
            max_pixels: Some(512 * 28 * 28), // 401,408, below the 1,003,520 default
            ..Default::default()
        };
        let config_tokens = Qwen2VLProcessor::from_preprocessor_config(&config)
            .calculate_num_tokens(1400, 1400)
            .unwrap();
        assert_eq!(config_tokens, 484); // resized to 616x616 -> (44*44)/4
        assert_ne!(
            config_tokens, default_tokens,
            "config max_pixels override must change the token count"
        );
    }

    #[test]
    fn test_preprocess_honors_config_max_pixels() {
        let image = create_test_image(1400, 1400, Rgb([128, 128, 128]));

        let config = PreProcessorConfig {
            max_pixels: Some(512 * 28 * 28),
            ..Default::default()
        };
        let processor = Qwen2VLProcessor::from_preprocessor_config(&config);
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.feature_token_counts[0], 484);
        if let Some(ModelSpecificValue::IntTensor { data, .. }) =
            result.model_specific.get("image_grid_thw")
        {
            assert_eq!(data, &[1, 44, 44]);
        } else {
            panic!("Expected image_grid_thw to be IntTensor");
        }
    }

    #[test]
    fn test_model_name() {
        let processor = Qwen2VLProcessor::new();
        assert_eq!(processor.model_name(), "qwen2-vl");
    }

    #[test]
    fn test_default_mean_std() {
        let processor = Qwen2VLProcessor::new();
        assert_eq!(processor.default_mean(), CLIP_MEAN);
        assert_eq!(processor.default_std(), CLIP_STD);
    }

    #[test]
    fn an_image_with_no_minimum_named_is_sized_as_the_reference_sizes_it() {
        let unnamed = Qwen2VLProcessor::from_preprocessor_config(&PreProcessorConfig::default());
        for processor in [Qwen2VLProcessor::new(), unnamed] {
            for (width, height, seed, patches, tokens) in
                [(224, 224, 7, 256, 64), (70, 100, 31, 32, 8)]
            {
                let image = lcg_rgb_image(width, height, seed);
                let result = processor.preprocess(&[&image]).unwrap();
                assert_eq!(result.encoder_input.shape(), &[patches, 1176]);
                assert_eq!(result.feature_token_counts, vec![tokens]);
                assert_eq!(
                    processor.calculate_num_tokens(width, height).unwrap(),
                    tokens
                );
            }
            assert_eq!(processor.video_min_pixels(), 256 * 28 * 28);
        }
    }

    #[test]
    fn a_still_handed_to_the_clip_form_keeps_that_forms_minimum() {
        let processor =
            Qwen2VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
        let image = lcg_rgb_image(224, 224, 7);
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1024, 1176]);
        assert_eq!(result.feature_token_counts, vec![256]);
        assert_eq!(processor.calculate_num_tokens(224, 224).unwrap(), 256);
        assert_eq!(processor.min_pixels(), 256 * 28 * 28);
        assert_eq!(processor.video_min_pixels(), DEFAULT_VIDEO_MIN_PIXELS);
    }

    #[test]
    fn a_pixel_budget_past_the_image_decoders_allocation_limit_is_refused_on_the_plan() {
        // A budget of 2^25 makes the float tensor over the temporal patch of two exceed the
        // decoder's allocation limit while one layer (12 bytes a pixel) fits.
        let config =
            PreProcessorConfig::from_json(r#"{"min_pixels":33554432,"max_pixels":33554432}"#)
                .unwrap();
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(33_554_432 * TENSOR_PIXEL_BYTES <= limit);
        let processor = Qwen2VLProcessor::from_config_for(&config, Modality::Image);
        assert!(processor.calculate_num_tokens(640, 480).is_err());
        // A config that plans within the limit reads as before.
        let within =
            Qwen2VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Image);
        assert!(within.calculate_num_tokens(640, 480).is_ok());
    }

    #[test]
    fn a_video_pixel_budget_past_the_image_decoders_allocation_limit_is_refused_on_the_plan() {
        let config =
            PreProcessorConfig::from_json(r#"{"min_pixels":268435456,"max_pixels":268435456}"#)
                .unwrap();
        let processor = Qwen2VLProcessor::from_config_for(&config, Modality::Video);
        assert!(matches!(
            processor.smart_resize_video(2, 480, 640),
            Err(TransformError::ShapeError(_))
        ));
        // A config that plans within the limit reads as before.
        let within =
            Qwen2VLProcessor::from_config_for(&PreProcessorConfig::default(), Modality::Video);
        assert!(within.smart_resize_video(2, 480, 640).is_ok());
    }
}
