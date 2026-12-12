//! SGLang day-0 aligns video frames to the nearest grid with Pillow bicubic resizing.

use super::MiniMaxM3VisionProcessor;
use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    error::MediaConnectorError,
    minimax_resize::{check_video_pixel_budget, sglang_dimensions},
    types::RgbFrameRef,
    vision::{
        processor::{reserve_video_buffer, VideoBuffer, VideoClipOptions, VisionPreProcessor},
        transforms::{resize_bicubic_pil_rgb, ClipBicubic, TransformError},
    },
};

/// Planned staged and final output dimensions for SGLang video preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SglangVideoDimensions {
    stage: (usize, usize),
    output: (usize, usize),
}

impl MiniMaxM3VisionProcessor {
    /// Plan staged and final output dimensions for SGLang video preprocessing
    /// and enforce MiniMax's temporal-merged pixel budget on the final grid.
    fn plan_sglang_video_dimensions(
        &self,
        width: u32,
        height: u32,
        frame_count: usize,
        clip: &VideoClipOptions,
    ) -> Result<SglangVideoDimensions, TransformError> {
        let factor = self.inner.get_factor();
        let cap = self.inner.video_max_pixels().isqrt() / factor * factor;
        if cap == 0 {
            return Err(TransformError::ShapeError(
                "MiniMax video pixel budget is below one patch group".into(),
            ));
        }
        let cap = clip.max_long_side_pixel.unwrap_or(cap as u32);
        let (stage_w, stage_h) =
            sglang_dimensions(width, height, cap).map_err(|error| match error {
                // Frames past the 200:1 aspect limit.
                MediaConnectorError::Image(_) => TransformError::UnsupportedGeometry(format!(
                    "{width}x{height} MiniMax video frames: {error}"
                )),
                _ => TransformError::ShapeError(error.to_string()),
            })?;
        let (stage_w, stage_h) = (stage_w as usize, stage_h as usize);
        let (out_h, out_w) = if self.inner.resizes() {
            self.inner
                .smart_resize_video(frame_count, stage_h, stage_w)?
        } else {
            (stage_h, stage_w)
        };
        let (Ok(out_w_u32), Ok(out_h_u32)) = (u32::try_from(out_w), u32::try_from(out_h)) else {
            return Err(TransformError::ShapeError(
                "MiniMax video output dimensions overflow u32".into(),
            ));
        };
        // Enforce MiniMax's API video pixel budget (`temporal_patch_size = 2`):
        // `scaled_width * scaled_height * ceil(frames / 2) <= 301,056,000`.
        check_video_pixel_budget(out_w_u32, out_h_u32, frame_count)
            .map_err(|error| TransformError::UnsupportedGeometry(error.to_string()))?;
        Ok(SglangVideoDimensions {
            stage: (stage_w, stage_h),
            output: (out_w, out_h),
        })
    }

    /// Mirror SGLang `get_video_tensor` followed by the builtin day-0 processor.
    pub(super) fn preprocess_sglang_video(
        &self,
        frames: &[RgbFrameRef<'_>],
        clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let first = frames.first().ok_or(TransformError::EmptyBatch)?;
        let (width, height) = (first.width, first.height);
        if width == 0
            || height == 0
            || frames
                .iter()
                .any(|f| f.width != width || f.height != height)
        {
            return Err(TransformError::ShapeError(
                "MiniMax video frames must share nonzero dimensions".into(),
            ));
        }
        if !clip.sample_fps.is_finite() || clip.sample_fps <= 0.0 {
            return Err(TransformError::ShapeError(
                "MiniMax video fps must be positive and finite".into(),
            ));
        }
        let SglangVideoDimensions {
            stage: (stage_w, stage_h),
            output: (out_w, out_h),
        } = self.plan_sglang_video_dimensions(width, height, frames.len(), clip)?;
        let output_frames = out_w.saturating_mul(out_h).saturating_mul(frames.len());
        // Only the current frame's first resize can overlap the materialized output frames.
        let intermediate = if (stage_w, stage_h) == (out_w, out_h) {
            0
        } else {
            stage_w.saturating_mul(stage_h)
        };
        reserve_video_buffer(VideoBuffer::ScratchBytes(
            output_frames.saturating_add(intermediate).saturating_mul(3),
        ))?;
        // The kernels of both resizes are built once for the frames of a clip
        // of two or more; a clip of one frame, and a frame the kernels do not
        // take, go through the one-off call, as before.
        let (stage, grid) = (
            (stage_w as u32, stage_h as u32),
            (out_w as u32, out_h as u32),
        );
        let regrid = self.inner.resizes() && (stage_w != out_w || stage_h != out_h);
        let to_stage = ClipBicubic::pil(frames.len(), (width, height), stage);
        let to_grid = if regrid {
            ClipBicubic::pil(frames.len(), stage, grid)
        } else {
            None
        };
        let resize =
            |shared: &Option<ClipBicubic>, data: &[u8], from: (u32, u32), to: (u32, u32)| {
                shared
                    .as_ref()
                    .and_then(|kernels| kernels.resize_image(from.0, from.1, data))
                    .map_or_else(
                        || resize_bicubic_pil_rgb(data, from.0, from.1, to.0, to.1),
                        Ok,
                    )
            };
        let mut resized = Vec::with_capacity(frames.len());
        for frame in frames {
            let mut pixels = resize(&to_stage, frame.data, (width, height), stage)?;
            if regrid {
                pixels = resize(&to_grid, pixels.as_raw(), stage, grid)?;
            }
            resized.push(pixels);
        }
        let frames: Vec<_> = resized
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect();
        // The native loader already selected the grid and Pillow pixels. Keep
        // bytes through patchification; normalize only at the wire boundary.
        let mut output = self
            .inner
            .clone()
            .with_aligned_video_frames(out_w * out_h)
            .preprocess_video_rgb(&frames, clip)?;
        output.item_sizes = vec![(width, height)];
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        encoder_inputs::{EncoderInput, ModelSpecificValue},
        minimax_resize::SGLANG_RESIZE_KEY,
        test_support::lcg_rgb_image,
        vision::{PreProcessorConfig, VisionPreProcessor},
    };

    /// Compare frame alignment, patch order and Pillow pixels with SGLang/HF output.
    #[test]
    fn sglang_video_matches_independent_torch_reference() {
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/golden/minimax_sglang_video.json"
        ))
        .unwrap();
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let frames: Vec<_> = golden["sampled_indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| {
                let frame = i.as_u64().unwrap() as u32;
                image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(320, 240, |x, y| {
                    image::Rgb(std::array::from_fn(|c| {
                        ((x * 17 + y * 29 + c as u32 * 71 + frame * 13) % 256) as u8
                    }))
                }))
            })
            .collect();
        let output = processor
            .preprocess_video(&frames, &VideoClipOptions::sampled_at(1.0))
            .unwrap();
        assert!(matches!(output.encoder_input, EncoderInput::U8 { .. }));
        assert_eq!(output.item_sizes, [(320, 240)]);
        assert_eq!(output.encoder_input.shape(), [792, 1176]);
        assert_eq!(output.feature_token_counts, [198]);
        let ModelSpecificValue::IntTensor { data, shape } =
            &output.model_specific["video_grid_thw"]
        else {
            panic!("integer video grid required")
        };
        assert_eq!(data, &[2, 18, 22]);
        assert_eq!(shape, &[1, 3]);
        let flat = output.encoder_input.flat_f32();
        for (i, v) in golden["indices"]
            .as_array()
            .unwrap()
            .iter()
            .zip(golden["values"].as_array().unwrap())
        {
            let index = i.as_u64().unwrap() as usize;
            let expected = v.as_f64().unwrap() as f32;
            assert!(
                (flat[index] - expected).abs() < 2e-5,
                "pixel {index}: {} versus {expected}",
                flat[index]
            );
        }
        let rgb: Vec<_> = frames.iter().map(image::DynamicImage::to_rgb8).collect();
        let borrowed: Vec<_> = rgb
            .iter()
            .map(|f| RgbFrameRef {
                width: f.width(),
                height: f.height(),
                data: f.as_raw(),
            })
            .collect();
        let fast = processor
            .preprocess_video_rgb(&borrowed, &VideoClipOptions::sampled_at(1.0))
            .unwrap();
        assert_eq!(fast.encoder_input.flat_f32(), flat);
    }

    /// Frames whose containers are longer than their pixels are resized as
    /// the exact frames are.
    #[test]
    fn frames_in_longer_containers_resize_as_their_images() {
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let exact: Vec<_> = (0..4).map(|seed| lcg_rgb_image(320, 240, seed)).collect();
        let longer: Vec<_> = exact
            .iter()
            .map(|frame| {
                let mut container = frame.to_rgb8().into_raw();
                container.extend_from_slice(&[0xAB; 7]);
                image::DynamicImage::ImageRgb8(
                    image::RgbImage::from_raw(320, 240, container).unwrap(),
                )
            })
            .collect();
        let clip = VideoClipOptions::sampled_at(1.0);
        let of_longer = processor.preprocess_video(&longer, &clip).unwrap();
        let of_exact = processor.preprocess_video(&exact, &clip).unwrap();
        assert_eq!(
            of_longer.encoder_input.flat_f32(),
            of_exact.encoder_input.flat_f32()
        );
    }

    /// An explicit loader cap survives byte patchification without an area resize.
    #[test]
    fn sglang_explicit_video_cap_keeps_source_size_and_loader_grid() {
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let output = processor
            .preprocess_video(
                &[image::DynamicImage::new_rgb8(1920, 1080)],
                &VideoClipOptions {
                    sample_fps: 1.0,
                    max_long_side_pixel: Some(1008),
                },
            )
            .unwrap();
        assert_eq!(output.item_sizes, [(1920, 1080)]);
        assert_eq!(output.encoder_input.shape(), [2880, 1176]);
        assert_eq!(output.feature_token_counts, [720]);
        assert!(matches!(output.encoder_input, EncoderInput::U8 { .. }));
    }

    /// Frames past SGLang's 200:1 aspect limit are refused as the request's
    /// geometry, before any frame is resized; a config whose pixel budget gives
    /// no usable long-side cap is not.
    #[test]
    fn sglang_video_past_the_aspect_limit_is_the_requests_geometry() {
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let clip = VideoClipOptions {
            sample_fps: 1.0,
            max_long_side_pixel: Some(672),
        };
        let frame = vec![0u8; 402 * 2 * 3];
        let frames = [RgbFrameRef {
            width: 402,
            height: 2,
            data: &frame,
        }];
        let error = processor.preprocess_video_rgb(&frames, &clip).unwrap_err();
        assert!(
            matches!(&error, TransformError::UnsupportedGeometry(message) if message.starts_with("402x2 MiniMax video frames")),
            "{error:?}"
        );
        // A budget of 84 x 84 pixels makes a cap under the 112 the grid takes.
        config.max_pixels = Some(84 * 84);
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let error = processor
            .preprocess_video_rgb(&frames, &VideoClipOptions::sampled_at(1.0))
            .unwrap_err();
        assert!(matches!(error, TransformError::ShapeError(_)), "{error:?}");
    }

    /// The combined HF processor disables a second resize after loader alignment.
    #[test]
    fn sglang_small_video_keeps_loader_grid() {
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
        let output = processor
            .preprocess_video(
                &[image::DynamicImage::new_rgb8(14, 14)],
                &VideoClipOptions::sampled_at(1.0),
            )
            .unwrap();
        assert_eq!(output.encoder_input.shape(), [64, 1176]);
        assert_eq!(output.feature_token_counts, [16]);
    }

    /// SGLang video preprocessing enforces the temporal-merged pixel budget
    /// `scaled_w * scaled_h * ceil(frames / 2) <= 301,056,000`.
    #[test]
    fn sglang_video_enforces_temporal_pixel_budget() {
        let mut config = PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        };
        config.extra.insert(SGLANG_RESIZE_KEY.into(), true.into());
        let processor = MiniMaxM3VisionProcessor::from_preprocessor_config(&config).unwrap();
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
        let err = processor.preprocess_video_rgb(&rgb, &clip).unwrap_err();
        assert!(
            matches!(&err, TransformError::UnsupportedGeometry(message) if message.contains("301056000")),
            "expected video pixel budget refusal, got: {err:?}"
        );

        // When `do_resize = true` and `min_pixels` enlarges staged frames beyond
        // the temporal-merged budget (504x504 -> 672x672 over 1340 frames =
        // 302,561,280 > 301,056,000), the final dimensions are rejected before
        // buffer allocation.
        let mut enlarging_config = PreProcessorConfig {
            do_resize: Some(true),
            min_pixels: Some(451_584),
            ..PreProcessorConfig::default()
        };
        enlarging_config
            .extra
            .insert(SGLANG_RESIZE_KEY.into(), true.into());
        let enlarging =
            MiniMaxM3VisionProcessor::from_preprocessor_config(&enlarging_config).unwrap();
        let small_clip = VideoClipOptions {
            sample_fps: 2.0,
            max_long_side_pixel: Some(504),
        };
        let small_frame = vec![0u8; 504 * 504 * 3];
        let small_rgb = vec![
            RgbFrameRef {
                width: 504,
                height: 504,
                data: &small_frame,
            };
            1340
        ];
        let enlarged_err = enlarging
            .preprocess_video_rgb(&small_rgb, &small_clip)
            .unwrap_err();
        assert!(
            matches!(&enlarged_err, TransformError::UnsupportedGeometry(message) if message.contains("301056000")),
            "expected enlarged video pixel budget refusal, got: {enlarged_err:?}"
        );

        // When `do_resize = true` and an explicit `max_pixels` override
        // downscales staged frames that would otherwise exceed the budget
        // (1288x1288 over 364 frames -> 56x56), the planned output fits and
        // is admitted instead of rejected on staged dimensions.
        let mut downscaling_config = PreProcessorConfig {
            do_resize: Some(true),
            max_pixels: Some(3_136),
            ..PreProcessorConfig::default()
        };
        downscaling_config
            .extra
            .insert(SGLANG_RESIZE_KEY.into(), true.into());
        let downscaling =
            MiniMaxM3VisionProcessor::from_preprocessor_config(&downscaling_config).unwrap();
        let dims = downscaling
            .plan_sglang_video_dimensions(1288, 1288, 364, &clip)
            .expect("explicit max_pixels downscaling into budget must be admitted");
        assert_eq!(
            dims,
            SglangVideoDimensions {
                stage: (1288, 1288),
                output: (56, 56),
            }
        );
    }
}
