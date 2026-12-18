//! Kimi-K3 composites transparent pixels over its `transparent_bg_config` chessboard instead of
//! dropping alpha, which would feed the encoder black where the reference feeds the board.

use image::DynamicImage;
use serde_json::Value;

use super::moonvit::{self, MoonVitF16Road, MoonVitF32Road, MoonVitParams};
use crate::{
    encoder_inputs::EncoderDtype,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{PreprocessedEncoderInputs, VisionPreProcessor},
        transforms::{
            TransformError, TransparentBg, TransparentBgConfig, TransparentBgFillStage,
            TransparentBgPattern,
        },
    },
};

pub(crate) const KIMI_K3_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
pub(crate) const KIMI_K3_STD: [f64; 3] = [0.5, 0.5, 0.5];

pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;
pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;
pub(crate) const DEFAULT_IN_PATCH_LIMIT: usize = 65536;
pub(crate) const DEFAULT_PATCH_LIMIT_ON_ONE_SIDE: usize = 512;

/// Verbatim from the checkpoint's `preprocessor_config.json`; the stage is `"after_resize"` where
/// the reference's fallback for a missing key is `"before_resize"`.
fn default_transparent_bg() -> TransparentBg {
    TransparentBg {
        config: TransparentBgConfig {
            pattern: TransparentBgPattern::Chessboard,
            chessboard_square_size: 8,
            chessboard_square_on_top_left: true,
            chessboard_white_value: 255,
            chessboard_gray_value: 180,
        },
        stage: TransparentBgFillStage::AfterResize,
    }
}

#[derive(Debug, Clone)]
pub struct KimiK3Processor {
    params: MoonVitParams,
    transparent_bg: Option<TransparentBg>,
    f32_road: MoonVitF32Road,
    f16_road: MoonVitF16Road,
}

impl Default for KimiK3Processor {
    fn default() -> Self {
        Self::new()
    }
}

impl KimiK3Processor {
    fn default_params() -> MoonVitParams {
        MoonVitParams {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            in_patch_limit: DEFAULT_IN_PATCH_LIMIT,
            patch_limit_on_one_side: DEFAULT_PATCH_LIMIT_ON_ONE_SIDE,
            mean: KIMI_K3_MEAN,
            std: KIMI_K3_STD,
        }
    }

    pub(crate) fn new() -> Self {
        let params = Self::default_params();
        let f16_road = MoonVitF16Road::for_params(&params);
        Self {
            params,
            transparent_bg: Some(default_transparent_bg()),
            f32_road: MoonVitF32Road::default(),
            f16_road,
        }
    }

    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let params = Self::default_params().resolved(config);
        let f16_road = MoonVitF16Road::for_params(&params);
        Self {
            params,
            transparent_bg: Self::resolved_transparent_bg(config),
            f32_road: MoonVitF32Road::default(),
            f16_road,
        }
    }

    /// An absent or malformed key keeps K3's shipped board, where the reference drops alpha for an
    /// absent key; a checkpoint wanting that must set `"transparent_bg_config": null` explicitly.
    fn resolved_transparent_bg(config: &PreProcessorConfig) -> Option<TransparentBg> {
        if config
            .extra
            .get("transparent_bg_config")
            .is_some_and(Value::is_null)
        {
            return None;
        }
        let default = default_transparent_bg();
        Some(TransparentBg {
            config: config
                .get_extra::<TransparentBgConfig>("transparent_bg_config")
                .unwrap_or(default.config),
            stage: config
                .get_extra::<TransparentBgFillStage>("transparent_bg_fill_stage")
                .unwrap_or(default.stage),
        })
    }
}

impl VisionPreProcessor for KimiK3Processor {
    /// The serving engines' loaders keep the original image mode for this model, so the reference
    /// receives alpha and composites it at its configured stage.
    fn keeps_alpha(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        KIMI_K3_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        KIMI_K3_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        moonvit::preprocess(self.params, images, self.transparent_bg)
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        moonvit::preprocess_wire(
            self.params,
            images,
            self.transparent_bg,
            dtype,
            &self.f32_road,
            self.f16_road,
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self
            .params
            .compute_resize_config(width as usize, height as usize)
            .num_tokens)
    }

    fn model_name(&self) -> &'static str {
        "kimi-k3"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage, Rgba, RgbaImage};
    use serde_json::json;

    #[test]
    fn k3_keeps_alpha_for_its_own_background_and_k25_does_not() {
        assert!(KimiK3Processor::new().keeps_alpha());
        assert!(!KimiK25Processor::new().keeps_alpha());
    }

    use super::*;
    use crate::vision::processors::kimi_k25::{
        KimiK25Processor, DEFAULT_IN_PATCH_LIMIT as K25_LIM,
    };

    fn norm_config() -> PreProcessorConfig {
        PreProcessorConfig {
            image_mean: Some(KIMI_K3_MEAN.to_vec()),
            image_std: Some(KIMI_K3_STD.to_vec()),
            ..Default::default()
        }
    }

    fn denormalize(v: f32) -> f32 {
        (v * 0.5 + 0.5) * 255.0
    }

    #[test]
    fn test_defaults_differ_from_k25() {
        let p = KimiK3Processor::new();
        assert_eq!(p.params.patch_size, 14);
        assert_eq!(p.params.merge_size, 2);
        assert_eq!(p.params.in_patch_limit, 65536);
        assert_ne!(
            p.params.in_patch_limit, K25_LIM,
            "K3's patch budget must not inherit K2.5's"
        );
        assert_eq!(p.model_name(), "kimi-k3");
    }

    #[test]
    fn test_larger_patch_budget_keeps_more_resolution() {
        let k3 = KimiK3Processor::new();
        let k25 = KimiK25Processor::new();

        let k3_tokens = k3.calculate_num_tokens(4000, 3000).unwrap();
        let k25_tokens = k25.calculate_num_tokens(4000, 3000).unwrap();
        assert!(
            k3_tokens > k25_tokens,
            "K3 should keep more tokens than K2.5 ({k3_tokens} vs {k25_tokens})"
        );
    }

    #[test]
    fn test_transparent_pixels_composite_over_chessboard() {
        let p = KimiK3Processor::from_preprocessor_config(&norm_config());
        let image = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([0, 0, 0, 0])));
        let result = p.preprocess(&[&image]).unwrap();

        let values: Vec<f32> = result
            .encoder_input_flat()
            .iter()
            .map(|&v| denormalize(v))
            .collect();

        assert!(
            values.iter().any(|&v| (v - 255.0).abs() < 0.5),
            "expected chessboard white (255)"
        );
        assert!(
            values.iter().any(|&v| (v - 180.0).abs() < 0.5),
            "expected chessboard grey (180)"
        );
        assert!(
            values
                .iter()
                .all(|&v| (v - 255.0).abs() < 0.5 || (v - 180.0).abs() < 0.5),
            "transparent input must not produce anything but board values"
        );
        assert!(
            !result.encoder_input_flat().iter().any(|&v| v < -0.9),
            "transparent pixels must not read as solid black"
        );
    }

    #[test]
    fn test_chessboard_phase_matches_reference() {
        // The reference greys a square when `(y//s + x//s) % 2 == 1` for
        // chessboard_square_on_top_left=true, so (0,0) is white.
        let p = KimiK3Processor::from_preprocessor_config(&norm_config());
        let image = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([0, 0, 0, 0])));
        let result = p.preprocess(&[&image]).unwrap();

        let flat = result.encoder_input_flat();
        assert!((denormalize(flat[0]) - 255.0).abs() < 0.5, "(0,0) is white");
        assert!((denormalize(flat[8]) - 180.0).abs() < 0.5, "(8,0) is grey");
    }

    #[test]
    fn test_opaque_pixels_are_untouched() {
        let p = KimiK3Processor::from_preprocessor_config(&norm_config());
        let opaque = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([255, 255, 255, 255])));
        let result = p.preprocess(&[&opaque]).unwrap();
        assert!(
            result
                .encoder_input_flat()
                .iter()
                .all(|&v| (v - 1.0).abs() < 1e-3),
            "fully opaque white must stay white"
        );
    }

    #[test]
    fn test_semi_transparent_blends_toward_background() {
        let p = KimiK3Processor::from_preprocessor_config(&norm_config());
        let image = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([0, 0, 0, 128])));
        let result = p.preprocess(&[&image]).unwrap();
        let values: Vec<f32> = result
            .encoder_input_flat()
            .iter()
            .map(|&v| denormalize(v))
            .collect();
        let alpha = 128.0 / 255.0;
        let expect_grey = (1.0 - alpha) * 180.0;
        let expect_white = (1.0 - alpha) * 255.0;
        assert!(
            values
                .iter()
                .all(|&v| (v - expect_grey).abs() < 1.5 || (v - expect_white).abs() < 1.5),
            "semi-transparent black should land between the board and black"
        );
    }

    #[test]
    fn test_rgb_input_matches_k25_pipeline() {
        let config = norm_config();
        let image = DynamicImage::from(RgbImage::from_pixel(196, 140, Rgb([37, 211, 102])));

        let k3 = KimiK3Processor::from_preprocessor_config(&config)
            .preprocess(&[&image])
            .unwrap();
        let k25 = KimiK25Processor::from_preprocessor_config(&config)
            .preprocess(&[&image])
            .unwrap();

        assert_eq!(k3.encoder_input.shape(), k25.encoder_input.shape());
        assert_eq!(k3.encoder_input_flat(), k25.encoder_input_flat());
    }

    #[test]
    fn test_transparent_bg_config_overridden_by_model_config() {
        let mut config = norm_config();
        config.extra.insert(
            "transparent_bg_config".to_string(),
            json!({ "pattern": "white" }),
        );
        let p = KimiK3Processor::from_preprocessor_config(&config);
        let image = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([0, 0, 0, 0])));
        let result = p.preprocess(&[&image]).unwrap();
        assert!(
            result
                .encoder_input_flat()
                .iter()
                .all(|&v| (v - 1.0).abs() < 1e-3),
            "a white background config must flatten transparency to pure white"
        );
    }

    #[test]
    fn test_fill_stage_before_resize_changes_output() {
        let mut config = norm_config();
        config
            .extra
            .insert("patch_limit_on_one_side".to_string(), json!(4));

        let image = DynamicImage::from(RgbaImage::from_pixel(560, 560, Rgba([0, 0, 0, 0])));
        let after = KimiK3Processor::from_preprocessor_config(&config)
            .preprocess(&[&image])
            .unwrap();

        config.extra.insert(
            "transparent_bg_fill_stage".to_string(),
            json!("before_resize"),
        );
        let before = KimiK3Processor::from_preprocessor_config(&config)
            .preprocess(&[&image])
            .unwrap();

        assert_eq!(after.encoder_input.shape(), before.encoder_input.shape());
        assert_ne!(
            after.encoder_input_flat(),
            before.encoder_input_flat(),
            "before_resize must not silently behave like after_resize"
        );
    }

    #[test]
    fn test_from_preprocessor_config_reads_limits() {
        let mut config = PreProcessorConfig::default();
        config
            .extra
            .insert("in_patch_limit".to_string(), json!(1024));
        config
            .extra
            .insert("patch_limit_on_one_side".to_string(), json!(64));
        let p = KimiK3Processor::from_preprocessor_config(&config);
        assert_eq!(p.params.in_patch_limit, 1024);
        assert_eq!(p.params.patch_limit_on_one_side, 64);
    }

    #[test]
    fn test_explicit_null_config_disables_compositing() {
        let mut config = norm_config();
        config
            .extra
            .insert("transparent_bg_config".to_string(), Value::Null);

        let p = KimiK3Processor::new();
        assert_eq!(p.resolved_transparent_bg(&config), None);

        let image = DynamicImage::from(RgbaImage::from_pixel(56, 56, Rgba([0, 0, 0, 0])));
        let result = KimiK3Processor::from_preprocessor_config(&config)
            .preprocess(&[&image])
            .unwrap();
        assert!(
            result
                .encoder_input_flat()
                .iter()
                .all(|&v| (v + 1.0).abs() < 1e-6),
            "an explicit null must fall back to dropping alpha"
        );
    }

    #[test]
    fn test_after_resize_ignores_colour_hidden_under_alpha() {
        // The reference resizes RGBA with PIL before compositing, and PIL premultiplies, so colour
        // under fully transparent pixels cannot bleed into neighbours.
        let mut config = norm_config();
        config
            .extra
            .insert("patch_limit_on_one_side".to_string(), json!(2));
        let p = KimiK3Processor::from_preprocessor_config(&config);

        let outputs = [[0, 0, 0], [255, 0, 255]].map(|hidden| {
            let mut img = RgbaImage::new(112, 112);
            for (_, y, px) in img.enumerate_pixels_mut() {
                *px = if y < 56 {
                    Rgba([255, 255, 255, 255])
                } else {
                    Rgba([hidden[0], hidden[1], hidden[2], 0])
                };
            }
            p.preprocess(&[&DynamicImage::from(img)]).unwrap()
        });

        assert_eq!(
            outputs[0].encoder_input_flat(),
            outputs[1].encoder_input_flat(),
            "a straight-alpha resize would let the hidden magenta bleed through"
        );
    }

    #[test]
    fn test_empty_batch_errors() {
        let p = KimiK3Processor::new();
        assert!(p.preprocess(&[]).is_err());
    }

    /// The two sides round the last bit differently, so each value is held to one part in a
    /// million.
    #[test]
    fn a_config_with_no_mean_and_std_normalizes_by_the_family_constants_as_the_reference() {
        let image = crate::test_support::lcg_rgb_image(70, 100, 31);
        let p = KimiK3Processor::from_preprocessor_config(&PreProcessorConfig::default());
        let result = p.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[48, 3, 14, 14]);

        let flat = result.encoder_input_flat();
        assert_eq!(flat.len(), 28224);
        for (index, reference) in [
            (0, -0.976_470_6_f32),
            (9408, 0.976_470_6),
            (18817, 0.764_705_9),
            (28223, -1.0),
        ] {
            assert!(
                (flat[index] - reference).abs() < 1e-6,
                "value {index}: {} against the reference's {reference}",
                flat[index]
            );
        }
    }
}
