//! K2.5 ships no `transparent_bg_config`: a frame that still carries an alpha channel has it
//! dropped rather than composited, the reference's `image.convert("RGB")` behavior.

use image::DynamicImage;

use super::moonvit::{self, MoonVitF16Road, MoonVitF32Road, MoonVitParams};
use crate::{
    encoder_inputs::EncoderDtype,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{PreprocessedEncoderInputs, VisionPreProcessor},
        transforms::TransformError,
    },
};

pub(crate) const KIMI_K25_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
pub(crate) const KIMI_K25_STD: [f64; 3] = [0.5, 0.5, 0.5];

pub(crate) const DEFAULT_PATCH_SIZE: usize = 14;
pub(crate) const DEFAULT_MERGE_SIZE: usize = 2;
/// Maximum total patches before merge (from preprocessor_config.json in_patch_limit)
pub(crate) const DEFAULT_IN_PATCH_LIMIT: usize = 16384;
pub(crate) const DEFAULT_PATCH_LIMIT_ON_ONE_SIDE: usize = 512;

#[derive(Debug, Clone)]
pub struct KimiK25Processor {
    params: MoonVitParams,
    f32_road: MoonVitF32Road,
    f16_road: MoonVitF16Road,
}

impl Default for KimiK25Processor {
    fn default() -> Self {
        Self::new()
    }
}

impl KimiK25Processor {
    pub(crate) fn new() -> Self {
        let params = MoonVitParams {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            in_patch_limit: DEFAULT_IN_PATCH_LIMIT,
            patch_limit_on_one_side: DEFAULT_PATCH_LIMIT_ON_ONE_SIDE,
            mean: KIMI_K25_MEAN,
            std: KIMI_K25_STD,
        };
        let f16_road = MoonVitF16Road::for_params(&params);
        Self {
            params,
            f32_road: MoonVitF32Road::default(),
            f16_road,
        }
    }

    pub(crate) fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        let params = Self::new().params.resolved(config);
        let f16_road = MoonVitF16Road::for_params(&params);
        Self {
            params,
            f32_road: MoonVitF32Road::default(),
            f16_road,
        }
    }
}

impl VisionPreProcessor for KimiK25Processor {
    fn default_mean(&self) -> [f64; 3] {
        KIMI_K25_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        KIMI_K25_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        // K2.5 ships no `transparent_bg_config`, so alpha is dropped.
        moonvit::preprocess(self.params, images, None)
    }

    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        moonvit::preprocess_wire(
            self.params,
            images,
            None,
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
        "kimi-k2.5"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;
    use crate::{
        test_support::create_test_image,
        vision::{preprocessor_config::PatchSize, processor::ModelSpecificValue},
    };

    #[test]
    fn test_defaults() {
        let p = KimiK25Processor::new();
        assert_eq!(p.params.patch_size, 14);
        assert_eq!(p.params.merge_size, 2);
        assert_eq!(p.params.factor(), 28);
        assert_eq!(p.params.in_patch_limit, DEFAULT_IN_PATCH_LIMIT);
    }

    #[test]
    fn test_mean_std() {
        let p = KimiK25Processor::new();
        assert_eq!(p.default_mean(), KIMI_K25_MEAN);
        assert_eq!(p.default_std(), KIMI_K25_STD);
    }

    #[test]
    fn test_model_name() {
        assert_eq!(KimiK25Processor::new().model_name(), "kimi-k2.5");
    }

    #[test]
    fn test_resize_config_no_upscale() {
        let p = KimiK25Processor::new();
        let cfg = p.params.compute_resize_config(100, 100);
        assert!(cfg.new_width <= 100);
        assert!(cfg.new_height <= 100);
        assert_eq!((cfg.new_height + cfg.pad_height) % 28, 0);
        assert_eq!((cfg.new_width + cfg.pad_width) % 28, 0);
    }

    #[test]
    fn test_resize_config_large_image_downscaled() {
        let p = KimiK25Processor::new();
        let cfg = p.params.compute_resize_config(4000, 3000);
        assert!(cfg.new_width < 4000);
        assert!(cfg.new_height < 3000);
        let padded_h = cfg.new_height + cfg.pad_height;
        let padded_w = cfg.new_width + cfg.pad_width;
        assert!(padded_h / 14 <= DEFAULT_PATCH_LIMIT_ON_ONE_SIDE * 2);
        assert!(padded_w / 14 <= DEFAULT_PATCH_LIMIT_ON_ONE_SIDE * 2);
    }

    #[test]
    fn test_resize_config_matches_hf_reference() {
        let p = KimiK25Processor::new();
        let cfg = p.params.compute_resize_config(600, 400);
        assert_eq!(cfg.new_width, 600);
        assert_eq!(cfg.new_height, 400);
        assert_eq!(cfg.pad_height, 20);
        assert_eq!(cfg.pad_width, 16);
        // Padded: 420 x 616, grid: 30 x 44, tokens: (30*44)/(2*2) = 330
        assert_eq!(cfg.num_tokens, 330);
    }

    #[test]
    fn test_preprocess_4d_output() {
        let config = PreProcessorConfig {
            do_normalize: Some(true),
            image_mean: Some(KIMI_K25_MEAN.to_vec()),
            image_std: Some(KIMI_K25_STD.to_vec()),
            ..Default::default()
        };
        let p = KimiK25Processor::from_preprocessor_config(&config);

        let image = create_test_image(600, 400, Rgb([128, 128, 128]));
        let result = p.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.ndim(), 4);
        assert_eq!(result.encoder_input.shape()[1], 3);
        assert_eq!(result.encoder_input.shape()[2], 14);
        assert_eq!(result.encoder_input.shape()[3], 14);

        assert!(result.model_specific.contains_key("grid_thws"));
        assert!(result.model_specific.contains_key("patches_per_image"));
        assert!(result.feature_token_counts[0] > 0);
    }

    #[test]
    fn test_preprocess_multiple_images() {
        let p = KimiK25Processor::new();
        let images = [
            create_test_image(600, 400, Rgb([100, 100, 100])),
            create_test_image(400, 600, Rgb([150, 150, 150])),
        ];

        let result = p.preprocess(&images.iter().collect::<Vec<_>>()).unwrap();

        assert_eq!(result.item_sizes.len(), 2);
        assert_eq!(result.feature_token_counts.len(), 2);
        assert_eq!(result.encoder_input.ndim(), 4);
        assert_eq!(result.encoder_input.shape()[1], 3);

        if let Some(ModelSpecificValue::IntTensor { data, shape }) =
            result.model_specific.get("grid_thws")
        {
            assert_eq!(shape, &[2, 3]);
            assert_eq!(data.len(), 6);
        } else {
            panic!("Expected grid_thws to be IntTensor");
        }

        if let Some(ModelSpecificValue::IntTensor { data, .. }) =
            result.model_specific.get("patches_per_image")
        {
            let total: i64 = data.iter().sum();
            assert_eq!(total as usize, result.encoder_input.shape()[0]);
        }
    }

    #[test]
    fn test_calculate_num_tokens() {
        let p = KimiK25Processor::new();
        let tokens = p.calculate_num_tokens(600, 400).unwrap();
        assert_eq!(tokens, 330);
    }

    #[test]
    fn test_from_preprocessor_config() {
        let config = PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            merge_size: Some(2),
            ..Default::default()
        };
        let p = KimiK25Processor::from_preprocessor_config(&config);
        assert_eq!(p.params.patch_size, 14);
        assert_eq!(p.params.merge_size, 2);
    }

    #[test]
    fn test_zero_padding_applied() {
        let config = PreProcessorConfig {
            image_mean: Some(KIMI_K25_MEAN.to_vec()),
            image_std: Some(KIMI_K25_STD.to_vec()),
            ..Default::default()
        };
        let p = KimiK25Processor::from_preprocessor_config(&config);

        // 100x100 white image — after normalization: (255/255 - 0.5) / 0.5 = 1.0
        // Padded region: (0/255 - 0.5) / 0.5 = -1.0
        let image = create_test_image(100, 100, Rgb([255, 255, 255]));
        let result = p.preprocess(&[&image]).unwrap();

        let flat = result.encoder_input_flat();
        let has_neg_ones = flat.iter().any(|&v| (v - (-1.0)).abs() < 1e-6);
        assert!(
            has_neg_ones,
            "Expected normalized-black padding (-1.0) in output"
        );

        let has_ones = flat.iter().any(|&v| (v - 1.0).abs() < 1e-6);
        assert!(
            has_ones,
            "Expected normalized-white image values (1.0) in output"
        );
    }

    #[test]
    fn test_preprocess_tiny_image() {
        let config = PreProcessorConfig {
            image_mean: Some(KIMI_K25_MEAN.to_vec()),
            image_std: Some(KIMI_K25_STD.to_vec()),
            ..Default::default()
        };
        let p = KimiK25Processor::from_preprocessor_config(&config);
        let image = create_test_image(1, 1, Rgb([128, 128, 128]));
        let result = p.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.ndim(), 4);
        assert!(result.encoder_input.shape()[0] > 0);
        assert!(result.feature_token_counts[0] > 0);
    }

    #[test]
    fn test_k25_drops_alpha_before_resizing() {
        // The reference drops alpha at load time, before any resize; resizing RGBA first would
        // premultiply and discard the colour under transparent pixels.
        let config = PreProcessorConfig {
            image_mean: Some(KIMI_K25_MEAN.to_vec()),
            image_std: Some(KIMI_K25_STD.to_vec()),
            extra: [(
                "patch_limit_on_one_side".to_string(),
                serde_json::json!(2), // caps the long side at 2 * 14 px
            )]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let p = KimiK25Processor::from_preprocessor_config(&config);
        let hidden_red = DynamicImage::from(image::RgbaImage::from_pixel(
            112,
            112,
            image::Rgba([255, 0, 0, 0]),
        ));

        let result = p.preprocess(&[&hidden_red]).unwrap();
        let &[patches, 3, ph, pw] = result.encoder_input.shape() else {
            panic!("unexpected shape {:?}", result.encoder_input.shape());
        };
        assert_eq!(patches, 4);
        for p in 0..patches {
            for y in 0..ph {
                for x in 0..pw {
                    let px = [0, 1, 2].map(|c| result.encoder_input.as_f32()[[p, c, y, x]]);
                    assert!(
                        (px[0] - 1.0).abs() < 1e-3 && px[1] < -0.99 && px[2] < -0.99,
                        "red under alpha=0 must survive as red at patch {p} ({x},{y}), got {px:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_in_patch_limit_resolved_from_config() {
        let mut config = PreProcessorConfig::default();
        config
            .extra
            .insert("in_patch_limit".to_string(), serde_json::json!(65536));

        let default_tokens = KimiK25Processor::new()
            .calculate_num_tokens(4000, 3000)
            .unwrap();
        let raised_tokens = KimiK25Processor::from_preprocessor_config(&config)
            .calculate_num_tokens(4000, 3000)
            .unwrap();
        assert!(
            raised_tokens > default_tokens,
            "raising in_patch_limit should raise the token count \
             ({raised_tokens} vs {default_tokens})"
        );
    }

    /// The two sides round the last bit differently, so each value is held to one part in a
    /// million.
    #[test]
    fn a_config_with_no_mean_and_std_normalizes_by_the_family_constants_as_the_reference() {
        let image = crate::test_support::lcg_rgb_image(70, 100, 31);
        let p = KimiK25Processor::from_preprocessor_config(&PreProcessorConfig::default());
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
