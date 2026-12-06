//! The image processor of the `paddleocr_vl` family.
//!
//! An image takes the smart resize of the Qwen-VL processors with one step
//! ahead of it: a side under the patch times the merge size is lifted to that
//! factor and the other side kept to the same ratio. Then come a Pillow
//! bicubic resize of its RGB bytes, the rescale and normalization of the
//! config's mean and std (every byte through its channel's table of the 256
//! levels), and `[3, patch, patch]` patches laid row-major over the patch
//! grid, the raster form the family's vision tower reads, one image after
//! the other. The family's processor config turns the resize, the rescale
//! (by 1/255) and the normalization on, and the processor runs all three; a
//! config that turns one off, or sets another rescale factor or filter, is
//! refused. `image_grid_thw` holds each image's grid and `patches_per_image` its
//! patch count; an image takes one token per merged patch.

use image::{DynamicImage, GenericImageView};
use ndarray::Array4;

use super::{
    moonvit::{append_patches, normalized_levels, write_patches, ResizeConfig},
    qwen_vl_base::{QwenVLConfig, QwenVLProcessorBase, QwenVideoResizeMode},
};
use crate::{
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    vision::{
        preprocessor_config::PreProcessorConfig, processor::VisionPreProcessor,
        transforms::TransformError,
    },
};

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_MIN_PIXELS: usize = 147_384;
const DEFAULT_MAX_PIXELS: usize = 2_822_400;
const DEFAULT_MEAN: [f64; 3] = [0.5; 3];
const DEFAULT_STD: [f64; 3] = [0.5; 3];
/// The Pillow filter number of the bicubic resize the processor runs.
const PIL_BICUBIC: usize = 3;

/// The `paddleocr_vl` image processor: the Qwen-VL smart resize with the
/// short side lifted first, a Pillow bicubic resize and row-major patches.
pub(crate) struct PaddleOcrVlProcessor {
    geometry: QwenVLProcessorBase,
    patch: usize,
    merge: usize,
    mean: [f64; 3],
    std: [f64; 3],
}

impl PaddleOcrVlProcessor {
    /// The processor of `config`: the pixel bounds are `min_pixels` /
    /// `max_pixels`, else the `size` edges, else the family's defaults; the
    /// mean and std are the config's, else 0.5.
    pub(crate) fn from_config(config: &PreProcessorConfig) -> Result<Self, String> {
        let patch = config.get_patch_size(DEFAULT_PATCH_SIZE);
        let merge = config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE);
        if patch == 0 || merge == 0 {
            return Err(format!(
                "patch_size {patch} and merge_size {merge} must be positive"
            ));
        }
        // The one form the processor runs: a config, or launch kwargs laid
        // over it, that turns a step off or sets another factor or filter is
        // refused rather than read as the family's default.
        let rescale_factor = config.get_rescale_factor();
        if config.do_resize == Some(false)
            || config.do_rescale == Some(false)
            || config.do_normalize == Some(false)
            || (rescale_factor - 1.0 / 255.0).abs() > f64::EPSILON
            || config
                .resampling
                .is_some_and(|filter| filter != PIL_BICUBIC)
        {
            return Err(format!(
                "the paddleocr_vl processor runs the bicubic resize, the rescale by 1/255 and \
                 the normalization alone: do_resize {:?}, do_rescale {:?}, do_normalize {:?}, \
                 rescale_factor {rescale_factor}, resample {:?}",
                config.do_resize, config.do_rescale, config.do_normalize, config.resampling
            ));
        }
        let min_pixels = config
            .min_pixels
            .or_else(|| config.get_shortest_edge())
            .unwrap_or(DEFAULT_MIN_PIXELS);
        let max_pixels = config
            .max_pixels
            .or_else(|| config.get_longest_edge())
            .unwrap_or(DEFAULT_MAX_PIXELS);
        let mean = if config.image_mean.is_some() {
            config.get_image_mean()
        } else {
            DEFAULT_MEAN
        };
        let std = if config.image_std.is_some() {
            config.get_image_std()
        } else {
            DEFAULT_STD
        };
        let geometry = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: patch,
            merge_size: merge,
            min_pixels,
            max_pixels,
            video_min_pixels: min_pixels,
            video_max_pixels: max_pixels,
            video_resize_mode: QwenVideoResizeMode::PerFrame,
            temporal_patch_size: 1,
            mean,
            std,
            model_name: "paddleocr_vl",
        })
        .lift_short_side_to_factor();
        Ok(Self {
            geometry,
            patch,
            merge,
            mean,
            std,
        })
    }

    /// The patch grid, rows then columns, of an image of `width` x `height`
    /// after its smart resize.
    fn grid(&self, width: u32, height: u32) -> Result<(usize, usize), TransformError> {
        let (height, width) = self
            .geometry
            .smart_resize(height as usize, width as usize)?;
        Ok((height / self.patch, width / self.patch))
    }

    fn tokens(&self, rows: usize, columns: usize) -> usize {
        rows * columns / (self.merge * self.merge)
    }
}

impl VisionPreProcessor for PaddleOcrVlProcessor {
    fn default_mean(&self) -> [f64; 3] {
        self.mean
    }

    fn default_std(&self) -> [f64; 3] {
        self.std
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let grids = images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                self.grid(width, height)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let patches: usize = grids.iter().map(|(rows, columns)| rows * columns).sum();
        let mut values = Vec::new();
        values
            .try_reserve_exact(patches * 3 * self.patch * self.patch)
            .map_err(|error| {
                TransformError::ReserveRefused(format!(
                    "cannot reserve {patches} paddleocr_vl patches: {error}"
                ))
            })?;
        let levels = normalized_levels(&self.mean, &self.std);
        for (&image, &(rows, columns)) in images.iter().zip(&grids) {
            let target = ResizeConfig {
                new_width: columns * self.patch,
                new_height: rows * self.patch,
                pad_width: 0,
                pad_height: 0,
                num_tokens: self.tokens(rows, columns),
            };
            append_patches(image, &target, self.patch, None, |rgb, size, grid| {
                write_patches(rgb, size, grid, self.patch, &levels, &mut values);
            })?;
        }
        let pixel_values = Array4::from_shape_vec((patches, 3, self.patch, self.patch), values)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        let grid_thw = grids
            .iter()
            .flat_map(|&(rows, columns)| [1, rows as i64, columns as i64])
            .collect();
        let patches_per_image = grids
            .iter()
            .map(|&(rows, columns)| (rows * columns) as i64)
            .collect();
        let feature_token_counts = grids
            .iter()
            .map(|&(rows, columns)| self.tokens(rows, columns))
            .collect();
        let item_sizes = images.iter().map(|image| image.dimensions()).collect();
        Ok(
            PreprocessedEncoderInputs::new(pixel_values, feature_token_counts, item_sizes)
                .with_extra(
                    "image_grid_thw",
                    ModelSpecificValue::int_2d(grid_thw, images.len(), 3),
                )
                .with_extra(
                    "patches_per_image",
                    ModelSpecificValue::int_1d(patches_per_image),
                ),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (rows, columns) = self.grid(width, height)?;
        Ok(self.tokens(rows, columns))
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        self.geometry.image_input_elements(width, height)
    }

    fn model_name(&self) -> &'static str {
        "paddleocr_vl"
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;

    fn processor() -> PaddleOcrVlProcessor {
        PaddleOcrVlProcessor::from_config(&PreProcessorConfig::default()).unwrap()
    }

    /// The sizes, grids and token counts the family's reference plans: a
    /// side under 28 is lifted to 28 first, so a 190 x 1 strip takes 380
    /// columns where the Qwen rule takes 378.
    #[test]
    fn an_image_takes_the_reference_grid_and_tokens() {
        let processor = processor();
        for (width, height, rows, columns, tokens) in [
            (640, 480, 34, 46, 391),
            (1280, 640, 46, 92, 1058),
            (190, 1, 2, 380, 190),
            (1, 190, 380, 2, 190),
        ] {
            assert_eq!(
                processor.grid(width, height).unwrap(),
                (rows, columns),
                "{width}x{height}"
            );
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                tokens,
                "{width}x{height}"
            );
        }
        let wide = DynamicImage::new_rgb8(640, 480);
        let strip = DynamicImage::new_rgb8(190, 1);
        let out = processor.preprocess(&[&wide, &strip]).unwrap();
        assert_eq!(out.feature_token_counts, [391, 190]);
        assert_eq!(out.encoder_input.shape(), [34 * 46 + 2 * 380, 3, 14, 14]);
        // The size plan a gateway takes ahead of the preprocess holds the
        // length of each image's values.
        assert_eq!(
            processor.image_input_elements(640, 480),
            Some(34 * 46 * 3 * 14 * 14)
        );
        assert_eq!(
            processor.image_input_elements(190, 1),
            Some(2 * 380 * 3 * 14 * 14)
        );
        let Some(ModelSpecificValue::IntTensor { data, shape }) =
            out.model_specific.get("image_grid_thw")
        else {
            panic!("the grid is an integer tensor");
        };
        assert_eq!(shape, &[2, 3]);
        assert_eq!(data, &[1, 34, 46, 1, 2, 380]);
        let Some(ModelSpecificValue::IntTensor { data, .. }) =
            out.model_specific.get("patches_per_image")
        else {
            panic!("the patch count is an integer tensor");
        };
        assert_eq!(data, &[34 * 46, 2 * 380]);
    }

    /// A picture whose four quadrants differ, already at a size the resize
    /// keeps (392 x 392, 28 x 28 patches): the patches follow the grid row by
    /// row, each holding its channels in turn, not the merge-block order of
    /// the Qwen-VL processors.
    #[test]
    fn the_patches_lie_row_major_in_raster_form() {
        let quadrant = |x: u32, y: u32| match (x < 196, y < 196) {
            (true, true) => Rgb([255, 0, 0]),
            (false, true) => Rgb([0, 255, 0]),
            (true, false) => Rgb([0, 0, 255]),
            (false, false) => Rgb([255, 255, 255]),
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(392, 392, quadrant));
        let out = processor().preprocess(&[&image]).unwrap();
        let pixels = out.encoder_input.as_f32();
        assert_eq!(pixels.shape(), [28 * 28, 3, 14, 14]);
        let channels = |patch: usize| -> [f32; 3] {
            std::array::from_fn(|channel| pixels[&[patch, channel, 0, 0][..]])
        };
        // Patch 27 ends the first row (top right); in the merge-block order
        // it would lie in the second row, top left.
        assert_eq!(channels(0), [1.0, -1.0, -1.0]);
        assert_eq!(channels(27), [-1.0, 1.0, -1.0]);
        assert_eq!(channels(14 * 28), [-1.0, -1.0, 1.0]);
        assert_eq!(channels(28 * 28 - 1), [1.0, 1.0, 1.0]);
    }

    /// The family's own settings build the processor; a setting that turns
    /// a step off or changes its factor or filter, as launch kwargs laid
    /// over the config can, is refused, since the processor would run the
    /// family's form all the same.
    #[test]
    fn a_config_off_the_family_form_is_refused() {
        let family = PreProcessorConfig {
            do_resize: Some(true),
            do_rescale: Some(true),
            do_normalize: Some(true),
            rescale_factor: Some(1.0 / 255.0),
            resampling: Some(PIL_BICUBIC),
            ..PreProcessorConfig::default()
        };
        assert!(PaddleOcrVlProcessor::from_config(&family).is_ok());
        for (setting, config) in [
            (
                "do_resize",
                PreProcessorConfig {
                    do_resize: Some(false),
                    ..family.clone()
                },
            ),
            (
                "do_rescale",
                PreProcessorConfig {
                    do_rescale: Some(false),
                    ..family.clone()
                },
            ),
            (
                "do_normalize",
                PreProcessorConfig {
                    do_normalize: Some(false),
                    ..family.clone()
                },
            ),
            (
                "rescale_factor",
                PreProcessorConfig {
                    rescale_factor: Some(1.0 / 127.5),
                    ..family.clone()
                },
            ),
            (
                "resample",
                PreProcessorConfig {
                    resampling: Some(2),
                    ..family.clone()
                },
            ),
        ] {
            assert!(
                PaddleOcrVlProcessor::from_config(&config).is_err(),
                "{setting} off the family form builds a processor"
            );
        }
    }
}
