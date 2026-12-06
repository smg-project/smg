//! The image processor of the `hunyuan_vl` family.
//!
//! An image takes the smart resize of the Qwen-VL processors, to multiples
//! of the patch times the merge size within the config's pixel bounds, then a
//! bicubic resize with antialias on its bytes whatever filter the config
//! names (the reference resizes bicubic alone). With `do_resize` off it keeps
//! its own size and bytes, and a side that is no multiple of the patch times
//! the merge size is refused, as the reference's patch layout refuses it.
//! Then come the rescale and normalization the config's flags turn on, and
//! patches laid row-major over the patch grid, not in the merge-block order
//! of the Qwen-VL processors. A patch holds its channels in turn, each
//! channel's rows repeated over the temporal patch.
//! `image_grid_thw` holds each image's grid and `num_image_patches` its patch
//! count, the name the model of the family reads the count by. An image
//! takes `(rows / merge) * (columns / merge + 1) + 2` tokens: a token for
//! each merged patch, one more at the end of each merged row, and two around
//! them.

use image::{DynamicImage, GenericImageView};
use ndarray::Array2;

use super::{
    qwen2_vl::{CLIP_MEAN, CLIP_STD},
    qwen_vl_base::{pixel_norm, QwenVLConfig, QwenVLProcessorBase, QwenVideoResizeMode},
};
use crate::{
    encoder_inputs::{ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::VisionPreProcessor,
        scratch,
        transforms::{self, TransformError},
    },
};

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 1;
const DEFAULT_MIN_PIXELS: usize = 512 * 512;
const DEFAULT_MAX_PIXELS: usize = 2048 * 2048;

/// The model-specific key of each image's grid, one row of `[1, rows,
/// columns]` an image.
pub(crate) const IMAGE_GRID_THW: &str = "image_grid_thw";
/// The model-specific key of each image's patch count, the count the model
/// slices the pixel rows by.
pub(crate) const NUM_IMAGE_PATCHES: &str = "num_image_patches";

/// The `hunyuan_vl` image processor: the Qwen-VL smart resize for the grid,
/// its own resize filter, normalization and patch order.
pub(crate) struct HunyuanVlProcessor {
    geometry: QwenVLProcessorBase,
    patch: usize,
    merge: usize,
    temporal: usize,
    do_resize: bool,
    mean: [f64; 3],
    std: [f64; 3],
    norm: PixelNorm,
}

fn three(values: Option<&[f64]>, default: [f64; 3]) -> [f64; 3] {
    match values {
        Some([first, second, third, ..]) => [*first, *second, *third],
        _ => default,
    }
}

impl HunyuanVlProcessor {
    /// The processor of `config`: the pixel bounds are `min_pixels` /
    /// `max_pixels`, else the `size` edges, else the family's defaults;
    /// `do_resize` is on unless the config turns it off.
    pub(crate) fn from_config(config: &PreProcessorConfig) -> Result<Self, String> {
        let patch = config.get_patch_size(DEFAULT_PATCH_SIZE);
        let merge = config.merge_size.unwrap_or(DEFAULT_MERGE_SIZE);
        let temporal = config
            .temporal_patch_size
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE);
        if patch == 0 || merge == 0 || temporal == 0 {
            return Err(format!(
                "patch_size {patch}, merge_size {merge} and temporal_patch_size {temporal} must \
                 be positive"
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
        let mean = three(config.image_mean.as_deref(), CLIP_MEAN);
        let std = three(config.image_std.as_deref(), CLIP_STD);
        let geometry = QwenVLProcessorBase::new(QwenVLConfig {
            patch_size: patch,
            merge_size: merge,
            min_pixels,
            max_pixels,
            video_min_pixels: min_pixels,
            video_max_pixels: max_pixels,
            video_resize_mode: QwenVideoResizeMode::TotalVolume,
            temporal_patch_size: temporal,
            mean,
            std,
            model_name: "hunyuan_vl",
        });
        let norm = pixel_norm(config, CLIP_MEAN, CLIP_STD, temporal * patch * patch);
        Ok(Self {
            geometry,
            patch,
            merge,
            temporal,
            do_resize: config.do_resize.unwrap_or(true),
            mean,
            std,
            norm,
        })
    }

    /// The patch grid, rows then columns, of an image of `width` x `height`
    /// after its smart resize, or as it stands with `do_resize` off.
    fn grid(&self, width: u32, height: u32) -> Result<(usize, usize), TransformError> {
        let (height, width) = if self.do_resize {
            self.geometry
                .smart_resize(height as usize, width as usize)?
        } else {
            let factor = self.geometry.get_factor();
            let fits = |side: u32| side > 0 && (side as usize).is_multiple_of(factor);
            if !fits(width) || !fits(height) {
                return Err(TransformError::ShapeError(format!(
                    "with do_resize off each side of a hunyuan_vl image must be a positive \
                     multiple of {factor}, got {width} x {height}"
                )));
            }
            (height as usize, width as usize)
        };
        Ok((height / self.patch, width / self.patch))
    }

    fn tokens(&self, rows: usize, columns: usize) -> usize {
        (rows / self.merge) * (columns / self.merge + 1) + 2
    }

    /// Append the patches of one resized image (`rows` x `columns` patches of
    /// interleaved RGB bytes) to `values`, row-major.
    fn push_patches(
        &self,
        rgb: &[u8],
        (rows, columns): (usize, usize),
        table: &[[f32; 256]; 3],
        values: &mut Vec<f32>,
    ) {
        let patch = self.patch;
        let stride = columns * patch * 3;
        for row in 0..rows {
            for column in 0..columns {
                for (channel, levels) in table.iter().enumerate() {
                    for _ in 0..self.temporal {
                        for line in 0..patch {
                            let start = (row * patch + line) * stride + column * patch * 3;
                            values.extend(
                                rgb[start + channel..start + patch * 3]
                                    .iter()
                                    .step_by(3)
                                    .map(|&level| levels[usize::from(level)]),
                            );
                        }
                    }
                }
            }
        }
    }
}

impl VisionPreProcessor for HunyuanVlProcessor {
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
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let grids = images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                self.grid(width, height)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let patches: usize = grids.iter().map(|(rows, columns)| rows * columns).sum();
        let features = 3 * self.temporal * self.patch * self.patch;
        // From the thread's float pool, where the tensor a sent request
        // wrote out went back.
        let mut values = scratch::try_take_f32_cap(patches * features).map_err(|error| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {patches} hunyuan_vl patches: {error}"
            ))
        })?;
        let table = self.norm.table_f32();
        for (&image, &(rows, columns)) in images.iter().zip(&grids) {
            let resized;
            let source = if self.do_resize {
                resized = transforms::resize_bicubic_torch_aa(
                    image,
                    (columns * self.patch) as u32,
                    (rows * self.patch) as u32,
                );
                &resized
            } else {
                image
            };
            let (_, _, rgb) = transforms::rgb_bytes(source);
            self.push_patches(&rgb, (rows, columns), &table, &mut values);
        }
        let pixel_values = Array2::from_shape_vec((patches, features), values)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        let grid_thw = grids
            .iter()
            .flat_map(|&(rows, columns)| [1, rows as i64, columns as i64])
            .collect();
        let num_image_patches = grids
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
                    IMAGE_GRID_THW,
                    ModelSpecificValue::int_2d(grid_thw, images.len(), 3),
                )
                .with_extra(
                    NUM_IMAGE_PATCHES,
                    ModelSpecificValue::int_1d(num_image_patches),
                ),
        )
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (rows, columns) = self.grid(width, height)?;
        Ok(self.tokens(rows, columns))
    }

    fn model_name(&self) -> &'static str {
        "hunyuan_vl"
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use image::{Rgb, RgbImage};

    use super::*;

    fn processor() -> HunyuanVlProcessor {
        HunyuanVlProcessor::from_config(&PreProcessorConfig::default())
            .expect("the default config serves")
    }

    #[test]
    fn an_image_takes_the_reference_grid_and_tokens_at_each_pixel_bound() {
        let processor = processor();
        // Raised to the pixel floor: 120 x 90 resizes to 608 x 448.
        assert_eq!(processor.grid(120, 90).unwrap(), (28, 38));
        assert_eq!(processor.calculate_num_tokens(120, 90).unwrap(), 282);
        // Inside the bounds: 1000 x 600 rounds to 992 x 608.
        assert_eq!(processor.grid(1000, 600).unwrap(), (38, 62));
        assert_eq!(processor.calculate_num_tokens(1000, 600).unwrap(), 610);
        // Brought under the pixel cap: 4000 x 3000 resizes to 2336 x 1760.
        assert_eq!(processor.grid(4000, 3000).unwrap(), (110, 146));
        assert_eq!(processor.calculate_num_tokens(4000, 3000).unwrap(), 4072);
    }

    #[test]
    fn the_patches_lie_row_major_not_in_merge_blocks() {
        let processor = processor();
        // 512 x 512 keeps its size: a grid of 32 x 32 patches, each painted
        // with a level of its own.
        let level = |row: u32, column: u32| ((row * 32 + column) % 251) as u8;
        let image = RgbImage::from_fn(512, 512, |x, y| {
            let value = level(y / 16, x / 16);
            Rgb([value, 255 - value, value / 2])
        });
        let out = processor
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        let pixels = out.encoder_input.as_f32();
        assert_eq!(pixels.shape(), &[1024, 768]);
        let table = transforms::to_tensor_and_normalize_table(&CLIP_MEAN, &CLIP_STD);
        // The centre of each channel block of a patch: line 8, column 8.
        let centre = |patch: usize, channel: usize| pixels[[patch, channel * 256 + 8 * 16 + 8]];
        // Row-major, the third patch is the third of the first row and patch
        // 32 opens the second row; in merge blocks they would be the first
        // and second patch of the second row.
        for (patch, row, column) in [(0, 0, 0), (1, 0, 1), (2, 0, 2), (32, 1, 0), (33, 1, 1)] {
            let value = level(row, column);
            assert_eq!(centre(patch, 0), table[0][usize::from(value)]);
            assert_eq!(centre(patch, 1), table[1][usize::from(255 - value)]);
            assert_eq!(centre(patch, 2), table[2][usize::from(value / 2)]);
        }
        assert_eq!(out.feature_token_counts, vec![16 * 17 + 2]);
    }

    #[test]
    fn the_rescale_and_normalize_flags_of_the_config_hold() {
        // 512 x 512 keeps its size, so each value is a byte of the one colour.
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(512, 512, Rgb([10, 20, 30])));
        let first_of_each_channel = |config: PreProcessorConfig| {
            let out = HunyuanVlProcessor::from_config(&config)
                .unwrap()
                .preprocess(&[&image])
                .unwrap();
            let pixels = out.encoder_input.as_f32();
            [pixels[[0, 0]], pixels[[0, 256]], pixels[[0, 512]]]
        };
        let raw = first_of_each_channel(PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..Default::default()
        });
        assert_eq!(raw, [10.0, 20.0, 30.0]);
        let rescaled = first_of_each_channel(PreProcessorConfig {
            do_normalize: Some(false),
            rescale_factor: Some(0.5),
            ..Default::default()
        });
        assert_eq!(rescaled, [5.0, 10.0, 15.0]);
    }

    #[test]
    fn with_do_resize_off_an_image_keeps_its_own_size_and_bytes() {
        let with = |do_resize| {
            HunyuanVlProcessor::from_config(&PreProcessorConfig {
                do_resize: Some(do_resize),
                ..Default::default()
            })
            .unwrap()
        };
        // On, as when the config names no flag: 256 x 192 is raised to the
        // pixel floor, 608 x 448.
        assert_eq!(with(true).grid(256, 192).unwrap(), (28, 38));
        let processor = with(false);
        assert_eq!(processor.grid(256, 192).unwrap(), (12, 16));
        assert_eq!(processor.calculate_num_tokens(256, 192).unwrap(), 6 * 9 + 2);
        let image = RgbImage::from_fn(256, 192, |x, y| Rgb([x as u8, y as u8, (x + y) as u8]));
        let out = processor
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        let pixels = out.encoder_input.as_f32();
        assert_eq!(pixels.shape(), &[192, 768]);
        assert_eq!(out.feature_token_counts, vec![6 * 9 + 2]);
        let table = transforms::to_tensor_and_normalize_table(&CLIP_MEAN, &CLIP_STD);
        // Patch 17, the second of the second patch row, holds the bytes of
        // columns 16 to 31 and rows 16 to 31 as they are.
        for line in 0..16 {
            for column in 0..16 {
                let at = line * 16 + column;
                assert_eq!(pixels[[17, at]], table[0][16 + column]);
                assert_eq!(pixels[[17, 256 + at]], table[1][16 + line]);
                assert_eq!(pixels[[17, 512 + at]], table[2][32 + line + column]);
            }
        }
        // A side that is no multiple of the patch times the merge size, 32,
        // here 240 and 200, cannot be laid in patches.
        assert!(processor.calculate_num_tokens(240, 192).is_err());
        assert!(processor.calculate_num_tokens(256, 200).is_err());
    }

    #[test]
    fn an_image_with_a_zero_side_is_refused() {
        let processor = processor();
        assert!(processor.calculate_num_tokens(0, 100).is_err());
        assert!(processor.calculate_num_tokens(100, 0).is_err());
    }

    #[test]
    fn a_zero_merge_or_temporal_size_is_refused() {
        for (merge, temporal) in [(0, 1), (2, 0)] {
            let config = PreProcessorConfig {
                merge_size: Some(merge),
                temporal_patch_size: Some(temporal),
                ..Default::default()
            };
            assert!(HunyuanVlProcessor::from_config(&config).is_err());
        }
    }

    #[test]
    fn the_size_edges_bound_the_pixels_of_a_config_without_pixel_bounds() {
        let with_edge = |edge: &str| {
            HunyuanVlProcessor::from_config(&PreProcessorConfig {
                size: Some(HashMap::from([(edge.to_string(), 1024 * 1024)])),
                ..Default::default()
            })
            .unwrap()
        };
        // A floor of 1024 x 1024 pixels raises 120 x 90 to 1184 x 896, not to
        // the 608 x 448 of the default floor.
        let floor = with_edge("shortest_edge");
        assert_eq!(floor.grid(120, 90).unwrap(), (56, 74));
        // A cap of 1024 x 1024 pixels brings 4000 x 3000 to 1152 x 864, not
        // to the 2336 x 1760 of the default cap.
        let cap = with_edge("longest_edge");
        assert_eq!(cap.grid(4000, 3000).unwrap(), (54, 72));
    }

    #[test]
    fn the_mean_and_std_of_the_config_are_the_defaults_it_reports() {
        let processor = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            image_mean: Some(vec![0.25, 0.5, 0.75]),
            image_std: Some(vec![0.125, 0.25, 0.375]),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(processor.default_mean(), [0.25, 0.5, 0.75]);
        assert_eq!(processor.default_std(), [0.125, 0.25, 0.375]);
    }

    #[test]
    fn with_do_resize_off_a_zero_side_is_refused() {
        let processor = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            ..Default::default()
        })
        .unwrap();
        // Zero is a multiple of 32, yet no patch can be laid on it.
        assert!(processor.calculate_num_tokens(0, 192).is_err());
        assert!(processor.calculate_num_tokens(256, 0).is_err());
    }

    #[test]
    fn an_empty_batch_is_refused() {
        assert!(matches!(
            processor().preprocess(&[]),
            Err(TransformError::EmptyBatch)
        ));
    }

    #[test]
    fn the_grid_of_each_image_is_its_rows_then_its_columns() {
        let processor = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            ..Default::default()
        })
        .unwrap();
        // With the resize off, 64 x 32 lays 2 rows of 4 patches and 32 x 96
        // lays 6 rows of 2.
        let wide = DynamicImage::ImageRgb8(RgbImage::new(64, 32));
        let tall = DynamicImage::ImageRgb8(RgbImage::new(32, 96));
        let out = processor.preprocess(&[&wide, &tall]).unwrap();
        let ModelSpecificValue::IntTensor { data, shape } = &out.model_specific[IMAGE_GRID_THW]
        else {
            panic!("image_grid_thw must be an int tensor");
        };
        assert_eq!(shape, &[2, 3]);
        assert_eq!(data, &[1, 2, 4, 1, 6, 2]);
        let ModelSpecificValue::IntTensor { data, .. } = &out.model_specific[NUM_IMAGE_PATCHES]
        else {
            panic!("num_image_patches must be an int tensor");
        };
        assert_eq!(data, &[8, 12]);
    }

    #[test]
    fn a_temporal_patch_of_two_repeats_each_channel_of_a_patch() {
        let processor = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            temporal_patch_size: Some(2),
            ..Default::default()
        })
        .unwrap();
        let image = RgbImage::from_fn(32, 32, |x, y| Rgb([x as u8, y as u8, (x + y) as u8]));
        let out = processor
            .preprocess(&[&DynamicImage::ImageRgb8(image)])
            .unwrap();
        let pixels = out.encoder_input.as_f32();
        // Four patches, each of 3 channels x 2 frames x 16 x 16 values, and
        // the second frame of each channel repeats the first.
        assert_eq!(pixels.shape(), &[4, 1536]);
        for patch in pixels.rows() {
            for channel in patch.as_slice().unwrap().as_chunks::<512>().0 {
                assert_eq!(channel[..256], channel[256..]);
            }
        }
    }

    #[test]
    fn the_output_takes_the_float_storage_the_thread_gave_back() {
        // On a thread of its own: the float pool is the thread's.
        std::thread::spawn(|| {
            let processor = processor();
            let image = DynamicImage::ImageRgb8(RgbImage::from_fn(64, 48, |x, y| {
                Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
            }));
            let len = processor
                .preprocess(&[&image])
                .unwrap()
                .encoder_input
                .as_f32()
                .len();
            // The storage a sent request gives back to the pool.
            let given = scratch::take_f32_cap(len);
            let storage = given.as_ptr();
            scratch::give_f32(given);
            let out = processor.preprocess(&[&image]).unwrap();
            assert_eq!(out.encoder_input.as_f32().as_ptr(), storage);
        })
        .join()
        .unwrap();
    }
}
