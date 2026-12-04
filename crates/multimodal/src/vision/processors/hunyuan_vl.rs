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
//! A destination whose wire dtype is known before preprocessing takes the
//! patches written once in that dtype from the bytes, through the crate's
//! writer of the same normalization, with no float tensor between.
//! `image_grid_thw` holds each image's grid and `num_image_patches` its patch
//! count, the name the model of the family reads the count by. An image
//! takes `(rows / merge) * (columns / merge + 1) + 2` tokens: a token for
//! each merged patch, one more at the end of each merged row, and two around
//! them.

use std::borrow::Cow;

use image::{DynamicImage, GenericImageView};
use ndarray::Array2;

use super::{
    qwen2_vl::{CLIP_MEAN, CLIP_STD},
    qwen_vl_base::{pixel_norm, QwenVLConfig, QwenVLProcessorBase, QwenVideoResizeMode},
};
use crate::{
    buffer_pool,
    encoder_inputs::{
        EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    pixel_convert::{PatchGrid, WireWriter},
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
        // One patch's features, in the widest element a path writes, fit
        // `usize`: a size the paths compute can then overflow only through
        // its patch count, which each path checks.
        let patch_bytes = 3_usize
            .checked_mul(temporal)
            .and_then(|values| values.checked_mul(patch))
            .and_then(|values| values.checked_mul(patch))
            .and_then(|values| values.checked_mul(size_of::<f32>()));
        if patch_bytes.is_none() {
            return Err(format!(
                "patch_size {patch} and temporal_patch_size {temporal} give a patch whose bytes \
                 overflow usize"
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
                return Err(TransformError::UnsupportedGeometry(format!(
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

    /// The patch grid of every image of the batch, refused as a whole where
    /// one image's is.
    fn grids(&self, images: &[&DynamicImage]) -> Result<Vec<(usize, usize)>, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        images
            .iter()
            .map(|image| {
                let (width, height) = image.dimensions();
                self.grid(width, height)
            })
            .collect()
    }

    /// The bytes of `image` at its patch grid's size: resized, or as they
    /// stand with `do_resize` off.
    fn patch_pixels<'a>(
        &self,
        image: &'a DynamicImage,
        (rows, columns): (usize, usize),
    ) -> Cow<'a, DynamicImage> {
        if self.do_resize {
            Cow::Owned(transforms::resize_bicubic_torch_aa(
                image,
                (columns * self.patch) as u32,
                (rows * self.patch) as u32,
            ))
        } else {
            Cow::Borrowed(image)
        }
    }

    /// The batch's outputs around its pixel values, the same for both forms
    /// of the encoder input: every image's grid, patch count, token count and
    /// size.
    fn with_grids(
        &self,
        images: &[&DynamicImage],
        grids: &[(usize, usize)],
        encoder_input: EncoderInput,
    ) -> PreprocessedEncoderInputs {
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
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
            .with_extra(
                IMAGE_GRID_THW,
                ModelSpecificValue::int_2d(grid_thw, images.len(), 3),
            )
            .with_extra(
                NUM_IMAGE_PATCHES,
                ModelSpecificValue::int_1d(num_image_patches),
            )
    }

    /// [`VisionPreProcessor::preprocess`] written once in `dtype` through
    /// `writer`: the patches of every image straight into the wire, in the
    /// order [`Self::push_patches`] lays them.
    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        writer: &WireWriter,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let grids = self.grids(images)?;
        let patches: usize = grids.iter().map(|(rows, columns)| rows * columns).sum();
        let refused = |reason: String| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {patches} hunyuan_vl patches: {reason}"
            ))
        };
        // `from_config` refuses a patch whose bytes overflow `usize`, so only
        // the patch count can overflow here. Every product stays checked: a
        // wrapped size would take a buffer shorter than the patches written.
        let overflows = || refused("their size overflows usize".to_string());
        let features = 3_usize
            .checked_mul(self.temporal)
            .and_then(|values| values.checked_mul(self.patch))
            .and_then(|values| values.checked_mul(self.patch))
            .ok_or_else(overflows)?;
        let patch_bytes = features
            .checked_mul(writer.element_size())
            .ok_or_else(overflows)?;
        let len = patches.checked_mul(patch_bytes).ok_or_else(overflows)?;
        // A pooled buffer: its bytes are a previous request's until the
        // patches are written, and the patches cover it.
        let mut wire = buffer_pool::try_take(len).map_err(|error| refused(error.to_string()))?;
        let mut written = 0;
        for (&image, &grid) in images.iter().zip(&grids) {
            let source = self.patch_pixels(image, grid);
            let (_, _, rgb) = transforms::rgb_bytes(&source);
            let band = grid.0 * grid.1 * patch_bytes;
            self.write_patches(&rgb, grid, writer, &mut wire[written..written + band]);
            written += band;
        }
        let encoder_input = EncoderInput::wire(wire, dtype, vec![patches, features], self.norm)
            .map_err(TransformError::ShapeError)?;
        Ok(self.with_grids(images, &grids, encoder_input))
    }

    /// The patches of one image's bytes (`rows` x `columns` patches of
    /// interleaved RGB bytes) as `band`, through the vector formula where
    /// `writer` holds one for a grid of patches of one frame, else through
    /// its tables.
    fn write_patches(
        &self,
        rgb: &[u8],
        (rows, columns): (usize, usize),
        writer: &WireWriter,
        band: &mut [u8],
    ) {
        let layout = PatchGrid {
            image: (columns * self.patch, rows * self.patch),
            grid: (columns, rows),
            patch: self.patch,
        };
        if self.temporal == 1 && writer.write_patches(band, rgb, &layout) {
            return;
        }
        self.write_patches_through_tables(rgb, (rows, columns), writer, band);
    }

    /// [`Self::write_patches`] through `writer`'s tables, a patch row at a
    /// time, each channel's rows repeated over the temporal patch: the road
    /// of every dtype, core and temporal patch the vector formula does not
    /// serve. Out of line, as its twin in the DeepSeek V4.1 processor.
    #[inline(never)]
    fn write_patches_through_tables(
        &self,
        rgb: &[u8],
        (rows, columns): (usize, usize),
        writer: &WireWriter,
        band: &mut [u8],
    ) {
        let patch = self.patch;
        let stride = columns * patch * 3;
        let run_bytes = patch * writer.element_size();
        let mut written = 0;
        for row in 0..rows {
            for column in 0..columns {
                for channel in 0..3 {
                    for _ in 0..self.temporal {
                        for line in 0..patch {
                            let start = (row * patch + line) * stride + column * patch * 3;
                            writer.write_channel(
                                &mut band[written..written + run_bytes],
                                rgb[start..start + patch * 3].as_chunks::<3>().0,
                                channel,
                            );
                            written += run_bytes;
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
        let grids = self.grids(images)?;
        let patches: usize = grids.iter().map(|(rows, columns)| rows * columns).sum();
        let features = 3 * self.temporal * self.patch * self.patch;
        let refused = |reason: String| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {patches} hunyuan_vl patches: {reason}"
            ))
        };
        let len = patches
            .checked_mul(features)
            .ok_or_else(|| refused("their size overflows usize".to_string()))?;
        let mut values =
            scratch::try_take_f32_cap(len).map_err(|error| refused(error.to_string()))?;
        let table = self.norm.table_f32();
        for (&image, &grid) in images.iter().zip(&grids) {
            let source = self.patch_pixels(image, grid);
            let (_, _, rgb) = transforms::rgb_bytes(&source);
            self.push_patches(&rgb, grid, &table, &mut values);
        }
        let pixel_values = Array2::from_shape_vec((patches, features), values)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        Ok(self.with_grids(images, &grids, pixel_values.into()))
    }

    /// The batch written once in `dtype` through the crate's writer of the
    /// processor's normalization: every word is the float path's value
    /// narrowed, or its four bytes in `float32`, and no float tensor is
    /// made. `None` for `uint8` (the processor emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let writer = WireWriter::new(&self.norm, dtype)?;
        Some(self.preprocess_into_wire(images, dtype, &writer))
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

    use image::{GrayImage, Rgb, RgbImage, RgbaImage};

    use super::*;
    use crate::{test_support::lcg_bytes, vision::preprocessor_config::PatchSize};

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
    fn with_do_resize_off_a_side_off_the_grid_is_the_requests_geometry() {
        let processor = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            ..Default::default()
        })
        .unwrap();
        // Zero is a multiple of 32, yet no patch can be laid on it.
        // A side off the grid is refused alike, as the request's geometry.
        for (width, height) in [(0, 192), (256, 0), (250, 192)] {
            let result = processor.calculate_num_tokens(width, height);
            assert!(
                matches!(&result, Err(TransformError::UnsupportedGeometry(message))
                    if message.contains(&format!("got {width} x {height}"))),
                "{result:?}"
            );
        }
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

    /// An image of `width` x `height` of seeded bytes, every level present.
    fn seeded(width: u32, height: u32, seed: u32) -> RgbImage {
        let bytes = lcg_bytes(width as usize * height as usize * 3, seed);
        RgbImage::from_raw(width, height, bytes).expect("the bytes of the size")
    }

    /// Writes `batch` once through `preprocess_wire` and twice through
    /// `preprocess` and the write, in every float dtype, and holds the two to
    /// the same bytes and the same outputs around them.
    fn assert_the_one_pass_wire_is_the_written_tensor(
        processor: &HunyuanVlProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor.preprocess(batch).unwrap();
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::F32(_)),
            "{case}"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("a float dtype is written in one pass")
                .unwrap();
            assert!(
                matches!(&one_pass.encoder_input, EncoderInput::Wire { dtype: own, .. } if *own == dtype),
                "{case} {dtype}: no wire of its dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}"
            );
            assert_eq!(one_pass.item_sizes, two_pass.item_sizes, "{case} {dtype}");
            assert_eq!(
                one_pass.model_specific.len(),
                two_pass.model_specific.len(),
                "{case} {dtype}"
            );
            for (key, value) in &two_pass.model_specific {
                assert_eq!(
                    format!("{:?}", one_pass.model_specific[key]),
                    format!("{value:?}"),
                    "{case} {dtype} {key}"
                );
            }
            let expected = two_pass.encoder_input.write_as(dtype);
            assert!(!expected.is_empty(), "{case} {dtype}");
            let wire = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(
                wire == expected,
                "{case} {dtype}: the one-pass wire differs from the written tensor"
            );
        }
    }

    /// The one-pass wire against the float path written out, byte for byte,
    /// in `bfloat16` (the vector formula over the patch grid where the core
    /// has it), `float16` and `float32` (the tables): odd sizes raised to the
    /// pixel floor or kept inside the bounds, one brought under the cap, a
    /// gray and a translucent image, a batch of two sizes, the resize off, a
    /// patch of 14, a temporal patch of two (the tables in every dtype), and
    /// the config's own mean, std and flags.
    #[test]
    fn the_one_pass_wire_is_the_float_tensor_written_in_every_dtype() {
        let image = |width, height, seed| DynamicImage::ImageRgb8(seeded(width, height, seed));
        let gray =
            DynamicImage::ImageLuma8(GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap());
        let translucent = DynamicImage::ImageRgba8(
            RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let (odd, aspect, inside, large) = (
            image(333, 197, 1),
            image(1001, 77, 2),
            image(641, 479, 3),
            image(2400, 1800, 4),
        );
        let default = processor();
        for (case, batch) in [
            ("333x197", vec![&odd]),
            ("1001x77", vec![&aspect]),
            ("641x479", vec![&inside]),
            ("2400x1800", vec![&large]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            ("a batch of two sizes", vec![&inside, &odd]),
        ] {
            assert_the_one_pass_wire_is_the_written_tensor(&default, &batch, case);
        }

        let with = |config: PreProcessorConfig| HunyuanVlProcessor::from_config(&config).unwrap();
        let kept = with(PreProcessorConfig {
            do_resize: Some(false),
            ..Default::default()
        });
        let (wide, tall) = (image(96, 64, 5), image(32, 160, 6));
        assert_the_one_pass_wire_is_the_written_tensor(&kept, &[&wide, &tall], "resize off");
        let small_patch = with(PreProcessorConfig {
            patch_size: Some(PatchSize {
                height: Some(14),
                width: Some(14),
            }),
            ..Default::default()
        });
        assert_the_one_pass_wire_is_the_written_tensor(&small_patch, &[&odd], "patch 14");
        let temporal = with(PreProcessorConfig {
            temporal_patch_size: Some(2),
            ..Default::default()
        });
        assert_the_one_pass_wire_is_the_written_tensor(&temporal, &[&odd], "temporal patch 2");
        let own_norm = with(PreProcessorConfig {
            image_mean: Some(vec![0.25, 0.5, 0.75]),
            image_std: Some(vec![0.125, 0.25, 0.375]),
            ..Default::default()
        });
        assert_the_one_pass_wire_is_the_written_tensor(&own_norm, &[&odd], "own mean and std");
        let raw = with(PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..Default::default()
        });
        assert_the_one_pass_wire_is_the_written_tensor(&raw, &[&odd], "no rescale or normalize");
    }

    #[test]
    fn the_one_pass_wire_refuses_what_the_float_path_refuses_and_leaves_uint8_alone() {
        let kept = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            ..Default::default()
        })
        .unwrap();
        // 240 is no multiple of 32: no patch grid on either path.
        let image = DynamicImage::ImageRgb8(seeded(240, 192, 9));
        assert!(kept.preprocess(&[&image]).is_err());
        assert!(kept
            .preprocess_wire(&[&image], EncoderDtype::BFloat16)
            .expect("bfloat16 is written in one pass")
            .is_err());
        assert!(matches!(
            kept.preprocess_wire(&[], EncoderDtype::Float32),
            Some(Err(TransformError::EmptyBatch))
        ));
        assert!(kept
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
    }

    /// A config whose patch, in the widest element, has more bytes than
    /// `usize` holds is refused when the processor is made. The largest
    /// temporal patch that is accepted then has every path refuse the four
    /// patches of an image: their size overflows, and a wrapped size would
    /// take a buffer too short for the patches written.
    #[test]
    fn sizes_that_overflow_are_refused_on_every_path() {
        let config = |temporal| PreProcessorConfig {
            do_resize: Some(false),
            temporal_patch_size: Some(temporal),
            ..Default::default()
        };
        // 3 x temporal x 16 x 16 features of four bytes each.
        let most = usize::MAX / (3 * 16 * 16 * size_of::<f32>());
        assert!(HunyuanVlProcessor::from_config(&config(most + 1)).is_err());
        // Features that fit `usize` and two bytes each that do not.
        assert!(
            HunyuanVlProcessor::from_config(&config(usize::MAX / (3 * 16 * 16 * 2) + 1)).is_err()
        );

        let processor = HunyuanVlProcessor::from_config(&config(most)).unwrap();
        let image = DynamicImage::ImageRgb8(seeded(32, 32, 11));
        assert!(matches!(
            processor.preprocess(&[&image]),
            Err(TransformError::ReserveRefused(_))
        ));
        // Four patches of that size still count within `usize`, and the
        // reserve refuses them. Eight do not: the float path's own check
        // refuses their count before it reserves.
        let wide = DynamicImage::ImageRgb8(seeded(64, 32, 12));
        let refused = processor.preprocess(&[&wide]).err();
        assert!(
            matches!(
                &refused,
                Some(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")
            ),
            "the float path took eight patches whose count overflows"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert!(
                matches!(
                    processor.preprocess_wire(&[&image], dtype),
                    Some(Err(TransformError::ReserveRefused(_)))
                ),
                "{dtype:?}"
            );
        }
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
