//! The `hunyuan_vl` image processor: Qwen-VL smart resize, then bicubic antialias resize whatever
//! filter the config names, and patches row-major, not in Qwen-VL merge-block order.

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

pub(crate) const IMAGE_GRID_THW: &str = "image_grid_thw";
pub(crate) const NUM_IMAGE_PATCHES: &str = "num_image_patches";

#[cfg(test)]
thread_local! {
    static BORROWED_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static POOLED_RESIZE_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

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
        // One patch's features in the widest element fit `usize`, so a size the paths compute can
        // overflow only through its patch count, which each path checks.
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

    fn patch_pixels<'a>(
        &self,
        image: &'a DynamicImage,
        (rows, columns): (usize, usize),
    ) -> Cow<'a, DynamicImage> {
        let target_w = (columns * self.patch) as u32;
        let target_h = (rows * self.patch) as u32;
        if self.do_resize && image.dimensions() != (target_w, target_h) {
            #[cfg(test)]
            POOLED_RESIZE_COUNT.with(|c| c.set(c.get() + 1));
            Cow::Owned(transforms::resize_bicubic_torch_aa_pooled(
                image, target_w, target_h,
            ))
        } else {
            #[cfg(test)]
            BORROWED_COUNT.with(|c| c.set(c.get() + 1));
            Cow::Borrowed(image)
        }
    }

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
        // Every product stays checked: a wrapped size would take a buffer shorter than the patches
        // written.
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
            let band = grid.0 * grid.1 * patch_bytes;
            {
                let (_, _, rgb) = transforms::rgb_bytes(&source);
                self.write_patches(&rgb, grid, writer, &mut wire[written..written + band]);
            }
            if let Cow::Owned(resized) = source {
                buffer_pool::recycle_image(resized);
            }
            written += band;
        }
        let encoder_input = EncoderInput::wire(wire, dtype, vec![patches, features], self.norm)
            .map_err(TransformError::ShapeError)?;
        Ok(self.with_grids(images, &grids, encoder_input))
    }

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
            {
                let (_, _, rgb) = transforms::rgb_bytes(&source);
                self.push_patches(&rgb, grid, &table, &mut values);
            }
            if let Cow::Owned(resized) = source {
                buffer_pool::recycle_image(resized);
            }
        }
        let pixel_values = Array2::from_shape_vec((patches, features), values)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        Ok(self.with_grids(images, &grids, pixel_values.into()))
    }

    /// `None` for `uint8` (the processor emits floats).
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
        assert_eq!(processor.grid(120, 90).unwrap(), (28, 38));
        assert_eq!(processor.calculate_num_tokens(120, 90).unwrap(), 282);
        assert_eq!(processor.grid(1000, 600).unwrap(), (38, 62));
        assert_eq!(processor.calculate_num_tokens(1000, 600).unwrap(), 610);
        assert_eq!(processor.grid(4000, 3000).unwrap(), (110, 146));
        assert_eq!(processor.calculate_num_tokens(4000, 3000).unwrap(), 4072);
    }

    #[test]
    fn the_patches_lie_row_major_not_in_merge_blocks() {
        let processor = processor();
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
        let centre = |patch: usize, channel: usize| pixels[[patch, channel * 256 + 8 * 16 + 8]];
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
        for line in 0..16 {
            for column in 0..16 {
                let at = line * 16 + column;
                assert_eq!(pixels[[17, at]], table[0][16 + column]);
                assert_eq!(pixels[[17, 256 + at]], table[1][16 + line]);
                assert_eq!(pixels[[17, 512 + at]], table[2][32 + line + column]);
            }
        }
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
        let floor = with_edge("shortest_edge");
        assert_eq!(floor.grid(120, 90).unwrap(), (56, 74));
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

    fn seeded(width: u32, height: u32, seed: u32) -> RgbImage {
        let bytes = lcg_bytes(width as usize * height as usize * 3, seed);
        RgbImage::from_raw(width, height, bytes).expect("the bytes of the size")
    }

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

    #[test]
    fn sizes_that_overflow_are_refused_on_every_path() {
        let config = |temporal| PreProcessorConfig {
            do_resize: Some(false),
            temporal_patch_size: Some(temporal),
            ..Default::default()
        };
        let most = usize::MAX / (3 * 16 * 16 * size_of::<f32>());
        assert!(HunyuanVlProcessor::from_config(&config(most + 1)).is_err());
        assert!(
            HunyuanVlProcessor::from_config(&config(usize::MAX / (3 * 16 * 16 * 2) + 1)).is_err()
        );

        let processor = HunyuanVlProcessor::from_config(&config(most)).unwrap();
        let image = DynamicImage::ImageRgb8(seeded(32, 32, 11));
        assert!(matches!(
            processor.preprocess(&[&image]),
            Err(TransformError::ReserveRefused(_))
        ));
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
            let given = scratch::take_f32_cap(len);
            let storage = given.as_ptr();
            scratch::give_f32(given);
            let out = processor.preprocess(&[&image]).unwrap();
            assert_eq!(out.encoder_input.as_f32().as_ptr(), storage);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn patch_pixels_borrows_exact_size_and_pools_on_either_axis_mismatch() {
        let proc = HunyuanVlProcessor::from_config(&PreProcessorConfig::default()).expect("cfg");
        let reset = || {
            BORROWED_COUNT.with(|c| c.set(0));
            POOLED_RESIZE_COUNT.with(|c| c.set(0));
        };
        let counts = || {
            (
                BORROWED_COUNT.with(std::cell::Cell::get),
                POOLED_RESIZE_COUNT.with(std::cell::Cell::get),
            )
        };

        let exact = DynamicImage::ImageRgb8(
            RgbImage::from_raw(512, 512, lcg_bytes(512 * 512 * 3, 1)).expect("exact"),
        );
        reset();
        let grid = proc.grid(512, 512).expect("grid");
        assert_eq!(grid, (32, 32));
        assert!(matches!(proc.patch_pixels(&exact, grid), Cow::Borrowed(_)));
        assert_eq!(counts(), (1, 0));

        let wide_by_one = DynamicImage::ImageRgb8(
            RgbImage::from_raw(513, 512, lcg_bytes(513 * 512 * 3, 2)).expect("wide"),
        );
        reset();
        let grid_w = proc.grid(513, 512).expect("grid_w");
        assert_eq!(grid_w, (32, 32));
        let owned_w = proc.patch_pixels(&wide_by_one, grid_w);
        assert!(matches!(owned_w, Cow::Owned(_)));
        assert_eq!(counts(), (0, 1));
        if let Cow::Owned(img) = owned_w {
            buffer_pool::recycle_image(img);
        }

        let tall_by_one = DynamicImage::ImageRgb8(
            RgbImage::from_raw(512, 513, lcg_bytes(512 * 513 * 3, 3)).expect("tall"),
        );
        reset();
        let grid_h = proc.grid(512, 513).expect("grid_h");
        assert_eq!(grid_h, (32, 32));
        let owned_h = proc.patch_pixels(&tall_by_one, grid_h);
        assert!(matches!(owned_h, Cow::Owned(_)));
        assert_eq!(counts(), (0, 1));
        if let Cow::Owned(img) = owned_h {
            buffer_pool::recycle_image(img);
        }

        let no_resize = HunyuanVlProcessor::from_config(&PreProcessorConfig {
            do_resize: Some(false),
            ..PreProcessorConfig::default()
        })
        .expect("no_resize");
        reset();
        assert!(matches!(
            no_resize.patch_pixels(&wide_by_one, (32, 32)),
            Cow::Borrowed(_)
        ));
        assert_eq!(counts(), (1, 0));
    }

    #[test]
    fn scale_one_bicubic_resize_is_bit_exact_identity_across_color_types() {
        let u16s = |n: usize, seed: u32| -> Vec<u16> {
            lcg_bytes(n * 2, seed)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect()
        };
        let f32s = |n: usize, seed: u32| -> Vec<f32> {
            lcg_bytes(n, seed)
                .into_iter()
                .map(|b| f32::from(b) / 255.0)
                .collect()
        };
        let ramp: Vec<u8> = (0..64 * 64 * 3).map(|i| (i % 256) as u8).collect();
        let cases: Vec<DynamicImage> = vec![
            DynamicImage::ImageRgb8(RgbImage::from_raw(64, 64, ramp).expect("rgb8")),
            DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 96, Rgb([0, 0, 0]))),
            DynamicImage::ImageRgb8(RgbImage::from_pixel(96, 32, Rgb([255, 255, 255]))),
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(64, 32, lcg_bytes(64 * 32 * 4, 11)).expect("rgba8"),
            ),
            DynamicImage::ImageLuma8(
                GrayImage::from_raw(32, 64, lcg_bytes(32 * 64, 13)).expect("luma8"),
            ),
            DynamicImage::ImageLumaA8(
                image::GrayAlphaImage::from_raw(32, 32, lcg_bytes(32 * 32 * 2, 17)).expect("la8"),
            ),
            DynamicImage::ImageRgb16(
                image::ImageBuffer::from_raw(32, 32, u16s(32 * 32 * 3, 19)).expect("rgb16"),
            ),
            DynamicImage::ImageRgba16(
                image::ImageBuffer::from_raw(16, 16, u16s(16 * 16 * 4, 23)).expect("rgba16"),
            ),
            DynamicImage::ImageLuma16(
                image::ImageBuffer::from_raw(16, 16, u16s(16 * 16, 29)).expect("luma16"),
            ),
            DynamicImage::ImageLumaA16(
                image::ImageBuffer::from_raw(16, 16, u16s(16 * 16 * 2, 31)).expect("la16"),
            ),
            DynamicImage::ImageRgb32F(
                image::ImageBuffer::from_raw(16, 16, f32s(16 * 16 * 3, 37)).expect("rgb32f"),
            ),
            DynamicImage::ImageRgba32F(
                image::ImageBuffer::from_raw(16, 16, f32s(16 * 16 * 4, 41)).expect("rgba32f"),
            ),
        ];
        for image in &cases {
            let (w, h) = image.dimensions();
            let resized = transforms::resize_bicubic_torch_aa(image, w, h);
            let (_, _, direct) = transforms::rgb_bytes(image);
            let (_, _, via_resize) = transforms::rgb_bytes(&resized);
            assert_eq!(
                direct.as_ref(),
                via_resize.as_ref(),
                "scale-1 mismatch for {w}x{h} {:?}",
                image.color()
            );
        }
    }

    #[test]
    fn pooled_resize_reuses_seeded_buffer_and_recycles_once_on_wire_and_f32() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            vision::execution::on_caller,
        };
        static WIRE_POOL: BufferPool = BufferPool::new();
        static BATCH_POOL: BufferPool = BufferPool::new();
        static F32_POOL: BufferPool = BufferPool::new();

        let proc = HunyuanVlProcessor::from_config(&PreProcessorConfig::default()).expect("cfg");
        let img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(513, 512, lcg_bytes(513 * 512 * 3, 29)).expect("img"),
        );
        let resize_bytes = 512 * 512 * 3;
        let wire_bytes = 512 * 512 * 3 * 2;
        let resize_cap = allocation_capacity(resize_bytes);
        let wire_cap = allocation_capacity(wire_bytes);
        let batch_wire_cap = allocation_capacity(wire_bytes * 2);

        let ref_img = transforms::resize_bicubic_torch_aa(&img, 512, 512);
        let want_wire: Vec<u8> =
            on_caller(|| proc.preprocess_wire(&[&ref_img], EncoderDtype::BFloat16))
                .expect("clean wire supported")
                .expect("clean wire ok")
                .encoder_input
                .into_wire_bytes_as(EncoderDtype::BFloat16)
                .expect("clean wire bytes")
                .to_vec();
        let want_f32: Vec<u32> = on_caller(|| proc.preprocess(&[&ref_img]))
            .expect("clean f32")
            .encoder_input
            .as_f32()
            .as_slice()
            .expect("clean f32 slice")
            .iter()
            .map(|v| v.to_bits())
            .collect();

        let seeded = vec![0xA5_u8; resize_cap];
        #[cfg(target_arch = "x86_64")]
        let ptr = seeded.as_ptr();
        WIRE_POOL.recycle(seeded);
        let seeded_wire = vec![0xA5_u8; wire_cap];
        let wire_ptr = seeded_wire.as_ptr();
        WIRE_POOL.recycle(seeded_wire);
        assert_eq!(WIRE_POOL.held(), resize_cap + wire_cap);
        assert_eq!(WIRE_POOL.trim_if_quiet(), 0);

        let wire_out = with_pool(&WIRE_POOL, || {
            on_caller(|| proc.preprocess_wire(&[&img], EncoderDtype::BFloat16))
        })
        .expect("wire supported")
        .expect("wire ok");
        assert_eq!(
            WIRE_POOL.held(),
            resize_cap,
            "pooled resized frame must return once while wire is still live"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                WIRE_POOL.trim_if_quiet(),
                0,
                "seeded resize buffer sat untouched in aside; resize did not use pool"
            );
            let reused = WIRE_POOL.take(resize_bytes);
            assert_eq!(
                reused.as_ptr(),
                ptr,
                "resize must reuse the seeded pooled buffer"
            );
            WIRE_POOL.recycle(reused);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(WIRE_POOL.trim_if_quiet(), resize_cap);
            assert_eq!(WIRE_POOL.held(), 0);
        }
        let payload = wire_out
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::BFloat16)
            .expect("wire bytes");
        assert_eq!(
            payload.as_ptr(),
            wire_ptr,
            "wire output must reuse the seeded wire buffer"
        );
        assert_eq!(
            &*payload,
            want_wire.as_slice(),
            "poisoned pool bytes leaked into bf16 wire output"
        );
        with_pool(&WIRE_POOL, || drop(payload.into_payload()));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(WIRE_POOL.held(), resize_cap + wire_cap);
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(WIRE_POOL.held(), wire_cap);

        let batch_seeded = vec![0xA5_u8; resize_cap];
        #[cfg(target_arch = "x86_64")]
        let batch_ptr = batch_seeded.as_ptr();
        BATCH_POOL.recycle(batch_seeded);
        BATCH_POOL.recycle(vec![0xA5_u8; batch_wire_cap]);
        assert_eq!(BATCH_POOL.trim_if_quiet(), 0);
        let batch_out = with_pool(&BATCH_POOL, || {
            on_caller(|| proc.preprocess_wire(&[&img, &img], EncoderDtype::BFloat16))
        })
        .expect("batch wire supported")
        .expect("batch wire ok");
        assert_eq!(
            BATCH_POOL.held(),
            resize_cap,
            "two-image batch must reuse one resized frame buffer across items"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                BATCH_POOL.trim_if_quiet(),
                0,
                "batch seeded resize buffer sat untouched in aside; resize did not use pool"
            );
            let batch_reused = BATCH_POOL.take(resize_bytes);
            assert_eq!(
                batch_reused.as_ptr(),
                batch_ptr,
                "two-image batch must reuse the seeded resized frame buffer"
            );
            BATCH_POOL.recycle(batch_reused);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(BATCH_POOL.trim_if_quiet(), resize_cap);
            assert_eq!(BATCH_POOL.held(), 0);
        }
        let batch_payload = batch_out
            .encoder_input
            .into_wire_bytes_as(EncoderDtype::BFloat16)
            .expect("batch wire bytes");
        assert_eq!(batch_payload.len(), want_wire.len() * 2);
        assert_eq!(
            &batch_payload[..want_wire.len()],
            want_wire.as_slice(),
            "first batch item mismatched clean wire output"
        );
        assert_eq!(
            &batch_payload[want_wire.len()..],
            want_wire.as_slice(),
            "second batch item mismatched clean wire output"
        );
        with_pool(&BATCH_POOL, || drop(batch_payload.into_payload()));
        #[cfg(target_arch = "x86_64")]
        assert_eq!(BATCH_POOL.held(), resize_cap + batch_wire_cap);
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(BATCH_POOL.held(), batch_wire_cap);

        let seeded2 = vec![0x5A_u8; resize_cap];
        #[cfg(target_arch = "x86_64")]
        let ptr2 = seeded2.as_ptr();
        F32_POOL.recycle(seeded2);
        assert_eq!(F32_POOL.trim_if_quiet(), 0);
        let f32_out = with_pool(&F32_POOL, || on_caller(|| proc.preprocess(&[&img]))).expect("f32");
        let got_f32: Vec<u32> = f32_out
            .encoder_input
            .as_f32()
            .as_slice()
            .expect("f32 slice")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            got_f32, want_f32,
            "poisoned pool bytes leaked into f32 output"
        );
        assert_eq!(
            F32_POOL.held(),
            resize_cap,
            "f32 road must return resized frame once"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                F32_POOL.trim_if_quiet(),
                0,
                "f32 seeded resize buffer sat untouched in aside; resize did not use pool"
            );
            let reused2 = F32_POOL.take(resize_bytes);
            assert_eq!(
                reused2.as_ptr(),
                ptr2,
                "f32 resize must reuse seeded buffer"
            );
            F32_POOL.recycle(reused2);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(F32_POOL.trim_if_quiet(), resize_cap);
            assert_eq!(F32_POOL.held(), 0);
        }
    }

    #[test]
    fn pooled_resize_takes_and_overwrites_seeded_pool_buffer() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            vision::execution::on_caller,
        };
        static SEEDED_POOL: BufferPool = BufferPool::new();
        static EMPTY_WIRE_POOL: BufferPool = BufferPool::new();
        static EMPTY_F32_POOL: BufferPool = BufferPool::new();

        let proc = HunyuanVlProcessor::from_config(&PreProcessorConfig::default()).expect("cfg");
        let img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(513, 512, lcg_bytes(513 * 512 * 3, 29)).expect("img"),
        );
        let resize_bytes = 512 * 512 * 3;
        let resize_cap = allocation_capacity(resize_bytes);
        let ref_img = transforms::resize_bicubic_torch_aa(&img, 512, 512);
        let ref_raw = ref_img.as_rgb8().expect("ref rgb8").as_raw().as_slice();

        let seeded = vec![0xA5_u8; resize_cap];
        let ptr = seeded.as_ptr();
        SEEDED_POOL.recycle(seeded);
        assert_eq!(SEEDED_POOL.trim_if_quiet(), 0);
        assert_eq!(SEEDED_POOL.held(), resize_cap);

        let Cow::Owned(resized) = with_pool(&SEEDED_POOL, || {
            on_caller(|| proc.patch_pixels(&img, (32, 32)))
        }) else {
            panic!("expected owned resized frame for 513x512 -> 512x512");
        };
        let raw = resized.as_rgb8().expect("resized rgb8").as_raw();
        assert_eq!(
            raw.as_slice(),
            ref_raw,
            "resized frame bytes must match the unpooled reference"
        );
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                SEEDED_POOL.held(),
                0,
                "pooled resize must take the seeded buffer out of the pool"
            );
            assert_eq!(
                raw.as_ptr(),
                ptr,
                "resized frame must reuse the seeded pooled buffer"
            );
            assert_eq!(
                raw.capacity(),
                resize_cap,
                "resized frame must keep the pooled class capacity"
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(SEEDED_POOL.held(), resize_cap);
            assert_ne!(raw.as_ptr(), ptr);
            assert_eq!(raw.capacity(), resize_bytes);
        }
        with_pool(&SEEDED_POOL, || buffer_pool::recycle_image(resized));
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                SEEDED_POOL.trim_if_quiet(),
                0,
                "recycled buffer must return to active class without fresh allocation"
            );
            assert_eq!(SEEDED_POOL.held(), resize_cap);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(SEEDED_POOL.held(), resize_cap);
            assert_eq!(SEEDED_POOL.trim_if_quiet(), resize_cap);
            assert_eq!(SEEDED_POOL.held(), 0);
        }

        let wire_out = with_pool(&EMPTY_WIRE_POOL, || {
            on_caller(|| proc.preprocess_wire(&[&img], EncoderDtype::BFloat16))
        })
        .expect("wire supported")
        .expect("wire ok");
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            EMPTY_WIRE_POOL.held(),
            resize_cap,
            "resizing wire request must populate empty pool with resized frame class"
        );
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(EMPTY_WIRE_POOL.held(), 0);
        drop(wire_out);

        let _f32_out =
            with_pool(&EMPTY_F32_POOL, || on_caller(|| proc.preprocess(&[&img]))).expect("f32");
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            EMPTY_F32_POOL.held(),
            resize_cap,
            "resizing f32 request must populate empty pool with resized frame class"
        );
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(EMPTY_F32_POOL.held(), 0);
    }

    #[test]
    fn borrowed_exact_size_frame_never_enters_pool_on_wire_or_f32() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            vision::execution::on_caller,
        };
        static WIRE_SINGLE: BufferPool = BufferPool::new();
        static WIRE_BATCH: BufferPool = BufferPool::new();
        static F32_SINGLE: BufferPool = BufferPool::new();
        static F32_BATCH: BufferPool = BufferPool::new();

        let proc = HunyuanVlProcessor::from_config(&PreProcessorConfig::default()).expect("cfg");
        let mut rgb_buf = Vec::with_capacity(allocation_capacity(512 * 512 * 3));
        rgb_buf.extend_from_slice(&lcg_bytes(512 * 512 * 3, 43));
        let exact_rgb =
            DynamicImage::ImageRgb8(RgbImage::from_raw(512, 512, rgb_buf).expect("exact_rgb"));
        let exact_rgba = DynamicImage::ImageRgba8(
            RgbaImage::from_raw(512, 512, lcg_bytes(512 * 512 * 4, 47)).expect("exact_rgba"),
        );

        for img in [&exact_rgb, &exact_rgba] {
            let wire_one = with_pool(&WIRE_SINGLE, || {
                on_caller(|| proc.preprocess_wire(&[img], EncoderDtype::BFloat16))
            })
            .expect("wire single supported")
            .expect("wire single ok");
            assert_eq!(
                WIRE_SINGLE.held(),
                0,
                "borrowed single frame must not be recycled into pool on wire road"
            );
            drop(wire_one);

            let wire_two = with_pool(&WIRE_BATCH, || {
                on_caller(|| proc.preprocess_wire(&[img, img], EncoderDtype::BFloat16))
            })
            .expect("wire batch supported")
            .expect("wire batch ok");
            assert_eq!(
                WIRE_BATCH.held(),
                0,
                "borrowed batch frames must not be recycled into pool on wire road"
            );
            drop(wire_two);

            let _f32_one =
                with_pool(&F32_SINGLE, || on_caller(|| proc.preprocess(&[img]))).expect("f32 one");
            assert_eq!(
                F32_SINGLE.held(),
                0,
                "borrowed single frame must not be recycled into pool on f32 road"
            );

            let _f32_two = with_pool(&F32_BATCH, || on_caller(|| proc.preprocess(&[img, img])))
                .expect("f32 two");
            assert_eq!(
                F32_BATCH.held(),
                0,
                "borrowed batch frames must not be recycled into pool on f32 road"
            );
        }
    }
}
