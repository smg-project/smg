//! Phi3-Vision image processor: the Dynamic HD transform, which tiles images into 336x336 crops.

use std::{borrow::Cow, ops::Range};

use image::{DynamicImage, GenericImageView, RgbImage};
use ndarray::{Array3, IxDyn};

use crate::{
    buffer_pool,
    encoder_inputs::{
        f16c_kernel_runs, write_bf16_strided_rows, write_floats, EncoderDtype, EncoderInput,
        PixelNorm,
    },
    pixel_convert::WireWriter,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        scratch,
        transforms::{self, TransformError},
    },
};

pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

pub(crate) const DEFAULT_NUM_CROPS: usize = 16;

pub(crate) const TILE_SIZE: u32 = 336;

#[derive(Debug, Clone)]
pub struct Phi3VisionProcessor {
    num_crops: usize,
    mean: [f64; 3],
    std: [f64; 3],
    table: [[f32; 256]; 3],
    white: [f32; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhiteRows {
    above: usize,
    below: usize,
}

struct HdImage {
    canvas: DynamicImage,
    white: Option<WhiteRows>,
    tensor: Array3<f32>,
}

impl Default for Phi3VisionProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Phi3VisionProcessor {
    pub(crate) fn new() -> Self {
        Self::with_norm(DEFAULT_NUM_CROPS, CLIP_MEAN, CLIP_STD)
    }

    #[cfg(test)]
    fn with_config(num_crops: usize) -> Self {
        Self::with_norm(num_crops, CLIP_MEAN, CLIP_STD)
    }

    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        Self::with_norm(
            config.num_crops.unwrap_or(DEFAULT_NUM_CROPS),
            config
                .image_mean
                .as_ref()
                .map(|v| [v[0], v[1], v[2]])
                .unwrap_or(CLIP_MEAN),
            config
                .image_std
                .as_ref()
                .map(|v| [v[0], v[1], v[2]])
                .unwrap_or(CLIP_STD),
        )
    }

    pub(crate) fn from_unchecked_config(
        config: &PreProcessorConfig,
    ) -> Result<Self, TransformError> {
        for (name, values) in [
            ("image_mean", &config.image_mean),
            ("image_std", &config.image_std),
        ] {
            if let Some(values) = values.as_ref().filter(|values| values.len() < 3) {
                return Err(TransformError::ShapeError(format!(
                    "Phi-3 {name} must have three channels, got {}",
                    values.len()
                )));
            }
        }
        let processor = Self::from_preprocessor_config(config);
        processor.validate()?;
        Ok(processor)
    }

    fn with_norm(num_crops: usize, mean: [f64; 3], std: [f64; 3]) -> Self {
        let table = transforms::to_tensor_then_normalize_table(&mean, &std);
        Self {
            num_crops,
            mean,
            std,
            table,
            white: table.map(|channel| channel[255]),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        if self.num_crops == 0 {
            return Err(TransformError::ShapeError(
                "Phi-3 num_crops must be at least 1".to_string(),
            ));
        }
        if self.table.iter().flatten().any(|value| !value.is_finite()) {
            return Err(TransformError::ShapeError(
                "Phi-3 image_mean and image_std must give finite values".to_string(),
            ));
        }
        let width = u32::try_from(self.num_crops)
            .ok()
            .and_then(|crops| crops.checked_mul(TILE_SIZE));
        if width.is_none() || batch_len(&self.batch_shape(1), size_of::<f32>()).is_err() {
            return Err(TransformError::ShapeError(format!(
                "Phi-3 num_crops {} does not fit: its HD width overflows u32 or its crops usize",
                self.num_crops
            )));
        }
        Ok(())
    }

    /// A crop count that cannot have one added stays `usize::MAX`, whose batch [`batch_len`]
    /// refuses.
    fn batch_shape(&self, images: usize) -> [usize; 5] {
        let tile = TILE_SIZE as usize;
        [images, self.num_crops.saturating_add(1), 3, tile, tile]
    }

    /// `height` must not exceed `width`, and both sides must have a pixel: the scale loop does not
    /// end on a zero side.
    fn hd_target(&self, width: u32, height: u32) -> (u32, u32) {
        let ratio = width as f64 / height as f64;
        let mut scale = 1.0f64;
        while scale * (scale / ratio).ceil() <= self.num_crops as f64 {
            scale += 1.0;
        }
        scale -= 1.0;
        let new_w = (scale * TILE_SIZE as f64) as u32;
        let new_h = (new_w as f64 / ratio) as u32;
        (new_w, new_h)
    }

    /// A target with a zero side is refused because the reference's resize raises on it rather than
    /// producing a pad-only tile.
    fn hd_target_or_refuse(&self, width: u32, height: u32) -> Result<(u32, u32), TransformError> {
        if width == 0 || height == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image has a side with no pixel; the HD transform needs a \
                 pixel on each side"
            )));
        }
        let (long, short) = if width < height {
            (height, width)
        } else {
            (width, height)
        };
        let target = self.hd_target(long, short);
        if target.0 == 0 || target.1 == 0 {
            let (target_w, target_h) = if width < height {
                (target.1, target.0)
            } else {
                target
            };
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image has no pixel on its shorter side after the HD transform \
                 (target {target_w}x{target_h}): an image whose longer side is more than {} times \
                 its shorter side is refused, as the reference's resize refuses it",
                self.num_crops.saturating_mul(TILE_SIZE as usize)
            )));
        }
        Ok(target)
    }

    fn hd_output_size(&self, width: u32, height: u32) -> Result<(u32, u32), TransformError> {
        let (target_w, target_h) = self.hd_target_or_refuse(width, height)?;
        let padded_h = target_h.div_ceil(TILE_SIZE) * TILE_SIZE;
        Ok(if width < height {
            (padded_h, target_w)
        } else {
            (target_w, padded_h)
        })
    }

    fn hd_transform(&self, image: &DynamicImage) -> HdImage {
        let (width, height) = image.dimensions();

        let transposed = width < height;
        let (padded, white) = {
            let img = if transposed {
                Cow::Owned(match image {
                    DynamicImage::ImageRgb8(rgb) => {
                        DynamicImage::ImageRgb8(transforms::transpose_rgb(rgb))
                    }
                    DynamicImage::ImageLuma8(grey) => {
                        DynamicImage::ImageLuma8(transforms::transpose_luma(grey))
                    }
                    other => other.fliph().rotate270(),
                })
            } else {
                Cow::Borrowed(image)
            };

            let (width, height) = img.dimensions();
            let (new_w, new_h) = self.hd_target(width, height);

            // The reference resizes through torchvision's `resize` default, which is
            // `PIL.Image.resize(BILINEAR)`: Pillow's triangle filter in its fixed point, two
            // passes.
            let padded = self.padding_336(new_w, new_h, |rows| {
                transforms::resize_bilinear_pil_pooled_into(&img, new_w, new_h, rows);
            });
            if let Cow::Owned(owned) = img {
                buffer_pool::recycle_image(owned);
            }
            padded
        };

        let (canvas, white) = if transposed {
            let turned = transforms::transpose_rgb(&padded);
            buffer_pool::recycle(padded.into_raw());
            (DynamicImage::ImageRgb8(turned), None)
        } else {
            (DynamicImage::ImageRgb8(padded), white)
        };
        let tensor = self.hd_tensor(&canvas, white);
        HdImage {
            canvas,
            white,
            tensor,
        }
    }

    /// `write_rows` must write every byte of its slice: the canvas is not cleared, and a pooled one
    /// holds an earlier request's bytes.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    #[expect(
        clippy::expect_used,
        reason = "the canvas holds exactly width * target_h * 3 bytes by construction"
    )]
    fn padding_336(
        &self,
        width: u32,
        height: u32,
        write_rows: impl FnOnce(&mut [u8]),
    ) -> (RgbImage, Option<WhiteRows>) {
        let target_h = ((height as f64 / TILE_SIZE as f64).ceil() * TILE_SIZE as f64) as u32;
        let top_padding = (target_h - height) / 2;

        let top = top_padding as usize * width as usize * 3;
        let mut canvas = buffer_pool::take(width as usize * target_h as usize * 3);
        let (above, rest) = canvas.split_at_mut(top);
        let (middle, below) = rest.split_at_mut(width as usize * height as usize * 3);
        above.fill(255);
        write_rows(middle);
        below.fill(255);
        let white = (target_h > height).then_some(WhiteRows {
            above: top_padding as usize,
            below: (target_h - height - top_padding) as usize,
        });
        let canvas = RgbImage::from_raw(width, target_h, canvas).expect("padded canvas size");
        (canvas, white)
    }

    fn hd_tensor(&self, hd_image: &DynamicImage, white: Option<WhiteRows>) -> Array3<f32> {
        #[cfg(target_arch = "x86_64")]
        if avx2::detected() {
            return avx2::hd_tensor(
                hd_image,
                white,
                self.mean.map(|v| v as f32),
                self.std.map(|v| v as f32),
                self.white,
            );
        }
        match white {
            None => transforms::to_tensor_by_table(hd_image, &self.table),
            Some(white) => transforms::to_tensor_by_table_under_white_rows(
                hd_image,
                &self.table,
                self.white,
                white.above,
                white.below,
            ),
        }
    }

    /// The reference uses `torch.nn.functional.interpolate(mode='bicubic')`: no antialiasing,
    /// `align_corners=False`, `a = -0.75`; `resize_bicubic_torch_f32` matches it bit for bit.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    fn create_global_image(&self, tensor: &Array3<f32>) -> Array3<f32> {
        transforms::resize_bicubic_torch_f32(tensor, TILE_SIZE as usize, TILE_SIZE as usize)
    }

    /// Calculate number of image tokens for given HD size.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    pub fn calculate_num_tokens(&self, h: usize, w: usize) -> usize {
        let grid_h = h / TILE_SIZE as usize;
        let grid_w = w / TILE_SIZE as usize;

        (grid_h * grid_w + 1) * 144 + 1 + (grid_h + 1) * 12
    }

    fn process_single_image(
        &self,
        image: &DynamicImage,
        slot_len: usize,
        values: &mut Vec<f32>,
    ) -> ((usize, usize), usize) {
        let image = match image {
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageLuma8(_) => Cow::Borrowed(image),
            other => Cow::Owned(DynamicImage::ImageRgb8(other.to_rgb8())),
        };

        // The reference composes `ToTensor` and `Normalize`: three roundings.
        let HdImage {
            canvas: hd_image,
            tensor,
            ..
        } = self.hd_transform(&image);
        let (hd_w, hd_h) = hd_image.dimensions();
        buffer_pool::recycle_image(hd_image);

        let tile = TILE_SIZE as usize;
        let end = values.len() + slot_len;
        let (global, _) = self.create_global_image(&tensor).into_raw_vec_and_offset();
        values.extend_from_slice(&global);

        let (h, w) = (hd_h as usize, hd_w as usize);
        let (planes, _) = tensor.into_raw_vec_and_offset();
        'tiles: for grid_y in 0..h / tile {
            for grid_x in 0..w / tile {
                if values.len() + 3 * tile * tile > end {
                    break 'tiles;
                }
                for plane in planes.chunks_exact(h * w) {
                    for row in plane.chunks_exact(w).skip(grid_y * tile).take(tile) {
                        values.extend_from_slice(&row[grid_x * tile..(grid_x + 1) * tile]);
                    }
                }
            }
        }
        scratch::give_f32(planes);

        values.resize(end, 0.0);

        let num_tokens = self.calculate_num_tokens(h, w);

        ((h, w), num_tokens)
    }
}

impl Phi3VisionProcessor {
    /// The nearest a `PixelNorm` comes to the three roundings of `ToTensor` then `Normalize`, whose
    /// values the wire holds.
    fn norm(&self) -> PixelNorm {
        let tile = TILE_SIZE as usize;
        PixelNorm {
            scale: 1.0,
            offset: self.mean.map(|mean| mean as f32 * 255.0),
            divisor: self.std.map(|std| std as f32 * 255.0),
            channel_block: tile * tile,
        }
    }

    fn write_single_image(
        &self,
        image: &DynamicImage,
        dtype: EncoderDtype,
        writer: Option<&WireWriter>,
        slot: &mut [u8],
    ) -> ((usize, usize), usize) {
        let image = match image {
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageLuma8(_) => Cow::Borrowed(image),
            other => Cow::Owned(DynamicImage::ImageRgb8(other.to_rgb8())),
        };
        let HdImage {
            canvas: hd_image,
            white,
            tensor,
        } = self.hd_transform(&image);
        let (hd_w, hd_h) = hd_image.dimensions();
        let (h, w) = (hd_h as usize, hd_w as usize);
        let tile = TILE_SIZE as usize;
        let crop_bytes = 3 * tile * tile * dtype.element_size();

        let (global, _) = self.create_global_image(&tensor).into_raw_vec_and_offset();
        let (global_slot, rest) = slot.split_at_mut(crop_bytes);
        write_floats(global_slot, &global, dtype);
        scratch::give_f32(global);

        let (rows, columns) = (h / tile, w / tile);
        let tiles = (rows * columns).min(self.num_crops);
        let (tile_slot, unfilled) = rest.split_at_mut(tiles * crop_bytes);
        let (planes, _) = tensor.into_raw_vec_and_offset();
        if let Some(writer) = writer {
            let (_, _, rgb) = transforms::rgb_bytes(&hd_image);
            write_tiles_through_tables(&rgb, w, columns, writer, tile_slot);
        } else if let Some(white) = white {
            let image_rows = white.above..h - white.below;
            write_float_tiles_under_white_rows(
                &planes, w, columns, image_rows, self.white, dtype, tile_slot,
            );
        } else {
            // Kept apart from the banded walk on purpose: that one adds a clamp of each tile's rows
            // and six empty fills a tile, which a canvas with no band does not need.
            let run_bytes = tile * dtype.element_size();
            let mut blocks = tile_slot.chunks_exact_mut(tile * run_bytes);
            for index in 0..tiles {
                let (grid_y, grid_x) = (index / columns, index % columns);
                let x0 = grid_x * tile;
                for plane in planes.chunks_exact(h * w) {
                    let Some(block) = blocks.next() else {
                        break;
                    };
                    if dtype == EncoderDtype::BFloat16 {
                        write_bf16_strided_rows(
                            block,
                            plane,
                            w,
                            x0,
                            tile,
                            grid_y * tile..(grid_y + 1) * tile,
                        );
                    } else {
                        for (row, run) in plane
                            .chunks_exact(w)
                            .skip(grid_y * tile)
                            .take(tile)
                            .zip(block.chunks_exact_mut(run_bytes))
                        {
                            write_floats(run, &row[x0..x0 + tile], dtype);
                        }
                    }
                }
            }
        }
        scratch::give_f32(planes);
        buffer_pool::recycle_image(hd_image);

        unfilled.fill(0);
        ((h, w), self.calculate_num_tokens(h, w))
    }

    /// `float16` uses `write_floats` only when the AVX2+F16C kernel runs, since the table beats
    /// scalar rounding elsewhere; both roads write identical bytes.
    fn tile_writer_for(&self, dtype: EncoderDtype) -> Option<WireWriter> {
        match dtype {
            EncoderDtype::Float16 if !f16c_kernel_runs() => {
                WireWriter::of_table(&self.table, dtype)
            }
            EncoderDtype::Uint8
            | EncoderDtype::Float16
            | EncoderDtype::BFloat16
            | EncoderDtype::Float32 => None,
        }
    }

    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        writer: Option<&WireWriter>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        for image in images {
            let (width, height) = image.dimensions();
            self.hd_target_or_refuse(width, height)?;
        }
        let shape = self.batch_shape(images.len());
        let len = batch_len(&shape, dtype.element_size())?;
        // A pooled buffer: its bytes are a previous request's until every
        // image's slot is written, and the slots cover it.
        let mut wire = buffer_pool::try_take(len).map_err(reserve_refused)?;
        let mut sizes = Vec::with_capacity(images.len());
        let mut tokens = Vec::with_capacity(images.len());
        for (image, slot) in images.iter().zip(wire.chunks_exact_mut(len / images.len())) {
            let ((h, w), num_tokens) = self.write_single_image(image, dtype, writer, slot);
            sizes.push((w as u32, h as u32));
            tokens.push(num_tokens);
        }
        let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), self.norm())
            .map_err(TransformError::ShapeError)?;
        Ok(with_image_sizes(encoder_input, sizes, tokens))
    }
}

fn write_tiles_through_tables(
    rgb: &[u8],
    width: usize,
    columns: usize,
    writer: &WireWriter,
    tile_slot: &mut [u8],
) {
    let tile = TILE_SIZE as usize;
    let run_bytes = tile * writer.element_size();
    let mut runs = tile_slot.chunks_exact_mut(run_bytes);
    for index in 0.. {
        let (grid_y, grid_x) = (index / columns.max(1), index % columns.max(1));
        for channel in 0..3 {
            for y in 0..tile {
                let Some(run) = runs.next() else {
                    return;
                };
                let start = ((grid_y * tile + y) * width + grid_x * tile) * 3;
                writer.write_channel(
                    run,
                    rgb[start..start + tile * 3].as_chunks::<3>().0,
                    channel,
                );
            }
        }
    }
}

fn write_float_tiles_under_white_rows(
    planes: &[f32],
    width: usize,
    columns: usize,
    image_rows: Range<usize>,
    white: [f32; 3],
    dtype: EncoderDtype,
    tile_slot: &mut [u8],
) {
    let tile = TILE_SIZE as usize;
    let run_bytes = tile * dtype.element_size();
    let plane_len = planes.len() / 3;
    let words = white.map(|value| {
        let mut word = [0_u8; 4];
        write_floats(&mut word[..dtype.element_size()], &[value], dtype);
        word
    });
    debug_assert!(
        !matches!(dtype, EncoderDtype::Uint8),
        "the uint8 wire has no float tiles"
    );
    for (index, crop) in tile_slot.chunks_exact_mut(3 * tile * run_bytes).enumerate() {
        let (grid_y, grid_x) = (index / columns, index % columns);
        let rows = grid_y * tile..(grid_y + 1) * tile;
        let first = image_rows.start.clamp(rows.start, rows.end);
        let last = image_rows.end.clamp(first, rows.end);
        for ((plane, block), word) in planes
            .chunks_exact(plane_len)
            .zip(crop.chunks_exact_mut(tile * run_bytes))
            .zip(&words)
        {
            let (above, rest) = block.split_at_mut((first - rows.start) * run_bytes);
            let (among, below) = rest.split_at_mut((last - first) * run_bytes);
            fill_words(above, *word, dtype);
            if dtype == EncoderDtype::BFloat16 {
                if first < last {
                    write_bf16_strided_rows(among, plane, width, grid_x * tile, tile, first..last);
                }
            } else {
                for (y, run) in (first..last).zip(among.chunks_exact_mut(run_bytes)) {
                    let start = y * width + grid_x * tile;
                    write_floats(run, &plane[start..start + tile], dtype);
                }
            }
            fill_words(below, *word, dtype);
        }
    }
}

fn fill_words(dst: &mut [u8], word: [u8; 4], dtype: EncoderDtype) {
    let [a, b, c, d] = word;
    match dtype {
        EncoderDtype::Uint8 => dst.fill(a), // not reached: see the caller's assertion
        EncoderDtype::BFloat16 | EncoderDtype::Float16 => dst.as_chunks_mut::<2>().0.fill([a, b]),
        EncoderDtype::Float32 => dst.as_chunks_mut::<4>().0.fill([a, b, c, d]),
    }
}

/// A wrapped length would reserve less than the crops written.
fn batch_len(shape: &[usize; 5], element_size: usize) -> Result<usize, TransformError> {
    shape
        .iter()
        .try_fold(element_size, |n, &d| n.checked_mul(d))
        .ok_or_else(|| reserve_refused(format!("{shape:?} overflows usize")))
}

fn reserve_refused(reason: impl std::fmt::Display) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Phi-3 patch output: {reason}"))
}

/// `image_sizes` is `[batch, 2]`, height then width.
fn with_image_sizes(
    encoder_input: EncoderInput,
    sizes: Vec<(u32, u32)>,
    tokens: Vec<usize>,
) -> PreprocessedEncoderInputs {
    let mut model_specific = std::collections::HashMap::new();
    model_specific.insert(
        "image_sizes".to_string(),
        ModelSpecificValue::IntTensor {
            data: sizes
                .iter()
                .flat_map(|&(w, h)| [h as i64, w as i64])
                .collect(),
            shape: vec![sizes.len(), 2],
        },
    );
    model_specific.insert(
        "num_img_tokens".to_string(),
        ModelSpecificValue::IntVec(tokens.iter().map(|&t| t as i64).collect()),
    );
    PreprocessedEncoderInputs {
        encoder_input,
        feature_token_counts: tokens,
        item_sizes: sizes,
        model_specific,
    }
}

impl VisionPreProcessor for Phi3VisionProcessor {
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

        for image in images {
            let (width, height) = image.dimensions();
            self.hd_target_or_refuse(width, height)?;
        }

        let shape = self.batch_shape(images.len());
        let len = batch_len(&shape, 1)?;
        let mut flat_data = scratch::try_take_f32_cap(len).map_err(reserve_refused)?;
        let mut all_image_sizes = Vec::with_capacity(images.len());
        let mut all_num_tokens = Vec::with_capacity(images.len());

        for image in images {
            let (image_size, num_tokens) =
                self.process_single_image(image, len / images.len(), &mut flat_data);
            all_image_sizes.push((image_size.1 as u32, image_size.0 as u32)); // (width, height)
            all_num_tokens.push(num_tokens);
        }

        let encoder_input = ndarray::ArrayD::<f32>::from_shape_vec(IxDyn(&shape), flat_data)
            .map_err(|e| TransformError::InvalidShape {
                expected: format!("valid 5D shape, but failed with error: {e}"),
                actual: shape.to_vec(),
            })?;
        Ok(with_image_sizes(
            encoder_input.into(),
            all_image_sizes,
            all_num_tokens,
        ))
    }

    /// `None` for `uint8` (the processor emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype == EncoderDtype::Uint8 {
            return None;
        }
        let writer = self.tile_writer_for(dtype);
        Some(self.preprocess_into_wire(images, dtype, writer.as_ref()))
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let (hd_w, hd_h) = self.hd_output_size(width, height)?;
        Ok(self.calculate_num_tokens(hd_h as usize, hd_w as usize))
    }

    fn model_name(&self) -> &'static str {
        "phi3-vision"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

/// Every arithmetic step rounds in IEEE-754 `f32`, producing the exact bits of
/// [`transforms::to_tensor_then_normalize_table`].
#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 enabled globally runs the plain loop"
    )
)]
mod avx2 {
    use core::arch::x86_64::{
        __m128i, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_div_ps, _mm256_set1_ps,
        _mm256_sub_ps, _mm_srli_si128,
    };

    use image::DynamicImage;
    use multiversion::multiversion;
    use ndarray::Array3;

    use super::WhiteRows;
    use crate::vision::{
        execution,
        rgb_runs::avx2::{deinterleave16, kernel_or_plain},
        scratch, transforms,
    };

    pub(super) fn detected() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    pub(super) fn hd_tensor(
        hd_image: &DynamicImage,
        white: Option<WhiteRows>,
        mean: [f32; 3],
        std: [f32; 3],
        white_values: [f32; 3],
    ) -> Array3<f32> {
        let (w, h, raw) = transforms::rgb_bytes(hd_image);
        let pixels = h * w;
        debug_assert_eq!(raw.len(), 3 * pixels, "RGB canvas byte count");
        let mut data = if raw.len() == 3 * pixels {
            scratch::take_f32_for_whole_write(3 * pixels)
        } else {
            scratch::take_f32(3 * pixels)
        };
        let (top, bottom) = match white {
            None => (0, pixels),
            Some(white) => {
                debug_assert!(
                    white.above + white.below <= h,
                    "{} + {} white rows past an image {h} rows high",
                    white.above,
                    white.below
                );
                let (top, bottom) = (white.above * w, (h - white.below) * w);
                debug_assert!(
                    raw[..top * 3]
                        .iter()
                        .chain(&raw[bottom * 3..])
                        .all(|&byte| byte == 255),
                    "a row of the {} above or {} below is not white",
                    white.above,
                    white.below
                );
                for (plane, value) in data.chunks_exact_mut(pixels).zip(white_values) {
                    plane[..top].fill(value);
                    plane[bottom..].fill(value);
                }
                (top, bottom)
            }
        };
        let (r_plane, rest) = data.split_at_mut(pixels);
        let (g_plane, b_plane) = rest.split_at_mut(pixels);
        deinterleave_banded(
            &raw[top * 3..bottom * 3],
            [
                &mut r_plane[top..bottom],
                &mut g_plane[top..bottom],
                &mut b_plane[top..bottom],
            ],
            mean,
            std,
        );
        #[expect(
            clippy::expect_used,
            reason = "data has exactly 3*h*w elements by construction"
        )]
        Array3::from_shape_vec((3, h, w), data).expect("shape matches pre-allocated buffer")
    }

    fn deinterleave_banded(
        rgb: &[u8],
        [r_plane, g_plane, b_plane]: [&mut [f32]; 3],
        mean: [f32; 3],
        std: [f32; 3],
    ) {
        let pixels = r_plane.len();
        debug_assert_eq!(pixels, g_plane.len());
        debug_assert_eq!(pixels, b_plane.len());
        debug_assert_eq!(rgb.len(), pixels * 3);
        let nthreads = execution::task_count_above(
            transforms::DEINTERLEAVE_SPLIT_MIN_BYTES,
            pixels.saturating_mul(3 * 4),
            pixels,
            transforms::DEINTERLEAVE_GRAIN,
        );
        if nthreads <= 1 {
            deinterleave_normalize(rgb, [r_plane, g_plane, b_plane], mean, std);
            return;
        }
        let chunk = pixels.div_ceil(nthreads).next_multiple_of(16);
        let (mut rr, mut gg, mut bb) = (r_plane, g_plane, b_plane);
        execution::scope(|s| {
            let mut p0 = 0_usize;
            while p0 < pixels {
                let n = chunk.min(pixels - p0);
                let (rb, rt) = rr.split_at_mut(n);
                let (gb, gt) = gg.split_at_mut(n);
                let (bbnd, bt) = bb.split_at_mut(n);
                rr = rt;
                gg = gt;
                bb = bt;
                let rgb_band = &rgb[p0 * 3..(p0 + n) * 3];
                s.spawn(move |_| deinterleave_normalize(rgb_band, [rb, gb, bbnd], mean, std));
                p0 += n;
            }
        });
    }

    #[multiversion(targets("x86_64+avx2"))]
    fn deinterleave_normalize(rgb: &[u8], planes: [&mut [f32]; 3], mean: [f32; 3], std: [f32; 3]) {
        kernel_or_plain!(
            deinterleave_normalize_avx2(rgb, planes, mean, std),
            deinterleave_normalize_plain(rgb, planes, mean, std)
        );
    }

    #[target_feature(enable = "avx2")]
    fn deinterleave_normalize_avx2(
        rgb: &[u8],
        [r_plane, g_plane, b_plane]: [&mut [f32]; 3],
        mean: [f32; 3],
        std: [f32; 3],
    ) {
        let v255 = _mm256_set1_ps(255.0);
        let vmean = mean.map(|v| _mm256_set1_ps(v));
        let vstd = std.map(|v| _mm256_set1_ps(v));
        let (rgb_chunks, rgb_rest) = rgb.as_chunks::<48>();
        let (r_chunks, r_rest) = r_plane.as_chunks_mut::<16>();
        let (g_chunks, g_rest) = g_plane.as_chunks_mut::<16>();
        let (b_chunks, b_rest) = b_plane.as_chunks_mut::<16>();
        for (((chunk, r_out), g_out), b_out) in
            rgb_chunks.iter().zip(r_chunks).zip(g_chunks).zip(b_chunks)
        {
            let planes = deinterleave16(*chunk);
            let outs = [r_out, g_out, b_out];
            for c in 0..3 {
                let bytes: __m128i = bytemuck::must_cast(planes[c]);
                let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes)));
                let a = _mm256_div_ps(_mm256_sub_ps(_mm256_div_ps(lo, v255), vmean[c]), vstd[c]);
                let b = _mm256_div_ps(_mm256_sub_ps(_mm256_div_ps(hi, v255), vmean[c]), vstd[c]);
                *outs[c] = bytemuck::must_cast([a, b]);
            }
        }
        if !r_rest.is_empty() {
            deinterleave_normalize_plain(rgb_rest, [r_rest, g_rest, b_rest], mean, std);
        }
    }

    fn deinterleave_normalize_plain(
        rgb: &[u8],
        [r_plane, g_plane, b_plane]: [&mut [f32]; 3],
        mean: [f32; 3],
        std: [f32; 3],
    ) {
        let (pixels, _) = rgb.as_chunks::<3>();
        for (((pixel, r), g), b) in pixels.iter().zip(r_plane).zip(g_plane).zip(b_plane) {
            *r = (f32::from(pixel[0]) / 255.0 - mean[0]) / std[0];
            *g = (f32::from(pixel[1]) / 255.0 - mean[1]) / std[1];
            *b = (f32::from(pixel[2]) / 255.0 - mean[2]) / std[2];
        }
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;
    use crate::test_support::{create_test_image, lcg_bytes};

    #[test]
    fn the_hd_resize_writes_every_byte_of_a_pooled_buffer() {
        use crate::buffer_pool::SENTINEL;
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(500, 300, |x, y| {
            Rgb([x as u8, y as u8, (x ^ y) as u8])
        }));
        let expected = transforms::resize_bilinear_pil(&image, 1344, 806);
        let mut resized = vec![SENTINEL; 1344 * 806 * 3];
        transforms::resize_bilinear_pil_pooled_into(&image, 1344, 806, &mut resized);
        assert!(
            resized == *expected.to_rgb8().as_raw(),
            "a byte of a pooled buffer was left unwritten"
        );
    }

    #[test]
    fn the_hd_resize_writes_its_rows_into_the_padded_canvas() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            vision::execution::on_caller,
        };
        let processor = Phi3VisionProcessor::with_config(4);
        // 1344x1200 resizes to a width of 672 and pads to 672x672: the resized rows and the canvas
        // fall in one class of the pool, which holds one buffer of it.
        let image = create_test_image(1344, 1200, Rgb([90, 120, 150]));
        let pool: &'static BufferPool = Box::leak(Box::new(BufferPool::new()));
        let kept = vec![0u8; allocation_capacity(672 * 672 * 3)];
        let address = kept.as_ptr();
        pool.recycle(kept);
        let hd = with_pool(pool, || on_caller(|| processor.hd_transform(&image).canvas));
        assert_eq!(hd.dimensions(), (672, 672));
        assert_eq!(
            hd.as_bytes().as_ptr(),
            address,
            "the canvas is the buffer the pool held"
        );
    }

    #[test]
    fn test_phi3_vision_processor_default() {
        let processor = Phi3VisionProcessor::new();
        assert_eq!(processor.num_crops, 16);
        assert_eq!(processor.default_mean(), CLIP_MEAN);
        assert_eq!(processor.default_std(), CLIP_STD);
    }

    #[test]
    fn test_hd_transform_square() {
        let processor = Phi3VisionProcessor::new();
        let image = create_test_image(504, 504, Rgb([128, 128, 128]));

        let hd_image = processor.hd_transform(&image).canvas;
        let (w, h) = hd_image.dimensions();

        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);

        let num_tiles = (h / 336) * (w / 336);
        assert!(num_tiles <= processor.num_crops as u32);
    }

    #[test]
    fn test_hd_transform_tall() {
        let processor = Phi3VisionProcessor::new();
        let image = create_test_image(400, 600, Rgb([100, 100, 100]));

        let hd_image = processor.hd_transform(&image).canvas;
        let (w, h) = hd_image.dimensions();

        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);
    }

    #[test]
    fn test_hd_transform_wide() {
        let processor = Phi3VisionProcessor::new();
        let image = create_test_image(600, 400, Rgb([150, 150, 150]));

        let hd_image = processor.hd_transform(&image).canvas;
        let (w, h) = hd_image.dimensions();

        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);
    }

    #[test]
    fn test_calculate_num_tokens() {
        let processor = Phi3VisionProcessor::new();

        let tokens = processor.calculate_num_tokens(1344, 1344);
        assert_eq!(tokens, 2509);

        let tokens = processor.calculate_num_tokens(1008, 1344);
        assert_eq!(tokens, 1921);

        let tokens = processor.calculate_num_tokens(1344, 1008);
        assert_eq!(tokens, 1933);
    }

    #[test]
    fn test_phi3_vision_preprocess() {
        let processor = Phi3VisionProcessor::new();

        let image = create_test_image(504, 504, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);

        let shape = result.encoder_input.shape();
        assert_eq!(shape.len(), 5);
        assert_eq!(shape[0], 1); // batch
        assert_eq!(shape[1], 17); // num_crops + 1
        assert_eq!(shape[2], 3); // channels
        assert_eq!(shape[3], 336); // height
        assert_eq!(shape[4], 336); // width

        assert!(result.model_specific.contains_key("image_sizes"));
        assert!(result.model_specific.contains_key("num_img_tokens"));
    }

    #[test]
    fn test_phi3_vision_preprocess_multiple() {
        let processor = Phi3VisionProcessor::new();

        let images = [
            create_test_image(504, 504, Rgb([100, 100, 100])),
            create_test_image(400, 600, Rgb([150, 150, 150])),
        ];

        let result = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();

        assert_eq!(result.batch_size(), 2);
        assert_eq!(result.item_sizes.len(), 2);
        assert_eq!(result.feature_token_counts.len(), 2);
    }

    #[test]
    fn a_batch_is_its_images_in_turn_and_unfilled_crops_are_zero() {
        use crate::test_support::lcg_rgb_image;

        let processor = Phi3VisionProcessor::new();
        let images = [
            lcg_rgb_image(300, 200, 1),
            lcg_rgb_image(90, 700, 2),
            lcg_rgb_image(700, 400, 3),
        ];
        let crop = 3 * (TILE_SIZE * TILE_SIZE) as usize;
        let mut joined = Vec::new();
        let mut filled_crops = Vec::new();
        for image in &images {
            let single = processor.preprocess(&[image]).unwrap();
            let (width, height) = single.item_sizes[0];
            let filled = 1 + ((width / TILE_SIZE) * (height / TILE_SIZE)) as usize;
            let values = single.encoder_input.as_f32();
            let values = values.as_slice().unwrap();
            assert!(values[filled * crop..]
                .iter()
                .all(|value| value.to_bits() == 0));
            joined.extend_from_slice(values);
            filled_crops.push(filled);
        }
        assert_eq!(filled_crops, [13, 17, 16]);

        let batch = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(batch.encoder_input.as_f32().as_slice().unwrap(), joined);
    }

    fn assert_the_one_pass_wire_is_the_written_tensor(
        processor: &Phi3VisionProcessor,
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
        use crate::test_support::lcg_rgb_image;

        let gray = DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap(),
        );
        let translucent = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let odd = lcg_rgb_image(333, 197, 1);
        let wide = lcg_rgb_image(1001, 77, 2);
        let tall = lcg_rgb_image(90, 700, 3);
        let whole = lcg_rgb_image(672, 336, 4);
        let large = lcg_rgb_image(1920, 1080, 5);

        let default = Phi3VisionProcessor::new();
        for (case, batch) in [
            ("333x197", vec![&odd]),
            ("1001x77", vec![&wide]),
            ("90x700", vec![&tall]),
            ("672x336", vec![&whole]),
            ("1920x1080", vec![&large]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            ("a batch of three crop counts", vec![&odd, &tall, &whole]),
        ] {
            assert_the_one_pass_wire_is_the_written_tensor(&default, &batch, case);
        }
        assert_the_one_pass_wire_is_the_written_tensor(
            &Phi3VisionProcessor::with_config(4),
            &[&large, &odd],
            "4 crops",
        );
        assert_the_one_pass_wire_is_the_written_tensor(
            &Phi3VisionProcessor::with_config(1),
            &[&tall],
            "1 crop",
        );
        let own_norm = Phi3VisionProcessor::from_preprocessor_config(&PreProcessorConfig {
            image_mean: Some(vec![0.25, 0.5, 0.75]),
            image_std: Some(vec![0.125, 0.25, 0.375]),
            ..Default::default()
        });
        assert_the_one_pass_wire_is_the_written_tensor(
            &own_norm,
            &[&odd, &large],
            "own mean and std",
        );
    }

    #[test]
    fn the_canvas_reports_its_white_rows_as_padded() {
        let processor = Phi3VisionProcessor::with_config(4);
        for (height, white) in [
            (336, None),
            (672, None),
            (335, Some((0, 1))),
            (1, Some((167, 168))),
            (378, Some((147, 147))),
            (337, Some((167, 168))),
        ] {
            let (canvas, reported) = processor.padding_336(672, height, |rows| rows.fill(9));
            assert_eq!(
                reported,
                white.map(|(above, below)| WhiteRows { above, below }),
                "672x{height}"
            );
            let (above, below) = white.unwrap_or((0, 0));
            let row = 672 * 3;
            let bytes = canvas.as_raw();
            assert_eq!(bytes.len(), row * (height as usize + above + below));
            assert!(bytes[..above * row].iter().all(|&byte| byte == 255));
            assert!(bytes[bytes.len() - below * row..]
                .iter()
                .all(|&byte| byte == 255));
            assert!(bytes[above * row..bytes.len() - below * row]
                .iter()
                .all(|&byte| byte == 9));
        }
        let wide = processor.hd_transform(&create_test_image(1920, 1080, Rgb([1, 2, 3])));
        assert_eq!(
            wide.white,
            Some(WhiteRows {
                above: 147,
                below: 147
            })
        );
        let tall = processor.hd_transform(&create_test_image(1080, 1920, Rgb([1, 2, 3])));
        assert_eq!(tall.white, None);
    }

    #[test]
    fn the_white_rows_filled_read_and_write_as_the_table_walked() {
        use crate::test_support::lcg_rgb_image;

        struct Norm {
            mean: [f64; 3],
            std: [f64; 3],
            white_is: fn(f32) -> bool,
        }
        let norm = |mean, std, white_is| Norm {
            mean,
            std,
            white_is,
        };
        let norms = [
            norm(CLIP_MEAN, CLIP_STD, f32::is_normal),
            norm([0.25, 0.5, 0.75], [0.125, 0.25, 0.375], f32::is_normal),
            norm([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], f32::is_normal),
            norm([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], f32::is_normal),
            norm([1.0, -2.0, 1e6], [1e-6, 1e3, 3.0], |v| v.to_bits() == 0),
            norm([1.0, 0.5, 0.5], [0.0, 0.5, 0.5], f32::is_nan),
            norm([0.0, 0.5, 0.5], [0.0, 0.5, 0.5], |v| v == f32::INFINITY),
            norm([0.0, 0.5, 0.5], [-0.0, 0.5, 0.5], |v| {
                v == f32::NEG_INFINITY
            }),
            norm([1.0, 0.5, 0.5], [-0.5, 0.5, 0.5], |v| {
                v.to_bits() == (-0.0_f32).to_bits()
            }),
            norm([0.0, 0.5, 0.5], [1e38, 0.5, 0.5], f32::is_subnormal),
        ];
        let width = 256;
        for Norm {
            mean,
            std,
            white_is,
        } in norms
        {
            let processor = Phi3VisionProcessor::with_norm(4, mean, std);
            assert!(
                white_is(processor.table[0][255]),
                "mean {mean:?} std {std:?}: table[0][255] is {}",
                processor.table[0][255]
            );
            assert_eq!(
                processor.validate().is_ok(),
                processor.table[0][255].is_finite(),
                "mean {mean:?} std {std:?}"
            );
            for channel in 0..3 {
                assert_eq!(
                    processor.white[channel].to_bits(),
                    processor.table[channel][255].to_bits()
                );
            }
            for (above, below) in [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (147, 147),
                (168, 167),
                (0, 335),
                (335, 0),
                (167, 168),
            ] {
                let height = 336;
                let canvas = DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
                    let y = y as usize;
                    if y < above || y >= height as usize - below {
                        Rgb([255, 255, 255])
                    } else {
                        Rgb([x as u8, (x + y as u32) as u8, (255 - x) as u8])
                    }
                }));
                let walked = transforms::to_tensor_by_table(&canvas, &processor.table);
                let filled = transforms::to_tensor_by_table_under_white_rows(
                    &canvas,
                    &processor.table,
                    processor.white,
                    above,
                    below,
                );
                assert!(
                    filled
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(walked.iter().map(|v| v.to_bits())),
                    "mean {mean:?} std {std:?}: {above} white rows above, {below} below"
                );
            }
            for crops in [1, 4, 16] {
                let processor = Phi3VisionProcessor::with_norm(crops, mean, std);
                // With one crop, an image wider than 336 times its height resizes to no row at all.
                let thin = if crops == 1 { 336 } else { 1344 };
                for (w, h) in [
                    (672, 335),
                    (thin, 1),
                    (thin, 2),
                    (1000, 700),
                    (1920, 1080),
                    (5, 3),
                ] {
                    let hd = processor.hd_transform(&lcg_rgb_image(w, h, w ^ h));
                    assert!(!hd.tensor.is_empty(), "{crops} crops, {w}x{h}");
                    let walked = transforms::to_tensor_by_table(&hd.canvas, &processor.table);
                    assert!(
                        hd.tensor
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(walked.iter().map(|v| v.to_bits())),
                        "{crops} crops, {w}x{h}, mean {mean:?} std {std:?}"
                    );
                }
            }
            let (wide, four_three) = (lcg_rgb_image(1920, 1080, 6), lcg_rgb_image(1024, 768, 7));
            assert_eq!(
                processor.hd_transform(&wide).white,
                Some(WhiteRows {
                    above: 147,
                    below: 147
                })
            );
            assert_eq!(
                processor.hd_transform(&four_three).white,
                Some(WhiteRows {
                    above: 84,
                    below: 84
                })
            );
            assert_the_one_pass_wire_is_the_written_tensor(
                &processor,
                &[&wide, &four_three],
                &format!("mean {mean:?} std {std:?}"),
            );
        }
    }

    #[test]
    fn every_band_height_filled_is_the_table_walked() {
        let processor = Phi3VisionProcessor::with_config(4);
        let (width, height) = (256_u32, 336_usize);
        let image = RgbImage::from_fn(width, height as u32, |x, y| {
            Rgb([x as u8, (x + y) as u8, (255 - x) as u8])
        });
        let row = width as usize * 3;
        let mut cases = 0;
        let placed_three_ways = [0, 1, 2, 168, 294, 335];
        for band in 0..height {
            let placements = if placed_three_ways.contains(&band) {
                vec![0, band / 2, band]
            } else {
                vec![band / 2]
            };
            for above in placements {
                let below = band - above;
                let mut canvas = image.clone();
                let bytes: &mut [u8] = &mut canvas;
                bytes[..above * row].fill(255);
                bytes[(height - below) * row..].fill(255);
                let canvas = DynamicImage::ImageRgb8(canvas);
                let walked = transforms::to_tensor_by_table(&canvas, &processor.table);
                let filled = transforms::to_tensor_by_table_under_white_rows(
                    &canvas,
                    &processor.table,
                    processor.white,
                    above,
                    below,
                );
                assert!(
                    filled
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(walked.iter().map(|v| v.to_bits())),
                    "{above} white rows above, {below} below"
                );
                cases += 1;
            }
        }
        assert_eq!(cases, height + 2 * placed_three_ways.len());
    }

    #[test]
    fn both_paths_take_the_white_rows_from_the_kept_value() {
        use crate::test_support::lcg_rgb_image;

        let processor = Phi3VisionProcessor::with_config(4);
        let mut marked = processor.clone();
        marked.white = [-1000.5, 2000.25, 7.0];
        let outputs = |processor: &Phi3VisionProcessor, image: &DynamicImage| {
            let floats = processor.preprocess(&[image]).unwrap();
            let mut outputs = vec![(
                "floats",
                EncoderDtype::Float32,
                floats.encoder_input.write_as(EncoderDtype::Float32),
            )];
            for (path, dtype) in [
                ("bfloat16 wire", EncoderDtype::BFloat16),
                ("float16 wire", EncoderDtype::Float16),
                ("float32 wire", EncoderDtype::Float32),
            ] {
                let wire = processor.preprocess_wire(&[image], dtype).unwrap().unwrap();
                outputs.push((
                    path,
                    dtype,
                    wire.encoder_input.into_bytes_as(dtype).unwrap(),
                ));
            }
            outputs
        };
        let tile = TILE_SIZE as usize;
        // 1920x1080 is 672x378 on a 672x672 canvas, two tiles a row: 147
        // white rows above the image's and 147 below.
        let wide = lcg_rgb_image(1920, 1080, 1);
        for ((path, dtype, own), (_, _, with_mark)) in outputs(&processor, &wide)
            .into_iter()
            .zip(outputs(&marked, &wide))
        {
            let size = dtype.element_size();
            let run = tile * size;
            let mut white_rows = 0;
            let uses_table = path == "float16 wire" && !f16c_kernel_runs();
            for (index, (own, with_mark)) in own
                .chunks_exact(run)
                .zip(with_mark.chunks_exact(run))
                .enumerate()
                .skip(3 * tile)
            {
                let (crop, channel, y) = (index / (3 * tile), index / tile % 3, index % tile);
                let canvas_row = (crop - 1) / 2 * tile + y;
                if (147..525).contains(&canvas_row) || uses_table {
                    assert!(
                        own == with_mark,
                        "{path}: crop {crop} channel {channel} row {y}"
                    );
                } else {
                    let mut word = [0_u8; 4];
                    write_floats(&mut word[..size], &[marked.white[channel]], dtype);
                    assert!(
                        with_mark.chunks_exact(size).all(|w| w == &word[..size]),
                        "{path}: crop {crop} channel {channel} white row {y}"
                    );
                    white_rows += 1;
                }
            }
            if !uses_table {
                assert_eq!(white_rows, 3 * 2 * 294, "{path}");
            }
        }
        let floats = marked.preprocess(&[&wide]).unwrap();
        let mut global_dtypes = vec![EncoderDtype::BFloat16, EncoderDtype::Float32];
        if f16c_kernel_runs() {
            global_dtypes.push(EncoderDtype::Float16);
        }
        for dtype in global_dtypes {
            let wire = marked.preprocess_wire(&[&wide], dtype).unwrap().unwrap();
            assert!(
                wire.encoder_input.into_bytes_as(dtype).unwrap()
                    == floats.encoder_input.write_as(dtype),
                "{dtype}: the marked wire is not the marked floats written out"
            );
        }
        for image in [lcg_rgb_image(504, 504, 2), lcg_rgb_image(1080, 1920, 3)] {
            assert!(outputs(&processor, &image) == outputs(&marked, &image));
        }
    }

    #[test]
    fn the_one_pass_wire_refuses_what_the_float_path_refuses_and_leaves_uint8_alone() {
        let processor = Phi3VisionProcessor::new();
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::Float32),
            Some(Err(TransformError::EmptyBatch))
        ));
        let empty = DynamicImage::ImageRgb8(RgbImage::new(0, 5));
        assert!(processor.preprocess(&[&empty]).is_err());
        assert!(processor
            .preprocess_wire(&[&empty], EncoderDtype::BFloat16)
            .expect("bfloat16 is written in one pass")
            .is_err());
        let image = create_test_image(64, 48, Rgb([1, 2, 3]));
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
    }

    #[test]
    fn test_model_name() {
        let processor = Phi3VisionProcessor::new();
        assert_eq!(processor.model_name(), "phi3-vision");
    }

    #[test]
    fn test_from_config() {
        let config = PreProcessorConfig {
            num_crops: Some(8),
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            ..Default::default()
        };

        let processor = Phi3VisionProcessor::from_preprocessor_config(&config);
        assert_eq!(processor.num_crops, 8);
        assert_eq!(processor.mean, [0.5, 0.5, 0.5]);
        assert_eq!(processor.std, [0.5, 0.5, 0.5]);
        assert_eq!(
            processor.table,
            transforms::to_tensor_then_normalize_table(&[0.5; 3], &[0.5; 3])
        );
    }

    #[test]
    fn test_transpose_equivalence() {
        use image::{GenericImageView, Rgb, RgbImage};

        let mut img = RgbImage::new(100, 200);
        img.put_pixel(0, 0, Rgb([255, 0, 0])); // Top-left = red
        img.put_pixel(99, 0, Rgb([0, 255, 0])); // Top-right = green
        img.put_pixel(0, 199, Rgb([0, 0, 255])); // Bottom-left = blue
        img.put_pixel(99, 199, Rgb([255, 255, 0])); // Bottom-right = yellow

        let img = DynamicImage::ImageRgb8(img);
        let transposed = img.fliph().rotate270();

        assert_eq!(transposed.get_pixel(0, 0).0[0..3], [255, 0, 0]); // (0,0) -> (0,0)
        assert_eq!(transposed.get_pixel(0, 99).0[0..3], [0, 255, 0]); // (99,0) -> (0,99)
        assert_eq!(transposed.get_pixel(199, 0).0[0..3], [0, 0, 255]); // (0,199) -> (199,0)
        assert_eq!(transposed.get_pixel(199, 99).0[0..3], [255, 255, 0]); // (99,199) -> (199,99)
    }

    #[test]
    fn pixel_values_match_the_checkpoint_processor() {
        use sha2::{Digest, Sha256};

        use crate::{
            encoder_inputs::EncoderDtype,
            test_support::{hex, lcg_rgb_image},
        };

        let processor = Phi3VisionProcessor::with_config(4);
        for (width, height, seed, size, tokens, f32_digest, bf16_digest) in [
            (
                100,
                70,
                5,
                (672, 672),
                757,
                "4ba40c76a86e532377e6f0d06588ec56b28368f787bd553cd76be9d3f978dba6",
                "1445925777c30b43f0684447a69ba5ce1843dd10a8e243d0d28a05da5a1f04b4",
            ),
            (
                50,
                90,
                6,
                (672, 672),
                757,
                "cc18aa698c7ef428146a204a673ea2718deb2f868fd806ebff1cd06038f70839",
                "d18defa6d67345620762d932ea558315425ba0b260fdc3ac3b9e925c16c5f507",
            ),
            (
                7,
                5,
                7,
                (672, 672),
                757,
                "70d7d5c83cb601d5e6bc462e4fba7985600a7bb0d816ff8c5b60043eead595a1",
                "a2b93fca8a9e60bd909adac8ba72b8a93428b0e7184bab8feabd6bfff6d3e85a",
            ),
            (
                1000,
                60,
                8,
                (336, 1344),
                745,
                "6323dbef746a9113b0d47154eca9c81e7f958dd31f50f9bf2440ce153eac5899",
                "8b206fbd9154dd3708c94f77db1857110d1a9cf92e1491ec722ac97c0182bb53",
            ),
        ] {
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(
                result.encoder_input.shape(),
                &[1, 5, 3, 336, 336],
                "{width}x{height}"
            );
            assert_eq!(
                result.item_sizes,
                vec![(size.1, size.0)],
                "{width}x{height}"
            );
            assert_eq!(
                result.feature_token_counts,
                vec![tokens],
                "{width}x{height}"
            );
            let digest = |dtype| hex(&Sha256::digest(result.encoder_input.write_as(dtype)));
            assert_eq!(
                digest(EncoderDtype::Float32),
                f32_digest,
                "{width}x{height} f32"
            );
            assert_eq!(
                digest(EncoderDtype::BFloat16),
                bf16_digest,
                "{width}x{height} bf16"
            );
        }
    }

    #[test]
    fn an_image_with_a_zero_side_is_refused_before_the_hd_transform() {
        let processor = Phi3VisionProcessor::with_config(4);
        for (width, height) in [(0, 7), (7, 0), (0, 0)] {
            let image = DynamicImage::new_rgb8(width, height);
            let error = processor
                .preprocess(&[&image])
                .expect_err("a side with no pixel");
            assert!(
                matches!(&error, TransformError::ShapeError(message)
                    if message.contains(&format!("{width}x{height}"))
                        && message.contains("a side with no pixel")),
                "{width}x{height}: {error}"
            );
            let error = VisionPreProcessor::calculate_num_tokens(&processor, width, height)
                .expect_err("a side with no pixel");
            assert!(
                matches!(&error, TransformError::ShapeError(message)
                    if message.contains("a side with no pixel")),
                "{width}x{height}: {error}"
            );
        }
    }

    #[test]
    fn the_token_count_from_the_declared_size_matches_the_transformed_image() {
        for num_crops in [4, 16] {
            let processor = Phi3VisionProcessor::with_config(num_crops);
            for (width, height) in [
                (336, 336),
                (1344, 1344),
                (1008, 1344),
                (1344, 1008),
                (640, 480),
                (480, 640),
                (1920, 1080),
                (1080, 1920),
                (50, 30),
                (30, 50),
                (1344, 1),
                (1, 1344),
                (4000, 300),
                (300, 4000),
            ] {
                let image = DynamicImage::new_rgb8(width, height);
                let batch = processor.preprocess(&[&image]).expect("served");
                assert_eq!(
                    VisionPreProcessor::calculate_num_tokens(&processor, width, height)
                        .expect("served"),
                    batch.feature_token_counts[0],
                    "{num_crops} crops, {width}x{height}"
                );
            }
        }
    }

    #[test]
    fn an_image_with_no_pixel_of_height_after_the_hd_transform_is_refused() {
        let processor = Phi3VisionProcessor::with_config(4);
        for (width, height, target) in [
            (6000, 1, "1344x0"),
            (1, 6000, "0x1344"),
            (2689, 2, "1344x0"),
        ] {
            let image = DynamicImage::new_rgb8(width, height);
            let error = processor
                .preprocess(&[&image])
                .expect_err("no pixel on the shorter side");
            assert!(
                matches!(&error, TransformError::ShapeError(message)
                    if message.contains(target) && message.contains("shorter side")),
                "{width}x{height}: {error}"
            );
            assert!(
                VisionPreProcessor::calculate_num_tokens(&processor, width, height).is_err(),
                "{width}x{height}"
            );
        }
        for (width, height) in [(1344, 1), (1, 1344)] {
            let image = DynamicImage::new_rgb8(width, height);
            assert!(processor.preprocess(&[&image]).is_ok(), "{width}x{height}");
            assert!(
                VisionPreProcessor::calculate_num_tokens(&processor, width, height).is_ok(),
                "{width}x{height}"
            );
        }
    }

    #[test]
    fn an_empty_batch_is_refused_as_empty_batch() {
        let processor = Phi3VisionProcessor::new();
        let result = processor.preprocess(&[]);
        assert!(matches!(result, Err(TransformError::EmptyBatch)));
    }

    fn both_paths(
        processor: &Phi3VisionProcessor,
        image: &DynamicImage,
    ) -> Vec<(
        &'static str,
        Result<PreprocessedEncoderInputs, TransformError>,
    )> {
        let mut results = vec![("float path", processor.preprocess(&[image]))];
        for (name, dtype) in [
            ("bfloat16", EncoderDtype::BFloat16),
            ("float16", EncoderDtype::Float16),
            ("float32", EncoderDtype::Float32),
        ] {
            let wire = processor
                .preprocess_wire(&[image], dtype)
                .expect("a float dtype is written in one pass");
            results.push((name, wire));
        }
        results
    }

    #[test]
    fn a_batch_that_cannot_be_reserved_is_an_error() {
        let processor = Phi3VisionProcessor::with_config(1 << 40);
        let image = create_test_image(1, 1, Rgb([0, 0, 0]));

        for (path, result) in both_paths(&processor, &image) {
            let error = result.expect_err("not reserved");
            assert!(
                matches!(&error, TransformError::ReserveRefused(message)
                    if message.contains("cannot reserve Phi-3 patch output")),
                "{path}: {error}"
            );
        }
    }

    #[test]
    fn a_batch_whose_size_overflows_is_an_error() {
        let image = create_test_image(1, 1, Rgb([0, 0, 0]));
        let crop = 3 * (TILE_SIZE * TILE_SIZE) as usize;

        for (path, result) in both_paths(&Phi3VisionProcessor::with_config(1 << 46), &image) {
            let error = result.expect_err("overflows");
            assert!(
                matches!(&error, TransformError::ReserveRefused(message)
                    if message.contains("overflows usize")),
                "{path}: {error}"
            );
        }

        let words_overflow = Phi3VisionProcessor::with_config(usize::MAX / (2 * crop));
        assert!(batch_len(&words_overflow.batch_shape(1), 1).is_ok());
        for (path, result) in both_paths(&words_overflow, &image).into_iter().skip(1) {
            let error = result.expect_err("overflows");
            assert!(
                matches!(&error, TransformError::ReserveRefused(message)
                    if message.contains("overflows usize")),
                "{path}: {error}"
            );
        }
    }

    #[test]
    fn validate_refuses_no_crop_and_a_crop_count_past_the_hd_width() {
        let largest = (u32::MAX / TILE_SIZE) as usize;
        assert!(Phi3VisionProcessor::new().validate().is_ok());
        assert!(Phi3VisionProcessor::with_config(largest).validate().is_ok());
        for num_crops in [0, largest + 1, usize::MAX] {
            let error = Phi3VisionProcessor::with_config(num_crops)
                .validate()
                .expect_err("refused");
            assert!(
                matches!(&error, TransformError::ShapeError(message) if message.contains("num_crops")),
                "{num_crops}: {error}"
            );
        }
    }

    #[test]
    fn a_table_that_is_not_finite_and_a_short_mean_or_std_are_refused() {
        let from = |json: &str| {
            Phi3VisionProcessor::from_unchecked_config(
                &PreProcessorConfig::from_json(json).unwrap(),
            )
            .map(|_| ())
            .map_err(|error| error.to_string())
        };
        assert_eq!(from(r#"{"num_crops": 4}"#), Ok(()));
        assert_eq!(from(r#"{"image_std": [0.5, 0.25, 1e-30]}"#), Ok(()));
        let finite = "image_mean and image_std must give finite values";
        for (json, names) in [
            (r#"{"image_std": [0.5, 0.0, 0.5]}"#, finite),
            (r#"{"image_std": [0.5, 0.5, 1e-60]}"#, finite),
            (r#"{"image_std": [0.5, 0.25, 1e-40]}"#, finite),
            (r#"{"image_mean": [1e39, 0.5, 0.5]}"#, finite),
            (
                r#"{"image_mean": [0.5, 0.5]}"#,
                "image_mean must have three channels, got 2",
            ),
            (
                r#"{"image_std": []}"#,
                "image_std must have three channels, got 0",
            ),
            (
                r#"{"num_crops": 0, "image_mean": [0.5]}"#,
                "image_mean must have three channels, got 1",
            ),
        ] {
            let refusal = from(json).expect_err(json);
            assert!(refusal.contains(names), "{json}: {refusal}");
        }
    }

    #[test]
    fn the_padded_canvas_is_taken_from_the_pool_and_returned_to_it() {
        use crate::vision::execution::on_caller;
        static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&POOL, || {
            let processor = Phi3VisionProcessor::with_config(4);
            let rows = RgbImage::from_raw(672, 378, lcg_bytes(672 * 378 * 3, 7)).expect("672x378");
            let mut expected = RgbImage::from_pixel(672, 672, Rgb([255, 255, 255]));
            image::imageops::replace(&mut expected, &rows, 0, 147);
            let class = buffer_pool::allocation_capacity(expected.as_raw().len());
            for round in 0..2 {
                let (canvas, white) =
                    processor.padding_336(672, 378, |middle| middle.copy_from_slice(rows.as_raw()));
                assert!(canvas == expected, "round {round}: pixels differ");
                assert_eq!(
                    white,
                    Some(WhiteRows {
                        above: 147,
                        below: 147
                    })
                );
                assert_eq!(
                    POOL.held(),
                    0,
                    "round {round}: the canvas is out of the pool"
                );
                buffer_pool::recycle(canvas.into_raw());
                assert_eq!(
                    POOL.held(),
                    class,
                    "round {round}: the canvas is idle in the pool"
                );
            }
            for (width, height) in [(1920, 1080), (1080, 1920)] {
                let image = create_test_image(width, height, Rgb([90, 120, 150]));
                on_caller(|| processor.preprocess(&[&image])).expect("a photo");
                let held = POOL.held();
                assert!(
                    held > class,
                    "{width}x{height}: the request returned the canvas"
                );
                on_caller(|| processor.preprocess(&[&image])).expect("a photo again");
                assert_eq!(
                    POOL.held(),
                    held,
                    "{width}x{height}: a second request takes and returns the same buffers"
                );
            }
        });
    }

    #[test]
    fn hd_tensor_matches_the_table_bit_for_bit_across_all_bytes_and_tails() {
        let norms = [
            (CLIP_MEAN, CLIP_STD),
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([0.123456, 0.654321, 0.999999], [0.333333, 0.777777, 1e-20]),
        ];
        let all_bytes: Vec<u8> = (0..256_u32)
            .flat_map(|b| [b as u8, b.wrapping_add(85) as u8, b.wrapping_add(170) as u8])
            .collect();
        let full = DynamicImage::ImageRgb8(RgbImage::from_raw(16, 16, all_bytes).unwrap());

        for (mean, std) in norms {
            let processor = Phi3VisionProcessor::with_norm(4, mean, std);
            let actual = processor.hd_tensor(&full, None);
            let expected = transforms::to_tensor_by_table(&full, &processor.table);
            assert_eq!(actual.dim(), expected.dim(), "mean={mean:?}, std={std:?}");
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "all 256 bytes differed for mean={mean:?}, std={std:?}"
            );
        }

        let processor = Phi3VisionProcessor::with_config(4);
        for pixels in (1_usize..=33).chain([67]) {
            let img = DynamicImage::ImageRgb8(
                RgbImage::from_raw(pixels as u32, 1, lcg_bytes(pixels * 3, pixels as u32)).unwrap(),
            );
            let actual = processor.hd_tensor(&img, None);
            let expected = transforms::to_tensor_by_table(&img, &processor.table);
            assert_eq!(actual.dim(), expected.dim(), "tail width {pixels}");
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "tail width {pixels} differed"
            );
        }

        for (w, h, above, below) in [
            (17_usize, 7_usize, 2_usize, 3_usize),
            (336, 336, 70, 70),
            (672, 672, 147, 147),
            (672, 672, 83, 85),
        ] {
            let mut raw = vec![255_u8; w * h * 3];
            let mid_rows = h - above - below;
            let body = lcg_bytes(w * mid_rows * 3, (w + h + above) as u32);
            raw[above * w * 3..(h - below) * w * 3].copy_from_slice(&body);
            let img = DynamicImage::ImageRgb8(RgbImage::from_raw(w as u32, h as u32, raw).unwrap());
            let white = WhiteRows { above, below };
            let actual = processor.hd_tensor(&img, Some(white));
            let expected = transforms::to_tensor_by_table_under_white_rows(
                &img,
                &processor.table,
                processor.white,
                above,
                below,
            );
            assert_eq!(
                actual.dim(),
                expected.dim(),
                "white band {w}x{h} ({above}/{below})"
            );
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "white band {w}x{h} ({above}/{below}) differed"
            );
        }
    }

    #[test]
    fn hd_tensor_is_bit_identical_across_wires_formats_and_eight_threads() {
        use std::sync::Arc;

        let processor = Arc::new(Phi3VisionProcessor::with_config(4));
        let cases: Vec<DynamicImage> = vec![
            create_test_image(1, 1, Rgb([42, 128, 200])),
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(192, 108, lcg_bytes(192 * 108 * 3, 11)).unwrap(),
            ),
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(108, 192, lcg_bytes(108 * 192 * 3, 13)).unwrap(),
            ),
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(73, 51, |x, y| {
                image::Rgba([(x * 7) as u8, (y * 11) as u8, (x ^ y) as u8, 128])
            })),
            DynamicImage::ImageLuma8(image::GrayImage::from_fn(61, 47, |x, y| {
                image::Luma([((x * 5 + y * 9) % 256) as u8])
            })),
        ];

        for (idx, image) in cases.iter().enumerate() {
            let baseline = processor.preprocess(&[image]).unwrap();
            let baseline_f32: Vec<u32> = baseline
                .encoder_input
                .as_f32()
                .as_slice()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let wire0 = processor.preprocess_wire(&[image], dtype).unwrap().unwrap();
                let wire0_bytes = wire0.encoder_input.into_bytes_as(dtype).unwrap();
                let handles: Vec<_> = (0..8)
                    .map(|_| {
                        let proc = Arc::clone(&processor);
                        let img = image.clone();
                        let want_f32 = baseline_f32.clone();
                        let want_wire = wire0_bytes.clone();
                        std::thread::spawn(move || {
                            let p = proc.preprocess(&[&img]).unwrap();
                            let got_f32: Vec<u32> = p
                                .encoder_input
                                .as_f32()
                                .as_slice()
                                .unwrap()
                                .iter()
                                .map(|v| v.to_bits())
                                .collect();
                            assert_eq!(got_f32, want_f32);
                            let w = proc.preprocess_wire(&[&img], dtype).unwrap().unwrap();
                            assert_eq!(
                                w.encoder_input.into_bytes_as(dtype).unwrap(),
                                want_wire.as_slice()
                            );
                        })
                    })
                    .collect();
                for h in handles {
                    h.join().unwrap();
                }
            }
            assert!(
                processor
                    .preprocess_wire(&[image], EncoderDtype::Uint8)
                    .is_none(),
                "case {idx}: uint8 stays None"
            );
        }

        let big_proc = Phi3VisionProcessor::new();
        let big = DynamicImage::ImageRgb8(
            RgbImage::from_raw(500, 500, lcg_bytes(500 * 500 * 3, 29)).unwrap(),
        );
        let HdImage {
            canvas,
            white,
            tensor,
        } = big_proc.hd_transform(&big);
        let expected = match white {
            None => transforms::to_tensor_by_table(&canvas, &big_proc.table),
            Some(w) => transforms::to_tensor_by_table_under_white_rows(
                &canvas,
                &big_proc.table,
                big_proc.white,
                w.above,
                w.below,
            ),
        };
        assert_eq!(tensor.dim(), expected.dim(), "16-crop HD tensor");
        assert!(
            tensor
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "16-crop HD tensor must match table bit for bit"
        );
        buffer_pool::recycle_image(canvas);
    }

    #[test]
    fn every_color_type_and_size_matches_to_rgb8_on_all_entries() {
        let processor = Phi3VisionProcessor::with_norm(4, CLIP_MEAN, CLIP_STD);

        let l16_all = DynamicImage::ImageLuma16(image::ImageBuffer::from_fn(256, 256, |x, y| {
            image::Luma([((y << 8) | x) as u16])
        }));
        let l16_ref = DynamicImage::ImageRgb8(l16_all.to_rgb8());
        assert_eq!(
            processor.preprocess(&[&l16_all]).unwrap().encoder_input,
            processor.preprocess(&[&l16_ref]).unwrap().encoder_input,
            "ImageLuma16 65,536 values preprocess"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert_eq!(
                processor
                    .preprocess_wire(&[&l16_all], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap(),
                processor
                    .preprocess_wire(&[&l16_ref], dtype)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(dtype)
                    .unwrap(),
                "ImageLuma16 65,536 values wire {dtype}"
            );
        }

        let sizes = [
            (1u32, 1u32, (672u32, 672u32)),
            (16, 16, (672, 672)),
            (336, 336, (672, 672)),
            (400, 300, (672, 504)),
            (300, 400, (672, 504)),
            (600, 10, (1344, 22)),
            (10, 600, (1344, 22)),
            (672, 672, (672, 672)),
            (1200, 900, (672, 504)),
            (900, 1200, (672, 504)),
            (2000, 10, (1344, 6)),
            (10, 2000, (1344, 6)),
        ];
        for (w, h, want_target) in sizes {
            let (long, short) = if w < h { (h, w) } else { (w, h) };
            assert_eq!(
                processor.hd_target(long, short),
                want_target,
                "L8 {w}x{h} hd_target"
            );
            let l8 = DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(w, h, lcg_bytes(w as usize * h as usize, w ^ h))
                    .unwrap(),
            );
            let rgb_ref = DynamicImage::ImageRgb8(l8.to_rgb8());
            assert_eq!(
                processor.preprocess(&[&l8]).unwrap().encoder_input,
                processor.preprocess(&[&rgb_ref]).unwrap().encoder_input,
                "L8 {w}x{h} preprocess"
            );
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                assert_eq!(
                    processor
                        .preprocess_wire(&[&l8], dtype)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(dtype)
                        .unwrap(),
                    processor
                        .preprocess_wire(&[&rgb_ref], dtype)
                        .unwrap()
                        .unwrap()
                        .encoder_input
                        .into_bytes_as(dtype)
                        .unwrap(),
                    "L8 {w}x{h} wire {dtype}"
                );
            }
        }

        let (w, h) = (37u32, 53u32);
        let n = w as usize * h as usize;
        let variants = [
            (
                "LA8",
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(w, h, lcg_bytes(2 * n, 11)).unwrap(),
                ),
            ),
            (
                "LA16",
                DynamicImage::ImageLumaA16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    image::LumaA([(x * 997 + y * 31) as u16, (x * 571 + y * 193) as u16])
                })),
            ),
            (
                "RGB8",
                DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, lcg_bytes(3 * n, 13)).unwrap()),
            ),
            (
                "RGBA8",
                DynamicImage::ImageRgba8(
                    image::RgbaImage::from_raw(w, h, lcg_bytes(4 * n, 17)).unwrap(),
                ),
            ),
            (
                "RGB16",
                DynamicImage::ImageRgb16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    Rgb([
                        (x * 733 + y * 17) as u16,
                        (x * 419 + y * 257) as u16,
                        (x * 131 + y * 613) as u16,
                    ])
                })),
            ),
            (
                "RGBA16",
                DynamicImage::ImageRgba16(image::ImageBuffer::from_fn(w, h, |x, y| {
                    image::Rgba([
                        (x * 733 + y * 17) as u16,
                        (x * 419 + y * 257) as u16,
                        (x * 131 + y * 613) as u16,
                        (x * 89 + y * 991) as u16,
                    ])
                })),
            ),
        ];
        for (name, img) in &variants {
            let rgb_ref = DynamicImage::ImageRgb8(img.to_rgb8());
            assert_eq!(
                processor.preprocess(&[img]).unwrap().encoder_input,
                processor.preprocess(&[&rgb_ref]).unwrap().encoder_input,
                "{name} preprocess"
            );
            assert_eq!(
                processor
                    .preprocess_wire(&[img], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap(),
                processor
                    .preprocess_wire(&[&rgb_ref], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap(),
                "{name} wire bf16"
            );
        }

        let b0 = DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(120, 80, lcg_bytes(120 * 80, 1)).unwrap(),
        );
        let b1 = DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(80, 120, lcg_bytes(80 * 120, 2)).unwrap(),
        );
        let b2 = DynamicImage::ImageRgb8(
            RgbImage::from_raw(100, 100, lcg_bytes(100 * 100 * 3, 3)).unwrap(),
        );
        let r0 = DynamicImage::ImageRgb8(b0.to_rgb8());
        let r1 = DynamicImage::ImageRgb8(b1.to_rgb8());
        assert_eq!(
            processor
                .preprocess(&[&b0, &b1, &b2])
                .unwrap()
                .encoder_input,
            processor
                .preprocess(&[&r0, &r1, &b2])
                .unwrap()
                .encoder_input,
            "mixed batch preprocess"
        );
        assert_eq!(
            processor
                .preprocess_wire(&[&b0, &b1, &b2], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap(),
            processor
                .preprocess_wire(&[&r0, &r1, &b2], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap(),
            "mixed batch wire bf16"
        );
    }

    #[test]
    fn gray_luma_resize_and_transpose_match_to_rgb8_and_recycle_pool() {
        use crate::buffer_pool::BufferPool;

        let empty = image::GrayImage::new(0, 0);
        assert_eq!(transforms::transpose_luma(&empty).dimensions(), (0, 0));

        let mut raw = lcg_bytes(73 * 139, 41);
        raw.extend_from_slice(&[0xEE; 9]);
        let grey = image::GrayImage::from_raw(73, 139, raw).unwrap();
        let got = transforms::transpose_luma(&grey);
        let want = DynamicImage::ImageLuma8(grey)
            .fliph()
            .rotate270()
            .into_luma8();
        assert_eq!(got.dimensions(), want.dimensions());
        assert_eq!(got.as_raw(), want.as_raw());

        for ((iw, ih), (ow, oh)) in [((336, 336), (336, 336)), ((800, 600), (672, 504))] {
            let l8 = DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(iw, ih, lcg_bytes(iw as usize * ih as usize, iw))
                    .unwrap(),
            );
            let rgb = DynamicImage::ImageRgb8(l8.to_rgb8());
            let mut got = vec![0xA5u8; ow as usize * oh as usize * 3];
            let mut want = vec![0x5Au8; ow as usize * oh as usize * 3];
            transforms::resize_bilinear_pil_pooled_into(&l8, ow, oh, &mut got);
            transforms::resize_bilinear_pil_pooled_into(&rgb, ow, oh, &mut want);
            assert_eq!(got, want, "{iw}x{ih} -> {ow}x{oh}");
        }

        static MINE_RESIZE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE_RESIZE, || {
            let l8 = DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(1200, 756, lcg_bytes(1200 * 756, 5)).unwrap(),
            );
            let mut out = vec![0u8; 1008 * 756 * 3];
            transforms::resize_bilinear_pil_pooled_into(&l8, 1008, 756, &mut out);
            assert_eq!(
                MINE_RESIZE.held(),
                1 << 20,
                "single-channel L8 resize should recycle its 1 MiB pooled buffer (held={})",
                MINE_RESIZE.held()
            );
        });

        static MINE_PORTRAIT: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE_PORTRAIT, || {
            let portrait = DynamicImage::ImageLuma8(
                image::GrayImage::from_raw(900, 1200, lcg_bytes(900 * 1200, 9)).unwrap(),
            );
            let processor = Phi3VisionProcessor::with_norm(4, CLIP_MEAN, CLIP_STD);
            let mut wire = vec![0u8; (4 + 1) * 3 * 336 * 336 * 2];
            processor.write_single_image(&portrait, EncoderDtype::BFloat16, None, &mut wire);
            assert!(
                MINE_PORTRAIT.held() >= 4 << 20,
                "portrait L8 transpose (2 MiB) + canvas (2 MiB) should recycle (held={})",
                MINE_PORTRAIT.held()
            );
        });
    }

    #[test]
    fn float16_wire_selects_fast_write_floats_road_when_f16c_active() {
        let processor = Phi3VisionProcessor::new();
        let expect_fast = f16c_kernel_runs();
        assert_eq!(
            processor.tile_writer_for(EncoderDtype::Float16).is_none(),
            expect_fast,
            "Float16 must take write_floats iff AVX2+F16C runtime kernel is active"
        );
        assert!(processor.tile_writer_for(EncoderDtype::BFloat16).is_none());
        assert!(processor.tile_writer_for(EncoderDtype::Float32).is_none());
        let img = create_test_image(16, 16, Rgb([1, 2, 3]));
        assert!(processor
            .preprocess_wire(&[&img], EncoderDtype::Uint8)
            .is_none());

        let p1 = Phi3VisionProcessor::with_config(1);
        let sq = create_test_image(TILE_SIZE, TILE_SIZE, Rgb([10, 20, 30]));
        let before = crate::encoder_inputs::f16c_kernel_values();
        p1.preprocess_wire(&[&sq], EncoderDtype::Float16)
            .unwrap()
            .unwrap();
        let processed = crate::encoder_inputs::f16c_kernel_values() - before;
        let crop_elems = 3 * (TILE_SIZE as usize) * (TILE_SIZE as usize);
        let want_processed = if expect_fast { 2 * crop_elems } else { 0 };
        assert_eq!(
            processed, want_processed,
            "Float16 1x1 wire must convert global + tile crops through F16C iff active"
        );
    }

    #[test]
    fn bfloat16_wire_routes_unpadded_and_banded_tiles_through_hoisted_bf16_road() {
        let active = crate::encoder_inputs::bf16_avx2_runs();
        let tile = TILE_SIZE as usize;
        let crop_elems = 3 * tile * tile;

        let p1 = Phi3VisionProcessor::with_config(1);
        let sq = create_test_image(TILE_SIZE, TILE_SIZE, Rgb([10, 20, 30]));
        let s0 = crate::encoder_inputs::bf16_strided_calls();
        let w0 = crate::encoder_inputs::bf16_words_calls();
        let (c0, v0) = crate::encoder_inputs::bf16_avx2_stats();
        let wire_sq = p1
            .preprocess_wire(&[&sq], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        let s1 = crate::encoder_inputs::bf16_strided_calls();
        let w1 = crate::encoder_inputs::bf16_words_calls();
        let (c1, v1) = crate::encoder_inputs::bf16_avx2_stats();
        assert_eq!(
            s1 - s0,
            3,
            "unpadded 1x1 image enters strided writer once per plane"
        );
        assert_eq!(
            w1 - w0,
            1,
            "unpadded 1x1 image enters write_bf16_words only for the global crop"
        );
        assert_eq!(
            c1 - c0,
            if active { 1 + 3 * tile } else { 0 },
            "unpadded 1x1 AVX2 call count"
        );
        assert_eq!(
            v1 - v0,
            if active { 2 * crop_elems } else { 0 },
            "unpadded 1x1 AVX2 value count"
        );
        let ref_sq = p1
            .preprocess(&[&sq])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert_eq!(
            wire_sq
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap(),
            ref_sq,
            "unpadded bfloat16 wire mismatch"
        );

        let p2 = Phi3VisionProcessor::with_config(2);
        let wide = create_test_image(TILE_SIZE * 2, 250, Rgb([40, 50, 60]));
        let hd = p2.hd_transform(&wide);
        let white = hd.white.expect("wide fixture must take white-banded road");
        let (hd_w, hd_h) = hd.canvas.dimensions();
        let image_rows = hd_h as usize - white.above - white.below;
        let tiles = ((hd_w as usize / tile) * (hd_h as usize / tile)).min(2);
        let s0 = crate::encoder_inputs::bf16_strided_calls();
        let w0 = crate::encoder_inputs::bf16_words_calls();
        let (c0, v0) = crate::encoder_inputs::bf16_avx2_stats();
        let wire_wide = p2
            .preprocess_wire(&[&wide], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap();
        let s1 = crate::encoder_inputs::bf16_strided_calls();
        let w1 = crate::encoder_inputs::bf16_words_calls();
        let (c1, v1) = crate::encoder_inputs::bf16_avx2_stats();
        assert_eq!(
            s1 - s0,
            3 * tiles,
            "white-banded image enters strided writer once per tile plane"
        );
        assert_eq!(
            w1 - w0,
            1,
            "white-banded image enters write_bf16_words only for the global crop"
        );
        assert_eq!(
            c1 - c0,
            if active {
                1 + 3 * tiles * image_rows
            } else {
                0
            },
            "white-banded AVX2 call count"
        );
        assert_eq!(
            v1 - v0,
            if active {
                crop_elems + 3 * tiles * image_rows * tile
            } else {
                0
            },
            "white-banded AVX2 value count"
        );
        let ref_wide = p2
            .preprocess(&[&wide])
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();
        assert_eq!(
            wire_wide
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap(),
            ref_wide,
            "white-banded bfloat16 wire mismatch"
        );
    }

    #[test]
    fn unpadded_float32_and_float16_multi_tile_rows_match_two_pass_tensor() {
        use crate::test_support::lcg_rgb_image;

        let p4 = Phi3VisionProcessor::with_config(4);
        let grid = lcg_rgb_image(TILE_SIZE * 2, TILE_SIZE * 2, 19);
        assert!(
            p4.hd_transform(&grid).white.is_none(),
            "2x2 grid fixture must take the unpadded tile walk"
        );
        for dtype in [EncoderDtype::Float32, EncoderDtype::Float16] {
            // `None` keeps float16 off the table writer `preprocess_wire` picks without F16C.
            let wire = p4
                .preprocess_into_wire(&[&grid], dtype, None)
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let reference = p4
                .preprocess(&[&grid])
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            assert_eq!(
                wire, reference,
                "unpadded 2x2 tile walk mismatch on {dtype:?}"
            );
        }
    }

    #[test]
    fn float16_wire_matches_table_road_across_every_level_config_grid_and_dirty_buffer() {
        use crate::{buffer_pool::BufferPool, test_support::lcg_rgb_image};

        let configs = [
            ("clip", CLIP_MEAN, CLIP_STD),
            ("half", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ("imagenet", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ("asym", [0.1, 0.5, 0.9], [0.15, 0.35, 0.75]),
        ];
        let all_rgb: [[u8; 3]; 256] = std::array::from_fn(|v| [v as u8; 3]);
        for (name, mean, std) in configs {
            let processor = Phi3VisionProcessor::with_norm(4, mean, std);
            let table_writer =
                WireWriter::of_table(&processor.table, EncoderDtype::Float16).unwrap();
            for ch in 0..3 {
                let mut from_table = vec![0xA5u8; 256 * 2];
                table_writer.write_channel(&mut from_table, &all_rgb, ch);
                let mut from_floats = vec![0x5Au8; 256 * 2];
                write_floats(
                    &mut from_floats,
                    &processor.table[ch],
                    EncoderDtype::Float16,
                );
                assert_eq!(from_floats, from_table, "{name} ch={ch} 256 levels");

                let mut w_table = [0xA5u8; 16 * 2];
                table_writer.write_channel(&mut w_table, &[[255u8; 3]; 16], ch);
                let mut w_float = [0x5Au8; 16 * 2];
                let before = crate::encoder_inputs::f16c_kernel_values();
                write_floats(
                    &mut w_float,
                    &[processor.white[ch]; 16],
                    EncoderDtype::Float16,
                );
                let w_done = crate::encoder_inputs::f16c_kernel_values() - before;
                assert_eq!(w_done, if f16c_kernel_runs() { 16 } else { 0 });
                assert_eq!(w_float, w_table, "{name} ch={ch} white pad run");
            }
            let img = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 17, |x, y| {
                let v = (x as u8).wrapping_add((y * 13) as u8);
                Rgb([v, v.wrapping_mul(3), v ^ 0x5A])
            }));
            let want = processor
                .preprocess(&[&img])
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            let got_float = processor
                .preprocess_into_wire(&[&img], EncoderDtype::Float16, None)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            let got_table = processor
                .preprocess_into_wire(&[&img], EncoderDtype::Float16, Some(&table_writer))
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16);
            assert_eq!(got_float, want, "{name} float road vs preprocess");
            assert_eq!(got_float, got_table, "{name} float road vs table road");
        }

        let tile = TILE_SIZE as usize;
        for n in 1..=4usize {
            let p = Phi3VisionProcessor::with_config(n * n);
            let tw = WireWriter::of_table(&p.table, EncoderDtype::Float16).unwrap();
            let sq = lcg_rgb_image(TILE_SIZE, TILE_SIZE, 10 + n as u32);
            let slot_bytes = (p.num_crops + 1) * 3 * tile * tile * 2;
            let mut slot_float = vec![0xA5u8; slot_bytes];
            let mut slot_table = vec![0x5Au8; slot_bytes];
            let ((h, w), _) =
                p.write_single_image(&sq, EncoderDtype::Float16, None, &mut slot_float);
            assert_eq!((w / tile, h / tile), (n, n), "square {n}x{n} grid");
            p.write_single_image(&sq, EncoderDtype::Float16, Some(&tw), &mut slot_table);
            assert_eq!(slot_float, slot_table, "dirty slot square {n}x{n}");
        }

        let processor = Phi3VisionProcessor::new();
        let table_writer = WireWriter::of_table(&processor.table, EncoderDtype::Float16).unwrap();
        let imgs = [
            (lcg_rgb_image(336, 336, 1), (4usize, 4usize)),
            (lcg_rgb_image(336, 200, 2), (5, 3)),
            (lcg_rgb_image(200, 336, 3), (3, 5)),
            (lcg_rgb_image(1344, 1344, 4), (4, 4)),
            (lcg_rgb_image(1000, 60, 5), (16, 1)),
        ];
        for (img, want_grid) in &imgs {
            let slot_bytes = (processor.num_crops + 1) * 3 * tile * tile * 2;
            let mut slot_float = vec![0xA5u8; slot_bytes];
            let mut slot_table = vec![0x5Au8; slot_bytes];
            let ((h, w), _) =
                processor.write_single_image(img, EncoderDtype::Float16, None, &mut slot_float);
            assert_eq!(
                (w / tile, h / tile),
                *want_grid,
                "16-crop grid {:?}",
                img.dimensions()
            );
            processor.write_single_image(
                img,
                EncoderDtype::Float16,
                Some(&table_writer),
                &mut slot_table,
            );
            assert_eq!(slot_float, slot_table, "dirty slot {:?}", img.dimensions());
        }
        static DIRTY_POOL: BufferPool = BufferPool::new();
        let mixed: Vec<&DynamicImage> = imgs[..3].iter().map(|(img, _)| img).collect();
        let want_batch = processor
            .preprocess(&mixed)
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float16);
        let got_batch = buffer_pool::with_pool(&DIRTY_POOL, || {
            let dirty = vec![0xA5u8; buffer_pool::allocation_capacity(want_batch.len())];
            DIRTY_POOL.recycle(dirty);
            processor
                .preprocess_wire(&mixed, EncoderDtype::Float16)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float16)
        });
        assert_eq!(got_batch, want_batch, "dirty pool mixed batch");
    }
}
