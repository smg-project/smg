//! Phi3-Vision image processor.
//!
//! This module implements the Phi3-Vision image preprocessing pipeline with
//! Dynamic High Definition (HD) transform, which tiles images into 336x336 crops.
//!
//! # Processing Pipeline
//!
//! 1. **HD Transform**: Resize (Pillow's bilinear, what torchvision's
//!    `resize` runs on a PIL image) and pad image to multiples of 336
//! 2. **Normalize**: `ToTensor` then CLIP `Normalize`, in torchvision's steps
//! 3. **Create Global Image**: torch's bicubic interpolation (no
//!    antialiasing) to 336x336
//! 4. **Tile**: Reshape into (num_tiles, 3, 336, 336)
//! 5. **Concatenate**: [global_image, tiles...]
//! 6. **Pad**: Zero-pad to (num_crops+1, 3, 336, 336)
//!
//! # Key Features
//!
//! - Dynamic resolution via HD transform
//! - Default num_crops: 16
//! - CLIP normalization: mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
//! - Token count formula: `((h//336)*(w//336)+1)*144 + 1 + (h//336+1)*12`

use std::{borrow::Cow, ops::Range};

use image::{DynamicImage, GenericImageView, RgbImage};
use ndarray::{Array3, IxDyn};

use crate::{
    buffer_pool,
    encoder_inputs::{write_floats, EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::WireWriter,
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        scratch,
        transforms::{self, TransformError},
    },
};

/// CLIP normalization mean values.
pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

/// CLIP normalization std values.
pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Default number of crops for HD transform.
pub(crate) const DEFAULT_NUM_CROPS: usize = 16;

/// Tile size used in Phi3-Vision (336x336).
pub(crate) const TILE_SIZE: u32 = 336;

/// Phi3-Vision image processor.
///
/// Implements Dynamic HD transform with tile-based processing.
#[derive(Debug, Clone)]
pub struct Phi3VisionProcessor {
    /// Maximum number of HD crops (not including global).
    num_crops: usize,
    /// Normalization mean.
    mean: [f64; 3],
    /// Normalization std.
    std: [f64; 3],
    /// Every byte through `ToTensor` then `Normalize(mean, std)`, per
    /// channel: the values of both paths, built once when the processor is
    /// made.
    table: [[f32; 256]; 3],
    /// The table's value for 255 in each channel: the float of every byte
    /// of the white rows `padding_336` gives a canvas, which are written as
    /// a fill of it.
    white: [f32; 3],
}

/// The white rows `padding_336` gave a canvas above and below the image's
/// rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhiteRows {
    above: usize,
    below: usize,
}

/// An image after [`Phi3VisionProcessor::hd_transform`]: the canvas, the
/// white rows it holds as rows, and its floats from
/// [`Phi3VisionProcessor::hd_tensor`].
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
    /// Create a new Phi3-Vision processor with default settings.
    pub(crate) fn new() -> Self {
        Self::with_norm(DEFAULT_NUM_CROPS, CLIP_MEAN, CLIP_STD)
    }

    /// Create a processor with custom settings.
    #[cfg(test)]
    fn with_config(num_crops: usize) -> Self {
        Self::with_norm(num_crops, CLIP_MEAN, CLIP_STD)
    }

    /// Create a processor from preprocessor config.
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

    /// [`Self::from_preprocessor_config`] for a config nobody has checked,
    /// as the registry's: refuses an `image_mean` or `image_std` of fewer
    /// than three channels before either is read, then what
    /// [`Self::validate`] refuses.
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

    /// A processor of `num_crops` crops normalized by `mean` and `std`,
    /// its table built from them.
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

    /// Refuse a crop count of zero, which leaves every image without a
    /// tile; one whose sizes do not fit: an HD width (`num_crops * 336`)
    /// past `u32`, or one image's `float32` crops past `usize`; and a mean
    /// and std whose table holds a value that is not finite (a std of zero
    /// or too near it, a mean past `f32`).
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

    /// The shape of a batch of `images` images: `[images, num_crops + 1, 3,
    /// 336, 336]`. A crop count that cannot have one added stays `usize::MAX`,
    /// whose batch [`batch_len`] refuses.
    fn batch_shape(&self, images: usize) -> [usize; 5] {
        let tile = TILE_SIZE as usize;
        [images, self.num_crops.saturating_add(1), 3, tile, tile]
    }

    /// The HD transform's target size for an image of `width` x `height`
    /// in landscape orientation (the transform turns a portrait image on its
    /// side first): the scale is the largest whose tiles fit the crop budget,
    /// the width `scale * 336`, the height that width over the aspect ratio.
    /// Both sides must have a pixel: the scale loop does not end on a zero
    /// side (`hd_target_or_refuse` refuses one before calling this).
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

    /// The HD transform's target for an image as given (either orientation),
    /// refused when it has no pixel on its shorter side (a landscape image's
    /// height, a portrait image's width): an image whose longer side is more
    /// than `num_crops * 336` times its shorter side scales to a target with
    /// a zero side, on which the reference's resize raises rather than
    /// producing a pad-only tile. An image with no pixel on a side to begin
    /// with is refused before the target is computed: the scale loop divides
    /// by the shorter side and would not end on it.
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
            // The target in the image's own orientation: a portrait image
            // loses its width, not its height.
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

    /// The HD transform's output size for an image as given, in the image's
    /// own orientation, from the target alone: the target's height padded up
    /// to whole tiles (`padding_336`; the width is whole tiles already), the
    /// sides swapped back for a portrait image, which the transform turns on
    /// its side and back. The token count needs only this size, not the
    /// transformed image.
    fn hd_output_size(&self, width: u32, height: u32) -> Result<(u32, u32), TransformError> {
        let (target_w, target_h) = self.hd_target_or_refuse(width, height)?;
        let padded_h = target_h.div_ceil(TILE_SIZE) * TILE_SIZE;
        Ok(if width < height {
            (padded_h, target_w)
        } else {
            (target_w, padded_h)
        })
    }

    /// HD transform: resize and pad image to multiples of 336.
    ///
    /// Algorithm:
    /// 1. If width < height, transpose (flip over main diagonal)
    /// 2. Calculate scale: while scale * ceil(scale/ratio) <= hd_num: scale++
    /// 3. Resize to new_w = scale * 336, new_h = new_w / ratio
    /// 4. Pad height to multiple of 336 (centered, white padding)
    /// 5. If transposed, transpose back
    ///
    /// With the canvas, the white rows the padding gave it, where it has any
    /// as rows (none for an image already whole tiles high, and none for a
    /// transposed one, whose band the transpose back turns into columns),
    /// and its floats from [`Self::hd_tensor`], which both paths read: no
    /// caller takes a canvas without them.
    fn hd_transform(&self, image: &DynamicImage) -> HdImage {
        let (width, height) = image.dimensions();

        let transposed = width < height;
        // The transposed copy of a portrait image lives in this block only:
        // it is read by the resize and freed before the canvas is turned back
        // and its floats are made.
        let (padded, white) = {
            let img = if transposed {
                // Transpose (PIL's Image.TRANSPOSE): the pixel at (x, y) goes
                // to (y, x). RGB8 and L8 transpose in one blocked pass; any
                // other layout goes through flip + quarter turn.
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

            // The reference resizes the PIL image through torchvision's
            // `resize` at its default interpolation, which is
            // `PIL.Image.resize(BILINEAR)`: Pillow's triangle filter widened
            // by the downscale factor, in its fixed point, two passes. Its
            // rows are written straight into the canvas padded to whole tiles
            // high.
            let padded = self.padding_336(new_w, new_h, |rows| {
                transforms::resize_bilinear_pil_pooled_into(&img, new_w, new_h, rows);
            });
            if let Cow::Owned(DynamicImage::ImageLuma8(grey)) = img {
                buffer_pool::recycle(grey.into_raw());
            }
            padded
        };

        // Transpose back if needed (transpose is self-inverse). The image has
        // then been read for the last time and its canvas is offered back to
        // the pool it came from.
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

    /// An image of `width` x `height` padded to whole tiles high (centered,
    /// white padding), its rows written by `write_rows` straight into the
    /// middle of the canvas; an image already whole tiles high is the canvas
    /// whole. `write_rows` must write every byte of the slice it is given
    /// (`width * height * 3` bytes): the canvas is not cleared, and a pooled
    /// one holds the bytes of an earlier request. The canvas is a buffer from
    /// the pool's `take` (a plain allocation outside the pooled range), which
    /// its last reader offers back to the pool: `process_single_image`, or the
    /// transpose back. With it, the white rows above and below the image's,
    /// `None` when there are none.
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

        // The canvas is a buffer of the pool, so its bytes are a previous
        // request's and every one of them is written here: the image's rows
        // are one block in its middle (the two have one width), and the band
        // above them and the band below are white.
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

    /// The HD image's normalized floats: the white rows `padding_336` gave it
    /// (`white`) as a fill of the table's value for 255, and the image rows
    /// converted to `f32` via `(byte / 255.0 - mean) / std` (AVX2 on x86-64,
    /// the kept table elsewhere).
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

    /// Create global image by bicubic interpolation to 336x336.
    ///
    /// The reference interpolates the normalized tensor with
    /// `torch.nn.functional.interpolate(mode='bicubic')`: no antialiasing,
    /// `align_corners=False`, the `a = -0.75` cubic; `resize_bicubic_torch_f32`
    /// is that kernel bit for bit.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    fn create_global_image(&self, tensor: &Array3<f32>) -> Array3<f32> {
        transforms::resize_bicubic_torch_f32(tensor, TILE_SIZE as usize, TILE_SIZE as usize)
    }

    /// Calculate number of image tokens for given HD size.
    ///
    /// Formula: `((h//336)*(w//336)+1)*144 + 1 + (h//336+1)*12`
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    pub fn calculate_num_tokens(&self, h: usize, w: usize) -> usize {
        let grid_h = h / TILE_SIZE as usize;
        let grid_w = w / TILE_SIZE as usize;

        // ((h//336)*(w//336)+1)*144 + 1 + (h//336+1)*12
        (grid_h * grid_w + 1) * 144 + 1 + (grid_h + 1) * 12
    }

    /// Process a single image through the full pipeline and append its
    /// `[num_crops + 1, 3, 336, 336]` values (`slot_len` of them) to
    /// `values`: the global image, the HD image's tiles in row-major order,
    /// zeros for the crops the image does not fill.
    fn process_single_image(
        &self,
        image: &DynamicImage,
        slot_len: usize,
        values: &mut Vec<f32>,
    ) -> ((usize, usize), usize) {
        // 1. Keep RGB8 and L8 borrowed (L8 skips `to_rgb8()`: it spreads at
        //    identity, spreads then resizes three channels on upscale, and
        //    resamples one channel on downscale); convert any other layout.
        let image = match image {
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageLuma8(_) => Cow::Borrowed(image),
            other => Cow::Owned(DynamicImage::ImageRgb8(other.to_rgb8())),
        };

        // 2. HD transform, and 3. to tensor [0, 1] and normalize, in
        //    torchvision's steps (the reference composes `ToTensor` and
        //    `Normalize`: three roundings)
        let HdImage {
            canvas: hd_image,
            tensor,
            ..
        } = self.hd_transform(&image);
        let (hd_w, hd_h) = hd_image.dimensions();
        // The HD image has been read for the last time: its buffer is offered
        // to the pool, which keeps a padding's canvas for the next request
        // (`padding_336` says what the buffer of an unpadded image is).
        buffer_pool::recycle_image(hd_image);

        // 4. The global image (336x336) comes first
        let tile = TILE_SIZE as usize;
        let end = values.len() + slot_len;
        let (global, _) = self.create_global_image(&tensor).into_raw_vec_and_offset();
        values.extend_from_slice(&global);

        // 5. The HD image's tiles, row-major, as far as the crops go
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

        // 6. Zeros for the crops the image does not fill
        values.resize(end, 0.0);

        // Calculate token count
        let num_tokens = self.calculate_num_tokens(h, w);

        // The returned size is the HD-transformed image size.
        ((h, w), num_tokens)
    }
}

impl Phi3VisionProcessor {
    /// `(byte - 255 * mean) / (255 * std)` in `f32`, the fused order, in the
    /// form a wire carries: the nearest a `PixelNorm` comes to the three
    /// roundings of `ToTensor` then `Normalize` whose values the wire holds.
    fn norm(&self) -> PixelNorm {
        let tile = TILE_SIZE as usize;
        PixelNorm {
            scale: 1.0,
            offset: self.mean.map(|mean| mean as f32 * 255.0),
            divisor: self.std.map(|std| std as f32 * 255.0),
            channel_block: tile * tile,
        }
    }

    /// [`Self::process_single_image`] written once through `writer` into
    /// `slot`, the image's `[num_crops + 1, 3, 336, 336]` words: the global
    /// image's floats, the HD image's tiles in tile order (from its floats,
    /// or from its bytes through `writer` where one is given), zero words for
    /// the crops the image does not fill.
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

        // The global image is interpolated from the normalized floats, which
        // no byte table gives: its 336x336 floats are written as words.
        let (global, _) = self.create_global_image(&tensor).into_raw_vec_and_offset();
        let (global_slot, rest) = slot.split_at_mut(crop_bytes);
        write_floats(global_slot, &global, dtype);
        scratch::give_f32(global);

        // The HD image's tiles, row-major, as far as the crops go.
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
            // No white rows: the plain walk, apart from the banded one above
            // on purpose. Called with every row as an image row, that one
            // writes these bytes through a clamp of each tile's rows and six
            // empty fills a tile, two for each channel plane; a canvas with
            // no band takes neither here.
            let run_bytes = tile * dtype.element_size();
            let mut runs = tile_slot.chunks_exact_mut(run_bytes);
            for index in 0..tiles {
                let (grid_y, grid_x) = (index / columns, index % columns);
                for plane in planes.chunks_exact(h * w) {
                    for row in plane.chunks_exact(w).skip(grid_y * tile).take(tile) {
                        if let Some(run) = runs.next() {
                            write_floats(run, &row[grid_x * tile..(grid_x + 1) * tile], dtype);
                        }
                    }
                }
            }
        }
        scratch::give_f32(planes);
        buffer_pool::recycle_image(hd_image);

        // Zero words for the crops the image does not fill.
        unfilled.fill(0);
        ((h, w), self.calculate_num_tokens(h, w))
    }

    /// Returns the tile table writer for `dtype`, or `None` when tiles go
    /// through [`write_floats`] (`bfloat16`, `float32`, or `float16` with
    /// runtime AVX2+F16C).
    fn tile_writer_for(&self, dtype: EncoderDtype) -> Option<WireWriter> {
        match dtype {
            EncoderDtype::Float16 if !has_fast_f16_write_floats() => {
                WireWriter::of_table(&self.table, dtype)
            }
            _ => None,
        }
    }

    /// [`VisionPreProcessor::preprocess`] written once in `dtype` through
    /// `writer`.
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

/// The tiles of an HD image (`width` pixels of interleaved RGB bytes a row,
/// `columns` tiles a row) written row-major through `writer`'s tables, each
/// tile's three channel planes in turn, until `tile_slot` is full.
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

/// The tiles of an HD image's floats (`planes`, three planes of `width`
/// floats a row, `columns` tiles a row) written row-major in `dtype` into
/// `tile_slot`, as many as it holds, each tile's three channel planes in
/// turn: the rows of `image_rows` from the floats, the white rows outside
/// them as a fill of the word of `white[c]`, the value every float of
/// theirs holds.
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
    // `preprocess_wire` returns `None` for the uint8 wire before it calls
    // this, so `dtype` is a float dtype here and `words` holds that dtype's
    // word of each channel's white value: in each tile, the rows above the
    // image's and below them are a fill of it, and the image's own rows are
    // its floats written as words one run at a time, as `write_floats`
    // writes any float run.
    debug_assert!(
        !matches!(dtype, EncoderDtype::Uint8),
        "the uint8 wire has no float tiles"
    );
    for (index, crop) in tile_slot.chunks_exact_mut(3 * tile * run_bytes).enumerate() {
        let (grid_y, grid_x) = (index / columns, index % columns);
        let rows = grid_y * tile..(grid_y + 1) * tile;
        // The tile's rows above the image's, among them, and below them.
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
            for (y, run) in (first..last).zip(among.chunks_exact_mut(run_bytes)) {
                let start = y * width + grid_x * tile;
                write_floats(run, &plane[start..start + tile], dtype);
            }
            fill_words(below, *word, dtype);
        }
    }
}

/// `dst` filled with `dtype`'s word of one value, again and again: the
/// first `dtype.element_size()` bytes of `word`, as [`write_floats`] writes
/// that value into them.
fn fill_words(dst: &mut [u8], word: [u8; 4], dtype: EncoderDtype) {
    let [a, b, c, d] = word;
    match dtype {
        EncoderDtype::Uint8 => dst.fill(a), // not reached: see the caller's assertion
        EncoderDtype::BFloat16 | EncoderDtype::Float16 => dst.as_chunks_mut::<2>().0.fill([a, b]),
        EncoderDtype::Float32 => dst.as_chunks_mut::<4>().0.fill([a, b, c, d]),
    }
}

/// Whether [`write_floats`] runs its runtime AVX2+F16C `float16` kernel here.
fn has_fast_f16_write_floats() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "f16c"))
    )))]
    {
        false
    }
}

/// The length of a batch buffer of `shape`'s elements, `element_size` units
/// each: the float tensor in elements (`1`), the wire in bytes. The reserve's
/// refusal when `usize` cannot count it: a wrapped length would reserve less
/// than the crops written.
fn batch_len(shape: &[usize; 5], element_size: usize) -> Result<usize, TransformError> {
    shape
        .iter()
        .try_fold(element_size, |n, &d| n.checked_mul(d))
        .ok_or_else(|| reserve_refused(format!("{shape:?} overflows usize")))
}

/// The refusal of a batch buffer that cannot be reserved, for `reason`.
fn reserve_refused(reason: impl std::fmt::Display) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve Phi-3 patch output: {reason}"))
}

/// A Phi3-Vision batch's outputs around its encoder input: every image's
/// HD size (`(width, height)`) and token count, and the `image_sizes`
/// (`[batch, 2]`, height then width) and `num_img_tokens` the model reads.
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

        // The batch [B, num_crops+1, 3, 336, 336], written once per image.
        // Pooled: it is the encoder input's storage, which returns to the
        // pool when the input is written out.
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

        // Phi3-Vision expects [B, num_crops+1, C, H, W]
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

    /// The batch written once in `dtype`, the tiles straight in tile order:
    /// every word is the float path's value narrowed, or its four bytes in
    /// `float32`, and no batch of floats is made. `None` for `uint8` (the
    /// processor emits floats).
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
        // Phi3-Vision has dynamic size based on HD transform
        None
    }
}

/// AVX2 planar deinterleave and torchvision `ToTensor` + `Normalize`
/// (`(byte / 255.0 - mean) / std`) for the HD canvas. Every arithmetic step
/// rounds in IEEE-754 `f32`, producing the exact bits of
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
        let nthreads = transforms::par_threads(pixels * 3 * 4, pixels);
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

    /// The HD resize writes its rows into the canvas, a buffer of the pool,
    /// which hands back the bytes of a previous request (and fills a fresh one
    /// with the sentinel in a debug build): every byte is written, so an image
    /// resized into a buffer filled with the sentinel equals the one the
    /// unpooled resize writes on zeroed buffers.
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

    /// The HD resize of an image that needs padding writes its rows straight
    /// into the padded canvas: the canvas is the one image buffer the
    /// transform takes from the pool, not a second one beside the resized
    /// rows.
    #[test]
    fn the_hd_resize_writes_its_rows_into_the_padded_canvas() {
        use crate::{
            buffer_pool::{allocation_capacity, with_pool, BufferPool},
            vision::execution::on_caller,
        };
        let processor = Phi3VisionProcessor::with_config(4);
        // 1344x1200 resizes to a width of 672 and pads to 672x672: the resized
        // rows and the canvas fall in one class of the pool, which holds one
        // buffer of it.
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

        // Should be multiple of 336
        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);

        // Should respect num_crops limit
        let num_tiles = (h / 336) * (w / 336);
        assert!(num_tiles <= processor.num_crops as u32);
    }

    #[test]
    fn test_hd_transform_tall() {
        let processor = Phi3VisionProcessor::new();
        let image = create_test_image(400, 600, Rgb([100, 100, 100]));

        let hd_image = processor.hd_transform(&image).canvas;
        let (w, h) = hd_image.dimensions();

        // Should be multiple of 336
        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);
    }

    #[test]
    fn test_hd_transform_wide() {
        let processor = Phi3VisionProcessor::new();
        let image = create_test_image(600, 400, Rgb([150, 150, 150]));

        let hd_image = processor.hd_transform(&image).canvas;
        let (w, h) = hd_image.dimensions();

        // Should be multiple of 336
        assert_eq!(h % 336, 0);
        assert_eq!(w % 336, 0);
    }

    #[test]
    fn test_calculate_num_tokens() {
        let processor = Phi3VisionProcessor::new();

        // 1344x1344 -> 4x4 grid -> (16+1)*144 + 1 + (4+1)*12 = 2448 + 1 + 60 = 2509
        let tokens = processor.calculate_num_tokens(1344, 1344);
        assert_eq!(tokens, 2509);

        // 1008x1344 -> 3x4 grid -> (12+1)*144 + 1 + (3+1)*12 = 1872 + 1 + 48 = 1921
        let tokens = processor.calculate_num_tokens(1008, 1344);
        assert_eq!(tokens, 1921);

        // 1344x1008 -> 4x3 grid -> (12+1)*144 + 1 + (4+1)*12 = 1872 + 1 + 60 = 1933
        let tokens = processor.calculate_num_tokens(1344, 1008);
        assert_eq!(tokens, 1933);
    }

    #[test]
    fn test_phi3_vision_preprocess() {
        let processor = Phi3VisionProcessor::new();

        let image = create_test_image(504, 504, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);

        // Check output shape is [1, num_crops+1, 3, 336, 336]
        let shape = result.encoder_input.shape();
        assert_eq!(shape.len(), 5);
        assert_eq!(shape[0], 1); // batch
        assert_eq!(shape[1], 17); // num_crops + 1
        assert_eq!(shape[2], 3); // channels
        assert_eq!(shape[3], 336); // height
        assert_eq!(shape[4], 336); // width

        // Check model-specific outputs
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

    /// A batch is its images' own outputs in turn, and the crops an image
    /// does not fill are zeros: an image's slot starts where the slot before
    /// it ends, whatever that image filled.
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
        // Two of the three leave crops unfilled; the tall one fills them all.
        assert_eq!(filled_crops, [13, 17, 16]);

        let batch = processor
            .preprocess(&images.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(batch.encoder_input.as_f32().as_slice().unwrap(), joined);
    }

    /// Writes `batch` once through `preprocess_wire` and twice through
    /// `preprocess` and the write, in every float dtype, and holds the two to
    /// the same bytes and the same outputs around them.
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

    /// The one-pass wire against the float path written out, byte for byte,
    /// in `bfloat16`, `float16` and `float32`: odd sizes, a wide and a tall
    /// (transposed) image, one that fills every crop, one whose sides are
    /// whole tiles, a gray and a translucent image, a batch whose images fill
    /// different crop counts (the zero crops), fewer crops, and the config's
    /// own mean and std.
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

    /// The canvas reports the white rows it was padded with: none for an
    /// image whole tiles high, one row below an image a row short of a tile,
    /// all but one row around an image one row high; and none for a tall
    /// image, whose white band the transpose back turns into columns.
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

    /// The fill of the white rows gives the floats the table walk gives, bit
    /// for bit, and the words that writing the walked floats gives, under
    /// the normalizations here: the checkpoint's, a config's own, means and
    /// stds at their extremes, and five whose `table[c][255]` is `-0.0` or
    /// subnormal, which `validate` accepts, or NaN or an infinity of each
    /// sign, which it refuses and `from_preprocessor_config` does not. The
    /// kept value is the table's own for 255; a 256x336 canvas whose image
    /// rows hold every byte value in every channel reads the same both ways
    /// with white rows above and below of 0 and 0, 0 and 1, 1 and 0, 1 and
    /// 1, 147 and 147, 168 and 167, 167 and 168, 0 and 335, and 335 and 0
    /// (every band height is
    /// [`every_band_height_filled_is_the_table_walked`]'s), and so does
    /// every canvas the HD rule gives the images here. The wire
    /// of a 16:9 and a 4:3 image in each float dtype is the float path's
    /// floats written out.
    #[test]
    fn the_white_rows_filled_read_and_write_as_the_table_walked() {
        use crate::test_support::lcg_rgb_image;

        /// A normalization and a test of what its `table[0][255]` is.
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
                // A width at which an image of one or two rows keeps a row:
                // with one crop, an image wider than 336 times its height
                // resizes to no row at all.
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

    /// Under the checkpoint's normalization, a 256x336 canvas whose image
    /// rows hold every byte value in every channel reads the same through
    /// the fill as through the table walk, bit for bit, for every band
    /// height from 0 to 335 rows split around the image (half above, rounded
    /// down, the rest below), and at heights 0, 1, 2, 168, 294 and 335 also
    /// with the band all above and all below: 348 canvases.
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

    /// The float path and the wire take the white rows from the kept value:
    /// a processor whose kept value is changed writes it in every white row
    /// of a wide image's tiles, in the floats and in the `bfloat16` and
    /// `float32` words, and elsewhere in the tiles what the processor writes
    /// (the global view reads the white rows, so it is not compared); the
    /// `float16` tiles come from the bytes through the table writer. A square
    /// image and a tall one have no white rows: every output is the table's.
    /// The marked processor's bfloat16 and float32 wires, global view
    /// included, are its float path written out: a path that walked the
    /// table for its floats would read the table's band in its global view.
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
            let uses_table = path == "float16 wire" && !has_fast_f16_write_floats();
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
        // The global view is interpolated from the canvas's floats, white
        // rows included: the marked processor's bfloat16 and float32 wires,
        // global view and all, are its float path written out, so the wire
        // reads the floats `hd_transform` made and not a walk of its own.
        let floats = marked.preprocess(&[&wide]).unwrap();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float32] {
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
        // The kept table is the config's mean and std, not the default's.
        assert_eq!(
            processor.table,
            transforms::to_tensor_then_normalize_table(&[0.5; 3], &[0.5; 3])
        );
    }

    #[test]
    fn test_transpose_equivalence() {
        // Test that fliph().rotate270() correctly implements PIL's Image.TRANSPOSE
        // TRANSPOSE swaps x and y coordinates: pixel at (x, y) goes to (y, x)
        use image::{GenericImageView, Rgb, RgbImage};

        let mut img = RgbImage::new(100, 200);
        img.put_pixel(0, 0, Rgb([255, 0, 0])); // Top-left = red
        img.put_pixel(99, 0, Rgb([0, 255, 0])); // Top-right = green
        img.put_pixel(0, 199, Rgb([0, 0, 255])); // Bottom-left = blue
        img.put_pixel(99, 199, Rgb([255, 255, 0])); // Bottom-right = yellow

        let img = DynamicImage::ImageRgb8(img);
        let transposed = img.fliph().rotate270();

        // After TRANSPOSE: (x, y) -> (y, x)
        assert_eq!(transposed.get_pixel(0, 0).0[0..3], [255, 0, 0]); // (0,0) -> (0,0)
        assert_eq!(transposed.get_pixel(0, 99).0[0..3], [0, 255, 0]); // (99,0) -> (0,99)
        assert_eq!(transposed.get_pixel(199, 0).0[0..3], [0, 0, 255]); // (0,199) -> (199,0)
        assert_eq!(transposed.get_pixel(199, 99).0[0..3], [255, 255, 0]); // (99,199) -> (199,99)
    }

    /// The pixel values of the checkpoint's own image processor (num_crops 4),
    /// bit for bit in `f32` and on the bfloat16 wire, on four generator
    /// images: a landscape and a portrait (the transposed path) that pad to
    /// 672x672, a 7x5 image, and a 1000x60 one whose HD size is 1344x336 (the
    /// width axis at four times the tile). The digests are SHA-256 of the
    /// processor's `pixel_values` bytes.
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

    /// An image with no pixel on a side never reaches the HD transform's scale
    /// loop, which divides by the shorter side and would not end: the batch
    /// and the token count refuse it first, in either orientation and at 0x0.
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

    /// The token count from the declared size alone agrees with the count the
    /// transformed image gives, at both crop budgets, in both orientations,
    /// whether or not the target's height needs padding to a whole tile.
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

    /// An image whose longer side is more than `num_crops * 336` times its
    /// shorter side scales to a target with no pixel on its shorter side
    /// (6000x1 -> 1344x0 at four crops, 1x6000 -> 0x1344), on which the
    /// reference's resize raises: the batch and the token count refuse it
    /// with the sizes named in the image's own orientation, while the 1344x1
    /// edge that keeps a pixel is served.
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

    /// The float path's batch and the one-pass wire in every float dtype,
    /// for a processor made without [`Phi3VisionProcessor::validate`].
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

    /// A batch of 2^40 crops is more bytes than any allocation holds: the
    /// request reads an error, on the float path and on the one-pass wire.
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

    /// A batch of 2^46 crops is more elements than `usize` counts: the size
    /// overflows before any room is asked, and the request reads an error,
    /// on the float path and on the one-pass wire. A batch whose floats
    /// `usize` counts but whose two-byte words it does not is refused as an
    /// overflow on every wire, the words counted in bytes.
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

    /// `validate` refuses a crop count of zero, one whose HD width
    /// (`num_crops * 336`) passes `u32`, and `usize::MAX`; it keeps the
    /// default and the largest count whose HD width fits.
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

    /// A mean and std whose table holds a value that is not finite are
    /// refused by `validate`: a std of zero, one that is zero in `f32`, one
    /// so small the division overflows, a mean past `f32`. The unchecked
    /// road refuses a mean or a std of fewer than three channels without
    /// reading it, also beside a crop count of zero, and takes a config that
    /// sets neither and one whose small std still gives finite values.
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

    /// The padded canvas is a buffer of the pool. Its bytes are a previous
    /// request's (the sentinel in a debug build), so the image's rows and
    /// the two white bands must cover every one of them; and a request
    /// returns the buffer, for a wide image (the canvas is the HD image) and
    /// for a tall one (the canvas is transposed back, then returned).
    #[test]
    fn the_padded_canvas_is_taken_from_the_pool_and_returned_to_it() {
        use crate::vision::execution::on_caller;
        static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&POOL, || {
            let processor = Phi3VisionProcessor::with_config(4);
            // 672x378 pads to 672x672: 147 white rows above and 147 below.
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
            // On the caller's thread every band of the resize takes and returns its buffer here,
            // so what the pool holds does not depend on how the resize is split across threads.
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

    /// `hd_tensor` matches `to_tensor_by_table` bit for bit across all 256 byte
    /// values in every channel, across five normalizations, across pixel counts
    /// leaving every remainder modulo 16 (`1..=33`), and with symmetric and
    /// asymmetric white-row bands.
    #[test]
    fn hd_tensor_matches_the_table_bit_for_bit_across_all_bytes_and_tails() {
        let norms = [
            (CLIP_MEAN, CLIP_STD),
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([0.123456, 0.654321, 0.999999], [0.333333, 0.777777, 1e-20]),
        ];
        // Every byte 0..=255 in each channel, shifted per channel so all three
        // channels carry distinct bytes in every pixel.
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

        // Tail lengths 1..=33 (no white rows) and banded white rows (symmetric
        // and asymmetric) with both small and multi-band widths.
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

    /// Eight threads sharing one `Phi3VisionProcessor` produce bit-identical
    /// `preprocess` and `preprocess_wire` outputs across all supported dtypes
    /// and canvas shapes (1x1, landscape padded, portrait transposed, RGBA,
    /// grayscale, and a 16-crop grid).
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

        // Largest default grid (num_crops = 16).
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

    /// Every decoded DynamicImage color type (L8, L16 across all 65,536 u16
    /// values, LA8, LA16, RGB8, RGBA8, RGB16, RGBA16) at small, square,
    /// landscape, portrait, and strip sizes produces bit-identical output to
    /// `DynamicImage::ImageRgb8(image.to_rgb8())` across `preprocess`,
    /// `preprocess_wire` (bf16, f16, f32), and multi-image batches.
    #[test]
    fn every_color_type_and_size_matches_to_rgb8_on_all_entries() {
        let processor = Phi3VisionProcessor::with_norm(4, CLIP_MEAN, CLIP_STD);

        // Exhaustive check over all 65,536 u16 values of ImageLuma16.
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

        // L8 at num_crops = 4: upscaled sizes (1x1..336x336, 400x300, 300x400,
        // 600x10, 10x600), exact identity (672x672 -> 672x672), and downscaling
        // landscape, portrait (via transpose_luma), and strip sizes taking the
        // single-channel resize.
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

        // All remaining DynamicImage variants (LA8, LA16, RGB8, RGBA8, RGB16, RGBA16).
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

        // Mixed multi-image batch (landscape L8, portrait L8, RGB8).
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

    /// Direct checks on `transpose_luma` (portrait, overlong container, empty)
    /// and `resize_bilinear_pil_pooled_into` (identity and downscale on L8),
    /// plus buffer-pool recycling for both the single-channel resize and the
    /// portrait transpose.
    #[test]
    fn gray_luma_resize_and_transpose_match_to_rgb8_and_recycle_pool() {
        use crate::buffer_pool::BufferPool;

        // Empty transpose stays total.
        let empty = image::GrayImage::new(0, 0);
        assert_eq!(transforms::transpose_luma(&empty).dimensions(), (0, 0));

        // Portrait with overlong container matches fliph().rotate270().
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

        // Identity and downscale through resize_bilinear_pil_pooled_into match RGB8.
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

        // Pool check: the single-channel resize's output and the portrait
        // transpose buffer both return to the pool.
        static MINE_RESIZE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE_RESIZE, || {
            // Width-only 1200x756 -> 1008x756 takes no intermediate band buffer;
            // only the recycled 762,048 B single-channel output enters the 1 MiB class.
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
            // 900x1200 portrait: transpose_luma holds 1,080,000 B (2 MiB class)
            // and the 672x672x3 canvas holds 1,354,752 B (also 2 MiB class).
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

    /// Pins `Float16` wire road selection: float road under runtime AVX2+F16C,
    /// table road when F16C is absent, compiled out, or off x86-64.
    #[test]
    fn float16_wire_selects_fast_write_floats_road_when_f16c_active() {
        let processor = Phi3VisionProcessor::new();
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let expect_fast = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        let expect_fast = false;

        assert_eq!(has_fast_f16_write_floats(), expect_fast);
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
    }

    /// Verifies `write_floats` equals `WireWriter::of_table` on all 256x3 levels,
    /// white padding, four configs, grids 1x1..4x4, mixed batches, and dirty pools.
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

                let mut w_table = [0xA5u8; 2];
                table_writer.write_channel(&mut w_table, &[[255u8; 3]], ch);
                let mut w_float = [0x5Au8; 2];
                write_floats(&mut w_float, &[processor.white[ch]], EncoderDtype::Float16);
                assert_eq!(w_float, w_table, "{name} ch={ch} white pad");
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

        // Grids 1x1 through 4x4, portrait/landscape, mixed batches, dirty 0xA5 buffer & pool.
        let processor = Phi3VisionProcessor::new();
        let table_writer = WireWriter::of_table(&processor.table, EncoderDtype::Float16).unwrap();
        let imgs = [
            lcg_rgb_image(336, 336, 1),
            lcg_rgb_image(336, 200, 2),
            lcg_rgb_image(200, 336, 3),
            lcg_rgb_image(1344, 1344, 4),
            lcg_rgb_image(1000, 60, 5),
        ];
        for img in &imgs {
            let slot_bytes = (processor.num_crops + 1) * 3 * 336 * 336 * 2;
            let mut slot_float = vec![0xA5u8; slot_bytes];
            let mut slot_table = vec![0x5Au8; slot_bytes];
            processor.write_single_image(img, EncoderDtype::Float16, None, &mut slot_float);
            processor.write_single_image(
                img,
                EncoderDtype::Float16,
                Some(&table_writer),
                &mut slot_table,
            );
            assert_eq!(slot_float, slot_table, "dirty slot {:?}", img.dimensions());
        }
        static DIRTY_POOL: BufferPool = BufferPool::new();
        let mixed: Vec<&DynamicImage> = imgs[..3].iter().collect();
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

    /// Verifies `preprocess_wire(..., Float16)` refuses empty, zero-sided,
    /// collapsed-axis, overflowing, and unreservable inputs identically to `preprocess`.
    #[test]
    fn float16_wire_refusal_order_matches_preprocess() {
        let p4 = Phi3VisionProcessor::with_config(4);
        let empty_want = p4.preprocess(&[]).unwrap_err();
        let empty_got = p4
            .preprocess_wire(&[], EncoderDtype::Float16)
            .unwrap()
            .unwrap_err();
        assert_eq!(format!("{empty_got}"), format!("{empty_want}"));

        for (w, h) in [(0, 7), (7, 0), (0, 0), (6000, 1), (1, 6000)] {
            let img = DynamicImage::new_rgb8(w, h);
            let want = p4.preprocess(&[&img]).unwrap_err();
            let got = p4
                .preprocess_wire(&[&img], EncoderDtype::Float16)
                .unwrap()
                .unwrap_err();
            assert_eq!(format!("{got}"), format!("{want}"), "{w}x{h}");
        }
        let tiny = create_test_image(1, 1, Rgb([0, 0, 0]));
        for crops in [1usize << 40, 1usize << 46] {
            let p = Phi3VisionProcessor::with_config(crops);
            let want = p.preprocess(&[&tiny]).unwrap_err();
            let got = p
                .preprocess_wire(&[&tiny], EncoderDtype::Float16)
                .unwrap()
                .unwrap_err();
            assert_eq!(format!("{got}"), format!("{want}"), "crops={crops}");
        }
    }
}
