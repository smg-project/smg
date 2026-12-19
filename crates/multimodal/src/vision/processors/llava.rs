//! LLaVA family image processors.
//!
//! This module implements preprocessing for:
//! - LLaVA 1.5: CLIP-based preprocessing with configurable aspect ratio handling
//! - LLaVA-NeXT: Multi-crop anyres processing for higher resolution
//!
//! # Image Aspect Ratio Modes
//!
//! The processing behavior depends on the `image_aspect_ratio` config:
//!
//! - **None/Square**: Standard CLIP processing (resize shortest edge, center crop)
//! - **"pad"**: Expand to square with mean color padding, then resize
//! - **"anyres"**: Multi-crop processing for higher resolution (LLaVA-NeXT)
//!
//! # Processing Pipeline
//!
//! ## LLaVA 1.5 (Standard - no expand_to_square)
//! Used for `llava-hf/*` models where `image_aspect_ratio` is not set:
//! 1. Resize so shortest edge = target_size (preserving aspect ratio)
//! 2. Center crop to target_size x target_size
//! 3. Rescale by 1/255
//! 4. Normalize with CLIP mean/std
//!
//! ## LLaVA 1.5 (Pad mode - with expand_to_square)
//! Used for `liuhaotian/llava-*` models where `image_aspect_ratio = "pad"`:
//! 1. Expand image to square by padding with mean color
//! 2. Resize to target size (typically 336x336)
//! 3. Normalize with CLIP mean/std
//!
//! ## LLaVA-NeXT
//! 1. Select best resolution from grid pinpoints
//! 2. Resize and pad to best resolution
//! 3. Divide into crops
//! 4. Process each crop + original resized image
//! 5. Stack all processed patches

use std::borrow::Cow;

use image::{imageops::FilterType, ColorType, DynamicImage, GenericImageView};
use ndarray::{self, Array3};
use serde_json::Value;

use super::qwen_vl_base::pixel_norm;
use crate::{
    buffer_pool,
    encoder_inputs::{EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{PatchFormula, PatchGrid, WireWriter},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs, VisionPreProcessor},
        scratch,
        transforms::{
            buffer_over_decoder_limit, center_crop, crop_rgb, expand_to_square,
            extend_planes_by_table, mean_to_rgb, paste_rgb, pil_to_filter, resize,
            resize_bicubic_torch_aa, resize_bicubic_torch_aa_cropped,
            resize_bicubic_torch_aa_squared, resize_bilinear_torch_aa,
            resize_bilinear_torch_aa_cropped, rgb_bytes, squared_resize_serves, stack_batch,
            to_tensor_by_table, TransformError, RGB_PIXEL_BYTES, TENSOR_PIXEL_BYTES,
        },
    },
};

/// CLIP normalization mean values used by LLaVA models.
pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];

/// CLIP normalization std values used by LLaVA models.
pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Minimum per-image pixel count for non-square or non-multiple-of-16
/// `bfloat16` images to use the flat 16-pixel AVX2 plane formula
/// (`PatchFormula::write_planes`): one full vector step beats both per-pixel
/// scalar rounding and a stack table walk on time and instruction count.
const FORMULA_PLANES_MIN_PIXELS: usize = 16;

/// Maximum batch pixel count written directly from `LlavaTransforms::table`
/// for `bfloat16` when the vector formula is unavailable or the image is
/// smaller than [`FORMULA_PLANES_MIN_PIXELS`].
const DIRECT_BF16_MAX_PIXELS: usize = 64;

/// Maximum batch pixel count written directly from `LlavaTransforms::table`
/// for `float16`: up to 296 pixels, per-pixel conversion beats building and
/// reading back a 768-entry stack table on both instruction count and wall
/// time; from 297 pixels the packed table road is cheaper.
const DIRECT_F16_MAX_PIXELS: usize = 296;

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct WireRoadCounts {
    formula_patches: usize,
    formula_planes: usize,
    direct: usize,
    u16_table: usize,
}

#[cfg(test)]
thread_local! {
    static WIRE_ROAD_COUNTS: std::cell::Cell<WireRoadCounts> = const {
        std::cell::Cell::new(WireRoadCounts {
            formula_patches: 0,
            formula_planes: 0,
            direct: 0,
            u16_table: 0,
        })
    };
}

#[cfg(test)]
fn record_wire_road(update: impl FnOnce(&mut WireRoadCounts)) {
    WIRE_ROAD_COUNTS.with(|cell| {
        let mut counts = cell.get();
        update(&mut counts);
        cell.set(counts);
    });
}

#[cfg(test)]
fn take_wire_road_counts() -> WireRoadCounts {
    WIRE_ROAD_COUNTS.with(|cell| cell.replace(WireRoadCounts::default()))
}

/// The reference processor's default grid pinpoints, `[[336, 672], [672, 336],
/// [672, 672], [1008, 336], [336, 1008]]` as `[height, width]`, here as
/// `(width, height)` in the same order: an image that fits several pinpoints
/// with the same effective and wasted resolution takes the first of them.
const DEFAULT_GRID_PINPOINTS: [(u32, u32); 5] =
    [(672, 336), (336, 672), (672, 672), (336, 1008), (1008, 336)];

/// Image aspect ratio handling mode.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ImageAspectRatio {
    /// Standard CLIP processing: resize shortest edge, center crop.
    /// Used for llava-hf/* models where image_aspect_ratio is not set.
    #[default]
    Square,
    /// Expand to square with mean color padding, then resize.
    /// Used for liuhaotian/llava-* models where image_aspect_ratio = "pad".
    Pad,
    /// Multi-crop anyres processing (handled by LlavaNextProcessor).
    Anyres,
}

impl std::str::FromStr for ImageAspectRatio {
    type Err = std::convert::Infallible;

    /// Parse from string value (e.g., from config).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "pad" => Self::Pad,
            "anyres" => Self::Anyres,
            _ if s.contains("anyres") => Self::Anyres, // anyres_max_12, etc.
            _ => Self::Square,
        })
    }
}

/// Resolved image transforms shared by the LLaVA variants.
#[derive(Debug, Clone)]
struct LlavaTransforms {
    mean: [f64; 3],
    filter: FilterType,
    target_size: Option<(u32, u32)>,
    /// The (height, width) of a `size` written as a height and a width: the
    /// resize gives exactly that pair.
    exact_size: Option<(u32, u32)>,
    crop_size: Option<(u32, u32)>,
    /// The plain processor's center crop, `(height, width)`: see
    /// `center_crop_sides`.
    center_crop: Option<(u32, u32)>,
    do_resize: bool,
    do_center_crop: bool,
    /// The reference's rescale and normalize in its own order and rounding
    /// (`pixel_norm`): what a wire is described by. Its channel block
    /// describes no layout here; a wire sets its own.
    norm: PixelNorm,
    /// The `f32` each byte maps to, per channel: `norm`'s table, built once.
    table: [[f32; 256]; 3],
    /// The vector formula that writes `table`'s `bfloat16` words for whole
    /// patches, where it reproduces them: settled with the table.
    patch_formula: Option<PatchFormula>,
    /// The sample side `patch_formula` writes the wire of: set by
    /// `LlavaNextProcessor` when it is made, where the formula exists and
    /// the sample size [`takes_the_patch_formula`]; `None` otherwise.
    formula_side: Option<u32>,
}

impl LlavaTransforms {
    fn new(config: &PreProcessorConfig) -> Self {
        // The table is the norm's values; the channel block describes a patch
        // layout and does not enter it.
        let norm = pixel_norm(config, CLIP_MEAN, CLIP_STD, 1);
        let table = norm.table_f32();
        Self {
            mean: config.get_image_mean(),
            // The reference's processors default to bicubic when the config
            // omits `resample`; the crate-wide fallback is bilinear.
            filter: pil_to_filter(config.resampling.or(Some(3))),
            target_size: config.get_target_size(),
            exact_size: config.get_exact_size(),
            crop_size: config.get_crop_size(),
            center_crop: center_crop_sides(config),
            do_resize: config.do_resize.unwrap_or(true),
            do_center_crop: config.do_center_crop.unwrap_or(true),
            norm,
            patch_formula: PatchFormula::of_table(&table, &norm),
            formula_side: None,
            table,
        }
    }
}

/// The plain processor's center crop, `(height, width)`: `crop_size` where it
/// writes two positive sides. Any other `crop_size` (a side of zero, a side
/// left out) is no pair: its height, as `get_crop_size` reads it, serves both
/// sides.
fn center_crop_sides(config: &PreProcessorConfig) -> Option<(u32, u32)> {
    let sides = config.crop_size.as_ref()?;
    let (height, width) = config.get_crop_size()?;
    let positive = |side: &str| sides.get(side).is_some_and(|&length| length > 0);
    if positive("height") && positive("width") {
        Some((height, width))
    } else {
        Some((height, height))
    }
}

/// LLaVA 1.5 image processor.
///
/// Implements CLIP-based preprocessing with configurable aspect ratio handling.
/// This processor is used for LLaVA 1.5 and similar models that expect fixed-size
/// square inputs.
///
/// # Aspect Ratio Modes
///
/// - `Square` (default): Standard CLIP processing (llava-hf/*)
/// - `Pad`: Expand to square with mean padding (liuhaotian/llava-*)
///
/// # Token Calculation
///
/// An image counts the patch grid of the tensor it becomes, as the reference
/// reads it off the tensor it made (the crop where the center crop is on,
/// the resized image where it is off); both divisions are whole:
/// ```text
/// num_tokens = (tensor_height / patch_size) * (tensor_width / patch_size)
/// ```
/// With default settings (336x336, patch_size=14): 576 tokens
#[derive(Debug, Clone)]
pub struct LlavaProcessor {
    transforms: LlavaTransforms,
    /// Patch size for token calculation (typically 14)
    pub patch_size: u32,
    /// Target image size after processing (typically 336)
    pub image_size: u32,
    /// Image aspect ratio handling mode
    pub aspect_ratio: ImageAspectRatio,
}

impl Default for LlavaProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LlavaProcessor {
    /// Create a new LLaVA 1.5 processor with default settings.
    ///
    /// Default: patch_size=14, image_size=336, aspect_ratio=Square
    /// This matches the llava-hf/* model behavior.
    pub fn new() -> Self {
        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size: 14,
            image_size: 336,
            aspect_ratio: ImageAspectRatio::Square,
        }
    }

    /// Create a processor with "pad" aspect ratio mode.
    ///
    /// This matches the liuhaotian/llava-* model behavior where
    /// images are expanded to square before processing.
    pub fn new_with_pad() -> Self {
        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size: 14,
            image_size: 336,
            aspect_ratio: ImageAspectRatio::Pad,
        }
    }

    /// Create a processor from model config JSON.
    ///
    /// Extracts patch_size, image_size, and image_aspect_ratio from config.
    pub(crate) fn from_config(config: &Value) -> Self {
        let patch_size = config
            .get("vision_config")
            .and_then(|v| v.get("patch_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(14);

        let image_size = config
            .get("vision_config")
            .and_then(|v| v.get("image_size"))
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(336);

        let aspect_ratio = config
            .get("image_aspect_ratio")
            .and_then(|v| v.as_str())
            .and_then(|s| s.parse().ok())
            .unwrap_or_default();

        Self {
            transforms: LlavaTransforms::new(&PreProcessorConfig::default()),
            patch_size,
            image_size,
            aspect_ratio,
        }
    }

    /// Resolve model geometry and image transforms once for a loaded model.
    pub fn from_configs(model_config: &Value, config: &PreProcessorConfig) -> Self {
        Self::from_config(model_config).with_preprocessor_config(config)
    }

    /// Resolve the image transforms and the token patch size from `config`,
    /// keeping this processor's model geometry otherwise.
    pub fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.patch_size = config.get_patch_size(self.patch_size as usize) as u32;
        self.transforms = LlavaTransforms::new(config);
        self
    }

    /// Refuse a patch size of zero: the token count divides by it.
    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        if self.patch_size == 0 {
            return Err(TransformError::ShapeError(
                "LLaVA patch_size must be positive".to_string(),
            ));
        }
        Ok(())
    }

    /// The side of the square target: the configured size, else the model's
    /// image size.
    fn target_side(&self) -> u32 {
        self.transforms
            .target_size
            .map_or(self.image_size, |(h, _w)| h)
    }

    /// The width and height the resize gives an image that keeping its
    /// aspect would make `kept`: the exact pair of a `size` written as a
    /// height and a width (the reference does not keep the aspect then),
    /// else `kept`.
    fn resized_size(&self, kept: (u32, u32)) -> (u32, u32) {
        self.transforms
            .exact_size
            .map_or(kept, |(height, width)| (width, height))
    }

    /// The width and height the pad mode resizes its square to: the square
    /// of `target`, or, with the center crop off, the pair of a `size` of a
    /// height and a width. With the crop on the square stays: this mode
    /// applies no crop, and the reference cuts the pair to its crop.
    fn padded_size(&self, target: u32) -> (u32, u32) {
        if self.transforms.do_center_crop {
            (target, target)
        } else {
            self.resized_size((target, target))
        }
    }

    /// The width and height of the image `prepared_image` emits for an input
    /// of `width` x `height`, by its own branches: the square of the pad mode,
    /// else the shortest edge resize and the center crop, which cuts a longer
    /// side and fills a shorter one: its output is the crop; a `size` of a
    /// height and a width is what either resize gives, the pad mode's with the
    /// center crop off alone.
    fn emitted_size(&self, width: u32, height: u32) -> (u32, u32) {
        let transforms = &self.transforms;
        let target = self.target_side();
        match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                if transforms.do_resize {
                    self.padded_size(target)
                } else {
                    let side = width.max(height);
                    (side, side)
                }
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                if transforms.do_center_crop {
                    let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target, target));
                    (crop_w, crop_h)
                } else if transforms.do_resize {
                    self.resized_size(shortest_edge_size((width, height), target))
                } else {
                    (width, height)
                }
            }
        }
    }

    /// The image tokens of a tensor of `width` x `height`: its whole patch
    /// rows times its whole patch columns.
    fn grid_tokens(&self, width: u32, height: u32) -> usize {
        let rows = (height / self.patch_size) as usize;
        rows.saturating_mul((width / self.patch_size) as usize)
    }

    /// Checks every decoder-limit bound that [`Self::prepared_image`] enforces
    /// for an image of `(w, h)` and `color`, in the same order and with the
    /// same error text, without touching pixels or allocating buffers.
    fn check_image_limits(
        &self,
        (w, h): (u32, u32),
        color: ColorType,
    ) -> Result<(), TransformError> {
        let transforms = &self.transforms;
        let filter = transforms.filter;
        let target_size = self.target_side();
        let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target_size, target_size));

        match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                let side = w.max(h);
                let (new_w, new_h) = self.padded_size(target_size);
                // On x86-64 a non-square RGB8 image resized to a square runs
                // straight from its rows without building the padded square,
                // when those rows fit the decoder limit; the target tensor is
                // checked first.
                if matches!(color, ColorType::Rgb8)
                    && transforms.do_resize
                    && new_w == new_h
                    && filter == FilterType::CatmullRom
                {
                    hold_tensor_to_decoder_limit(new_w, new_w)?;
                    let rows = buffer_over_decoder_limit(
                        u64::from(new_w),
                        u64::from(side),
                        RGB_PIXEL_BYTES,
                    );
                    if rows.is_none() && squared_resize_serves(w, h, new_w) {
                        return Ok(());
                    }
                }
                if w != h {
                    // With the resize off the square itself becomes the float
                    // tensor, the larger of the two buffers.
                    let pixel_bytes = if transforms.do_resize {
                        RGB_PIXEL_BYTES
                    } else {
                        TENSOR_PIXEL_BYTES
                    };
                    let square = u64::from(side);
                    if let Some((bytes, limit)) =
                        buffer_over_decoder_limit(square, square, pixel_bytes)
                    {
                        return Err(TransformError::ShapeError(format!(
                            "a {w}x{h} image pads a {side}x{side} square with a buffer of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
                        )));
                    }
                }
                let (out_w, out_h) = if transforms.do_resize {
                    (new_w, new_h)
                } else {
                    (side, side)
                };
                hold_tensor_to_decoder_limit(out_w, out_h)
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                let resized_dims = if transforms.do_resize {
                    // The exact pair where `size` writes a height and a width.
                    let (new_w, new_h) = self.resized_size(shortest_edge_size((w, h), target_size));
                    // The whole resize is held to the limit on every target,
                    // ahead of both paths: the crop path builds the kernels of
                    // the whole output axis before it keeps the crop's part.
                    // The bicubic and bilinear resizes build RGB and the other
                    // filters keep the pixel layout of the source; with the crop off
                    // the float tensor of the whole resize is built too. The
                    // largest of these buffers is the one held.
                    let resize_pixel_bytes =
                        if matches!(filter, FilterType::CatmullRom | FilterType::Triangle) {
                            RGB_PIXEL_BYTES
                        } else {
                            u64::from(color.bytes_per_pixel())
                        };
                    let pixel_bytes = if transforms.do_center_crop {
                        resize_pixel_bytes
                    } else {
                        resize_pixel_bytes.max(TENSOR_PIXEL_BYTES)
                    };
                    if let Some((bytes, limit)) =
                        buffer_over_decoder_limit(u64::from(new_w), u64::from(new_h), pixel_bytes)
                    {
                        return Err(TransformError::ShapeError(format!(
                            "a {w}x{h} image resizes to {new_w}x{new_h} with a buffer of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
                        )));
                    }
                    (new_w, new_h)
                } else {
                    (w, h)
                };
                let (out_w, out_h) = if transforms.do_center_crop {
                    (crop_w, crop_h)
                } else {
                    resized_dims
                };
                hold_tensor_to_decoder_limit(out_w, out_h)
            }
        }
    }

    /// Resize, pad, and center-crop one image through the LLaVA 1.5 pipeline.
    ///
    /// The processing flow depends on `self.aspect_ratio`: `Square` resizes
    /// the shortest edge and center-crops; `Pad` expands to a square with mean
    /// padding and then resizes.
    ///
    /// Runs [`Self::check_image_limits`] before allocating or transforming
    /// pixels so every refusal is reported without building intermediate
    /// images. Both the float path and the one-pass wire call this function,
    /// keeping the output hold at the float tensor's twelve bytes a pixel on
    /// the wire path too so both paths refuse the same images.
    fn prepared_image<'a>(
        &self,
        image: &'a DynamicImage,
    ) -> Result<Cow<'a, DynamicImage>, TransformError> {
        let dims = image.dimensions();
        self.check_image_limits(dims, image.color())?;

        let transforms = &self.transforms;
        let filter = transforms.filter;
        let target_size = self.target_side();

        // The crop's height and width (each may differ from target_size).
        let (crop_h, crop_w) = transforms.center_crop.unwrap_or((target_size, target_size));

        let processed = match self.aspect_ratio {
            ImageAspectRatio::Pad => {
                // Pad mode: expand to square with mean color padding, then resize.
                let (w, h) = dims;
                let side = w.max(h);
                let (new_w, new_h) = self.padded_size(target_size);
                // On x86-64 the square of an RGB image is resized to a square
                // without the square: the same bytes, from the square's rows
                // at the target width, taken where those rows fit the limit
                // of the decoder. Any other image takes the square below.
                if let (DynamicImage::ImageRgb8(rgb), true, FilterType::CatmullRom) =
                    (image, transforms.do_resize && new_w == new_h, filter)
                {
                    let rows = buffer_over_decoder_limit(
                        u64::from(new_w),
                        u64::from(side),
                        RGB_PIXEL_BYTES,
                    );
                    if rows.is_none() {
                        let color = mean_to_rgb(&transforms.mean);
                        if let Some(resized) = resize_bicubic_torch_aa_squared(rgb, color, new_w) {
                            return Ok(Cow::Owned(DynamicImage::ImageRgb8(resized)));
                        }
                    }
                }
                let squared = if w == h {
                    Cow::Borrowed(image)
                } else {
                    let mean_color = mean_to_rgb(&transforms.mean);
                    Cow::Owned(expand_to_square(image, mean_color))
                };

                // Resize to the target: its square, or the exact pair with
                // the center crop off.
                if transforms.do_resize {
                    Cow::Owned(resize_as_reference(&squared, new_w, new_h, filter).into_owned())
                } else {
                    squared
                }
            }
            ImageAspectRatio::Square | ImageAspectRatio::Anyres => {
                // Square mode: Standard CLIP processing.
                // Resize so shortest edge equals target_size, then center crop.
                let resized = if transforms.do_resize {
                    // The exact pair where `size` writes a height and a width.
                    let (new_w, new_h) = self.resized_size(shortest_edge_size(dims, target_size));
                    if transforms.do_center_crop
                        && matches!(filter, FilterType::CatmullRom | FilterType::Triangle)
                        && new_w >= crop_w
                        && new_h >= crop_h
                        && (new_w > crop_w || new_h > crop_h)
                    {
                        // The crop's pixels alone on x86-64, by the bicubic or
                        // the triangle kernel of `filter` (the columns a
                        // center crop discards are never resampled, and of the
                        // rows only the ones its height taps read are); the
                        // whole and a crop elsewhere. The same bytes as the
                        // resize followed by `center_crop`. A side under the
                        // crop is filled below, behind the whole resize.
                        let crop = (crop_w, crop_h);
                        let origin = ((new_w - crop_w) / 2, (new_h - crop_h) / 2);
                        let cropped = if filter == FilterType::Triangle {
                            resize_bilinear_torch_aa_cropped(image, new_w, new_h, origin, crop)
                        } else {
                            resize_bicubic_torch_aa_cropped(image, new_w, new_h, origin, crop)
                        };
                        return Ok(Cow::Owned(cropped));
                    }
                    resize_as_reference(image, new_w, new_h, filter)
                } else {
                    Cow::Borrowed(image)
                };

                // Center crop to crop_size: a longer side is cut, a shorter
                // one filled, as the reference's default backend does.
                if transforms.do_center_crop {
                    crop_or_fill(resized, crop_w, crop_h)
                } else {
                    resized
                }
            }
        };

        Ok(processed)
    }

    /// Process a single image through the LLaVA 1.5 pipeline into a `[3, H, W]`
    /// float tensor.
    fn process_one_image(&self, image: &DynamicImage) -> Result<Array3<f32>, TransformError> {
        let processed = self.prepared_image(image)?;
        Ok(to_tensor_by_table(&processed, &self.transforms.table))
    }

    /// Whether a `width` x `height` prepared image takes the patch formula in
    /// `dtype`: `bfloat16`, a processor whose formula reproduces its table,
    /// and a square side that [`takes_the_patch_formula`] admits.
    fn uses_patch_formula(&self, width: u32, height: u32, dtype: EncoderDtype) -> bool {
        dtype == EncoderDtype::BFloat16
            && self.transforms.patch_formula.is_some()
            && takes_the_patch_formula(width, height)
    }

    /// Writes `images` into a pooled `[num_images, 3, H, W]` wire in `dtype`
    /// without building an intermediate `f32` tensor. Every image goes through
    /// [`Self::prepared_image`], so the resize, pad, center crop, and decoder
    /// limit checks match [`VisionPreProcessor::preprocess`]. Returns `None`
    /// for `uint8`.
    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if dtype == EncoderDtype::Uint8 {
            return None;
        }
        Some(self.write_batch_wire(images, dtype))
    }

    fn write_batch_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;
        let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();
        let first = self.prepared_image(images[0])?;
        let (w, h) = first.dimensions();
        if item_sizes.len() > 1 {
            self.check_batch_sizes(&images[1..], &item_sizes[1..], (w, h))?;
        }
        let shape = [images.len(), 3, h as usize, w as usize];
        let element_size = dtype.element_size();
        let len = batch_len(&shape, element_size, "LLaVA image output")?;
        // A pooled buffer: its bytes are a previous request's until the planes
        // cover it.
        let mut wire = buffer_pool::try_take(len).map_err(|error| {
            TransformError::ReserveRefused(format!("cannot reserve LLaVA image output: {error}"))
        })?;
        let image_bytes = 3 * h as usize * w as usize * element_size;
        let feature_token_counts = vec![self.grid_tokens(w, h); images.len()];

        if self.uses_patch_formula(w, h, dtype) {
            if let Some(formula) = &self.transforms.patch_formula {
                self.write_wire_images_by_formula(
                    images,
                    first,
                    w,
                    &mut wire,
                    image_bytes,
                    formula,
                )?;
                return self.finish_wire(wire, dtype, shape, feature_token_counts, item_sizes);
            }
        }
        self.write_wire_images_by_table(images, first, (w, h), &mut wire, image_bytes, dtype)?;
        self.finish_wire(wire, dtype, shape, feature_token_counts, item_sizes)
    }

    /// Verifies that every trailing image's [`Self::emitted_size`] matches the
    /// first image's `(w, h)` before the batch wire is reserved. When any
    /// trailing image differs in size, runs [`Self::check_image_limits`] on
    /// the trailing images in input order without building pixels so a
    /// trailing image's own refusal comes ahead of
    /// [`TransformError::InvalidShape`], matching `preprocess`, without taking
    /// pool storage for the wire.
    #[inline(never)]
    fn check_batch_sizes(
        &self,
        trailing: &[&DynamicImage],
        trailing_sizes: &[(u32, u32)],
        (w, h): (u32, u32),
    ) -> Result<(), TransformError> {
        for &(iw, ih) in trailing_sizes {
            let (ew, eh) = self.emitted_size(iw, ih);
            if (ew, eh) != (w, h) {
                for (image, &size) in trailing.iter().zip(trailing_sizes) {
                    self.check_image_limits(size, image.color())?;
                }
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, eh as usize, ew as usize],
                });
            }
        }
        Ok(())
    }

    /// Writes each image's `[3, side, side]` `bfloat16` planes directly into
    /// `wire` through `formula`. Out of line so the formula loop stays apart
    /// from the table road.
    #[inline(never)]
    fn write_wire_images_by_formula(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        side: u32,
        wire: &mut [u8],
        image_bytes: usize,
        formula: &PatchFormula,
    ) -> Result<(), TransformError> {
        let grid = PatchGrid {
            image: (side as usize, side as usize),
            grid: (1, 1),
            patch: side as usize,
        };
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (side, side) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {side}, {side}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if let Some(slot) = slots.next() {
                #[cfg(test)]
                record_wire_road(|c| c.formula_patches += 1);
                let (_, _, raw) = rgb_bytes(&prepared);
                formula.write(slot, &raw, &grid);
            }
        }
        Ok(())
    }

    // Keep the four per-image loops (`write_wire_images_by_formula`,
    // `write_wire_images_direct`, `write_wire_images_by_formula_planes`,
    // `write_wire_images_by_table`) separate: unifying the per-image loops
    // behind a closure helper grew `write_wire_images_by_formula` by 496 bytes
    // (+323 bytes across the three earlier loops) and added +6 instructions on
    // `336x336` `bfloat16` (b1) and +7 on `336x336` `float32` (b10).

    /// Writes each image's `[3, h, w]` planes directly from
    /// `self.transforms.table` without building a converted `WireWriter` table.
    #[inline(never)]
    fn write_wire_images_direct(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        dtype: EncoderDtype,
    ) -> Result<(), TransformError> {
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.direct += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    let (rgb, _) = raw.as_chunks::<3>();
                    if !WireWriter::write_planes_from_table(
                        slot,
                        rgb,
                        &self.transforms.table,
                        dtype,
                    ) {
                        return Err(TransformError::ShapeError(format!(
                            "unsupported LLaVA wire dtype {dtype}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Writes each image's `[3, h, w]` `bfloat16` planes directly into `wire`
    /// through `formula` for non-square or non-multiple-of-16 shapes of at
    /// least [`FORMULA_PLANES_MIN_PIXELS`] pixels, using 16-pixel vector steps
    /// across the image's contiguous RGB bytes with at most one tail step per
    /// image. Out of line so [`Self::write_wire_images_by_formula`] stays
    /// unchanged.
    #[inline(never)]
    fn write_wire_images_by_formula_planes(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        formula: &PatchFormula,
    ) -> Result<(), TransformError> {
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.formula_planes += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    formula.write_planes(slot, &raw);
                }
            }
        }
        Ok(())
    }

    /// Writes each image's `[3, h, w]` planes into `wire` in one pass over its
    /// RGB bytes. Non-formula `bfloat16` images of at least
    /// [`FORMULA_PLANES_MIN_PIXELS`] pixels use the vector plane formula when
    /// available; `Float32` and small `bfloat16`/`float16` batches convert per
    /// pixel directly from `self.transforms.table`; larger 16-bit table batches
    /// populate a 1,536-byte stack table in place with no heap allocation.
    #[inline(never)]
    fn write_wire_images_by_table(
        &self,
        images: &[&DynamicImage],
        first: Cow<'_, DynamicImage>,
        (w, h): (u32, u32),
        wire: &mut [u8],
        image_bytes: usize,
        dtype: EncoderDtype,
    ) -> Result<(), TransformError> {
        let image_pixels = (w as usize).saturating_mul(h as usize);
        if dtype == EncoderDtype::BFloat16 && image_pixels >= FORMULA_PLANES_MIN_PIXELS {
            if let Some(formula) = &self.transforms.patch_formula {
                return self.write_wire_images_by_formula_planes(
                    images,
                    first,
                    (w, h),
                    wire,
                    image_bytes,
                    formula,
                );
            }
        }
        let total_pixels = images.len().saturating_mul(image_pixels);
        let direct = match dtype {
            EncoderDtype::Float32 => true,
            EncoderDtype::BFloat16 => total_pixels <= DIRECT_BF16_MAX_PIXELS,
            EncoderDtype::Float16 => total_pixels <= DIRECT_F16_MAX_PIXELS,
            EncoderDtype::Uint8 => false,
        };
        if direct {
            return self.write_wire_images_direct(images, first, (w, h), wire, image_bytes, dtype);
        }
        let mut tables = [[0u16; 256]; 3];
        if !WireWriter::fill_u16_table(&mut tables, &self.transforms.table, dtype) {
            return Err(TransformError::ShapeError(format!(
                "unsupported LLaVA wire dtype {dtype}"
            )));
        }
        let mut first = Some(first);
        let mut slots = wire.chunks_exact_mut(image_bytes.max(1));
        for image in images {
            let prepared = match first.take() {
                Some(prepared) => prepared,
                None => self.prepared_image(image)?,
            };
            let (pw, ph) = prepared.dimensions();
            if (pw, ph) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, ph as usize, pw as usize],
                });
            }
            if image_bytes > 0 {
                if let Some(slot) = slots.next() {
                    #[cfg(test)]
                    record_wire_road(|c| c.u16_table += 1);
                    let (_, _, raw) = rgb_bytes(&prepared);
                    let (rgb, _) = raw.as_chunks::<3>();
                    WireWriter::write_u16_planes(slot, rgb, &tables);
                }
            }
        }
        Ok(())
    }

    /// Wraps a filled `wire` with its normalization metadata, token counts, and
    /// input sizes.
    fn finish_wire(
        &self,
        wire: Vec<u8>,
        dtype: EncoderDtype,
        shape: [usize; 4],
        feature_token_counts: Vec<usize>,
        item_sizes: Vec<(u32, u32)>,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let norm = PixelNorm {
            channel_block: shape[2] * shape[3],
            ..self.transforms.norm
        };
        let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
            .map_err(TransformError::ShapeError)?;
        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            feature_token_counts,
            item_sizes,
        ))
    }
}

/// Refuses the float tensor of a `width` x `height` image (twelve bytes a
/// pixel) where it passes the allocation limit of the image decoder.
fn hold_tensor_to_decoder_limit(width: u32, height: u32) -> Result<(), TransformError> {
    match buffer_over_decoder_limit(u64::from(width), u64::from(height), TENSOR_PIXEL_BYTES) {
        Some((bytes, limit)) => Err(TransformError::ShapeError(format!(
            "a {width}x{height} image becomes a float tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image"
        ))),
        None => Ok(()),
    }
}

impl VisionPreProcessor for LlavaProcessor {
    fn default_mean(&self) -> [f64; 3] {
        CLIP_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        CLIP_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;

        // Store original sizes
        let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();

        // Process each image
        let tensors: Vec<Array3<f32>> = images
            .iter()
            .map(|img| self.process_one_image(img))
            .collect::<Result<_, _>>()?;

        // Each image counts the patch grid of the tensor it became.
        let feature_token_counts: Vec<usize> = tensors
            .iter()
            .map(|tensor| {
                let (_channels, height, width) = tensor.dim();
                self.grid_tokens(width as u32, height as u32)
            })
            .collect();

        // Stack into batch: one image is its batch, with no copy.
        let encoder_input = stack_batch(tensors)?;

        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            feature_token_counts,
            item_sizes,
        ))
    }

    /// The batch written once in `dtype` (`bfloat16`, `float16`, or `float32`)
    /// into a pooled wire without an intermediate `f32` tensor. Square
    /// `bfloat16` outputs whose side is a whole multiple of 16 pixels use the
    /// verified patch formula where the processor holds one; every other shape
    /// and float dtype maps through the processor's table in a single pass over
    /// the RGB pixels. `None` for `uint8` (the processor emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        self.preprocess_into_wire(images, dtype)
    }

    /// The count `preprocess` and `preprocess_wire` give an image of `width` x
    /// `height`: the patch grid of the output that size becomes. A size with a
    /// side of zero is no image and counts the square target. A size whose
    /// float tensor passes the allocation limit of the image decoder is
    /// refused by the size alone, as `prepared_image` refuses that output.
    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        if width == 0 || height == 0 {
            let side = self.target_side();
            return Ok(self.grid_tokens(side, side));
        }
        let (width, height) = self.emitted_size(width, height);
        hold_tensor_to_decoder_limit(width, height)?;
        Ok(self.grid_tokens(width, height))
    }

    fn model_name(&self) -> &'static str {
        "llava"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        let size = self.target_side();
        Some((size, size))
    }
}

// ============================================================================
// LLaVA-NeXT (Anyres) Support
// ============================================================================

/// LLaVA-NeXT image processor with anyres (multi-crop) support.
///
/// LLaVA-NeXT processes high-resolution images by:
/// 1. Selecting the best resolution from predefined grid pinpoints
/// 2. Resizing and padding the image to that resolution
/// 3. Dividing into crops
/// 4. Processing each crop plus the original resized image
///
/// # Token Calculation
///
/// For LLaVA-NeXT, the number of tokens depends on the selected resolution
/// and on the height and width a sample's tensor ends as (its crop where the
/// center crop is on, else the square target), as the reference takes them
/// from its tensor; every division is whole:
/// ```text
/// sample_rows = sample_height / patch_size
/// sample_columns = sample_width / patch_size
/// base_tokens = sample_rows * sample_columns
/// grid_shape = (sample_columns * (best_width / sample_width),
///               sample_rows * (best_height / sample_height))
/// unpad_shape = adjusted for aspect ratio
/// total_tokens = base_tokens + (unpad_w + 1) * unpad_h
/// ```
///
/// A sample that leaves the grid no row is counted by the square target and
/// the model's image size instead.
#[derive(Debug, Clone)]
pub struct LlavaNextProcessor {
    /// Base processor for individual patches
    pub base: LlavaProcessor,
    /// Grid pinpoints for resolution selection [(width, height), ...]
    pub image_grid_pinpoints: Vec<(u32, u32)>,
}

impl Default for LlavaNextProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LlavaNextProcessor {
    /// Resolve model geometry and image transforms once for a loaded model.
    pub(crate) fn from_configs(model_config: &Value, config: &PreProcessorConfig) -> Self {
        Self::from_config(model_config).with_preprocessor_config(config)
    }

    /// Resolve the image transforms from `config`, keeping this processor's
    /// model geometry.
    pub(crate) fn with_preprocessor_config(mut self, config: &PreProcessorConfig) -> Self {
        self.base.transforms = LlavaTransforms::new(config);
        self.with_formula_side()
    }

    /// This processor with `formula_side` settled from its sample size: the
    /// side where the formula exists and [`takes_the_patch_formula`] takes
    /// the sample, else `None`. Every constructor ends here.
    fn with_formula_side(mut self) -> Self {
        let (height, width) = self.sample_size();
        let transforms = &mut self.base.transforms;
        transforms.formula_side = (transforms.patch_formula.is_some()
            && takes_the_patch_formula(width, height))
        .then_some(width);
        self
    }

    /// Refuse a size of zero the token count, the anyres grid or the sample
    /// crops divide by, a resize target of zero (every sample would be the
    /// crop's fill alone), and a sample whose float tensor has more bytes
    /// than `usize` holds.
    pub(crate) fn validate(&self) -> Result<(), TransformError> {
        self.base.validate()?;
        let crop = self.sample_crop();
        let zero = if self.base.image_size == 0 {
            "image_size"
        } else if crop.0 == 0 || crop.1 == 0 {
            "crop_size (or size, when it is absent)"
        } else if self.base.target_side() == 0 {
            "size"
        } else {
            // Every patch of a batch has the sample's size (a patch of another
            // shape is refused), so a batch's size can then overflow only
            // through its patch count, which `batch_len` checks.
            let (height, width) = self.sample_size();
            let bytes = [3, height as usize, width as usize, size_of::<f32>()]
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d));
            return match bytes {
                Some(_) => Ok(()),
                None => Err(TransformError::ShapeError(format!(
                    "LLaVA-NeXT sample of {height}x{width} has more bytes than usize holds"
                ))),
            };
        };
        Err(TransformError::ShapeError(format!(
            "LLaVA-NeXT {zero} must be positive"
        )))
    }

    /// A sample's crop, `(height, width)`: `crop_size`, else the square
    /// target.
    fn sample_crop(&self) -> (u32, u32) {
        let target = self.base.target_side();
        self.base.transforms.crop_size.unwrap_or((target, target))
    }

    /// The height and width a sample's tensor ends as: its crop where the
    /// center crop is on, else the square target.
    fn sample_size(&self) -> (u32, u32) {
        if self.base.transforms.do_center_crop {
            self.sample_crop()
        } else {
            let target = self.base.target_side();
            (target, target)
        }
    }

    /// The patch rows and columns of one sample, and of the whole grid of the
    /// best resolution: `((sample rows, sample columns), (grid rows, grid
    /// columns))`.
    ///
    /// The reference's prompt road reads a sample's height and width off the
    /// tensor it made and hands them to `_get_number_of_features`: each over
    /// the patch size, times how often it goes into the best resolution. A
    /// sample that leaves the grid no row (it is higher than the best
    /// resolution, or lower than one patch) is counted by the target and the
    /// model's image size: the reference divides by zero there and gives no
    /// count.
    fn feature_grid(&self, original_size: (u32, u32)) -> ((u32, u32), (u32, u32)) {
        let patch_size = self.base.patch_size;
        let (sample_h, sample_w) = self.sample_size();
        let (best_w, best_h) = self.select_best_resolution(original_size);
        let (rows, columns) = (sample_h / patch_size, sample_w / patch_size);
        let grid_rows = rows * best_h.checked_div(sample_h).unwrap_or(0);
        if grid_rows != 0 {
            let grid_columns = columns * best_w.checked_div(sample_w).unwrap_or(0);
            return ((rows, columns), (grid_rows, grid_columns));
        }
        // 24 patches a side for 336/14; the grid shape in crops (e.g. 1x2 for
        // a 336x672 best resolution).
        let npatches = self.base.target_side() / patch_size;
        let (grid_w, grid_h) = self.get_anyres_grid_shape(original_size);
        ((npatches, npatches), (npatches * grid_h, npatches * grid_w))
    }

    /// Create a new LLaVA-NeXT processor with default settings.
    ///
    /// Default grid pinpoints are common LLaVA-NeXT resolutions.
    pub(crate) fn new() -> Self {
        Self {
            base: LlavaProcessor::new(),
            image_grid_pinpoints: DEFAULT_GRID_PINPOINTS.to_vec(),
        }
        .with_formula_side()
    }

    /// Create a processor from model config.
    pub(crate) fn from_config(config: &Value) -> Self {
        let base = LlavaProcessor::from_config(config);

        let grid_pinpoints = config
            .get("image_grid_pinpoints")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|p| {
                        let pair = p.as_array()?;
                        // HF config stores pinpoints as [height, width]
                        let h = pair.first()?.as_u64()? as u32;
                        let w = pair.get(1)?.as_u64()? as u32;
                        Some((w, h))
                    })
                    .collect()
            })
            .unwrap_or_else(|| DEFAULT_GRID_PINPOINTS.to_vec());

        Self {
            base,
            image_grid_pinpoints: grid_pinpoints,
        }
        .with_formula_side()
    }

    /// Select the best resolution from grid pinpoints for the given image.
    ///
    /// Minimizes wasted pixels while maximizing effective resolution.
    pub(crate) fn select_best_resolution(&self, original_size: (u32, u32)) -> (u32, u32) {
        select_best_resolution(original_size, &self.image_grid_pinpoints)
    }

    /// Get the grid shape (in crops) for anyres processing.
    ///
    /// Returns (grid_width, grid_height) — the number of 336×336 crops along
    /// each axis of the best-fit resolution. The token count reads it only
    /// for a sample that leaves the grid no row.
    pub(crate) fn get_anyres_grid_shape(&self, image_size: (u32, u32)) -> (u32, u32) {
        let (width, height) = self.select_best_resolution(image_size);
        (width / self.base.image_size, height / self.base.image_size)
    }

    /// Resize and pad image to target resolution, maintaining aspect ratio.
    fn resize_and_pad_image(&self, image: &DynamicImage, target: (u32, u32)) -> DynamicImage {
        resize_and_pad_image(image, target, self.base.transforms.filter)
    }

    /// Divide image into square crops of `side`.
    #[expect(
        clippy::unused_self,
        reason = "method logically belongs to the processor; keeps API consistent"
    )]
    fn divide_to_samples(&self, image: &DynamicImage, side: u32) -> Vec<DynamicImage> {
        divide_to_samples(image, side)
    }

    /// A patch's pixels as the model takes them: resized to the target size
    /// and center-cropped as configured (a crop of that size stays as it is).
    fn patch_pixels<'a>(&self, image: &'a DynamicImage) -> Cow<'a, DynamicImage> {
        let transforms = &self.base.transforms;
        let filter = transforms.filter;

        let target_size = self.base.target_side();

        // Resize patch to target size (a crop of that size stays as it is)
        let resized = if transforms.do_resize {
            resize_as_reference(image, target_size, target_size, filter)
        } else {
            Cow::Borrowed(image)
        };

        // Center crop if configured: a side longer than the crop is cut and
        // a side shorter than the crop is filled, as the reference does.
        if transforms.do_center_crop {
            if let Some((crop_h, crop_w)) = transforms.crop_size {
                crop_or_fill(resized, crop_w, crop_h)
            } else {
                resized
            }
        } else {
            resized
        }
    }
    /// Every image's samples, token count and size: what both forms of the
    /// encoder input are written from.
    fn samples(&self, images: &[&DynamicImage]) -> Result<NextSamples, TransformError> {
        TransformError::if_empty(images)?;

        let mut per_image: Vec<Vec<DynamicImage>> = Vec::with_capacity(images.len());
        let mut feature_token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());

        let filter = self.base.transforms.filter;
        let target_size = self.base.target_side();
        // The reference cuts squares of the crop height.
        let (sample_side, _) = self.sample_crop();

        for image in images {
            let original_size = image.dimensions();
            item_sizes.push(original_size);

            let best_resolution = self.select_best_resolution(original_size);
            let image_padded = self.resize_and_pad_image(image, best_resolution);
            let image_original_resize =
                resize_as_reference(image, target_size, target_size, filter).into_owned();

            let mut samples = vec![image_original_resize];
            samples.extend(self.divide_to_samples(&image_padded, sample_side));

            per_image.push(samples);

            feature_token_counts.push(self.calculate_num_tokens(original_size.0, original_size.1)?);
        }
        Ok(NextSamples {
            per_image,
            feature_token_counts,
            item_sizes,
        })
    }

    /// [`VisionPreProcessor::preprocess_wire`] through the table: the
    /// table's writer is made here and the walk is out of line.
    #[inline(always)]
    fn preprocess_wire_by_table(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let writer = WireWriter::of_table(&self.base.transforms.table, dtype)?;
        self.write_wire_by_table(images, &writer, dtype)
    }

    /// Every sample through `writer`'s tables, the answer written in place:
    /// out of line, so that its loop compiles alone, apart from the road
    /// choice and the writer's construction.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "the caller's answer is this `Option`, so the walk writes it in place"
    )]
    #[inline(never)]
    fn write_wire_by_table(
        &self,
        images: &[&DynamicImage],
        writer: &WireWriter,
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let transforms = &self.base.transforms;
        Some(self.samples(images).and_then(|samples| {
            let (wire, shape) = batch_patches_into_wire(&samples.per_image, writer, |sample| {
                self.patch_pixels(sample)
            })?;
            let norm = PixelNorm {
                channel_block: shape[3] * shape[4],
                ..transforms.norm
            };
            let encoder_input = EncoderInput::wire(wire, dtype, shape.to_vec(), norm)
                .map_err(TransformError::ShapeError)?;
            Ok(with_image_sizes(
                encoder_input,
                samples.feature_token_counts,
                samples.item_sizes,
            ))
        }))
    }

    /// Whether `preprocess_wire` tries the formula road for `dtype`: the
    /// `bfloat16` wire and a `formula_side` settled when the processor was
    /// made. One test of a stored field, the one choice of the road; the
    /// formula road still writes through the table when the sample size is
    /// not the stored side.
    #[inline(always)]
    fn takes_patch_formula(&self, dtype: EncoderDtype) -> bool {
        dtype == EncoderDtype::BFloat16 && self.base.transforms.formula_side.is_some()
    }

    /// The `bfloat16` wire written by the patch formula. Where the sample
    /// size is no longer the side the formula was settled for (the model
    /// geometry is a public field, so it can change after the processor was
    /// made), the table writes it. Out of line, and called last.
    #[inline(never)]
    fn preprocess_wire_by_formula(
        &self,
        images: &[&DynamicImage],
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let transforms = &self.base.transforms;
        let (Some(side), Some(formula)) = (transforms.formula_side, &transforms.patch_formula)
        else {
            return self.preprocess_wire_by_table(images, EncoderDtype::BFloat16);
        };
        if self.sample_size() != (side, side) {
            return self.preprocess_wire_by_table(images, EncoderDtype::BFloat16);
        }
        Some(self.samples(images).and_then(|samples| {
            let (wire, shape) =
                batch_patches_by_formula(&samples.per_image, formula, side, |sample| {
                    self.patch_pixels(sample)
                })?;
            let norm = PixelNorm {
                channel_block: shape[3] * shape[4],
                ..transforms.norm
            };
            let encoder_input =
                EncoderInput::wire(wire, EncoderDtype::BFloat16, shape.to_vec(), norm)
                    .map_err(TransformError::ShapeError)?;
            Ok(with_image_sizes(
                encoder_input,
                samples.feature_token_counts,
                samples.item_sizes,
            ))
        }))
    }
}

/// A LLaVA-NeXT batch before its encoder input is written, one entry an
/// image in each list.
struct NextSamples {
    /// The image's samples: the whole image resized, then the crops of its
    /// padded best resolution.
    per_image: Vec<Vec<DynamicImage>>,
    feature_token_counts: Vec<usize>,
    /// The image's own width and height.
    item_sizes: Vec<(u32, u32)>,
}

/// A LLaVA-NeXT batch's outputs around its encoder input: the token counts,
/// the sizes, and the `image_sizes` tensor as `[num_images, 2]` in (height,
/// width) order, matching the HF LlavaNextImageProcessor output format the
/// engine expects.
fn with_image_sizes(
    encoder_input: EncoderInput,
    feature_token_counts: Vec<usize>,
    item_sizes: Vec<(u32, u32)>,
) -> PreprocessedEncoderInputs {
    let num_images = item_sizes.len();
    let image_sizes_flat: Vec<i64> = item_sizes
        .iter()
        .flat_map(|&(w, h)| [h as i64, w as i64])
        .collect();
    let mut result =
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes);
    result.model_specific.insert(
        "image_sizes".to_string(),
        ModelSpecificValue::int_2d(image_sizes_flat, num_images, 2),
    );
    result
}

impl VisionPreProcessor for LlavaNextProcessor {
    fn default_mean(&self) -> [f64; 3] {
        CLIP_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        CLIP_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let samples = self.samples(images)?;

        // Build 5D encoder_input [num_images, max_patches, C, H, W] matching the
        // HF LlavaNextImageProcessor output the engine expects with Batched layout.
        let table = &self.base.transforms.table;
        let encoder_input = batch_patches(&samples.per_image, table, |sample| {
            self.patch_pixels(sample)
        })?;
        Ok(with_image_sizes(
            encoder_input.into(),
            samples.feature_token_counts,
            samples.item_sizes,
        ))
    }

    /// The batch written once in `dtype` through the crate's writer over the
    /// processor's table, the one the float path reads: every word is the
    /// float path's value narrowed, or its four bytes in `float32`, and no
    /// float tensor is made. Where `LlavaNextProcessor::takes_patch_formula`
    /// says so, the formula writes the samples instead of the table. `None`
    /// for `uint8` (the processor emits floats).
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        if self.takes_patch_formula(dtype) {
            return self.preprocess_wire_by_formula(images);
        }
        self.preprocess_wire_by_table(images, dtype)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        // The patch rows and columns of one sample and of the whole grid, by
        // the size a sample's tensor ends as.
        let ((sample_rows, sample_columns), (grid_rows, grid_columns)) =
            self.feature_grid((width, height));

        // Base feature tokens (from original resized image through ViT).
        // CLIP ViT produces a token for every patch of a sample plus CLS.
        // With vision_feature_select_strategy="default" CLS is removed,
        // leaving (image_size/patch_size)^2 = 576 features of a 336 sample.
        let base_features = sample_rows as usize * sample_columns as usize;

        // The unpadded feature dimensions as the reference's
        // `_get_unpadded_features` computes them: feature space (the grid's
        // rows and columns), the ratios in double precision, the
        // unpadded side rounded to seven decimals and truncated. Rounding it
        // moved the padding by one row on some sizes (1366x768: 1948 tokens
        // against the reference's 1850), and the engine refuses a request
        // whose placeholders do not match its own count.
        let current_w = f64::from(grid_columns);
        let current_h = f64::from(grid_rows);
        let aspect_ratio = f64::from(width) / f64::from(height);
        let current_aspect = current_w / current_h;

        let (feat_h, feat_w) = if aspect_ratio > current_aspect {
            // Landscape: the height is unpadded.
            let new_h = unpadded_side(f64::from(height) * (current_w / f64::from(width)));
            let padding = ((current_h - new_h) / 2.0).floor();
            (current_h - 2.0 * padding, current_w)
        } else {
            // Portrait or square: the width is unpadded.
            let new_w = unpadded_side(f64::from(width) * (current_h / f64::from(height)));
            let padding = ((current_w - new_w) / 2.0).floor();
            (current_h, current_w - 2.0 * padding)
        };

        let unpadded_features = (feat_h * feat_w) as usize;
        let newline_features = feat_h as usize; // one newline token per row

        Ok(unpadded_features + newline_features + base_features)
    }

    fn model_name(&self) -> &'static str {
        "llava-next"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        // LLaVA-NeXT has variable output size based on crops
        // Return the base patch size
        let size = self.base.target_side();
        Some((size, size))
    }
}

// ============================================================================
// Helper Functions (ported from mistral.rs)
// ============================================================================

/// Select the best resolution from possible resolutions for the given image size.
///
/// Minimizes wasted pixels while maximizing effective resolution.
fn select_best_resolution(
    original_size: (u32, u32),
    possible_resolutions: &[(u32, u32)],
) -> (u32, u32) {
    let (original_width, original_height) = original_size;
    let mut best_fit = (0, 0);
    // The reference's arithmetic: double precision, truncation to integers.
    let original_width_f = f64::from(original_width);
    let original_height_f = f64::from(original_height);
    let mut max_effective_resolution = 0_u32;
    let mut min_wasted_resolution = u32::MAX;

    for &(width, height) in possible_resolutions {
        let scale =
            (f64::from(width) / original_width_f).min(f64::from(height) / original_height_f);
        let (downscaled_width, downscaled_height) = (
            (original_width_f * scale) as u32,
            (original_height_f * scale) as u32,
        );
        let effective_resolution = std::cmp::min(
            downscaled_width * downscaled_height,
            original_width * original_height,
        );
        let wasted_resolution = width * height - effective_resolution;

        if effective_resolution > max_effective_resolution
            || (effective_resolution == max_effective_resolution
                && wasted_resolution < min_wasted_resolution)
        {
            best_fit = (width, height);
            max_effective_resolution = effective_resolution;
            min_wasted_resolution = wasted_resolution;
        }
    }
    best_fit
}

/// The reference's `int(round(x, 7))` for an unpadded side: rounded to seven
/// decimals, then truncated, so that a product one ulp under an integer counts
/// as that integer and anything else rounds down.
fn unpadded_side(value: f64) -> f64 {
    ((value * 1e7).round() / 1e7).floor()
}

/// Resize and pad image to target resolution, centering the image.
fn resize_and_pad_image(
    image: &DynamicImage,
    target: (u32, u32),
    filter: FilterType,
) -> DynamicImage {
    let (original_width, original_height) = image.dimensions();
    let (target_width, target_height) = target;

    // The reference's arithmetic: double precision, the ceiling to an integer.
    let scale_w = f64::from(target_width) / f64::from(original_width);
    let scale_h = f64::from(target_height) / f64::from(original_height);

    let (new_width, new_height) = if scale_w < scale_h {
        (
            target_width,
            std::cmp::min(
                (f64::from(original_height) * scale_w).ceil() as u32,
                target_height,
            ),
        )
    } else {
        (
            std::cmp::min(
                (f64::from(original_width) * scale_h).ceil() as u32,
                target_width,
            ),
            target_height,
        )
    };

    let resized = resize_as_reference(image, new_width, new_height, filter);
    let paste_x = (target_width - new_width) / 2;
    let paste_y = (target_height - new_height) / 2;

    // The paste onto the black canvas copies the stored colours: an alpha
    // channel is dropped the way the reference's RGB conversion drops it,
    // whatever the image's size (the reference resize hands a same-size
    // image back as it is), so no layout blends over the canvas.
    let rgb = match &*resized {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
        other => Cow::Owned(other.to_rgb8()),
    };
    DynamicImage::ImageRgb8(paste_rgb(
        &rgb,
        target_width,
        target_height,
        paste_x,
        paste_y,
        [0, 0, 0],
    ))
}

/// The size of the reference's shortest-edge resize: the shorter side becomes
/// `size` and the longer side `size * long / short` truncated to an integer
/// (the reference's `int()`), not rounded. One pixel on the long side moves
/// every sample of the resize and the center crop with it.
fn shortest_edge_size((width, height): (u32, u32), size: u32) -> (u32, u32) {
    let (short, long) = if width <= height {
        (width, height)
    } else {
        (height, width)
    };
    let long = ((u64::from(size) * u64::from(long)) as f64 / f64::from(short)) as u32;
    if width <= height {
        (size, long)
    } else {
        (long, size)
    }
}

/// The reference's resize of a decoded image to `width` x `height`: the image
/// itself when it already has that size (the reference returns it untouched),
/// the torchvision `uint8` antialiased bicubic for a bicubic `filter` (the
/// kernel the family's reference processors run on the bytes, which the SIMD
/// Catmull-Rom parts from by one to ten levels on a tenth of the pixels), the
/// same resize with the triangle kernel for a bilinear `filter` (it resizes
/// the width first and rounds to bytes before the height; the SIMD resizer
/// takes the height first, one level off on a fifth to a quarter of the
/// values of a noise image) and the SIMD resizer for the other filters.
fn resize_as_reference(
    image: &DynamicImage,
    width: u32,
    height: u32,
    filter: FilterType,
) -> Cow<'_, DynamicImage> {
    if image.dimensions() == (width, height) {
        return Cow::Borrowed(image);
    }
    Cow::Owned(match filter {
        FilterType::CatmullRom => resize_bicubic_torch_aa(image, width, height),
        FilterType::Triangle => resize_bilinear_torch_aa(image, width, height),
        FilterType::Nearest | FilterType::Gaussian | FilterType::Lanczos3 => {
            resize(image, width, height, filter)
        }
    })
}

/// Divide image into square crops of `side`.
fn divide_to_samples(image: &DynamicImage, side: u32) -> Vec<DynamicImage> {
    let (width, height) = image.dimensions();
    let mut samples = Vec::new();

    for y in (0..height).step_by(side as usize) {
        for x in (0..width).step_by(side as usize) {
            let patch = match image {
                // Row copies out of the image's own bytes; the generic crop
                // fills a zeroed image pixel by pixel.
                DynamicImage::ImageRgb8(rgb) => {
                    DynamicImage::ImageRgb8(crop_rgb(rgb, x, y, side, side))
                }
                other => other.crop_imm(x, y, side, side),
            };
            samples.push(patch);
        }
    }
    samples
}

/// The center crop of the reference's default backend, of an image to
/// `crop_w` x `crop_h`: a side longer than the crop is cut around its middle,
/// and a side shorter than the crop is filled with zero bytes, the lower
/// half of the gap before the image. The reference fills before it rescales
/// and normalizes, so a filled pixel reads as a black one. An image of the
/// crop's size stays as it is.
fn crop_or_fill(image: Cow<'_, DynamicImage>, crop_w: u32, crop_h: u32) -> Cow<'_, DynamicImage> {
    let (width, height) = image.dimensions();
    if (width, height) == (crop_w, crop_h) {
        return image;
    }
    let cut = if width > crop_w || height > crop_h {
        Cow::Owned(center_crop(&image, crop_w, crop_h))
    } else {
        image
    };
    let (width, height) = cut.dimensions();
    if (width, height) == (crop_w, crop_h) {
        return cut;
    }
    let rgb = match &*cut {
        DynamicImage::ImageRgb8(rgb) => Cow::Borrowed(rgb),
        other => Cow::Owned(other.to_rgb8()),
    };
    Cow::Owned(DynamicImage::ImageRgb8(paste_rgb(
        &rgb,
        crop_w,
        crop_h,
        (crop_w - width) / 2,
        (crop_h - height) / 2,
        [0, 0, 0],
    )))
}

/// The batch tensor `[num_images, max_patches, 3, h, w]`, `max_patches` the
/// widest image's patch count: every image's patches in order, then zero
/// patches up to that width. `pixels` gives a sample's pixels as the model
/// takes them, and their floats go through `table` straight into the batch's
/// buffer, every element written once (a tensor per patch was zero-filled,
/// written and then copied here: three passes over floats that take one). A
/// patch of another shape than the first is refused rather than broadcast
/// into its slot.
fn batch_patches<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    table: &[[f32; 256]; 3],
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<ndarray::Array5<f32>, TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    // The batch's patch shape is the first patch's, read before any float is
    // written so that the buffer is allocated once at its size.
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    let Some((w, h)) = first.as_ref().map(|patch| patch.dimensions()) else {
        return Err(TransformError::EmptyBatch);
    };
    let shape = [num_images, max_patches, 3, h as usize, w as usize];
    let len = batch_len(&shape, 1, "LLaVA-NeXT patch output")?;
    // A factor of `len`, which fits: both counts are at least one.
    let patch_len = 3 * h as usize * w as usize;
    // From the float pool: the batch is sent from another thread than this
    // one, and its storage comes round by the pool's shelf.
    let mut data = scratch::try_take_f32_cap(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    for samples in samples_per_image {
        for sample in samples {
            // The first patch's pixels are the ones its shape was read from.
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            extend_planes_by_table(&mut data, &raw, table);
        }
        data.resize(data.len() + (max_patches - samples.len()) * patch_len, 0.0);
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds num_images * max_patches * 3 * h * w elements by construction"
    )]
    let tensor =
        ndarray::Array5::from_shape_vec(shape, data).expect("patch tensor matches its shape");
    Ok(tensor)
}

/// [`batch_patches`] written once through `writer` in its dtype: every
/// patch's three planes straight into a pooled wire, the missing patches of
/// an image as the zero words of the float path's zero padding. Its shape is
/// `[num_images, max_patches, 3, h, w]`; a patch of another shape than the
/// first is refused as there.
fn batch_patches_into_wire<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    writer: &WireWriter,
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<(Vec<u8>, [usize; 5]), TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    let Some((w, h)) = first.as_ref().map(|patch| patch.dimensions()) else {
        return Err(TransformError::EmptyBatch);
    };
    let shape = [num_images, max_patches, 3, h as usize, w as usize];
    let len = batch_len(&shape, writer.element_size(), "LLaVA-NeXT patch output")?;
    // A factor of `len`, which fits: both counts are at least one.
    let plane_bytes = h as usize * w as usize * writer.element_size();
    // A pooled buffer: its bytes are a previous request's until the planes
    // and the padding are written, and the two cover it.
    let mut wire = buffer_pool::try_take(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    let mut planes = wire.chunks_exact_mut(plane_bytes.max(1));
    for samples in samples_per_image {
        for sample in samples {
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (w, h) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {h}, {w}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            let (rgb, _) = raw.as_chunks::<3>();
            for (channel, plane) in planes.by_ref().take(3).enumerate() {
                writer.write_channel(plane, rgb, channel);
            }
        }
        for plane in planes.by_ref().take(3 * (max_patches - samples.len())) {
            plane.fill(0);
        }
    }
    Ok((wire, shape))
}

/// [`batch_patches_into_wire`] through `formula`, in `bfloat16`: each patch
/// is the one patch of a [`PatchGrid`] of `side`, whose planes are the
/// wire's, and the missing patches of an image are zero words, plane by
/// plane. The samples are cut at the sample size, `side` square, and a patch
/// of another shape is refused as the table walk refuses one unlike the
/// first; so every patch fits the grid and the formula writes it whole.
fn batch_patches_by_formula<'a>(
    samples_per_image: &'a [Vec<DynamicImage>],
    formula: &PatchFormula,
    side: u32,
    mut pixels: impl FnMut(&'a DynamicImage) -> Cow<'a, DynamicImage>,
) -> Result<(Vec<u8>, [usize; 5]), TransformError> {
    let num_images = samples_per_image.len();
    let max_patches = samples_per_image.iter().map(Vec::len).max().unwrap_or(0);
    if max_patches == 0 {
        return Err(TransformError::EmptyBatch);
    }
    // The side is known before any patch is, so a batch `usize` cannot count
    // is refused here, before a patch takes its buffers.
    let shape = [num_images, max_patches, 3, side as usize, side as usize];
    let element_size = EncoderDtype::BFloat16.element_size();
    let len = batch_len(&shape, element_size, "LLaVA-NeXT patch output")?;
    // A factor of `len`, which fits: every count is at least one.
    let plane_bytes = side as usize * side as usize * element_size;
    let grid = PatchGrid {
        image: (side as usize, side as usize),
        grid: (1, 1),
        patch: side as usize,
    };
    // The first patch is prepared before the wire is reserved, as the table
    // walk prepares it, so that a wire the allocator cannot give is refused
    // after the patch's own buffers are taken and not met in them.
    let mut first = samples_per_image.iter().flatten().next().map(&mut pixels);
    // A pooled buffer: its bytes are a previous request's until the patches
    // and the padding are written, and the two cover it.
    let mut wire = buffer_pool::try_take(len).map_err(|error| {
        TransformError::ReserveRefused(format!("cannot reserve LLaVA-NeXT patch output: {error}"))
    })?;
    let mut patches = wire.chunks_exact_mut(3 * plane_bytes);
    for samples in samples_per_image {
        for (sample, cells) in samples.iter().zip(patches.by_ref()) {
            let patch = first.take().unwrap_or_else(|| pixels(sample));
            let (patch_w, patch_h) = patch.dimensions();
            if (patch_w, patch_h) != (side, side) {
                return Err(TransformError::InvalidShape {
                    expected: format!("[3, {side}, {side}]"),
                    actual: vec![3, patch_h as usize, patch_w as usize],
                });
            }
            let (_, _, raw) = rgb_bytes(&patch);
            formula.write(cells, &raw, &grid);
        }
        for cells in patches.by_ref().take(max_patches - samples.len()) {
            for plane in cells.chunks_exact_mut(plane_bytes) {
                plane.fill(0);
            }
        }
    }
    Ok((wire, shape))
}

/// Pixels the patch formula gathers in one step of a row.
const PATCH_FORMULA_STEP: u32 = 16;

/// Whether a `width` x `height` patch is written with the patch formula
/// rather than through the tables: a square whose side is a whole number of
/// the formula's steps, and not empty. A row with a partial step pays a
/// whole step and a cut store for it, which on small sides is slower than
/// the table walk, so such a side keeps the walk. Sides of whole steps from
/// 16 to 512 were measured at fewer instructions than the table walk and no
/// slower.
fn takes_the_patch_formula(width: u32, height: u32) -> bool {
    width == height && width > 0 && width.is_multiple_of(PATCH_FORMULA_STEP)
}

/// The length of a batch buffer of `shape`'s elements, `element_size` units
/// each: the float tensor in elements (`1`), the wire in bytes. The reserve's
/// refusal when `usize` cannot count it: a wrapped length would reserve less
/// than the patches written.
fn batch_len<const R: usize>(
    shape: &[usize; R],
    element_size: usize,
    what: &str,
) -> Result<usize, TransformError> {
    shape
        .iter()
        .try_fold(element_size, |n, &d| n.checked_mul(d))
        .ok_or_else(|| {
            TransformError::ReserveRefused(format!(
                "cannot reserve {what}: {shape:?} overflows usize"
            ))
        })
}

#[cfg(test)]
mod tests {
    use image::{GrayImage, Rgb, RgbImage};

    use super::*;
    use crate::test_support::{create_test_image, gradient_rgb, hex, lcg_bytes, lcg_rgb_image};

    #[test]
    fn test_llava_processor_default() {
        let processor = LlavaProcessor::new();
        assert_eq!(processor.patch_size, 14);
        assert_eq!(processor.image_size, 336);
        assert_eq!(processor.aspect_ratio, ImageAspectRatio::Square);
    }

    #[test]
    fn test_llava_processor_with_pad() {
        let processor = LlavaProcessor::new_with_pad();
        assert_eq!(processor.patch_size, 14);
        assert_eq!(processor.image_size, 336);
        assert_eq!(processor.aspect_ratio, ImageAspectRatio::Pad);
    }

    #[test]
    fn test_llava_token_calculation() {
        let processor = LlavaProcessor::new();

        // 336 / 14 = 24, 24 * 24 = 576
        let tokens = processor.calculate_num_tokens(336, 336).unwrap();
        assert_eq!(tokens, 576);
    }

    #[test]
    fn test_llava_preprocess_square() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(true),
            do_normalize: Some(true),
            image_mean: Some(CLIP_MEAN.to_vec()),
            image_std: Some(CLIP_STD.to_vec()),
            ..Default::default()
        };
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(336, 336, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
        assert_eq!(result.feature_token_counts[0], 576);
    }

    #[test]
    fn test_llava_preprocess_rectangular_square_mode() {
        // Square mode (default): resize shortest edge, center crop
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(true),
            do_normalize: Some(true),
            size: Some([("shortest_edge".to_string(), 336)].into_iter().collect()),
            crop_size: Some(
                [("height".to_string(), 336), ("width".to_string(), 336)]
                    .into_iter()
                    .collect(),
            ),
            ..Default::default()
        };
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);

        // Tall image - should be resized so shortest edge = 336, then center cropped
        let image = create_test_image(200, 400, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
    }

    #[test]
    fn test_llava_preprocess_rectangular_pad_mode() {
        // Pad mode: expand to square with mean padding, then resize
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaProcessor::new_with_pad().with_preprocessor_config(&config);

        // Tall image should be padded to square first
        let image = create_test_image(200, 400, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.batch_size(), 1);
        // After expand_to_square: 400x400, then resize to 336x336
        assert_eq!(result.height().unwrap(), 336);
        assert_eq!(result.width().unwrap(), 336);
    }

    /// The pad mode holds each path to the buffer it builds, against the
    /// allocation limit of the image decoder: the square path refuses a
    /// square past it, and the x86-64 path of an RGB image, whose rows have
    /// the target width, serves what fits and leaves the rest to the square.
    #[test]
    fn a_thin_images_pad_is_held_to_the_decoders_allocation_limit() {
        let processor = LlavaProcessor::new_with_pad();
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(limit, 512 * 1024 * 1024);
        // The last square inside the limit and the first past it.
        assert_eq!(
            buffer_over_decoder_limit(13_377, 13_377, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(13_378, 13_378, RGB_PIXEL_BYTES),
            Some((536_912_652, limit))
        );
        // A gray strip takes the square path on every target.
        let gray = DynamicImage::new_luma8(13_378, 1);
        let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
        assert!(
            error.contains(
                "13378x1 image pads a 13378x13378 square with a buffer of 536912652 bytes"
            ),
            "{error}"
        );
        // With the resize off the square becomes the float tensor: a strip
        // whose square fits at three bytes a pixel is refused at twelve.
        assert_eq!(
            buffer_over_decoder_limit(6_688, 6_688, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_689, 6_689, RGB_PIXEL_BYTES),
            None
        );
        let mut unresized = LlavaProcessor::new_with_pad();
        unresized.transforms.do_resize = false;
        let strip = DynamicImage::new_luma8(6_689, 1);
        let error = unresized.preprocess(&[&strip]).unwrap_err().to_string();
        assert!(
            error.contains("6689x1 image pads a 6689x6689 square with a buffer of 536912652 bytes"),
            "{error}"
        );
        // An RGB strip whose rows at the target width pass the limit too.
        assert!(buffer_over_decoder_limit(336, 532_611, RGB_PIXEL_BYTES).is_some());
        let long = DynamicImage::new_rgb8(532_611, 1);
        assert!(processor.preprocess(&[&long]).is_err());
        // An RGB strip whose square passes the limit and whose rows fit it:
        // x86-64 serves it, every other target refuses it.
        let thin = DynamicImage::new_rgb8(13_378, 1);
        assert_eq!(
            processor.preprocess(&[&thin]).is_ok(),
            cfg!(target_arch = "x86_64")
        );
    }

    /// With the resize off the image keeps its size into the float tensor, at
    /// twelve bytes a pixel where a gray source holds one: the tensor is held
    /// to the allocation limit of the image decoder, in the pad mode for a
    /// square source and in the square mode with the crop off.
    #[test]
    fn a_kept_images_float_tensor_is_held_to_the_decoders_allocation_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(
            buffer_over_decoder_limit(6_688, 6_688, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_689, 6_689, TENSOR_PIXEL_BYTES),
            Some((536_912_652, limit))
        );
        let gray = DynamicImage::new_luma8(6_689, 6_689);
        let mut padded = LlavaProcessor::new_with_pad();
        padded.transforms.do_resize = false;
        let mut cropless = LlavaProcessor::new();
        cropless.transforms.do_resize = false;
        cropless.transforms.do_center_crop = false;
        for processor in [&padded, &cropless] {
            let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
            assert!(
                error.contains("6689x6689 image becomes a float tensor of 536912652 bytes"),
                "{error}"
            );
        }
    }

    /// A side of 6700: its resize in RGB fits the allocation limit of the
    /// image decoder, its float tensor does not.
    fn assert_a_6700_tensor_alone_passes_the_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(
            buffer_over_decoder_limit(13_400, 6_700, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(6_700, 6_700, TENSOR_PIXEL_BYTES),
            Some((538_680_000, limit))
        );
    }

    /// The fast path of the pad mode emits the float tensor of the target
    /// square at once: it holds that tensor to the limit by the plan alone,
    /// before it resizes anything, on every target. A 2x1 image takes that
    /// path; a square one needs no pad and takes the plain resize.
    #[test]
    fn the_pad_fast_paths_float_tensor_is_held_before_it_runs() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut processor = LlavaProcessor::new_with_pad();
        processor.transforms.target_size = Some((6_700, 6_700));
        processor.transforms.filter = FilterType::CatmullRom;
        let wide = DynamicImage::new_rgb8(2, 1);
        let error = processor.preprocess(&[&wide]).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    /// The crop path of the square mode emits the float tensor of the crop
    /// at once: it holds that tensor to the limit by the plan alone, before
    /// it resizes anything. A 2x1 image resizes to 13400x6700 and keeps its
    /// crop of 6700x6700.
    #[test]
    fn the_crop_paths_float_tensor_is_held_before_it_runs() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut processor = LlavaProcessor::new();
        processor.transforms.target_size = Some((6_700, 6_700));
        processor.transforms.center_crop = Some((6_700, 6_700));
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::CatmullRom;
        let wide = DynamicImage::new_rgb8(2, 1);
        let error = processor.preprocess(&[&wide]).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    /// The count holds the float tensor of a size as the preprocessing does,
    /// by the size alone: the kept image at the two sides of the limit and
    /// the square of a pad target past it. No image is built.
    #[test]
    fn the_count_holds_the_float_tensor_by_the_size_alone() {
        assert_a_6700_tensor_alone_passes_the_limit();
        let mut padded = LlavaProcessor::new_with_pad();
        padded.transforms.do_resize = false;
        let mut cropless = LlavaProcessor::new();
        cropless.transforms.do_resize = false;
        cropless.transforms.do_center_crop = false;
        for processor in [&padded, &cropless] {
            assert_eq!(
                processor.calculate_num_tokens(6_688, 6_688).unwrap(),
                processor.grid_tokens(6_688, 6_688)
            );
            let error = processor
                .calculate_num_tokens(6_689, 6_689)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("6689x6689 image becomes a float tensor of 536912652 bytes"),
                "{error}"
            );
        }
        let mut target = LlavaProcessor::new_with_pad();
        target.transforms.target_size = Some((6_700, 6_700));
        let error = target.calculate_num_tokens(2, 1).unwrap_err().to_string();
        assert!(
            error.contains("6700x6700 image becomes a float tensor of 538680000 bytes"),
            "{error}"
        );
    }

    /// The square mode holds its whole resize to the allocation limit of the
    /// image decoder on every target, ahead of the crop: a strip at the two
    /// sides of the limit, by the plan alone (no resize is built).
    #[test]
    fn a_thin_images_resize_is_held_to_the_decoders_allocation_limit() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(shortest_edge_size((1, 1_585), 336), (336, 532_560));
        assert_eq!(
            buffer_over_decoder_limit(336, 532_560, RGB_PIXEL_BYTES),
            None
        );
        assert_eq!(shortest_edge_size((1, 1_586), 336), (336, 532_896));
        assert_eq!(
            buffer_over_decoder_limit(336, 532_896, RGB_PIXEL_BYTES),
            Some((537_159_168, limit))
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::CatmullRom;
        let thin = DynamicImage::new_rgb8(1, 1_586);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x1586 image resizes to 336x532896 with a buffer of 537159168 bytes"),
            "{error}"
        );
        // The bicubic and bilinear resizes build RGB from any source: a gray
        // strip is counted at three bytes a pixel, not at its own one.
        assert_eq!(buffer_over_decoder_limit(336, 532_896, 1), None);
        let gray = DynamicImage::new_luma8(1, 1_586);
        for filter in [FilterType::CatmullRom, FilterType::Triangle] {
            processor.transforms.filter = filter;
            let error = processor.preprocess(&[&gray]).unwrap_err().to_string();
            assert!(
                error.contains(
                    "1x1586 image resizes to 336x532896 with a buffer of 537159168 bytes"
                ),
                "{filter:?}: {error}"
            );
        }
    }

    /// A filter other than the bicubic and bilinear ones resizes in the pixel
    /// layout of the source, so an image that kept its alpha channel is counted at four
    /// bytes a pixel: the four-byte line at its two sides, by the plan alone,
    /// and a strip under the RGB line refused past the four-byte one.
    #[test]
    fn a_thin_images_resize_is_counted_in_its_own_pixel_layout() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(buffer_over_decoder_limit(336, 399_457, 4), None);
        assert_eq!(
            buffer_over_decoder_limit(336, 399_458, 4),
            Some((536_871_552, limit))
        );
        assert_eq!(shortest_edge_size((1, 1_189), 336), (336, 399_504));
        assert_eq!(
            buffer_over_decoder_limit(336, 399_504, RGB_PIXEL_BYTES),
            None
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = true;
        processor.transforms.filter = FilterType::Lanczos3;
        let thin = DynamicImage::new_rgba8(1, 1_189);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x1189 image resizes to 336x399504 with a buffer of 536933376 bytes"),
            "{error}"
        );
    }

    /// With the crop off the float tensor of the whole resize is built, at
    /// four times the bytes of its RGB resize: it is the buffer held, its line
    /// at its two sides by the plan alone, and a strip under the RGB line
    /// refused past it.
    #[test]
    fn a_thin_images_float_tensor_is_held_with_the_crop_off() {
        let limit = image::Limits::default().max_alloc.unwrap();
        assert_eq!(TENSOR_PIXEL_BYTES, 12);
        assert_eq!(
            buffer_over_decoder_limit(336, 133_152, TENSOR_PIXEL_BYTES),
            None
        );
        assert_eq!(
            buffer_over_decoder_limit(336, 133_153, TENSOR_PIXEL_BYTES),
            Some((536_872_896, limit))
        );
        assert_eq!(shortest_edge_size((1, 397), 336), (336, 133_392));
        assert_eq!(
            buffer_over_decoder_limit(336, 133_392, RGB_PIXEL_BYTES),
            None
        );
        let mut processor = LlavaProcessor::new();
        processor.transforms.do_center_crop = false;
        processor.transforms.filter = FilterType::CatmullRom;
        let thin = DynamicImage::new_rgb8(1, 397);
        let error = processor.preprocess(&[&thin]).unwrap_err().to_string();
        assert!(
            error.contains("1x397 image resizes to 336x133392 with a buffer of 537836544 bytes"),
            "{error}"
        );
    }

    #[test]
    fn test_select_best_resolution() {
        let pinpoints = vec![(336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008)];

        // Square image should pick square resolution
        let best = select_best_resolution((500, 500), &pinpoints);
        assert_eq!(best, (672, 672));

        // Wide image should pick wide resolution
        let best = select_best_resolution((800, 400), &pinpoints);
        assert_eq!(best, (672, 336));

        // Tall image should pick tall resolution
        let best = select_best_resolution((400, 800), &pinpoints);
        assert_eq!(best, (336, 672));
    }

    #[test]
    fn test_llava_next_processor_default() {
        let processor = LlavaNextProcessor::new();
        assert!(!processor.image_grid_pinpoints.is_empty());
        assert_eq!(processor.base.patch_size, 14);
    }

    #[test]
    fn test_llava_next_preprocess() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(500, 500, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        // 5D: [num_images=1, num_patches, C, H, W]
        assert_eq!(result.batch_size(), 1);
        // Should have multiple patches (original + crops) in the second dimension
        assert!(result.encoder_input.shape()[1] > 1);
    }

    /// The anyres cut is a square of the crop height, whatever the crop
    /// width: a 672x672 image gives four samples beside the resized
    /// original, each center-cropped to the crop.
    #[test]
    fn the_anyres_cut_is_a_square_of_the_crop_height() {
        let config = PreProcessorConfig::from_json(
            r#"{"crop_size": {"height": 336, "width": 224}, "do_center_crop": true,
                "do_resize": true, "size": {"shortest_edge": 336}}"#,
        )
        .unwrap();
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);

        let image = create_test_image(672, 672, Rgb([128, 128, 128]));
        let result = processor.preprocess(&[&image]).unwrap();

        assert_eq!(result.encoder_input.shape(), &[1, 5, 3, 336, 224]);
    }

    #[test]
    fn test_divide_to_samples() {
        let image = create_test_image(672, 672, Rgb([128, 128, 128]));
        let samples = divide_to_samples(&image, 336);

        // 672x672 / 336x336 = 2x2 = 4 patches
        assert_eq!(samples.len(), 4);

        for sample in &samples {
            assert_eq!(sample.width(), 336);
            assert_eq!(sample.height(), 336);
        }
    }

    /// An image whose bytes vary with the position: a misplaced byte shows.
    fn gradient(width: u32, height: u32, seed: usize) -> RgbImage {
        RgbImage::from_raw(
            width,
            height,
            gradient_rgb(width as usize, height as usize, seed),
        )
        .expect("gradient size")
    }

    #[test]
    fn the_padded_image_is_the_generic_paste_on_black() {
        // A wide image (padded above and below) and a tall one (padded on
        // the sides), each resized the way the processor resizes it and
        // pasted with the generic paste onto a zeroed canvas.
        for (width, height, target) in [(100u32, 40u32, (672u32, 336u32)), (40, 100, (336, 672))] {
            let image = DynamicImage::ImageRgb8(gradient(width, height, 3));
            let padded = resize_and_pad_image(&image, target, FilterType::CatmullRom);
            let (scale_w, scale_h) = (
                target.0 as f64 / width as f64,
                target.1 as f64 / height as f64,
            );
            let (new_w, new_h) = if scale_w < scale_h {
                (
                    target.0,
                    ((height as f64 * scale_w).ceil() as u32).min(target.1),
                )
            } else {
                (
                    ((width as f64 * scale_h).ceil() as u32).min(target.0),
                    target.1,
                )
            };
            let resized = resize_as_reference(&image, new_w, new_h, FilterType::CatmullRom);
            let mut expected = DynamicImage::new_rgb8(target.0, target.1);
            image::imageops::overlay(
                &mut expected,
                &*resized,
                i64::from((target.0 - new_w) / 2),
                i64::from((target.1 - new_h) / 2),
            );
            assert_eq!(padded.dimensions(), (target.0, target.1));
            assert_eq!(padded.as_bytes(), expected.as_bytes(), "{width}x{height}");
        }
    }

    #[test]
    fn an_image_with_alpha_is_pasted_by_its_stored_colours_at_every_size() {
        // A same-size image comes back from the reference resize as it is, a
        // resized one as RGB: both canvases hold the stored colours, the alpha
        // dropped as the reference's RGB conversion drops it, not blended over
        // the black canvas.
        for (width, height) in [(672u32, 672u32), (673, 672)] {
            let rgba = image::RgbaImage::from_fn(width, height, |x, y| {
                image::Rgba([(x % 256) as u8, (y % 256) as u8, 200, 0])
            });
            let opaque = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba.clone()).to_rgb8());
            let padded = resize_and_pad_image(
                &DynamicImage::ImageRgba8(rgba),
                (672, 672),
                FilterType::CatmullRom,
            );
            let expected = resize_and_pad_image(&opaque, (672, 672), FilterType::CatmullRom);
            assert_eq!(padded.as_bytes(), expected.as_bytes(), "{width}x{height}");
        }
    }

    #[test]
    fn the_crops_are_the_generic_crops() {
        // A grid of whole crops, a grid the image's edges clip, a column.
        for (width, height) in [(672, 672), (700, 500), (336, 1008)] {
            let image = DynamicImage::ImageRgb8(gradient(width, height, 5));
            let samples = divide_to_samples(&image, 336);
            let mut expected = Vec::new();
            for y in (0..height).step_by(336) {
                for x in (0..width).step_by(336) {
                    expected.push(image.crop_imm(x, y, 336, 336));
                }
            }
            assert_eq!(samples.len(), expected.len(), "{width}x{height}");
            for (sample, expected) in samples.iter().zip(&expected) {
                assert_eq!(
                    sample.dimensions(),
                    expected.dimensions(),
                    "{width}x{height}"
                );
                assert_eq!(sample.as_bytes(), expected.as_bytes(), "{width}x{height}");
            }
        }
    }

    #[test]
    fn a_patch_of_another_shape_is_refused_not_broadcast() {
        // A one-pixel-wide patch after a full one: a zeroed tensor's assign
        // would have broadcast it across its slot; the batch refuses it.
        let samples = vec![vec![
            DynamicImage::ImageRgb8(gradient(336, 336, 3)),
            DynamicImage::ImageRgb8(gradient(1, 336, 5)),
        ]];
        let processor = LlavaNextProcessor::new();
        assert!(matches!(
            batch_patches(&samples, &processor.base.transforms.table, Cow::Borrowed),
            Err(TransformError::InvalidShape { .. })
        ));
    }

    #[test]
    fn the_batch_tensor_holds_every_patch_and_zero_padding() {
        let config = PreProcessorConfig {
            do_resize: Some(true),
            do_center_crop: Some(false),
            do_normalize: Some(true),
            ..Default::default()
        };
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        // A square image takes the square grid (four crops and the base
        // image); a small wide one a two-crop grid, padded to the square's
        // patch count in the batch.
        let square = DynamicImage::ImageRgb8(gradient(500, 500, 7));
        let wide = DynamicImage::ImageRgb8(gradient(100, 50, 11));
        let result = processor.preprocess(&[&square, &wide]).unwrap();
        let tensor = result.encoder_input.as_f32();
        assert_eq!(tensor.shape(), &[2, 5, 3, 336, 336]);

        // The zeroed form: a zero tensor with every patch assigned.
        let filter = processor.base.transforms.filter;
        let mut expected = ndarray::Array5::<f32>::zeros((2, 5, 3, 336, 336));
        for (i, image) in [&square, &wide].into_iter().enumerate() {
            let best_resolution = processor.select_best_resolution(image.dimensions());
            let padded = processor.resize_and_pad_image(image, best_resolution);
            let mut samples = vec![resize_as_reference(image, 336, 336, filter).into_owned()];
            samples.extend(processor.divide_to_samples(&padded, 336));
            for (j, sample) in samples.iter().enumerate() {
                expected
                    .slice_mut(ndarray::s![i, j, .., .., ..])
                    .assign(&to_tensor_by_table(
                        &processor.patch_pixels(sample),
                        &processor.base.transforms.table,
                    ));
            }
        }
        assert_eq!(tensor.as_slice().unwrap(), expected.as_slice().unwrap());
    }

    /// Writes `batch` in one pass through LLaVA-NeXT's `preprocess_wire` and
    /// in two through `preprocess` and the write, in every float dtype, and
    /// holds the two to the same bytes and the same outputs around them.
    fn assert_the_next_wire_is_the_written_tensor(
        processor: &LlavaNextProcessor,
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

    /// LLaVA-NeXT's one-pass wire against the float path written out, byte
    /// for byte, in `bfloat16`, `float16` and `float32`: odd sizes, a thin and
    /// a tall image, one at the sample size, a gray and a translucent image, a
    /// batch whose images cut different patch counts (the zero padding), the
    /// reference config, a crop that is no square, and the config's own mean,
    /// std and flags.
    #[test]
    fn the_llava_next_one_pass_wire_is_the_float_tensor_written_in_every_dtype() {
        let gray =
            DynamicImage::ImageLuma8(GrayImage::from_raw(99, 101, lcg_bytes(99 * 101, 7)).unwrap());
        let translucent = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(121, 90, lcg_bytes(121 * 90 * 4, 8)).unwrap(),
        );
        let odd = lcg_rgb_image(333, 197, 1);
        let thin = lcg_rgb_image(1001, 77, 2);
        let tall = lcg_rgb_image(77, 1001, 3);
        let exact = lcg_rgb_image(336, 336, 4);
        let wide = lcg_rgb_image(1000, 400, 5);
        let square = lcg_rgb_image(700, 700, 6);

        let default = LlavaNextProcessor::new();
        let patches =
            |image: &DynamicImage| default.preprocess(&[image]).unwrap().encoder_input.shape()[1];
        assert!(
            patches(&wide) < patches(&square),
            "the batch below pads its first image"
        );
        for (case, batch) in [
            ("333x197", vec![&odd]),
            ("1001x77", vec![&thin]),
            ("77x1001", vec![&tall]),
            ("336x336", vec![&exact]),
            ("gray 99x101", vec![&gray]),
            ("rgba 121x90", vec![&translucent]),
            ("a batch of two patch counts", vec![&wide, &square]),
        ] {
            assert_the_next_wire_is_the_written_tensor(&default, &batch, case);
        }

        let reference = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        assert_the_next_wire_is_the_written_tensor(
            &reference,
            &[&odd, &square],
            "reference config",
        );
        assert_the_next_wire_is_the_written_tensor(
            &anyres_with_crop(224, 300),
            &[&odd],
            "crop 224x300",
        );
        let own_norm = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            image_mean: Some(vec![0.25, 0.5, 0.75]),
            image_std: Some(vec![0.125, 0.25, 0.375]),
            ..reference_config()
        });
        assert_the_next_wire_is_the_written_tensor(&own_norm, &[&odd], "own mean and std");
        let raw = LlavaNextProcessor::new().with_preprocessor_config(&PreProcessorConfig {
            do_rescale: Some(false),
            do_normalize: Some(false),
            ..reference_config()
        });
        assert_the_next_wire_is_the_written_tensor(&raw, &[&odd], "no rescale or normalize");
    }

    /// A LLaVA-NeXT processor whose samples are `height` x `width`: the
    /// crop's size, cut as squares of its height from pinpoints of one and
    /// two such squares, and resized to the longer side first.
    fn of_sample(height: u32, width: u32) -> LlavaNextProcessor {
        let model = serde_json::json!({
            "image_grid_pinpoints": [[height, 2 * height], [2 * height, height], [2 * height, 2 * height]],
            "vision_config": {"image_size": height.max(width), "patch_size": 1},
        });
        let mut config = crop_config(height, width);
        config.size = Some(
            [("shortest_edge".to_string(), height.max(width))]
                .into_iter()
                .collect(),
        );
        LlavaNextProcessor::from_configs(&model, &config)
    }

    /// The one-pass wire against the float path written out, byte for byte,
    /// in every float dtype, on square samples of every side from 1 to 48
    /// (the formula at 16, 32 and 48, the table walk at every side with a
    /// partial step) and on samples that are no square: a batch of an image that cuts
    /// three samples before one that cuts five (the padding), a 1x1 image,
    /// and a thin and a tall one.
    #[test]
    fn the_llava_next_wire_of_every_sample_side_is_the_float_tensor_written() {
        let one = lcg_rgb_image(1, 1, 21);
        let wide = lcg_rgb_image(97, 31, 22);
        let square = lcg_rgb_image(64, 64, 23);
        let thin = lcg_rgb_image(301, 5, 24);
        let tall = lcg_rgb_image(5, 301, 25);
        let sides = (1..=48).map(|side| (side, side));
        for (height, width) in sides.chain([(16, 24), (24, 16), (1, 7), (33, 32)]) {
            let processor = of_sample(height, width);
            let shape = processor.preprocess(&[&wide, &square]).unwrap();
            assert_eq!(
                &shape.encoder_input.shape()[1..],
                &[5, 3, height as usize, width as usize],
                "{height}x{width}"
            );
            for (case, batch) in [
                ("a batch of three and five samples", vec![&wide, &square]),
                ("1x1", vec![&one]),
                ("301x5 and 5x301", vec![&thin, &tall]),
            ] {
                let case = format!("sample {height}x{width}, {case}");
                assert_the_next_wire_is_the_written_tensor(&processor, &batch, &case);
            }
        }
    }

    /// The formula takes square samples of whole sixteen-pixel steps alone:
    /// the release sample of 336 and every multiple of 16, not a side with a
    /// partial step and not a crop that is no square.
    #[test]
    fn the_patch_formula_takes_square_samples_of_whole_steps() {
        for side in [16, 32, 48, 64, 336, 1024] {
            assert!(takes_the_patch_formula(side, side), "{side}");
        }
        for side in [0, 1, 8, 15, 17, 24, 33, 200, 337] {
            assert!(!takes_the_patch_formula(side, side), "{side}");
        }
        for (width, height) in [(336, 320), (16, 32), (300, 336)] {
            assert!(!takes_the_patch_formula(width, height), "{width}x{height}");
        }
    }

    /// The `bfloat16` wire bytes `processor` writes for `batch`.
    fn bf16_wire(processor: &LlavaNextProcessor, batch: &[&DynamicImage]) -> Vec<u8> {
        let inputs = processor
            .preprocess_wire(batch, EncoderDtype::BFloat16)
            .expect("bfloat16 is written in one pass")
            .unwrap();
        match inputs.encoder_input {
            EncoderInput::Wire { bytes, .. } => bytes,
            _ => panic!("no wire"),
        }
    }

    /// The release config at 336, but rescale-only (normalize off) with a
    /// factor of 1.00390625: 24 of its 768 `bfloat16` words are ties the
    /// formula rounds the other way.
    fn tie_config() -> PreProcessorConfig {
        let mut config = reference_config();
        config.do_normalize = Some(false);
        config.rescale_factor = Some(1.003_906_25);
        config
    }

    /// The road each constructor's processor takes, read through its one
    /// choice: the formula on x86-64 with AVX2 for `bfloat16` samples of the CLIP normalization
    /// that are squares of whole sixteen-pixel steps (336, the release, and
    /// 16, 32, 48), the table for `float16`, `float32`, the other sides and
    /// crops, and a normalization the formula does not reproduce.
    #[test]
    fn production_takes_the_patch_formula_where_the_rule_and_the_check_allow() {
        let formula = cfg!(target_arch = "x86_64") && vector_unit();
        for (case, side, processor) in [
            ("default", 336, LlavaNextProcessor::new()),
            (
                "model config alone",
                336,
                LlavaNextProcessor::from_config(&serde_json::json!({})),
            ),
            (
                "reference",
                336,
                LlavaNextProcessor::new().with_preprocessor_config(&reference_config()),
            ),
            ("16", 16, of_sample(16, 16)),
            ("32", 32, of_sample(32, 32)),
            ("48", 48, of_sample(48, 48)),
        ] {
            assert_eq!(
                processor.takes_patch_formula(EncoderDtype::BFloat16),
                formula,
                "{case}"
            );
            // The formula writes only where the settled side is the sample's:
            // the formula road falls back to the table on any other side.
            assert_eq!(
                processor.base.transforms.formula_side,
                formula.then_some(side),
                "{case}"
            );
            for dtype in [
                EncoderDtype::Float16,
                EncoderDtype::Float32,
                EncoderDtype::Uint8,
            ] {
                assert!(!processor.takes_patch_formula(dtype), "{case} {dtype}");
            }
        }
        let tie = LlavaNextProcessor::new().with_preprocessor_config(&tie_config());
        for (case, processor) in [
            ("17", of_sample(17, 17)),
            ("24", of_sample(24, 24)),
            ("336x320", of_sample(336, 320)),
            ("tie", tie),
        ] {
            assert!(
                !processor.takes_patch_formula(EncoderDtype::BFloat16),
                "{case}"
            );
        }
    }

    /// The road production takes: the registry's `LlavaNextSpec` builds the
    /// image processor once a model, with `LlavaNextProcessor::from_configs`
    /// and then `validate`, from the model's config and its preprocessor
    /// config. A released LLaVA-NeXT preprocessor config read by
    /// `PreProcessorConfig::from_json`, and the same config serialized with
    /// processor kwargs laid over it at the top level and read back by plain
    /// serde (the gateway's overlay of `mm_processor_kwargs`, here ImageNet's
    /// mean and std), each give a processor settled at 336 whose `bfloat16`
    /// wire takes the formula on x86-64 with AVX2. The overlaid processor's
    /// wire is the wire of a processor configured with ImageNet's
    /// normalization outright.
    #[test]
    fn the_registry_road_settles_the_patch_formula_on_both_config_roads() {
        let model = serde_json::json!({
            "model_type": "llava_next",
            "image_token_index": 32000,
            "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
            "vision_config": {"model_type": "clip_vision_model", "image_size": 336, "patch_size": 14},
        });
        let released = PreProcessorConfig::from_json(
            r#"{"aspect_ratio_setting": "anyres", "crop_size": {"height": 336, "width": 336},
                "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
                "do_pad": true, "do_rescale": true, "do_resize": true,
                "image_grid_pinpoints": [[336, 672], [672, 336], [672, 672], [1008, 336], [336, 1008]],
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_processor_type": "LlavaNextImageProcessor",
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "processor_class": "LlavaNextProcessor", "resample": 3,
                "rescale_factor": 0.00392156862745098, "size": {"shortest_edge": 336}}"#,
        )
        .unwrap();
        let (mean, std) = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        let mut overlaid = serde_json::to_value(&released).unwrap();
        overlaid["image_mean"] = serde_json::json!(mean);
        overlaid["image_std"] = serde_json::json!(std);
        let overlaid: PreProcessorConfig = serde_json::from_value(overlaid).unwrap();
        let mut imagenet = released.clone();
        imagenet.image_mean = Some(mean.to_vec());
        imagenet.image_std = Some(std.to_vec());
        let image = lcg_rgb_image(97, 31, 38);
        let mut wires = Vec::new();
        for (case, config) in [
            ("parsed", &released),
            ("kwargs laid over", &overlaid),
            ("ImageNet configured", &imagenet),
        ] {
            let processor = LlavaNextProcessor::from_configs(&model, config);
            processor.validate().unwrap();
            assert_eq!(processor.sample_size(), (336, 336), "{case}");
            assert_eq!(
                processor.takes_patch_formula(EncoderDtype::BFloat16),
                vector_unit(),
                "{case}"
            );
            // The formula writes only where the settled side is the sample's:
            // the formula road falls back to the table on any other side.
            assert_eq!(
                processor.base.transforms.formula_side,
                vector_unit().then_some(336),
                "{case}"
            );
            assert_the_next_wire_is_the_written_tensor(&processor, &[&image], case);
            wires.push(bf16_wire(&processor, &[&image]));
        }
        assert_eq!(
            wires[1], wires[2],
            "the kwargs are ImageNet's normalization"
        );
        assert_ne!(wires[0], wires[1], "the kwargs change the normalization");
    }

    /// Whether the cores this test runs on have the vector unit the formula
    /// needs.
    fn vector_unit() -> bool {
        #[cfg(target_arch = "x86_64")]
        return std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// A batch whose wire `usize` cannot count is refused before the formula
    /// road prepares a patch: the size is checked first, so no patch takes
    /// buffers for a wire that cannot exist.
    #[test]
    fn the_formula_road_refuses_an_uncountable_batch_before_it_prepares_a_patch() {
        let processor = LlavaNextProcessor::new();
        let Some(formula) = processor.base.transforms.patch_formula.as_ref() else {
            return;
        };
        let sample = || lcg_rgb_image(1, 1, 5);
        let samples = vec![
            (0..5).map(|_| sample()).collect::<Vec<_>>(),
            (0..5).map(|_| sample()).collect(),
        ];
        let mut prepared = 0;
        let refused = batch_patches_by_formula(&samples, formula, 1 << 30, |image| {
            prepared += 1;
            Cow::Borrowed(image)
        });
        assert!(
            matches!(&refused, Err(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")),
            "{refused:?}"
        );
        assert_eq!(prepared, 0);
    }

    /// Every patch of a batch is the formula's: a processor given the
    /// formula of another normalization (ImageNet's) writes, for batches of
    /// an image of five samples and one of three, in both orders (the second
    /// padded with two zero samples) and alone, the wire of that other
    /// processor, word for word, and not its own table's.
    #[test]
    fn the_patch_formula_writes_every_patch_of_a_batch() {
        if !LlavaNextProcessor::new().takes_patch_formula(EncoderDtype::BFloat16) {
            return;
        }
        let mut imagenet = reference_config();
        imagenet.image_mean = Some(vec![0.485, 0.456, 0.406]);
        imagenet.image_std = Some(vec![0.229, 0.224, 0.225]);
        let other = LlavaNextProcessor::new().with_preprocessor_config(&imagenet);
        assert!(
            other.base.transforms.patch_formula.is_some(),
            "the formula reproduces ImageNet's table"
        );
        let own = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        let mut swapped = own.clone();
        swapped
            .base
            .transforms
            .patch_formula
            .clone_from(&other.base.transforms.patch_formula);
        let wide = lcg_rgb_image(97, 31, 31);
        let square = lcg_rgb_image(500, 500, 32);
        let samples = |image: &DynamicImage| own.samples(&[image]).unwrap().per_image[0].len();
        assert_eq!(samples(&square), 5);
        assert_eq!(samples(&wide), 3);
        for batch in [vec![&square, &wide], vec![&wide, &square], vec![&square]] {
            let written = bf16_wire(&swapped, &batch);
            assert_eq!(written, bf16_wire(&other, &batch));
            assert_ne!(written, bf16_wire(&own, &batch));
        }
    }

    /// A processor whose sample is its model's image size, settled for the
    /// formula at 336 and then given another image size through the public
    /// field, writes the new size through the table: its wire is the float
    /// tensor written, in every dtype.
    #[test]
    fn a_sample_size_changed_after_the_processor_was_made_is_written_by_the_table() {
        let mut config = reference_config();
        config.do_center_crop = Some(false);
        config.size = None;
        let mut processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(processor.sample_size(), (336, 336));
        processor.base.image_size = 24;
        assert_eq!(processor.sample_size(), (24, 24));
        let image = lcg_rgb_image(97, 31, 35);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "image size 24");
    }

    /// A processor settled for the formula at 336 whose crop then changes in
    /// place, its stored side left as it was, writes the new sample through
    /// the table: the formula road reads a sample size that is not its side.
    /// Its wire is the float tensor written, in every dtype.
    #[test]
    fn a_crop_changed_after_the_processor_was_made_is_written_by_the_table() {
        let mut processor = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        let settled = processor.base.transforms.formula_side;
        assert_eq!(settled.is_some(), vector_unit());
        processor.base.transforms.crop_size = Some((24, 24));
        assert_eq!(processor.sample_size(), (24, 24));
        assert_eq!(processor.base.transforms.formula_side, settled);
        let image = lcg_rgb_image(97, 31, 36);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "crop 24 in place");
    }

    /// A processor settled for the formula whose base is given another
    /// config through `LlavaProcessor::with_preprocessor_config`, the public
    /// road that replaces the transforms, takes the table for it: that road
    /// settles no side. The wire is the new config's float tensor written,
    /// for a crop of 24, a normalization the formula does not reproduce, and
    /// one it does (ImageNet's), in every dtype.
    #[test]
    fn a_base_given_another_config_after_the_processor_was_made_is_written_by_the_table() {
        let mut imagenet = reference_config();
        imagenet.image_mean = Some(vec![0.485, 0.456, 0.406]);
        imagenet.image_std = Some(vec![0.229, 0.224, 0.225]);
        let image = lcg_rgb_image(97, 31, 37);
        for (case, config) in [
            ("crop 24", crop_config(24, 24)),
            ("tie normalization", tie_config()),
            ("ImageNet normalization", imagenet),
        ] {
            let mut processor =
                LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
            processor.base = processor.base.with_preprocessor_config(&config);
            assert_eq!(processor.base.transforms.formula_side, None, "{case}");
            assert_the_next_wire_is_the_written_tensor(&processor, &[&image], case);
        }
    }

    /// A normalization whose formula parts from the table in some words
    /// keeps the table walk, so its `bfloat16` wire is the float tensor
    /// written, byte for byte, as in every other dtype.
    #[test]
    fn a_normalization_the_formula_does_not_reproduce_is_written_by_the_table() {
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&tie_config());
        let image = lcg_rgb_image(1000, 700, 33);
        let square = lcg_rgb_image(336, 336, 34);
        assert_the_next_wire_is_the_written_tensor(&processor, &[&image], "tie, one image");
        assert_the_next_wire_is_the_written_tensor(
            &processor,
            &[&square, &image],
            "tie, a batch of three and five samples",
        );
    }

    #[test]
    fn the_llava_next_one_pass_wire_refuses_what_the_float_path_refuses_and_leaves_uint8_alone() {
        let processor = LlavaNextProcessor::new();
        let samples = vec![vec![
            DynamicImage::ImageRgb8(gradient(336, 336, 3)),
            DynamicImage::ImageRgb8(gradient(1, 336, 5)),
        ]];
        let writer = WireWriter::of_table(&processor.base.transforms.table, EncoderDtype::BFloat16)
            .expect("bfloat16 has a writer");
        assert!(matches!(
            batch_patches_into_wire(&samples, &writer, Cow::Borrowed),
            Err(TransformError::InvalidShape { .. })
        ));
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::Float32),
            Some(Err(TransformError::EmptyBatch))
        ));
        let image = lcg_rgb_image(64, 48, 9);
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
    }

    /// A `size` of zero is refused when the processor is made, beside a
    /// `crop_size` that is positive as well as without one; the reference
    /// config is taken.
    #[test]
    fn a_llava_next_resize_target_of_zero_is_refused() {
        let refusal = |json: &str| {
            let config = PreProcessorConfig::from_json(json).unwrap();
            LlavaNextProcessor::new()
                .with_preprocessor_config(&config)
                .validate()
                .map_err(|error| error.to_string())
        };
        let beside_a_crop = refusal(
            r#"{"size": {"shortest_edge": 0}, "crop_size": {"height": 336, "width": 336}}"#,
        )
        .unwrap_err();
        assert!(
            beside_a_crop.contains("LLaVA-NeXT size must be positive"),
            "{beside_a_crop}"
        );
        let no_crop = refusal(r#"{"size": {"shortest_edge": 0}}"#).unwrap_err();
        assert!(no_crop.contains("must be positive"), "{no_crop}");
        assert!(LlavaNextProcessor::new()
            .with_preprocessor_config(&reference_config())
            .validate()
            .is_ok());
    }

    /// A sample whose float tensor has more bytes than `usize` holds is
    /// refused when the processor is made. `batch_len`, which sizes the float
    /// tensor and the wire, refuses a batch whose elements fit `usize` while
    /// its bytes in two- or four-byte words do not, and one whose elements do
    /// not fit through its image count or its patch count; it counts the
    /// largest batch of 336x336 patches whose `float32` bytes fit. The test
    /// holds that length alone: it cannot see a path that sizes its buffer
    /// some other way.
    #[test]
    fn the_batch_length_refuses_a_size_that_overflows() {
        let crop =
            |side| LlavaNextProcessor::new().with_preprocessor_config(&crop_config(side, side));
        assert!(crop(336).validate().is_ok());
        let refusal = crop(u32::MAX).validate().unwrap_err().to_string();
        assert!(refusal.contains("more bytes than usize holds"), "{refusal}");

        let patch = 3 * 336 * 336;
        let refused = |result: Result<usize, TransformError>| {
            matches!(
                result,
                Err(TransformError::ReserveRefused(reason)) if reason.contains("overflows usize")
            )
        };
        // Elements that fit `usize`, and two bytes each that do not.
        let images = usize::MAX / (patch * 2) + 1;
        let shape = [images, 1, 3, 336, 336];
        assert_eq!(
            batch_len(&shape, 1, "LLaVA-NeXT patch output").ok(),
            Some(images * patch)
        );
        for element_size in [2, 4] {
            assert!(
                refused(batch_len(&shape, element_size, "LLaVA-NeXT patch output")),
                "{element_size}"
            );
        }
        // Elements that do not fit, by the images and by the patches.
        let over = usize::MAX / patch + 1;
        assert!(refused(batch_len(
            &[over, 1, 3, 336, 336],
            1,
            "LLaVA-NeXT patch output"
        )));
        assert!(refused(batch_len(
            &[1, over, 3, 336, 336],
            1,
            "LLaVA-NeXT patch output"
        )));
        let most = usize::MAX / (patch * 4);
        assert_eq!(
            batch_len(&[1, most, 3, 336, 336], 4, "LLaVA-NeXT patch output").ok(),
            Some(most * patch * 4)
        );
    }

    /// The checkpoint's `preprocessor_config.json` the reference ran with.
    fn reference_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"crop_size": {"height": 336, "width": 336}, "do_center_crop": true,
                "do_convert_rgb": true, "do_normalize": true, "do_rescale": true,
                "do_resize": true,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
                "resample": 3, "rescale_factor": 0.00392156862745098,
                "size": {"shortest_edge": 336}}"#,
        )
        .unwrap()
    }

    /// The reference's config with a crop of another height and width.
    fn crop_config(height: u32, width: u32) -> PreProcessorConfig {
        let mut config = reference_config();
        config.crop_size = Some(
            [("height".to_string(), height), ("width".to_string(), width)]
                .into_iter()
                .collect(),
        );
        config
    }

    fn anyres_with_crop(height: u32, width: u32) -> LlavaNextProcessor {
        LlavaNextProcessor::new().with_preprocessor_config(&crop_config(height, width))
    }

    /// The token counts of a 70x100, a 1366x768, a 640x480 and a 100x31
    /// image.
    fn token_counts(processor: &LlavaNextProcessor) -> [usize; 4] {
        [(70, 100), (1366, 768), (640, 480), (100, 31)]
            .map(|(width, height)| processor.calculate_num_tokens(width, height).unwrap_or(0))
    }

    fn f32_at(bytes: &[u8], index: usize) -> f32 {
        f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
    }

    /// A pinned case: a seeded image, the SHA-256 of the reference's f32
    /// tensor on the same bytes, and four of its elements as
    /// `(index, the value the previous code gave, the reference's value)`.
    struct Pinned {
        width: u32,
        height: u32,
        seed: u32,
        digest: &'static str,
        witnesses: &'static [(usize, f32, f32)],
    }

    fn assert_pinned(bytes: &[u8], case: &Pinned) {
        use sha2::{Digest, Sha256};

        let Pinned {
            width,
            height,
            digest,
            witnesses,
            ..
        } = case;
        for &(index, previous, reference) in *witnesses {
            let value = f32_at(bytes, index);
            assert!(
                value.to_bits() == reference.to_bits(),
                "{width}x{height} element {index}: {value} (the previous code gave {previous}, \
                 the reference {reference})"
            );
        }
        assert_eq!(hex(&Sha256::digest(bytes)), *digest, "{width}x{height}");
    }

    /// The reference's shortest-edge resize truncates the long side (`int()`);
    /// rounding it, as the processor did, moved every sample of a 47x22 image.
    #[test]
    fn shortest_edge_resize_truncates_the_long_side_as_the_reference() {
        assert_eq!(shortest_edge_size((47, 22), 336), (717, 336)); // 717.8: not 718
        assert_eq!(shortest_edge_size((22, 47), 336), (336, 717));
        assert_eq!(shortest_edge_size((1024, 768), 336), (448, 336));
        assert_eq!(shortest_edge_size((336, 336), 336), (336, 336));
    }

    /// The reference's processors default to bicubic when a config omits
    /// `resample`, and the crate-wide fallback is bilinear: a processor built
    /// without a config (`new()`) resized, padded and
    /// patched through the other kernel.
    #[test]
    fn a_config_without_resample_resizes_bicubic_like_the_reference() {
        let bicubic = LlavaTransforms::new(&PreProcessorConfig::default());
        assert_eq!(bicubic.filter, FilterType::CatmullRom);
        let bilinear = PreProcessorConfig {
            resampling: Some(2),
            ..Default::default()
        };
        assert_eq!(LlavaTransforms::new(&bilinear).filter, FilterType::Triangle);
    }

    /// A `size` written as a height and a width (a map of both, or a list of
    /// two) is the size the resize gives the image, the aspect not kept, as
    /// the reference's: 448 x 448 and 1,024 image tokens with the center crop
    /// off, where the height served as a shortest edge (448 x 640 and 1,440
    /// tokens for a 1000x700 image). The center crop then cuts that image,
    /// and the pad mode resizes its square to the pair with the center crop
    /// off; with the crop on, which it does not apply, it keeps the square
    /// of the height, as before. Each digest is the
    /// SHA-256 of the reference processor's f32 tensor on the same bytes
    /// (bicubic, which a config without `resample` gets); a row with fewer
    /// digests than images and the bilinear row hold the shape and the
    /// counts there. A shortest edge, a pair beside a shortest edge, a height
    /// alone, a pair with a side of zero and a pair with the resize off read
    /// as before.
    #[test]
    fn a_size_of_a_height_and_a_width_is_the_size_of_the_resized_image() {
        use sha2::{Digest, Sha256};

        // (width, height, seed)
        let images = [
            (47, 22, 17),
            (22, 47, 19),
            (1000, 700, 31),
            (700, 1000, 37),
            (500, 300, 41),
            (60, 60, 43),
        ];
        let mut wrong = Vec::new();
        // `keys` are the keys of the config a row moves; `shape` is the
        // height and the width of the tensor.
        let mut read = |pad, keys: &str, images: &[_], shape, digests: &[&str]| {
            let [rows, columns]: [usize; 2] = shape;
            let tokens = (rows / 14) * (columns / 14);
            let model = serde_json::json!({
                "image_aspect_ratio": if pad { "pad" } else { "square" },
                "vision_config": {"patch_size": 14, "image_size": 336}
            });
            let config = PreProcessorConfig::from_json(&format!(
                r#"{{{keys}, "do_convert_rgb": true, "do_normalize": true,
                    "do_rescale": true, "rescale_factor": 0.00392156862745098,
                    "image_mean": [0.48145466, 0.4578275, 0.40821073],
                    "image_std": [0.26862954, 0.26130258, 0.27577711]}}"#
            ))
            .unwrap();
            let processor = LlavaProcessor::from_configs(&model, &config);
            for (index, &(width, height, seed)) in images.iter().enumerate() {
                let image = lcg_rgb_image(width, height, seed);
                let result = processor.preprocess(&[&image]).unwrap();
                let made = (
                    result.encoder_input.shape().to_vec(),
                    result.feature_token_counts.clone(),
                    processor.calculate_num_tokens(width, height).unwrap(),
                );
                let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
                let digest = hex(&Sha256::digest(&bytes));
                let pinned = digests.get(index).copied().unwrap_or(digest.as_str());
                if made != (vec![1, 3, rows, columns], vec![tokens], tokens) || pinned != digest {
                    wrong.push(format!(
                        "pad {pad} {keys} {width}x{height}: {made:?} {digest}"
                    ));
                }
            }
        };

        let pair = r#""size": {"height": 448, "width": 448}, "do_center_crop": false"#;
        let square = [
            "77064a6a10ce1fa1e4d8b056ebb0c7bd45c3e0cdf79b8baaa30eaa85ceaeaff5",
            "f5a7b72b7b90c536eac5f7f640cba53906b4d58f60ef8ffd5c138ba90e6d78ce",
            "a3d855e5676916a563d3e3c4d859fcf00655c9df46be23307aab5292c6d60d9d",
            "93cee85e8c437c918b6e4bdbcab9d341a2594bb87e937157679753d8b507e4ee",
            "606e96f81a49a0a8dab0070f2fee8d20997ab02f0acaa5e02021356e2cd298b6",
            "634b53138a81768369b63553258d5492a2622f7cf88f8b3e3aa7ada45392feef",
        ];
        read(false, pair, &images, [448, 448], &square);
        let list = r#""size": [448, 448], "do_center_crop": false"#;
        read(false, list, &images, [448, 448], &square);
        read(
            false,
            r#""size": {"height": 448, "width": 448}, "crop_size": {"height": 336, "width": 336}"#,
            &images,
            [336, 336],
            &[
                "8e3b15ae4e23d8526f5ec37f898cdc6dc8146c69d90b257141777f873d1056f7",
                "c512f963c4ba6b6596ab972f1112c6fefeae61cfdea000fefc19b81cf8ee3904",
                "048b512eed30156fdb1a68600cdfcbdb0b48442b9448460ba417da662c149901",
                "a6860c30357b04bb23d5421eb58b0fb1e9b06b06572c77692ae08dcb64efc87b",
                "039b2355a63df55ad137b838b52f3862c6b0d3de0a998acaa6b5ce0ed32b3383",
                "e882cceda4a469970a4b914f9a1924d16848a088d6a54d4b5e2fdee478612911",
            ],
        );
        let wide = r#""size": {"height": 336, "width": 448}, "do_center_crop": false"#;
        read(
            false,
            wide,
            &images,
            [336, 448],
            &[
                "b2097e66bbdc04970230fa53614df6bd911955893f3c3275a45bd88d4737d849",
                "5eb7034f32fadf8ab4140ebc22cc735fece02fbeafda102b3cbe669849fd7c1b",
                "a85e154924368f90d237c4e51ab66b26eb5d3464b4de73366a4cc63dd5235f20",
                "071472a42421c8e872e95adb07e9266667dfd970440ed48296887ef14f9de67e",
                "4a51150dc99fd9f79b7e62fa9f20b1a84d05ebb8ac2efad86b7e8f1572f4dbcc",
                "ebcb67eef83277f5c60fdf44c7abb0e2954d59f8fe2eecd941c3facd30356f57",
            ],
        );
        read(
            false,
            r#""size": {"height": 336, "width": 448}, "crop_size": {"height": 224, "width": 224}"#,
            &images,
            [224, 224],
            &[
                "eea0d7966ef40457702cc1bf2578baf8f01d4415d6d166a764503a40d1463396",
                "5f463d8dcf568e388fcea286b36e597558136503a451cf61798dfe0279321b03",
                "40987ec75c61ec5cafc9897bbc1d0998eeb79ab70c9a928f90e53c3ecf6c5190",
            ],
        );
        // A side of the pair under the crop is filled with zeros up to the
        // crop, so the shape and the count stay the crop's: the width under
        // it, the height over it and the width under it, both sides under it.
        let crop = r#""crop_size": {"height": 336, "width": 336}"#;
        for (size, digests) in [
            (
                r#"{"height": 336, "width": 224}"#,
                [
                    "c9d8645aabfa013fbab9fbdcb8f2b97bfb0e1f8396883d6d0e3ef11b408bc277",
                    "6e6d3de0e59f3162d9a8f74cdf20fc71534e11ec88d8f73947450eeb95569a47",
                    "9c5b8cb4f2ec8f375ca309b2f6a0ec789f0a5cc994d1196b1877e1bccbfcdd96",
                ],
            ),
            (
                r#"{"height": 448, "width": 224}"#,
                [
                    "41cd1d8e8a7bb554db5438af87175767e2426aca121392498c8077fceacfa9ce",
                    "9e2dd2aeea2f527caf3f5e29a05f059165fec4477a0f9e1b9954d12efa8fe92d",
                    "ab7477f1e76b1ba1b198f3f4e8958d79fd93b245642ff855ac9e2adf2b3f8065",
                ],
            ),
            (
                r#"{"height": 224, "width": 280}"#,
                [
                    "171d3eea6d8f4747278fd9447eb367710fcc39c976c68457a2a5820cf8d2db13",
                    "0905187deec34986391790d3261b47188e588ae321dc8296ee167364da18b051",
                    "123891309234cedc758c2f4f360aa82cb4cd76ae0602c15544f65e279f4e3bc0",
                ],
            ),
        ] {
            let keys = format!(r#""size": {size}, {crop}"#);
            read(false, &keys, &images, [336, 336], &digests);
        }
        read(
            true,
            wide,
            &images,
            [336, 448],
            &[
                "94c0df244d2d317d6c944819c1b529f68d64f6c2f8a29d48defe5289f1b1677f",
                "cac8de204083a5043c16d5171116a8060b28074b00c61a76d7fe067e40f1bc33",
                "6ad4494662c5cebacd786aeee5e94048d13e28514c99b015942697cca80ff7bf",
            ],
        );
        // The pad mode applies no center crop: with the crop on it keeps
        // the square of the height, as before.
        read(
            true,
            r#""size": {"height": 336, "width": 448}"#,
            &images[2..3],
            [336, 336],
            &[],
        );
        let bilinear = format!(r#"{pair}, "resample": 2"#);
        read(false, &bilinear, &images, [448, 448], &[]);

        // Read as before: the tensor of the 1000x700 image.
        for (size, shape) in [
            (r#"{"shortest_edge": 448}"#, [448, 640]),
            ("448", [448, 640]),
            ("[448]", [448, 640]),
            (
                r#"{"height": 448, "width": 448, "shortest_edge": 336}"#,
                [448, 640],
            ),
            (r#"{"height": 448}"#, [448, 640]),
            (r#"{"height": 448, "width": 0}"#, [448, 640]),
            (
                r#"{"height": 448, "width": 448}, "do_resize": false"#,
                [700, 1000],
            ),
        ] {
            let keys = format!(r#""size": {size}, "do_center_crop": false"#);
            read(false, &keys, &images[2..3], shape, &[]);
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The anyres token count truncates the unpadded side as the reference's
    /// `_get_unpadded_features` does (`int(round(x, 7))`); rounding it moved
    /// the padding by one row on the first three sizes (default pinpoints,
    /// a 336 image of 14-pixel patches).
    #[test]
    fn anyres_token_counts_truncate_the_unpadded_side_as_the_reference() {
        let processor = LlavaNextProcessor::new();
        for (width, height, tokens) in [
            (1366, 768, 1850),  // rounded: 1948
            (2560, 1080, 1944), // rounded: 1992
            (100, 31, 1262),    // rounded: 1360
            (1920, 1080, 1948),
            (1024, 768, 2340),
        ] {
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap_or(0),
                tokens,
                "{width}x{height}"
            );
        }
    }

    /// Under a crop larger than the size the reference counts by the tensor
    /// it made: its prompt road hands the crop's height and width to
    /// `_get_number_of_features`. The count went by the size, and described
    /// 336 columns under a tensor of 449. Where a crop is higher than the
    /// best resolution of an image the reference divides by zero and gives
    /// no count: the count by the size stays there. A crop wider than the
    /// best resolution leaves the grid no column: the base sample's patches,
    /// and one more under an odd count of rows.
    #[test]
    fn the_anyres_count_follows_a_crop_larger_than_the_size_as_the_reference() {
        // The stock config, crop and size one square: as before.
        let stock = [984, 1850, 2340, 1262];
        assert_eq!(token_counts(&anyres_with_crop(336, 336)), stock);
        // 336 high and 449 wide.
        assert_eq!(
            token_counts(&anyres_with_crop(336, 449)),
            [1176, 1362, 1560, 1098]
        );
        // Higher than the size: the best resolution of the first and of the
        // last image is 336 high, and the reference gives no count there.
        assert_eq!(
            token_counts(&anyres_with_crop(449, 336)),
            [stock[0], 2042, 2144, stock[3]]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(448, 448)),
            [stock[0], 1618, 1816, stock[3]]
        );
        // Wider than the best resolution of each of the four images (672):
        // 24 rows of 50 patches, then 23.
        assert_eq!(token_counts(&anyres_with_crop(336, 700)), [1200; 4]);
        assert_eq!(
            token_counts(&anyres_with_crop(322, 700)),
            [1151, 1150, 1150, 1151]
        );
    }

    /// Under a crop smaller than the size the tensor is cut to the crop and
    /// the reference counts by it; the count went by the size (984 for the
    /// 70x100 image under each of these crops). A crop the config names with
    /// the center crop off is not applied, and the count stays by the size.
    #[test]
    fn the_anyres_count_follows_a_crop_smaller_than_the_size_as_the_reference() {
        assert_eq!(
            token_counts(&anyres_with_crop(224, 224)),
            [464, 1530, 2020, 942]
        );
        // 336 high and 224 wide, then 224 high and 336 wide.
        assert_eq!(
            token_counts(&anyres_with_crop(336, 224)),
            [792, 1658, 2148, 1070]
        );
        assert_eq!(
            token_counts(&anyres_with_crop(224, 336)),
            [592, 1658, 2148, 1070]
        );

        let mut config = crop_config(224, 224);
        config.do_center_crop = Some(false);
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(token_counts(&processor), [984, 1850, 2340, 1262]);
    }

    /// Under a size that is not the model's image size (224 under 336) a
    /// sample's tensor is 224 by 224 and the best resolution is cut in tiles
    /// of 224; the reference counts by that tensor, as it does under a crop
    /// of 224 by 224. The count took a sample's patches from the size and the
    /// grid from the model's image size: 850 for the 1366x768 image, 2 by 2
    /// tiles where the tensor holds 3 by 3.
    #[test]
    fn the_anyres_count_follows_a_size_other_than_the_models_image_size_as_the_reference() {
        let mut config = crop_config(224, 224);
        config.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        assert_eq!(processor.base.image_size, 336);
        assert_eq!(token_counts(&processor), [464, 1530, 2020, 942]);

        // The tensor the count describes: the base sample and 3 by 3 tiles.
        let image = DynamicImage::ImageRgb8(gradient(1366, 768, 3));
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 10, 3, 224, 224]);
        assert_eq!(result.feature_token_counts[0], 1530);
    }

    /// A solid image goes through no resize and no crop, so every element is
    /// the table's entry for its byte: the reference's
    /// `(byte - mean * 255) / (std * 255)` in `f32`. The previous
    /// `(byte / 255 - mean) * (1 / std)` landed one ULP away on most levels
    /// (its bits in the comment column).
    #[test]
    fn the_byte_table_carries_the_reference_arithmetic() {
        // (byte level, the reference's f32 bits per channel)
        let levels: [(u8, [u32; 3]); 4] = [
            (0, [0xbfe5_68dc, 0xbfe0_44b7, 0xbfbd_77d8]), // was bfe568db bfe044b8 bfbd77d7
            (1, [0xbfe3_8a80, 0xbfde_58f1, 0xbfbb_a5e2]), // was bfe38a7f bfde58f1 bfbba5e1
            (128, [0x3d9c_560e, 0x3e2c_f360, 0x3eae_0dc1]), // was 3d9c561f 3e2cf36b 3eae0dc4
            (255, [0x3ff7_1542, 0x4004_cae4, 0x4009_5661]), // was 3ff71541 4004cae5 40095660
        ];
        let processor = LlavaProcessor::new().with_preprocessor_config(&reference_config());
        let plane = 336 * 336;
        for (level, bits) in levels {
            let image = create_test_image(336, 336, Rgb([level, level, level]));
            let result = processor.preprocess(&[&image]).unwrap();
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            assert_eq!(bytes.len(), 3 * plane * 4);
            for (channel, expected) in bits.into_iter().enumerate() {
                let differing = (channel * plane..(channel + 1) * plane)
                    .filter(|&index| f32_at(&bytes, index).to_bits() != expected)
                    .count();
                assert_eq!(
                    differing,
                    0,
                    "level {level} channel {channel}: {} elements are not {:e}",
                    differing,
                    f32::from_bits(expected)
                );
            }
        }
    }

    /// Two seeded images through the LLaVA 1.5 pipeline (shortest edge to
    /// 336, the long side truncated, center crop, the byte table) against
    /// the reference processor's output on the same bytes. The previous
    /// kernel and arithmetic differed on 98 % of the elements, by up to half
    /// a normalized unit (34 levels).
    #[test]
    fn square_pixels_match_the_reference_bit_for_bit() {
        let cases = [
            Pinned {
                width: 47,
                height: 22,
                seed: 17,
                digest: "689379d9448235ebb241c2469828e6ca07bb76fd2085e463a0cb03680b5e7734",
                witnesses: &[
                    (0, 1.3755962, 1.3609976),
                    (1, 1.3901947, 1.3755959),
                    (168_469, 0.108866245, 0.13888161),
                    (338_687, 1.5202143, 1.5059942),
                ],
            },
            Pinned {
                width: 22,
                height: 47,
                seed: 19,
                digest: "93820fb925930e91c5352aaae675674154c2cce424534a0ad3a53d82d42745b7",
                witnesses: &[
                    (0, 0.36830464, 0.38290295),
                    (1, 0.3537062, 0.36830452),
                    (168_207, 1.9998451, 1.9848369),
                    (338_687, -0.04399298, -0.029773047),
                ],
            },
        ];
        let processor = LlavaProcessor::new().with_preprocessor_config(&reference_config());
        for case in &cases {
            let image = lcg_rgb_image(case.width, case.height, case.seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(result.encoder_input.shape(), &[1, 3, 336, 336]);
            assert_pinned(&result.encoder_input.write_as(EncoderDtype::Float32), case);
        }
    }

    /// A `crop_size` that does not write two positive sides is no pair: the
    /// config still loads and its height serves both sides. A zero width and
    /// a width left out cut the square of the height, a height left out the
    /// square of the 224 `get_crop_size` defaults to, and a zero height an
    /// empty tensor with no image token. A zero `size` with no `crop_size`
    /// loads to an empty tensor too. A row with pixels holds the bytes of
    /// the config that writes its square out.
    #[test]
    fn a_side_of_zero_or_left_out_still_loads_and_cuts_a_square() {
        // (the config, the side of the square it cuts)
        let rows = [
            (r#"{"crop_size": {"height": 336, "width": 0}}"#, 336),
            (r#"{"crop_size": {"height": 0, "width": 336}}"#, 0),
            (r#"{"size": {"shortest_edge": 0}}"#, 0),
            (r#"{"crop_size": {"height": 336}}"#, 336),
            (r#"{"crop_size": {"width": 336}}"#, 224),
        ];
        let read = |json: &str, width: u32, height: u32, seed| {
            let config = PreProcessorConfig::from_json(json).unwrap();
            let processor = LlavaProcessor::new().with_preprocessor_config(&config);
            processor.validate()?;
            let result = processor.preprocess(&[&lcg_rgb_image(width, height, seed)])?;
            Ok::<_, TransformError>((
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height)?,
                result.encoder_input.write_as(EncoderDtype::Float32),
            ))
        };
        let mut wrong = Vec::new();
        for (json, side) in rows {
            let tokens = (side / 14) * (side / 14);
            let square = format!(r#"{{"crop_size": {{"height": {side}, "width": {side}}}}}"#);
            for (width, height, seed) in [(1000, 700, 31), (700, 1000, 37)] {
                let made = read(json, width, height, seed);
                let holds = made.as_ref().is_ok_and(|(shape, counts, count, bytes)| {
                    shape == &[1, 3, side, side]
                        && counts == &[tokens]
                        && *count == tokens
                        && (side == 0
                            || read(&square, width, height, seed)
                                .is_ok_and(|written| written.3 == *bytes))
                });
                if !holds {
                    let made = made.map(|(shape, counts, count, _bytes)| (shape, counts, count));
                    wrong.push(format!("{json} {width}x{height}: {made:?}"));
                }
            }
        }
        assert_eq!(wrong, Vec::<String>::new());
    }

    /// A `crop_size` whose height and width differ cuts the image to that
    /// height and that width, and the count is the grid of that tensor: the
    /// reference's 336 x 224 and 384 image tokens, where the height served
    /// both sides (336 x 336 and 576 tokens). Each digest is the SHA-256 of
    /// the reference processor's f32 tensor on the same bytes: bicubic (on
    /// x86-64 the crop's pixels alone) and no resize (the cut alone). The
    /// bilinear rows (the resize, then the cut) hold the shape and the
    /// counts. The 45x22 and the 22x45 image are cut at a half pixel; the
    /// 60x60 one is a square behind the resize, which the cut alone narrows.
    #[test]
    fn a_crop_of_two_different_sides_gives_a_tensor_of_those_sides() {
        use sha2::{Digest, Sha256};

        // (width, height, seed)
        let images = [
            (47, 22, 17),
            (22, 47, 19),
            (45, 22, 23),
            (22, 45, 29),
            (1000, 700, 31),
            (700, 1000, 37),
            (100, 60, 41),
            (60, 60, 43),
        ];
        let mut bilinear = crop_config(336, 224);
        bilinear.resampling = Some(2);
        let mut unresized = crop_config(336, 224);
        unresized.do_resize = Some(false);

        let mut wrong = Vec::new();
        let mut read = |mode: &str, config: &PreProcessorConfig, images: &[_], digests: &[&str]| {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            for (index, &(width, height, seed)) in images.iter().enumerate() {
                let image = lcg_rgb_image(width, height, seed);
                let result = processor.preprocess(&[&image]).unwrap();
                let made = (
                    result.encoder_input.shape().to_vec(),
                    result.feature_token_counts.clone(),
                    processor.calculate_num_tokens(width, height).unwrap(),
                );
                let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
                let digest = hex(&Sha256::digest(&bytes));
                let pinned = digests.get(index).copied().unwrap_or(digest.as_str());
                if made != (vec![1, 3, 336, 224], vec![384], 384) || pinned != digest {
                    wrong.push(format!("{mode} {width}x{height}: {made:?} {digest}"));
                }
            }
        };
        read(
            "bicubic",
            &crop_config(336, 224),
            &images,
            &[
                "90c674556a07a6849998e66effc80b13ac0a624f402c6394799a121f5b89a46a",
                "6e35e53d42ecabc5988f68dd24e9c5e9b27cdf12d9a8441aae4d43c19c2a0370",
                "8550ce6f265285fd7a999d1c4efd771ff93e814f81c1e0a65ad80373b0a653a8",
                "d581e7f593aa6166ab794948ff64b1b257fb80a711bdcd9b377c0e64a42e901c",
                "47bc98720135025dfa1af973fb052a5716b26d961a11a2989e93341933fd325a",
                "e4e864164a3ec0140a260cc8e667950974ccdcb6c3f592d3cb8a5d30384822d9",
                "429780e671e6262a92161bfe95ce6352531c6ae4c407361837528d7c2df95c56",
                "56bd71e2459bfb21f2332dc54026226c5c736a8899eb3c8aebe15c60b0bcf3ef",
            ],
        );
        read("bilinear", &bilinear, &images, &[]);
        read(
            "no resize",
            &unresized,
            &images[4..6],
            &[
                "5dad50de1d30f02ce74208c658824d970941a5349b5e144a1f5990c0cde6201f",
                "af2233f7b7c43aab32fd19cb4917985996529099e4762d76ca2021697f403a25",
            ],
        );
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// With the center crop on, a side of the resized image that stays under
    /// the crop is filled up to the crop with zero bytes ahead of the
    /// rescale, as the reference processor fills it: the tensor is the crop
    /// and the count its grid (336 x 336 and 576 image tokens, where the
    /// side was left: 224 x 320 and 352 for the first row). Each digest is
    /// the SHA-256 of the reference processor's f32 tensor on the same
    /// bytes: both sides under the crop, one side over it and one under it,
    /// and the resize off with even and with odd gaps (the placement).
    #[test]
    fn a_side_under_the_crop_is_filled_up_to_the_crop() {
        use sha2::{Digest, Sha256};

        let mut small = reference_config();
        small.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let mut unresized = reference_config();
        unresized.do_resize = Some(false);

        // (config, width, height, seed, the reference's digest)
        let rows = [
            (
                &small,
                1000,
                700,
                31,
                "f3961f8635bab486b685c1ad367d6f766ce8e8ee29bf187d476bcee36be3dfc1",
            ),
            (
                &small,
                1000,
                300,
                59,
                "0395cb280e2a632667d32d8b85995504870bd2870ba77f2eda5712acfb1eda26",
            ),
            (
                &unresized,
                100,
                60,
                41,
                "795671cb711289509fc8b96bf9ad6f1ff479a99fb1c4f9598bfda901a557a280",
            ),
            (
                &unresized,
                101,
                61,
                53,
                "68db2ddf381690e3b298563a3c3cbad8259ff2f3cd5ddda33ee89d530df450d3",
            ),
        ];
        let mut wrong = Vec::new();
        for (config, width, height, seed, pinned) in rows {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let made = (
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height).unwrap(),
            );
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if made != (vec![1, 3, 336, 336], vec![576], 576) || digest != pinned {
                wrong.push(format!("{width}x{height}: {made:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// A `crop_size` of two different sides fills a side up to its own crop
    /// length: an image equal to the crop stays as it is, an image under the
    /// crop on one side is filled on that side alone, and the tensor is the
    /// reference's on the same bytes. A side over its own crop length is cut
    /// to it.
    #[test]
    fn a_crop_of_two_different_sides_fills_each_side_up_to_its_own_length() {
        use sha2::{Digest, Sha256};

        let mut tall = crop_config(336, 224);
        tall.do_resize = Some(false);
        let mut wide = crop_config(224, 336);
        wide.do_resize = Some(false);
        let mut small = crop_config(336, 224);
        small.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());

        // (config, width, height, seed, the tensor's height and width, the
        // reference's digest)
        let rows = [
            (
                &tall,
                224,
                336,
                61,
                (336, 224),
                "2c8850c7ebffb5bde7c474ab9b5ea023897f8dc2d7be00fc4b3ba65dbcb3df89",
            ),
            (
                &tall,
                100,
                336,
                67,
                (336, 224),
                "1a659ee180880fac9396ad202b75327995f1ede88213bbbfd7ce066cb0546803",
            ),
            (
                &tall,
                224,
                100,
                71,
                (336, 224),
                "dd6e0121ebe069edea24f3884076aa8007c1999b169a5d05c9fdacd3ac9b2540",
            ),
            (
                &tall,
                100,
                60,
                73,
                (336, 224),
                "7d1430d55baf257d00cabc5cf9b9fdc49d0a373c983182c2789eb296f0a9d307",
            ),
            (
                &tall,
                100,
                500,
                101,
                (336, 224),
                "a70e173ca428e9e4b6735489efe23296ce5722a4d2a5ec50e4ea14b464b0a65a",
            ),
            (
                &wide,
                100,
                224,
                83,
                (224, 336),
                "7729985bcab6f623c7457778cf7cdb917b5b5961f6f48fa7e96532e253a1a467",
            ),
            (
                &wide,
                224,
                100,
                89,
                (224, 336),
                "7003115c997bdc75a833105f79668733fddd24619e94bdb2108a666e02ea3b6c",
            ),
            (
                &small,
                700,
                1000,
                37,
                (336, 224),
                "7c6fe532746297daccb37e30619ed182b86f6543805bae0cd8fdc7a5c69eafe0",
            ),
            (
                &tall,
                300,
                100,
                79,
                (336, 224),
                "4b1e34deaa8ab7a472deee04dc7981bf6bf7d75020ef2ded05c9b810d7357d98",
            ),
            (
                &wide,
                336,
                224,
                97,
                (224, 336),
                "78841297fc8d7b170ff9ef25f0fc0f135f6abe1ed2b65c994385b62d7f874c3a",
            ),
            (
                &wide,
                300,
                100,
                79,
                (224, 336),
                "c7c1c7a4c3e5e5b45ca7a94fd7d1924c04416c98f147243553323720b4b023f1",
            ),
            (
                &small,
                1000,
                700,
                31,
                (336, 224),
                "190eb8fcc1b3ff4b4e4219a9b751639b37b297ee38f13bb53c9d6707b46c2d96",
            ),
        ];
        let mut wrong = Vec::new();
        for (config, width, height, seed, (tensor_h, tensor_w), pinned) in rows {
            let processor = LlavaProcessor::new().with_preprocessor_config(config);
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let tokens = (tensor_h / 14) * (tensor_w / 14);
            let made = (
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
                processor.calculate_num_tokens(width, height).unwrap(),
            );
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if made != (vec![1, 3, tensor_h, tensor_w], vec![tokens], tokens) || digest != pinned {
                wrong.push(format!("{width}x{height}: {made:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Three images in one call at a shortest edge of 224 under a crop of
    /// height 224 and width 336: one under the crop's width (filled), one
    /// equal to the crop, one wider than it (cut). Each tensor is the crop,
    /// so the call stacks, and its bytes are the reference's for the same
    /// call.
    #[test]
    fn images_of_three_shapes_in_one_call_are_each_the_crop() {
        use sha2::{Digest, Sha256};

        let mut config = crop_config(224, 336);
        config.size = Some([("shortest_edge".to_string(), 224)].into_iter().collect());
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);
        let images = [
            lcg_rgb_image(224, 224, 41),
            lcg_rgb_image(336, 224, 43),
            lcg_rgb_image(1000, 500, 59),
        ];
        let result = processor
            .preprocess(&[&images[0], &images[1], &images[2]])
            .unwrap();
        assert_eq!(result.encoder_input.shape().to_vec(), vec![3, 3, 224, 336]);
        assert_eq!(result.feature_token_counts, vec![384, 384, 384]);
        let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
        assert_eq!(
            hex(&Sha256::digest(&bytes)),
            "2e4d59d959890c10b18e904742bbbfc4ffb079a4b43d944ea422df1b960e5207"
        );
    }

    /// Two seeded images through the anyres pipeline (the base image plus the
    /// two crops of a 336x672 or 672x336 best fit, zero padding between)
    /// against the reference processor's output on the same bytes, and a
    /// third under a crop of height 336 and width 224.
    #[test]
    fn anyres_patches_match_the_reference_bit_for_bit() {
        let cases = [
            Pinned {
                width: 50,
                height: 80,
                seed: 23,
                digest: "0a3e2fce52f497bbb9924bf4c53c3f86de8a802dde9b92fb571e9247e36eec18",
                witnesses: &[
                    (0, 1.3901947, 1.3609976),
                    (1, 1.404793, 1.3755959),
                    (515_366, -0.041211426, 0.003811711),
                    (1_016_063, -1.4802197, -1.4802198),
                ],
            },
            Pinned {
                width: 90,
                height: 40,
                seed: 29,
                digest: "5d3e3201a87eff97701f05e6776916b659837e5b4bdbc10f51401bb25d3007ba",
                witnesses: &[
                    (0, 0.10553299, 0.120131284),
                    (1, 0.0033440161, 0.0033438762),
                    (504_902, 0.67916137, 0.67916125),
                    (1_016_063, -1.4802197, -1.4802198),
                ],
            },
        ];
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&reference_config());
        for case in &cases {
            let image = lcg_rgb_image(case.width, case.height, case.seed);
            let result = processor.preprocess(&[&image]).unwrap();
            assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 336]);
            assert_pinned(&result.encoder_input.write_as(EncoderDtype::Float32), case);
        }

        // The same pipeline under a crop that is not square: the cut stays a
        // square of the crop height and every sample is center-cropped to
        // the crop. No earlier code is pinned here: both columns of a
        // witness hold the reference's value. The last two witnesses lie in
        // the image of one cut sample each, not in its padding.
        let narrow = Pinned {
            width: 70,
            height: 100,
            seed: 31,
            digest: "74409fd7d651d3fa92e934aea2555e6b7450880157db3013701913880b34c2c4",
            witnesses: &[
                (0, -0.9309554, -0.9309554),
                (1, -1.2667192, -1.2667192),
                (351_208, 0.5891146, 0.5891146),
                (677_182, 0.7096704, 0.7096704),
            ],
        };
        let mut config = reference_config();
        config.crop_size = Some(
            [("height".to_string(), 336), ("width".to_string(), 224)]
                .into_iter()
                .collect(),
        );
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        let image = lcg_rgb_image(narrow.width, narrow.height, narrow.seed);
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 224]);
        assert_pinned(
            &result.encoder_input.write_as(EncoderDtype::Float32),
            &narrow,
        );
    }

    /// A crop wider than a sample: the reference's default backend fills
    /// every sample to the crop with zeros before it rescales and
    /// normalizes, the lower half of an odd gap before the sample (56
    /// columns before it, 57 behind). Four elements are held to the
    /// reference's values by themselves: the first two lie in the fill, the
    /// last two in the image of one cut sample each.
    #[test]
    fn a_crop_wider_than_a_sample_is_filled_as_the_reference() {
        let filled = Pinned {
            width: 70,
            height: 100,
            seed: 31,
            digest: "04aa1320be4f31082ac6692517ce19a9faf418d231c01049f810d8df87c7659a",
            witnesses: &[],
        };
        let processor = anyres_with_crop(336, 449);
        let image = lcg_rgb_image(filled.width, filled.height, filled.seed);
        let result = processor.preprocess(&[&image]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 3, 3, 336, 449]);
        let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
        for (index, reference) in [
            (0, -1.7922626_f32),
            (648_804, -1.752097),
            (703_895, 0.5891146),
            (1_357_469, 0.7096704),
        ] {
            let value = f32_at(&bytes, index);
            assert!(
                value.to_bits() == reference.to_bits(),
                "element {index}: {value} (the reference {reference})"
            );
        }
        assert_pinned(&bytes, &filled);
    }

    /// The center crop of the reference's default backend alone on a 3 x 2
    /// image of the bytes 1 to 18: one call cuts the longer side and fills
    /// the shorter one, and the lower half of an odd gap lies before the
    /// image in the height as in the width. Both results are the reference's
    /// bytes.
    #[test]
    fn a_sample_is_cut_on_one_side_and_filled_on_the_other_as_the_reference() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_raw(3, 2, (1..=18).collect()).unwrap());

        // 1 wide, 5 high: the middle column, one zero row before it and two behind.
        let tall = crop_or_fill(Cow::Borrowed(&image), 1, 5);
        assert_eq!(tall.dimensions(), (1, 5));
        assert_eq!(
            tall.to_rgb8().into_raw(),
            [0, 0, 0, 4, 5, 6, 13, 14, 15, 0, 0, 0, 0, 0, 0]
        );

        // 6 wide, 1 high: the first row, one zero column before it and two behind.
        let wide = crop_or_fill(Cow::Borrowed(&image), 6, 1);
        assert_eq!(wide.dimensions(), (6, 1));
        assert_eq!(
            wide.to_rgb8().into_raw(),
            [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0, 0, 0]
        );
    }

    /// A bilinear `resample` resizes as the reference does: the width first,
    /// rounded to bytes, and then the height. Each digest is the SHA-256 of
    /// the reference processor's f32 tensor on the same bytes: two images
    /// scaled down and two scaled up to a shortest edge of 336 under the
    /// crop of 336.
    #[test]
    fn a_bilinear_resize_is_the_references_on_the_same_bytes() {
        use sha2::{Digest, Sha256};

        let mut config = reference_config();
        config.resampling = Some(2);

        // (width, height, seed, the reference's digest)
        let rows = [
            (
                1000,
                700,
                31,
                "cbd919764f6ee3a62da9a15dfc193d4a609784694cc3ffce03191ad2fcf3ea2f",
            ),
            (
                700,
                1000,
                37,
                "42cd130e67c5b2548ad1dc34cf44b678358e93479e0298a5f1564f8cc828a5e0",
            ),
            (
                200,
                150,
                43,
                "fdf502fc8a57b695af8c3bbaf6a2dd9dafd5c7f7bdc2cdd745433b48e8d702f7",
            ),
            (
                100,
                60,
                47,
                "7c12a708a6059ea57dfaaf2be19795d6e10e6a3b9642db9887bceb54c4181db1",
            ),
        ];
        let processor = LlavaProcessor::new().with_preprocessor_config(&config);
        let mut wrong = Vec::new();
        for (width, height, seed, pinned) in rows {
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let made = (
                result.encoder_input.shape().to_vec(),
                result.feature_token_counts.clone(),
            );
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if made != (vec![1, 3, 336, 336], vec![576]) || digest != pinned {
                wrong.push(format!("{width}x{height}: {made:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The anyres pipeline under a bilinear `resample` (the base image and
    /// the cut samples of the best fit) against the reference processor's
    /// output on the same bytes: two images scaled up and one scaled down.
    #[test]
    fn anyres_patches_of_a_bilinear_resize_match_the_reference() {
        use sha2::{Digest, Sha256};

        let mut config = reference_config();
        config.resampling = Some(2);

        // (width, height, seed, the samples, the reference's digest)
        let rows = [
            (
                50,
                80,
                23,
                3,
                "e1c6f6d6a6b689020b7530104f84e01664d248f6e089aafac1a203799331dad3",
            ),
            (
                90,
                40,
                29,
                3,
                "79eb465bb1060e8256b2cc9b255c257c0c1d4047736a3fcd03a95bca26c9cdf6",
            ),
            (
                1000,
                700,
                31,
                5,
                "d45a5eb65d83eacb966db30fad312aa0a5e270746ad7f9bb9eaa38efba6b072a",
            ),
        ];
        let processor = LlavaNextProcessor::new().with_preprocessor_config(&config);
        let mut wrong = Vec::new();
        for (width, height, seed, samples, pinned) in rows {
            let image = lcg_rgb_image(width, height, seed);
            let result = processor.preprocess(&[&image]).unwrap();
            let shape = result.encoder_input.shape().to_vec();
            let bytes = result.encoder_input.write_as(EncoderDtype::Float32);
            let digest = hex(&Sha256::digest(&bytes));
            if shape != vec![1, samples, 3, 336, 336] || digest != pinned {
                wrong.push(format!("{width}x{height}: {shape:?} {digest}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Compares `processor.preprocess_wire(batch, dtype)` against
    /// `processor.preprocess(batch)` written in `dtype`: both paths must
    /// succeed and match in shape, token counts, item sizes, and every byte.
    fn assert_llava_wire_matches_float_tensor(
        processor: &LlavaProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let two_pass = processor
            .preprocess(batch)
            .unwrap_or_else(|err| panic!("{case}: float path must succeed, got {err}"));
        assert!(
            matches!(two_pass.encoder_input, EncoderInput::F32(_)),
            "{case}: float path returns F32"
        );
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let one_pass = processor
                .preprocess_wire(batch, dtype)
                .expect("float wire dtype is written in one pass")
                .unwrap_or_else(|err| panic!("{case} {dtype}: wire path must succeed, got {err}"));
            assert!(
                matches!(
                    &one_pass.encoder_input,
                    EncoderInput::Wire { dtype: own, .. } if *own == dtype
                ),
                "{case} {dtype}: wire dtype"
            );
            assert_eq!(
                one_pass.encoder_input.shape(),
                two_pass.encoder_input.shape(),
                "{case} {dtype}: shape"
            );
            assert_eq!(
                one_pass.feature_token_counts, two_pass.feature_token_counts,
                "{case} {dtype}: tokens"
            );
            assert_eq!(
                one_pass.item_sizes, two_pass.item_sizes,
                "{case} {dtype}: sizes"
            );
            let expected = two_pass.encoder_input.write_as(dtype);
            let actual = one_pass.encoder_input.into_bytes_as(dtype).unwrap();
            assert!(actual == expected, "{case} {dtype}: bytes differ");
        }
        assert!(
            processor
                .preprocess_wire(batch, EncoderDtype::Uint8)
                .is_none(),
            "{case}: uint8 returns None"
        );
    }

    /// Compares `processor.preprocess_wire(batch, dtype)` against
    /// `processor.preprocess(batch)` on an intentionally refused batch: both
    /// paths must fail with the same error variant and message, and `uint8`
    /// must return `None`.
    fn assert_llava_wire_refusal_matches_float_tensor(
        processor: &LlavaProcessor,
        batch: &[&DynamicImage],
        case: &str,
    ) {
        let expected = processor
            .preprocess(batch)
            .expect_err(&format!("{case}: float path must refuse batch"));
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let actual = processor
                .preprocess_wire(batch, dtype)
                .expect("float wire dtype is written in one pass")
                .expect_err(&format!("{case} {dtype}: wire path must refuse batch"));
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected),
                "{case} {dtype}: error variant {actual:?} vs {expected:?}"
            );
            assert_eq!(actual.to_string(), expected.to_string(), "{case} {dtype}");
        }
        assert!(
            processor
                .preprocess_wire(batch, EncoderDtype::Uint8)
                .is_none(),
            "{case}: uint8 returns None"
        );
    }

    /// `LlavaProcessor::preprocess_wire` matches the float path across
    /// `bfloat16`, `float16`, and `float32`, both aspect-ratio modes (`Square`
    /// and `Pad`), edge sizes and strips, multi-image batches, non-formula
    /// shapes, and stale pooled buffers.
    #[test]
    fn llava_one_pass_wire_matches_float_tensor_across_dtypes_modes_and_sizes() {
        let square = LlavaProcessor::new();
        let pad = LlavaProcessor::new_with_pad();

        let big_cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&big_cfg);

        // Recycle a 512x512 bfloat16 wire (1,572,864 bytes) into an isolated
        // pool, then take a smaller 448x448 wire (1,204,224 bytes) of the same
        // 2 MiB class: the allocation is reused and its stale bytes are
        // overwritten.
        let big = lcg_rgb_image(512, 512, 1);
        let smaller = lcg_rgb_image(448, 448, 2);
        let bf16_wire = |image: &DynamicImage| {
            passthrough
                .preprocess_wire(&[image], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap()
        };
        static REUSE_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&REUSE_POOL, || {
            let larger = bf16_wire(&big);
            let recycled_ptr = larger.as_ptr();
            let recycled_cap = larger.capacity();
            buffer_pool::recycle(larger);
            assert_eq!(
                REUSE_POOL.held(),
                recycled_cap,
                "pool holds the recycled 512x512 wire"
            );
            let reused = bf16_wire(&smaller);
            assert_eq!(
                REUSE_POOL.held(),
                0,
                "smaller 448x448 wire took the pooled buffer"
            );
            assert_eq!(
                reused.as_ptr(),
                recycled_ptr,
                "smaller 448x448 wire reused the recycled allocation"
            );
            let expected = passthrough
                .preprocess(&[&smaller])
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::BFloat16)
                .unwrap();
            assert!(reused == expected, "reused 448x448 wire bytes");
        });

        let valid_sizes = [
            (1, 1),
            (7, 5),
            (16, 16),
            (255, 257),
            (335, 336),
            (336, 335),
            (336, 336),
            (337, 336),
            (336, 337),
            (640, 480),
            (480, 640),
            (4000, 15),
        ];
        for (i, &(w, h)) in valid_sizes.iter().enumerate() {
            let img = lcg_rgb_image(w, h, 10 + i as u32);
            assert_llava_wire_matches_float_tensor(&square, &[&img], &format!("square {w}x{h}"));
            assert_llava_wire_matches_float_tensor(&pad, &[&img], &format!("pad {w}x{h}"));
        }
        // Extreme strips exceed the 512 MiB resize decoder limit in Square mode
        // (1,344,000 x 336 x 3 = 1.35 GB) while succeeding in Pad mode (4000^2 x 3 = 48 MB).
        for (i, &(w, h)) in [(4000, 1), (1, 4000)].iter().enumerate() {
            let img = lcg_rgb_image(w, h, 30 + i as u32);
            assert_llava_wire_refusal_matches_float_tensor(
                &square,
                &[&img],
                &format!("square {w}x{h}"),
            );
            assert_llava_wire_matches_float_tensor(&pad, &[&img], &format!("pad {w}x{h}"));
        }

        // Multi-image batches mixing distinct input sizes.
        let a = lcg_rgb_image(336, 336, 50);
        let b = lcg_rgb_image(640, 480, 51);
        let c = lcg_rgb_image(15, 29, 52);
        assert_llava_wire_matches_float_tensor(&square, &[&a, &b, &c], "square batch 3");
        assert_llava_wire_matches_float_tensor(&pad, &[&a, &b, &c], "pad batch 3");

        // Shapes outside the square patch-formula road (rectangular and
        // non-multiple-of-16 sides) dispatch through `write_wire_images_by_table`
        // (plane formula for >= 16 px bfloat16 when AVX2 is available, direct
        // for float32 / <= 64 px bfloat16 / <= 296 px float16, packed u16 table
        // above those limits) and still match bit for bit.
        let has_formula = square.transforms.patch_formula.is_some();
        assert_eq!(
            square.uses_patch_formula(336, 336, EncoderDtype::BFloat16),
            has_formula
        );
        assert!(!square.uses_patch_formula(336, 336, EncoderDtype::Float16));
        assert!(!square.uses_patch_formula(336, 336, EncoderDtype::Float32));
        // One whole step is the smallest side the formula takes.
        assert_eq!(
            passthrough.uses_patch_formula(16, 16, EncoderDtype::BFloat16),
            has_formula
        );
        let one_step = lcg_rgb_image(16, 16, 53);
        assert_llava_wire_matches_float_tensor(&passthrough, &[&one_step], "passthrough 16x16");
        for (w, h) in [(1, 1), (8, 8), (15, 15), (17, 17), (330, 330), (336, 448)] {
            assert!(!passthrough.uses_patch_formula(w, h, EncoderDtype::BFloat16));
            let img = lcg_rgb_image(w, h, w + h);
            assert_llava_wire_matches_float_tensor(
                &passthrough,
                &[&img],
                &format!("passthrough {w}x{h}"),
            );
        }
        // Multi-image batches straddling the direct-vs-table thresholds
        // (`DIRECT_BF16_MAX_PIXELS` without a formula; `DIRECT_F16_MAX_PIXELS`
        // in float16: 128 px direct, 512 px packed table).
        let px8_a = lcg_rgb_image(8, 8, 54);
        let px8_b = lcg_rgb_image(8, 8, 55);
        assert_llava_wire_matches_float_tensor(
            &passthrough,
            &[&px8_a, &px8_b],
            "passthrough 8x8 batch 2 (128 px)",
        );
        let one_step_b = lcg_rgb_image(16, 16, 56);
        assert_llava_wire_matches_float_tensor(
            &passthrough,
            &[&one_step, &one_step_b],
            "passthrough 16x16 batch 2 (512 px)",
        );
        // Empty spatial dimension (0x16 with resize and crop disabled) succeeds.
        let zero = DynamicImage::ImageRgb8(RgbImage::new(0, 16));
        assert_llava_wire_matches_float_tensor(&passthrough, &[&zero], "zero width");
    }

    /// Every byte value `0..=255` of every channel through every wire road:
    /// square patch formula (`336x336` bfloat16), plane formula and direct
    /// (`15x18` = 270 px), packed `u16` table (`17x18` = 306 px float16, and
    /// `336x336` with no formula), plus processors with custom normalizations
    /// and disabled rescale or normalize.
    #[test]
    fn llava_one_pass_wire_writes_every_byte_value_in_every_channel_and_custom_norm() {
        let ramp_image = |w: u32, h: u32| {
            let mut raw = vec![0_u8; (w * h * 3) as usize];
            for (i, px) in raw.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let v = (i % 256) as u8;
                *px = [v, v.wrapping_add(85), v.wrapping_add(170)];
            }
            DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, raw).unwrap())
        };
        let square_ramp = ramp_image(336, 336);
        let direct_ramp = ramp_image(15, 18);
        let table_ramp = ramp_image(17, 18);

        let configs = [
            (
                "clip_passthrough",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    ..Default::default()
                },
            ),
            (
                "half_norm",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    image_mean: Some(vec![0.5, 0.5, 0.5]),
                    image_std: Some(vec![0.5, 0.5, 0.5]),
                    ..Default::default()
                },
            ),
            (
                "distinct_norm",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    image_mean: Some(vec![0.1, 0.2, 0.3]),
                    image_std: Some(vec![0.4, 0.5, 0.6]),
                    ..Default::default()
                },
            ),
            (
                "no_normalize",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    do_normalize: Some(false),
                    ..Default::default()
                },
            ),
            (
                "no_rescale",
                PreProcessorConfig {
                    do_resize: Some(false),
                    do_center_crop: Some(false),
                    do_rescale: Some(false),
                    ..Default::default()
                },
            ),
        ];

        let clip_proc = LlavaProcessor::new().with_preprocessor_config(&configs[0].1);
        let clip_bf16 = clip_proc
            .preprocess_wire(&[&square_ramp], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap()
            .encoder_input
            .into_bytes_as(EncoderDtype::BFloat16)
            .unwrap();

        for (label, cfg) in &configs {
            let proc = LlavaProcessor::new().with_preprocessor_config(cfg);
            assert_llava_wire_matches_float_tensor(&proc, &[&square_ramp], &format!("{label} 336"));
            assert_llava_wire_matches_float_tensor(
                &proc,
                &[&direct_ramp],
                &format!("{label} 15x18"),
            );
            assert_llava_wire_matches_float_tensor(
                &proc,
                &[&table_ramp],
                &format!("{label} 17x18"),
            );
            if *label != "clip_passthrough" {
                let other_bf16 = proc
                    .preprocess_wire(&[&square_ramp], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                assert_ne!(other_bf16, clip_bf16, "{label}: distinct from CLIP");
            }
        }

        // Forcing `patch_formula = None` on a 336x336 processor exercises the
        // bfloat16 table road at the formula's own size.
        let mut no_formula = clip_proc;
        no_formula.transforms.patch_formula = None;
        assert!(!no_formula.uses_patch_formula(336, 336, EncoderDtype::BFloat16));
        assert_llava_wire_matches_float_tensor(&no_formula, &[&square_ramp], "no_formula 336");
    }

    /// Every `DynamicImage` pixel format and alpha pattern matches the float
    /// path in `bfloat16`, `float16`, and `float32` for both `Square` and
    /// `Pad` modes.
    #[test]
    fn llava_one_pass_wire_matches_float_path_across_formats_and_alpha() {
        let (w, h) = (64_u32, 48_u32);
        let n = (w * h) as usize;
        let b8 = lcg_bytes(n * 4, 71);
        let b16: Vec<u16> = lcg_bytes(n * 8, 72)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let bf32: Vec<f32> = lcg_bytes(n * 4, 73)
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect();
        let mut rgba = b8[..n * 4].to_vec();
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[3] = match i % 5 {
                0 => 0,
                1 => 1,
                2 => 128,
                3 => 254,
                _ => 255,
            };
        }
        let images: Vec<(&str, DynamicImage)> = vec![
            (
                "rgb8",
                DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, b8[..n * 3].to_vec()).unwrap()),
            ),
            (
                "rgba8",
                DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, rgba).unwrap()),
            ),
            (
                "luma8",
                DynamicImage::ImageLuma8(GrayImage::from_raw(w, h, b8[..n].to_vec()).unwrap()),
            ),
            (
                "luma_a8",
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(w, h, b8[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb16",
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba16",
                DynamicImage::ImageRgba16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 4].to_vec()).unwrap(),
                ),
            ),
            (
                "luma16",
                DynamicImage::ImageLuma16(
                    image::ImageBuffer::from_raw(w, h, b16[..n].to_vec()).unwrap(),
                ),
            ),
            (
                "luma_a16",
                DynamicImage::ImageLumaA16(
                    image::ImageBuffer::from_raw(w, h, b16[..n * 2].to_vec()).unwrap(),
                ),
            ),
            (
                "rgb32f",
                DynamicImage::ImageRgb32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 3].to_vec()).unwrap(),
                ),
            ),
            (
                "rgba32f",
                DynamicImage::ImageRgba32F(
                    image::ImageBuffer::from_raw(w, h, bf32[..n * 4].to_vec()).unwrap(),
                ),
            ),
        ];
        let square = LlavaProcessor::new();
        let pad = LlavaProcessor::new_with_pad();
        for (label, img) in &images {
            assert_llava_wire_matches_float_tensor(&square, &[img], &format!("square {label}"));
            assert_llava_wire_matches_float_tensor(&pad, &[img], &format!("pad {label}"));
        }
    }

    /// Empty batches, mismatched prepared shapes on both the formula and table
    /// roads, wire byte-length overflow, and decoder-limit refusals match the
    /// float path's errors.
    #[test]
    fn llava_one_pass_wire_refuses_empty_mismatched_overflow_and_decoder_limit() {
        let processor = LlavaProcessor::new();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            assert!(matches!(
                processor.preprocess_wire(&[], dtype),
                Some(Err(TransformError::EmptyBatch))
            ));
        }
        assert!(processor
            .preprocess_wire(&[], EncoderDtype::Uint8)
            .is_none());

        // Mismatched batch shapes on both formula (336x336 vs 320x320) and
        // table (15x15 vs 17x17) roads.
        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);
        for (first, second) in [
            (lcg_rgb_image(336, 336, 80), lcg_rgb_image(320, 320, 81)),
            (lcg_rgb_image(15, 15, 82), lcg_rgb_image(17, 17, 83)),
        ] {
            let expected = passthrough.preprocess(&[&first, &second]).unwrap_err();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let actual = passthrough
                    .preprocess_wire(&[&first, &second], dtype)
                    .unwrap()
                    .unwrap_err();
                assert_eq!(
                    std::mem::discriminant(&actual),
                    std::mem::discriminant(&expected),
                    "{dtype}: error variant {actual:?} vs {expected:?}"
                );
                assert_eq!(actual.to_string(), expected.to_string(), "{dtype}");
            }
        }

        // Mismatched batch shapes are refused before taking any pool storage,
        // with the float path's exact error text.
        static MISMATCH_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let big = lcg_rgb_image(512, 512, 85);
        let smaller = lcg_rgb_image(448, 448, 86);
        let huge_a = DynamicImage::ImageRgb8(RgbImage::new(2048, 2048));
        let small_b = lcg_rgb_image(336, 336, 87);
        let same_width = lcg_rgb_image(512, 448, 88);
        let same_height = lcg_rgb_image(448, 512, 89);
        buffer_pool::with_pool(&MISMATCH_POOL, || {
            // Prime both the 2 MiB class (2- and 3-image 336x336 bf16/f16
            // wires) and the 4 MiB class (2-image 512x512 bf16/f16 and
            // 2-/3-image 336x336 f32 wires) so any premature wire reservation
            // in any float dtype drains `MISMATCH_POOL.held()`.
            let primed_2m = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let primed_4m = buffer_pool::take(2 * 3 * 512 * 512 * 2);
            let primed_cap = primed_2m.capacity() + primed_4m.capacity();
            buffer_pool::recycle(primed_2m);
            buffer_pool::recycle(primed_4m);
            assert_eq!(MISMATCH_POOL.held(), primed_cap);
            let check_refused_matches_expected =
                |proc: &LlavaProcessor,
                 batch: &[&DynamicImage],
                 expected: &TransformError,
                 case: &str| {
                    for dtype in [
                        EncoderDtype::BFloat16,
                        EncoderDtype::Float16,
                        EncoderDtype::Float32,
                    ] {
                        let actual = proc
                            .preprocess_wire(batch, dtype)
                            .expect("float wire dtype is handled")
                            .expect_err("wire path refuses batch");
                        assert_eq!(
                            std::mem::discriminant(&actual),
                            std::mem::discriminant(expected),
                            "{case} ({dtype}): error variant {actual:?} vs {expected:?}"
                        );
                        assert_eq!(actual.to_string(), expected.to_string(), "{case} ({dtype})");
                        assert_eq!(
                            MISMATCH_POOL.held(),
                            primed_cap,
                            "{case} ({dtype}) took nothing from the pool"
                        );
                    }
                };
            let check_refused_untouched =
                |proc: &LlavaProcessor, batch: &[&DynamicImage], case: &str| {
                    let expected = proc
                        .preprocess(batch)
                        .expect_err("float path refuses mismatched or over-limit batch");
                    check_refused_matches_expected(proc, batch, &expected, case);
                };
            check_refused_untouched(
                &passthrough,
                &[&big, &smaller],
                "mismatched 512x512 + 448x448",
            );
            check_refused_untouched(
                &passthrough,
                &[&huge_a, &small_b],
                "mismatched 2048x2048 + 336x336",
            );
            // A later image that differs from the first in one dimension only.
            for (second, case) in [
                (&same_width, "mismatched 512x512 + 512x448"),
                (&same_height, "mismatched 512x512 + 448x512"),
            ] {
                check_refused_untouched(&passthrough, &[&big, second], case);
            }
            // Mismatched batches where an image also fails the decoder limit:
            // the mismatched image itself (`[336x336, 6700x6700]` on
            // passthrough and `[336x336, 1x6700]` on pad), the first image, a
            // later image after an earlier mismatch, and two later images both
            // over the limit (the earlier wins), all matching `preprocess`
            // without taking pool storage.
            let over_passthrough = DynamicImage::ImageLuma8(GrayImage::new(6700, 6700));
            check_refused_untouched(
                &passthrough,
                &[&small_b, &over_passthrough],
                "passthrough [336x336, 6700x6700] limit before mismatch",
            );

            let pad_no_resize = LlavaProcessor::new_with_pad().with_preprocessor_config(&cfg);
            // Straddle the 512 MiB limit (6688 under, 6700 over) without
            // asking `preprocess` to materialize a 640 MiB 6688x6688 tensor;
            // keep float-path parity on a smaller 1x1000 strip.
            let under_limit_strip = DynamicImage::ImageRgb8(RgbImage::new(1, 6688));
            let expected_6688 = TransformError::InvalidShape {
                expected: "[3, 336, 336]".to_string(),
                actual: vec![3, 6688, 6688],
            };
            check_refused_matches_expected(
                &pad_no_resize,
                &[&small_b, &under_limit_strip],
                &expected_6688,
                "pad mismatched 1x6688 strip under limit returns InvalidShape",
            );
            let small_strip = DynamicImage::ImageRgb8(RgbImage::new(1, 1000));
            let over_a = DynamicImage::ImageRgb8(RgbImage::new(1, 6700));
            let over_b = DynamicImage::ImageRgb8(RgbImage::new(1, 6800));
            for (batch, case) in [
                (
                    vec![&small_b, &small_strip],
                    "pad mismatched 1x1000 strip matches float InvalidShape",
                ),
                (
                    vec![&over_a, &smaller],
                    "first image refused before mismatch",
                ),
                (vec![&small_b, &over_a], "mismatched image itself refused"),
                (
                    vec![&small_b, &smaller, &over_a],
                    "later image refused after mismatch",
                ),
                (
                    vec![&small_b, &over_a, &over_b],
                    "two later images refused: first wins",
                ),
            ] {
                check_refused_untouched(&pad_no_resize, &batch, case);
            }
        });

        // A later image whose emitted size matches the first's but whose own
        // preparation fails the decoder limit: sizes agree, so the wire is
        // reserved and then freed when the write loop's `prepared_image` arm
        // refuses it (patch-formula road for square bf16; plane-formula/table
        // for non-square bf16, packed table for f16, and direct for f32).
        let thin = DynamicImage::new_rgb8(1, 1_586);
        assert_llava_wire_refusal_matches_float_tensor(
            &processor,
            &[&small_b, &thin],
            "later image refused after wire reserved (default square: formula bf16, table f16, direct f32)",
        );
        let rect_crop_cfg = PreProcessorConfig {
            crop_size: Some(std::collections::HashMap::from([
                ("height".to_string(), 320),
                ("width".to_string(), 336),
            ])),
            ..Default::default()
        };
        let rect_crop = LlavaProcessor::new().with_preprocessor_config(&rect_crop_cfg);
        assert_llava_wire_refusal_matches_float_tensor(
            &rect_crop,
            &[&small_b, &thin],
            "later image refused after wire reserved (rectangular crop: plane-formula/table bf16, table f16, direct f32)",
        );
        static MATCH_REFUSAL_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&MATCH_REFUSAL_POOL, || {
            let b_bf16 = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let b_f16 = buffer_pool::take(2 * 3 * 336 * 336 * 2);
            let b_f32 = buffer_pool::take(2 * 3 * 336 * 336 * 4);
            let (cap_bf16, cap_f16, cap_f32) =
                (b_bf16.capacity(), b_f16.capacity(), b_f32.capacity());
            buffer_pool::recycle(b_bf16);
            buffer_pool::recycle(b_f16);
            buffer_pool::recycle(b_f32);
            let mut remaining = cap_bf16 + cap_f16 + cap_f32;
            assert_eq!(MATCH_REFUSAL_POOL.held(), remaining);
            for (dtype, cap) in [
                (EncoderDtype::BFloat16, cap_bf16),
                (EncoderDtype::Float16, cap_f16),
                (EncoderDtype::Float32, cap_f32),
            ] {
                assert!(processor
                    .preprocess_wire(&[&small_b, &thin], dtype)
                    .unwrap()
                    .is_err());
                remaining -= cap;
                assert_eq!(
                    MATCH_REFUSAL_POOL.held(),
                    remaining,
                    "{dtype}: wire taken on matching sizes is not recycled on trailing refusal"
                );
            }
        });

        // Batch byte length overflow refuses before taking any pool buffer.
        assert!(matches!(
            batch_len(&[usize::MAX, 3, 336, 336], 2, "LLaVA image output"),
            Err(TransformError::ReserveRefused(_))
        ));

        // Decoder limit refusal matches the float path's error variant and message.
        let mut huge_target = LlavaProcessor::new();
        huge_target.image_size = 50_000;
        let tiny = lcg_rgb_image(16, 16, 84);
        let float_err = huge_target.preprocess(&[&tiny]).unwrap_err();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let wire_err = huge_target
                .preprocess_wire(&[&tiny], dtype)
                .unwrap()
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&wire_err),
                std::mem::discriminant(&float_err),
                "{dtype}: error variant {wire_err:?} vs {float_err:?}"
            );
            assert_eq!(wire_err.to_string(), float_err.to_string(), "{dtype}");
        }
    }

    /// All four per-image wire walks (`write_wire_images_by_formula`,
    /// `write_wire_images_direct`, `write_wire_images_by_formula_planes`, and
    /// `write_wire_images_by_table`) return the exact
    /// `TransformError::InvalidShape` variant and text that `stack_batch`
    /// returns when a trailing image's prepared dimensions differ from the
    /// first image's.
    #[test]
    fn write_wire_images_roads_agree_with_stack_batch_invalid_shape_text() {
        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);

        // Formula road (square multiple of 16, bfloat16, when formula is present).
        if let Some(formula) = &passthrough.transforms.patch_formula {
            let a = lcg_rgb_image(16, 16, 91);
            let b = lcg_rgb_image(15, 14, 92);
            let expected = passthrough.preprocess(&[&a, &b]).unwrap_err();
            let first = passthrough.prepared_image(&a).unwrap();
            let image_bytes = 3 * 16 * 16 * 2;
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_by_formula(&[&a, &b], first, 16, &mut wire, image_bytes, formula)
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected)
            );
            assert_eq!(actual.to_string(), expected.to_string(), "formula road");
        }

        // Direct road (8x6 = 48 px, rectangular so w != h, all float dtypes).
        let a8 = lcg_rgb_image(8, 6, 93);
        let b7 = lcg_rgb_image(7, 5, 94);
        let expected_direct = passthrough.preprocess(&[&a8, &b7]).unwrap_err();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            let first = passthrough.prepared_image(&a8).unwrap();
            let image_bytes = 3 * 8 * 6 * dtype.element_size();
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_direct(&[&a8, &b7], first, (8, 6), &mut wire, image_bytes, dtype)
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected_direct),
                "direct road ({dtype})"
            );
            assert_eq!(
                actual.to_string(),
                expected_direct.to_string(),
                "direct road ({dtype})"
            );
        }

        // Plane-formula and packed-table roads via `write_wire_images_by_table`
        // (17x19 = 323 px > DIRECT_F16_MAX_PIXELS, rectangular so w != h:
        // bfloat16 delegates to `write_wire_images_by_formula_planes` when a
        // formula is present and uses the packed table otherwise; float16 uses
        // the packed table).
        let a17 = lcg_rgb_image(17, 19, 95);
        let b15 = lcg_rgb_image(15, 13, 96);
        let expected_table = passthrough.preprocess(&[&a17, &b15]).unwrap_err();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
            let first = passthrough.prepared_image(&a17).unwrap();
            let image_bytes = 3 * 17 * 19 * dtype.element_size();
            let mut wire = vec![0u8; 2 * image_bytes];
            let actual = passthrough
                .write_wire_images_by_table(
                    &[&a17, &b15],
                    first,
                    (17, 19),
                    &mut wire,
                    image_bytes,
                    dtype,
                )
                .unwrap_err();
            assert_eq!(
                std::mem::discriminant(&actual),
                std::mem::discriminant(&expected_table),
                "table/plane-formula road ({dtype})"
            );
            assert_eq!(
                actual.to_string(),
                expected_table.to_string(),
                "table/plane-formula road ({dtype})"
            );
        }
    }

    /// One shared `LlavaProcessor` (by `Arc` reference and cloned handles)
    /// produces the exact float-path bytes across eight concurrent threads in
    /// every wire dtype.
    #[test]
    fn one_shared_llava_processor_writes_wires_across_eight_threads() {
        use std::sync::Arc;

        let processor = Arc::new(LlavaProcessor::new());
        let specs: [(u32, u32, EncoderDtype); 8] = [
            (336, 336, EncoderDtype::BFloat16),
            (640, 480, EncoderDtype::BFloat16),
            (256, 256, EncoderDtype::BFloat16),
            (480, 640, EncoderDtype::Float16),
            (336, 336, EncoderDtype::Float16),
            (1024, 768, EncoderDtype::Float32),
            (16, 16, EncoderDtype::Float32),
            (255, 257, EncoderDtype::BFloat16),
        ];
        let images: Vec<_> = specs
            .iter()
            .enumerate()
            .map(|(i, &(w, h, _))| lcg_rgb_image(w, h, 200 + i as u32))
            .collect();
        let expected: Vec<Vec<u8>> = images
            .iter()
            .zip(&specs)
            .map(|(img, &(_, _, dtype))| {
                processor
                    .preprocess(&[img])
                    .unwrap()
                    .encoder_input
                    .write_as(dtype)
            })
            .collect();

        std::thread::scope(|scope| {
            let handles: Vec<_> = images
                .iter()
                .zip(&specs)
                .zip(&expected)
                .enumerate()
                .map(|(i, ((img, &(_, _, dtype)), expected))| {
                    let shared = Arc::clone(&processor);
                    let cloned = (*processor).clone();
                    scope.spawn(move || {
                        let proc_ref: &LlavaProcessor = if i % 2 == 0 { &shared } else { &cloned };
                        for _ in 0..3 {
                            let actual = proc_ref
                                .preprocess_wire(&[img], dtype)
                                .unwrap()
                                .unwrap()
                                .encoder_input
                                .into_bytes_as(dtype)
                                .unwrap();
                            assert!(actual == *expected, "thread {i} {dtype}");
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("worker thread");
            }
        });
    }

    /// Pins which writer road each LLaVA 1.5 wire class takes: square
    /// multiples of 16 in `bfloat16` take the patch formula, non-formula
    /// `bfloat16` images of at least 16 pixels take the flat plane formula
    /// (never `write_u16_planes`), sub-16-pixel `bfloat16` and `float16` up to
    /// 296 pixels take the direct table road, larger `float16` and no-formula
    /// `bfloat16` take the packed `u16` table road, and `float32` takes direct.
    #[test]
    fn llava_wire_roads_pin_formula_planes_direct_and_u16_table() {
        let cfg = PreProcessorConfig {
            do_resize: Some(false),
            do_center_crop: Some(false),
            ..Default::default()
        };
        let passthrough = LlavaProcessor::new().with_preprocessor_config(&cfg);
        let has_formula = passthrough.transforms.patch_formula.is_some();

        let run = |proc: &LlavaProcessor, imgs: &[&DynamicImage], dtype: EncoderDtype| {
            let _ = take_wire_road_counts();
            let actual = proc
                .preprocess_wire(imgs, dtype)
                .expect("float wire")
                .expect("wire ok")
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            let counts = take_wire_road_counts();
            let expected = proc
                .preprocess(imgs)
                .unwrap()
                .encoder_input
                .into_bytes_as(dtype)
                .unwrap();
            assert!(actual == expected, "bytes differ for {dtype}");
            counts
        };

        if has_formula {
            for side in [16u32, 336] {
                let img = lcg_rgb_image(side, side, side);
                let c = run(&passthrough, &[&img], EncoderDtype::BFloat16);
                assert_eq!(c.formula_patches, 1, "{side}x{side} bf16: {c:?}");
                assert_eq!(c.formula_planes, 0, "{side}x{side} bf16: {c:?}");
                assert_eq!(c.u16_table, 0, "{side}x{side} bf16: {c:?}");
            }
            for (w, h) in [
                (8u32, 8u32),
                (64, 1),
                (65, 1),
                (256, 1),
                (17, 17),
                (33, 33),
                (337, 337),
                (320, 336),
                (1000, 10),
                (10, 1000),
            ] {
                let img = lcg_rgb_image(w, h, w * 31 + h);
                let c = run(&passthrough, &[&img], EncoderDtype::BFloat16);
                assert_eq!(c.formula_planes, 1, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.formula_patches, 0, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.direct, 0, "{w}x{h} bf16: {c:?}");
                assert_eq!(c.u16_table, 0, "{w}x{h} bf16: {c:?}");
            }
            let img17_a = lcg_rgb_image(17, 17, 77);
            let img17_b = lcg_rgb_image(17, 17, 78);
            let img17_c = lcg_rgb_image(17, 17, 79);
            let batch2 = run(&passthrough, &[&img17_a, &img17_b], EncoderDtype::BFloat16);
            assert_eq!(batch2.formula_planes, 2, "17x17 b2 bf16: {batch2:?}");
            assert_eq!(batch2.u16_table, 0, "17x17 b2 bf16: {batch2:?}");
            let batch3 = run(
                &passthrough,
                &[&img17_a, &img17_b, &img17_c],
                EncoderDtype::BFloat16,
            );
            assert_eq!(batch3.formula_planes, 3, "17x17 b3 bf16: {batch3:?}");
            assert_eq!(batch3.u16_table, 0, "17x17 b3 bf16: {batch3:?}");
        }

        for (w, h) in [(1u32, 1u32), (3, 5)] {
            let img = lcg_rgb_image(w, h, w * 13 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::BFloat16);
            assert_eq!(c.direct, 1, "{w}x{h} bf16: {c:?}");
            assert_eq!(c.u16_table, 0, "{w}x{h} bf16: {c:?}");
        }

        for (w, h) in [
            (1u32, 1u32),
            (65, 1),
            (256, 1),
            (257, 1),
            (17, 17),
            (296, 1),
        ] {
            let img = lcg_rgb_image(w, h, w * 17 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float16);
            assert_eq!(c.direct, 1, "{w}x{h} f16: {c:?}");
            assert_eq!(c.u16_table, 0, "{w}x{h} f16: {c:?}");
        }
        for (w, h) in [
            (297u32, 1u32),
            (298, 1),
            (299, 1),
            (320, 1),
            (512, 1),
            (336, 336),
            (337, 337),
        ] {
            let img = lcg_rgb_image(w, h, w * 19 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float16);
            assert_eq!(c.u16_table, 1, "{w}x{h} f16: {c:?}");
            assert_eq!(c.direct, 0, "{w}x{h} f16: {c:?}");
        }
        for (w, h) in [(1u32, 1u32), (17, 17), (337, 337)] {
            let img = lcg_rgb_image(w, h, w * 23 + h);
            let c = run(&passthrough, &[&img], EncoderDtype::Float32);
            assert_eq!(c.direct, 1, "{w}x{h} f32: {c:?}");
            assert_eq!(c.u16_table, 0, "{w}x{h} f32: {c:?}");
        }

        let mut no_formula = passthrough.clone();
        no_formula.transforms.patch_formula = None;
        let img337 = lcg_rgb_image(337, 337, 99);
        let c = run(&no_formula, &[&img337], EncoderDtype::BFloat16);
        assert_eq!(c.u16_table, 1, "no-formula 337x337 bf16: {c:?}");
        assert_eq!(c.formula_planes, 0, "no-formula 337x337 bf16: {c:?}");
    }
}
