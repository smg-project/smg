//! DeepSeek-V4.1 vision preprocessor.
//!
//! Port of the reference `load_image` in the checkpoint's
//! `inference/image_processor.py` (the same math as the serving engine's
//! `models/deepseek_v4_1/common/mm_preprocess.py`) so that token counts and
//! pixel values match the reference. Each `<｜deepseek_image｜>` placeholder
//! in the prompt expands to `[IMAGE_START] + ([IMAGE] * n_llm_w +
//! [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]` positions; every span position
//! carries `image_token_id` in `input_ids` and the roles ride along in a
//! per-image `types` tensor (the reference's out-of-band `token_types`).
//! IMAGE slots receive aligner rows in reading order; the delimiters take the
//! learned `image_start` / `image_newline` / `image_end` vectors.
//!
//! The span is spliced verbatim: the engine no longer pads the span for
//! compressor alignment, so the budget is the full `max_image_tokens`
//! and no token is reserved.

use std::borrow::Cow;

use image::{DynamicImage, Rgb, RgbImage};
use ndarray::Array4;

use crate::{
    buffer_pool::{self, PooledFrame},
    encoder_inputs::{
        EncoderDtype, EncoderInput, ModelSpecificValue, PixelNorm, PreprocessedEncoderInputs,
    },
    pixel_convert::{PatchGrid, WireWriter},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::VisionPreProcessor,
        transforms::{
            buffer_over_decoder_limit, contain_pad_plan, pad_to_size_pil_rgb,
            resize_bicubic_pil_rgb, resize_bicubic_pil_rgb_pooled, rgb_bytes, TransformError,
            TENSOR_PIXEL_BYTES,
        },
    },
};

enum PlacedBytes<'a> {
    Unpooled(Cow<'a, [u8]>),
    Pooled(PooledFrame),
}

impl PlacedBytes<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Unpooled(bytes) => bytes,
            Self::Pooled(frame) => &frame.0,
        }
    }
}

struct PlacedRgb<'a> {
    rgb: PlacedBytes<'a>,
    width: usize,
    height: usize,
    pad_x: usize,
    pad_y: usize,
}

/// Span role tags carried by the per-image `types` tensor (the reference's
/// out-of-band `token_types`).
pub(crate) const IMAGE_START: i64 = 0;
pub(crate) const IMAGE: i64 = 1;
pub(crate) const IMAGE_NEW_LINE: i64 = 2;
pub(crate) const IMAGE_END: i64 = 3;

/// Padding color of the reference `ImageOps.pad` call.
const PAD_COLOR: Rgb<u8> = Rgb([127, 127, 127]);

const DEFAULT_PATCH_SIZE: usize = 14;
const DEFAULT_DOWNSAMPLE_RATIO: usize = 3;
const DEFAULT_MAX_NUM_TOKENS: usize = 1024;
/// The geometry needs a start, an end, and at least one row of one token: a
/// configured `max_image_tokens` below this would underflow the budget maths.
const MIN_MAX_NUM_TOKENS: usize = 4;
const DEFAULT_MIN_PIXELS: usize = 295936;

/// Resize plan for one image: ViT patch grid, LLM token grid, and the target
/// pixel size, all derived from the original pixel size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridPlan {
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub best_height: usize,
    pub best_width: usize,
}

impl GridPlan {
    /// Total number of LLM tokens the image span occupies.
    pub(crate) fn num_image_tokens(&self) -> usize {
        num_image_tokens(self.n_llm_h, self.n_llm_w)
    }
}

fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

/// Token grid the aligner produces from a patch grid of this pixel size.
fn llm_grid(
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    downsample_ratio: usize,
) -> (usize, usize) {
    (
        ((best_height / patch_size) as f64 / downsample_ratio as f64).ceil() as usize,
        ((best_width / patch_size) as f64 / downsample_ratio as f64).ceil() as usize,
    )
}

/// Largest aspect-preserving pixel size whose token grid still fits in
/// max_n_token. Returns (best_height, best_width).
fn solve_resize_ratio(
    height: f64,
    width: f64,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = height / width;
    let max_w_float = ((max_n_token - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        // very tall: collapse to a single column
        return ((max_n_token - 2) / 2 * cell, cell);
    }
    if max_h_float < 1.0 {
        // very wide: collapse to a single row
        return (cell, (max_n_token - 3) * cell);
    }
    let beta =
        (max_w_float.floor() * cell as f64 / width).min(max_h_float.floor() * cell as f64 / height);
    (
        (height * beta / patch_size as f64).floor() as usize * patch_size,
        (width * beta / patch_size as f64).floor() as usize * patch_size,
    )
}

/// Shrink the pixel size until the image costs at most max_n_token LLM tokens.
fn safe_resize(
    height: f64,
    width: f64,
    best_height: usize,
    best_width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize, usize, usize) {
    let (mut n_llm_h, mut n_llm_w) =
        llm_grid(best_height, best_width, patch_size, downsample_ratio);
    let (mut best_height, mut best_width) = (best_height, best_width);
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token {
        (best_height, best_width) =
            solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token);
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, patch_size, downsample_ratio);
        debug_assert!(num_image_tokens(n_llm_h, n_llm_w) <= max_n_token);
    }
    (n_llm_h, n_llm_w, best_height, best_width)
}

/// Reading-order span layout: one IMAGE_NEW_LINE per row.
pub(crate) fn image_token_types(n_llm_h: usize, n_llm_w: usize) -> Vec<i64> {
    let mut types = Vec::with_capacity(num_image_tokens(n_llm_h, n_llm_w));
    types.push(IMAGE_START);
    for _ in 0..n_llm_h {
        types.extend(std::iter::repeat_n(IMAGE, n_llm_w));
        types.push(IMAGE_NEW_LINE);
    }
    types.push(IMAGE_END);
    types
}

/// DeepSeek-V4.1 per-image transform (the PIL-input equivalent of the
/// reference `load_image`).
#[derive(Debug, Clone)]
pub struct DeepseekV41Processor {
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
    min_pixels: usize,
    max_wh_ratio: Option<f64>,
}

impl Default for DeepseekV41Processor {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepseekV41Processor {
    /// Processor with the checkpoint's `vision_config` defaults.
    pub fn new() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            downsample_ratio: DEFAULT_DOWNSAMPLE_RATIO,
            max_n_token: DEFAULT_MAX_NUM_TOKENS,
            min_pixels: DEFAULT_MIN_PIXELS,
            max_wh_ratio: None,
        }
    }

    /// Build from a preprocessor config, falling back to the checkpoint
    /// defaults for absent fields. DeepSeek-V4.1 ships no
    /// `preprocessor_config.json`; overrides use the `vision_config` field
    /// names from `config.json`.
    pub fn from_preprocessor_config(config: &PreProcessorConfig) -> Self {
        // Every geometry input is floored at 1: a zero from a malformed
        // config would divide by zero (patch) or saturate the grid
        // (downsample) instead of producing a request error later.
        Self {
            patch_size: config.get_patch_size(DEFAULT_PATCH_SIZE).max(1),
            downsample_ratio: config
                .get_extra("downsample_ratio")
                .unwrap_or(DEFAULT_DOWNSAMPLE_RATIO)
                .max(1),
            max_n_token: config
                .get_extra("max_image_tokens")
                .unwrap_or(DEFAULT_MAX_NUM_TOKENS)
                .max(MIN_MAX_NUM_TOKENS),
            min_pixels: config.min_pixels.unwrap_or(DEFAULT_MIN_PIXELS),
            max_wh_ratio: config
                .get_extra::<f64>("max_wh_ratio")
                .filter(|ratio| ratio.is_finite() && *ratio > 0.0),
        }
    }

    /// Resize plan for an image of the given original size; a pure function
    /// of its arguments (the reference `plan_image_grid` / `load_image`
    /// geometry).
    pub fn plan_image_grid(&self, width: u32, height: u32) -> GridPlan {
        let p = self.patch_size;
        let mut width = f64::from(width);
        let mut height = f64::from(height);
        if let Some(max_wh_ratio) = self.max_wh_ratio {
            if width > height * max_wh_ratio {
                width = height * max_wh_ratio;
            }
        }
        if 0.0 < width * height && width * height < self.min_pixels as f64 {
            let ratio = (self.min_pixels as f64 / (width * height)).sqrt();
            // Python `int()` truncates toward zero; the values are positive.
            width = (width * ratio).trunc();
            height = (height * ratio).trunc();
        }
        let best_width = (width / p as f64).ceil() as usize * p;
        let best_height = (height / p as f64).ceil() as usize * p;
        let (n_llm_h, n_llm_w, best_height, best_width) = safe_resize(
            height,
            width,
            best_height,
            best_width,
            p,
            self.downsample_ratio,
            self.max_n_token,
        );
        GridPlan {
            n_vit_h: best_height / p,
            n_vit_w: best_width / p,
            n_llm_h,
            n_llm_w,
            best_height,
            best_width,
        }
    }

    /// The reference stretches with `>=` here while `plan_image_grid` clamps with `>` (see `transform`).
    fn stretches(&self, width: u32, height: u32) -> bool {
        self.max_wh_ratio
            .is_some_and(|ratio| f64::from(width) >= ratio * f64::from(height))
    }

    /// The pixel size and layout of one decoded image: the reference
    /// `load_image`'s resize or pad to the plan's size, over the image's own
    /// RGB bytes (borrowed when it is already RGB8).
    fn transform(&self, image: &DynamicImage, plan: &GridPlan) -> Result<RgbImage, TransformError> {
        let (width, height, rgb) = rgb_bytes(image);
        let (width, height) = (width as u32, height as u32);
        let (out_w, out_h) = (plan.best_width as u32, plan.best_height as u32);
        // The reference stretches with `>=` here while `plan_image_grid`
        // clamps the width with `>`, so at exactly
        // `width == max_wh_ratio * height` the width is kept and the
        // image is stretched rather than padded. Pillow's `Image.resize`
        // defaults to BICUBIC.
        if self.stretches(width, height) {
            resize_bicubic_pil_rgb(&rgb, width, height, out_w, out_h)
        } else {
            pad_to_size_pil_rgb(&rgb, width, height, out_w, out_h, PAD_COLOR)
        }
    }

    fn prepare_placed<'a>(
        &self,
        image: &'a DynamicImage,
        plan: &GridPlan,
    ) -> Result<PlacedRgb<'a>, TransformError> {
        let (width, height, rgb) = rgb_bytes(image);
        let (width, height) = (width as u32, height as u32);
        let (out_w, out_h) = (plan.best_width as u32, plan.best_height as u32);
        let (target_w, target_h, pad_x, pad_y) = if self.stretches(width, height) {
            (out_w, out_h, 0, 0)
        } else {
            contain_pad_plan(width, height, out_w, out_h)?
        };
        if width == target_w && height == target_h {
            if width == 0 || height == 0 {
                return Err(TransformError::ShapeError(format!(
                    "PIL bicubic RGB source {width}x{height} must be non-empty"
                )));
            }
            return Ok(PlacedRgb {
                rgb: PlacedBytes::Unpooled(rgb),
                width: target_w as usize,
                height: target_h as usize,
                pad_x: pad_x as usize,
                pad_y: pad_y as usize,
            });
        }
        let resized = resize_bicubic_pil_rgb_pooled(&rgb, width, height, target_w, target_h)?;
        Ok(PlacedRgb {
            rgb: PlacedBytes::Pooled(PooledFrame(resized)),
            width: target_w as usize,
            height: target_h as usize,
            pad_x: pad_x as usize,
            pad_y: pad_y as usize,
        })
    }

    /// The image's pixel bytes in patch order, appended to `out`: patch
    /// `(i, j)` in row-major order holds `[c, dy, dx]` elements, matching the
    /// reference `reshape(3, n_vit_h, p, n_vit_w, p).permute(1, 3, 0, 2, 4)`
    /// before it normalizes them (`/ 255`, then `(x - 0.5) / 0.5`).
    fn patchify_into(&self, image: &RgbImage, plan: &GridPlan, out: &mut Vec<u8>) {
        let p = self.patch_size;
        let raw = image.as_raw();
        let row_stride = plan.best_width * 3;
        for i in 0..plan.n_vit_h {
            for j in 0..plan.n_vit_w {
                for c in 0..3 {
                    for dy in 0..p {
                        let row = &raw[(i * p + dy) * row_stride + j * p * 3..][..p * 3];
                        out.extend(row.as_chunks::<3>().0.iter().map(|pixel| pixel[c]));
                    }
                }
            }
        }
    }

    /// [`Self::preprocess_into_wire`]'s table fallback, a patch row at a time:
    /// the road of every dtype and core the vector formula does not serve.
    /// Out of line: its loops are compiled alone, so what the caller holds
    /// beside them does not move their registers.
    #[inline(never)]
    fn patchify_through_tables(
        &self,
        image: &RgbImage,
        plan: &GridPlan,
        writer: &WireWriter,
        band: &mut [u8],
    ) {
        let p = self.patch_size;
        let raw = image.as_raw();
        let row_stride = plan.best_width * 3;
        let run_bytes = p * writer.element_size();
        let mut written = 0;
        for i in 0..plan.n_vit_h {
            for j in 0..plan.n_vit_w {
                for c in 0..3 {
                    for dy in 0..p {
                        let row = &raw[(i * p + dy) * row_stride + j * p * 3..][..p * 3];
                        writer.write_channel(
                            &mut band[written..written + run_bytes],
                            row.as_chunks::<3>().0,
                            c,
                        );
                        written += run_bytes;
                    }
                }
            }
        }
    }

    /// [`Self::plan_image_grid`] held to the allocation limit of the image
    /// decoder: a plan whose float tensor, the largest buffer of the image (its
    /// tiles cover the resized image), is above it is refused here, before
    /// any buffer is built, so the token count and the preprocessing agree on
    /// every image.
    fn checked_plan(&self, width: u32, height: u32) -> Result<GridPlan, TransformError> {
        let plan = self.plan_image_grid(width, height);
        if plan.n_vit_h == 0 || plan.n_vit_w == 0 {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image plans an empty {}x{} patch grid",
                plan.n_vit_h, plan.n_vit_w
            )));
        }
        if let Some((bytes, limit)) = buffer_over_decoder_limit(
            plan.best_width as u64,
            plan.best_height as u64,
            TENSOR_PIXEL_BYTES,
        ) {
            return Err(TransformError::ShapeError(format!(
                "a {width}x{height} image plans a {}x{} tensor of {bytes} bytes, above the {limit} bytes the image decoder admits for one decoded image",
                plan.best_width, plan.best_height
            )));
        }
        Ok(plan)
    }

    /// The resize plan of every image of the batch, in order.
    fn plans(&self, images: &[&DynamicImage]) -> Result<Vec<GridPlan>, TransformError> {
        images
            .iter()
            .map(|image| self.checked_plan(image.width(), image.height()))
            .collect()
    }

    /// One image's band in `writer`'s dtype, `placed` centered in the plan's
    /// size with `pad_rgb` around it: full interior patch rows straight from
    /// its bytes, border and side-padded rows through one `p`-row strip.
    fn write_placed_band(
        &self,
        placed: &PlacedRgb<'_>,
        plan: &GridPlan,
        writer: &WireWriter,
        pad_rgb: [u8; 3],
        band: &mut [u8],
    ) {
        let p = self.patch_size;
        let src = placed.rgb.as_slice();
        let row_band_bytes = plan.n_vit_w * 3 * p * p * writer.element_size();
        let dst_stride = plan.best_width * 3;
        let src_stride = placed.width * 3;
        let pad_left_bytes = placed.pad_x * 3;
        let copy_bytes = placed
            .width
            .min(plan.best_width.saturating_sub(placed.pad_x))
            * 3;
        debug_assert_eq!(plan.best_width, plan.n_vit_w * p);
        debug_assert_eq!(plan.best_height, plan.n_vit_h * p);
        debug_assert_eq!(src.len(), placed.width * placed.height * 3);
        debug_assert_eq!(band.len(), plan.n_vit_h * row_band_bytes);

        let mut scratch: Option<(Vec<u8>, PooledFrame)> = None;
        let mut write_strip_rows = |row_range: std::ops::Range<usize>, dst: &mut [u8]| {
            debug_assert_eq!(dst.len(), row_range.len() * row_band_bytes);
            // One `p`-row RGB strip keeps border and horizontal-pad rows on `write_patches`
            // without allocating a full padded canvas; hoisted so top+bottom borders share it.
            let (pad_row, strip) = scratch.get_or_insert_with(|| {
                let mut pad_row = vec![0u8; dst_stride];
                for px in pad_row.as_chunks_mut::<3>().0 {
                    *px = pad_rgb;
                }
                let mut strip = PooledFrame(buffer_pool::take_kept(p * dst_stride));
                strip.0.clear();
                for _ in 0..p {
                    strip.0.extend_from_slice(&pad_row);
                }
                (pad_row, strip)
            });
            let layout = PatchGrid {
                image: (plan.best_width, p),
                grid: (plan.n_vit_w, 1),
                patch: p,
            };
            let mut off = 0;
            for i in row_range {
                let top = i * p;
                let pad_top = placed.pad_y.saturating_sub(top).min(p);
                let src_y = top.saturating_sub(placed.pad_y);
                let rows_in = (p - pad_top).min(placed.height.saturating_sub(src_y));
                for dy in 0..pad_top {
                    strip.0[dy * dst_stride..(dy + 1) * dst_stride].copy_from_slice(pad_row);
                }
                for dy in 0..rows_in {
                    let s_off = (src_y + dy) * src_stride;
                    let d_off = (pad_top + dy) * dst_stride + pad_left_bytes;
                    strip.0[d_off..d_off + copy_bytes]
                        .copy_from_slice(&src[s_off..s_off + copy_bytes]);
                }
                for dy in (pad_top + rows_in)..p {
                    strip.0[dy * dst_stride..(dy + 1) * dst_stride].copy_from_slice(pad_row);
                }
                let wrote =
                    writer.write_patches(&mut dst[off..off + row_band_bytes], &strip.0, &layout);
                assert!(wrote, "has_patch_formula guaranteed a patch formula");
                off += row_band_bytes;
            }
            debug_assert_eq!(off, dst.len(), "every strip row of dst must be written");
        };

        if placed.pad_x == 0 && placed.width == plan.best_width {
            let first_full = placed.pad_y.div_ceil(p).min(plan.n_vit_h);
            let last_full = ((placed.pad_y + placed.height) / p)
                .min(plan.n_vit_h)
                .max(first_full);
            let mut written_rows = 0;
            if first_full > 0 {
                write_strip_rows(0..first_full, &mut band[..first_full * row_band_bytes]);
                written_rows += first_full;
            }
            if last_full > first_full {
                let mid_rows = last_full - first_full;
                let src_y0 = first_full * p - placed.pad_y;
                let mid_rgb =
                    &src[src_y0 * placed.width * 3..(src_y0 + mid_rows * p) * placed.width * 3];
                let layout = PatchGrid {
                    image: (placed.width, mid_rows * p),
                    grid: (plan.n_vit_w, mid_rows),
                    patch: p,
                };
                let wrote = writer.write_patches(
                    &mut band[first_full * row_band_bytes..last_full * row_band_bytes],
                    mid_rgb,
                    &layout,
                );
                assert!(wrote, "has_patch_formula guaranteed a patch formula");
                written_rows += mid_rows;
            }
            if last_full < plan.n_vit_h {
                write_strip_rows(
                    last_full..plan.n_vit_h,
                    &mut band[last_full * row_band_bytes..],
                );
                written_rows += plan.n_vit_h - last_full;
            }
            debug_assert_eq!(written_rows, plan.n_vit_h);
        } else {
            write_strip_rows(0..plan.n_vit_h, band);
        }
    }

    /// [`VisionPreProcessor::preprocess_wire`]'s work once the writer exists:
    /// the batch's patches written once in the wire's dtype into one pooled
    /// buffer, each image's band behind the one before it.
    fn preprocess_into_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
        writer: &WireWriter,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let plans = self.plans(images)?;
        let total_patches = checked_patch_total(plans.iter().map(|plan| {
            plan.n_vit_h
                .checked_mul(plan.n_vit_w)
                .ok_or_else(|| refused("its size overflows usize"))
        }))?;
        let p = self.patch_size;
        let patch_bytes = output_len(&[3, p, p, writer.element_size()])?;
        // A pooled buffer: its bytes are a previous request's until the
        // bands are written, and the bands cover it.
        let mut wire = PooledFrame(
            buffer_pool::try_take(output_len(&[total_patches, patch_bytes])?).map_err(refused)?,
        );
        let mut written = 0;
        for (image, plan) in images.iter().zip(&plans) {
            let band_bytes = plan.n_vit_h * plan.n_vit_w * patch_bytes;
            if writer.has_patch_formula() {
                let placed = self.prepare_placed(image, plan)?;
                let band = &mut wire.0[written..written + band_bytes];
                self.write_placed_band(&placed, plan, writer, PAD_COLOR.0, band);
            } else {
                let transformed = self.transform(image, plan)?;
                let band = &mut wire.0[written..written + band_bytes];
                self.patchify_through_tables(&transformed, plan, writer, band);
            }
            written += band_bytes;
        }
        debug_assert_eq!(written, wire.0.len());
        let encoder_input = EncoderInput::wire(
            wire.take(),
            dtype,
            vec![total_patches, 3, p, p],
            wire_norm(p),
        )
        .map_err(TransformError::ShapeError)?;
        Ok(with_spans(images, &plans, encoder_input))
    }
}

/// The sum of patch counts across a batch, or the request's error on `usize` overflow.
fn checked_patch_total(
    counts: impl IntoIterator<Item = Result<usize, TransformError>>,
) -> Result<usize, TransformError> {
    counts.into_iter().try_fold(0usize, |total, count| {
        total
            .checked_add(count?)
            .ok_or_else(|| refused("its size overflows usize"))
    })
}

/// The request's error for a patch output that cannot be reserved.
fn refused(reason: impl std::fmt::Display) -> TransformError {
    TransformError::ReserveRefused(format!(
        "cannot reserve DeepSeek-V4.1 patch output: {reason}"
    ))
}

/// The product of `factors`, the size of a patch output, or the request's
/// error when `usize` cannot count it.
fn output_len(factors: &[usize]) -> Result<usize, TransformError> {
    factors
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| refused("its size overflows usize"))
}

/// The `f32` every pixel byte normalizes to, in the reference's own `f32`
/// operation order: `v / 255`, then `(x - 0.5) / 0.5`. The table replaces
/// two divisions per element with a lookup and keeps every bit, since each
/// entry is that computation.
fn value_table() -> [f32; 256] {
    std::array::from_fn(|value| (value as f32 / 255.0 - 0.5) / 0.5)
}

/// [`value_table`]'s normalization in the form a wire carries: every byte
/// less 127.5, over 127.5, the same for the three channels. In `f32` it
/// rounds once where the reference rounds twice, so half of its `float32`
/// values are not the reference's; narrowed to `bfloat16` or `float16`,
/// every byte's value is the reference's value narrowed. So the one-pass
/// wire is written with this normalization in those two dtypes, and with
/// [`value_table`] itself in `float32`; it names this normalization in all
/// three.
fn wire_norm(patch_size: usize) -> PixelNorm {
    PixelNorm {
        scale: 1.0,
        offset: [127.5; 3],
        divisor: [127.5; 3],
        channel_block: patch_size * patch_size,
    }
}

/// The batch's outputs around its patches, the same for both forms of the
/// encoder input: every image's token count and size, its grids and the
/// roles of its span.
fn with_spans(
    images: &[&DynamicImage],
    plans: &[GridPlan],
    encoder_input: EncoderInput,
) -> PreprocessedEncoderInputs {
    let mut feature_token_counts = Vec::with_capacity(images.len());
    let mut item_sizes = Vec::with_capacity(images.len());
    let mut vit_grid = Vec::with_capacity(images.len() * 2);
    let mut llm_grid = Vec::with_capacity(images.len() * 2);
    let mut types = Vec::new();
    let mut patches_per_image = Vec::with_capacity(images.len());
    let mut types_per_image = Vec::with_capacity(images.len());
    for (image, plan) in images.iter().zip(plans) {
        feature_token_counts.push(plan.num_image_tokens());
        item_sizes.push((image.width(), image.height()));
        vit_grid.extend([plan.n_vit_h as i64, plan.n_vit_w as i64]);
        llm_grid.extend([plan.n_llm_h as i64, plan.n_llm_w as i64]);
        types.extend(image_token_types(plan.n_llm_h, plan.n_llm_w));
        patches_per_image.push((plan.n_vit_h * plan.n_vit_w) as i64);
        types_per_image.push(plan.num_image_tokens() as i64);
    }

    let n_images = images.len();
    PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
        .with_extra(
            "vit_grid",
            ModelSpecificValue::IntTensor {
                data: vit_grid,
                shape: vec![n_images, 2],
            },
        )
        .with_extra(
            "llm_grid",
            ModelSpecificValue::IntTensor {
                data: llm_grid,
                shape: vec![n_images, 2],
            },
        )
        .with_extra("types", ModelSpecificValue::int_1d(types))
        .with_extra(
            "patches_per_image",
            ModelSpecificValue::int_1d(patches_per_image),
        )
        .with_extra(
            "types_per_image",
            ModelSpecificValue::int_1d(types_per_image),
        )
}

impl VisionPreProcessor for DeepseekV41Processor {
    /// An image's resize plan, padding and patches depend on that image and the config only.
    fn supports_per_image_preprocessing(&self) -> bool {
        true
    }

    fn default_mean(&self) -> [f64; 3] {
        [0.5, 0.5, 0.5]
    }

    fn default_std(&self) -> [f64; 3] {
        [0.5, 0.5, 0.5]
    }

    /// The patches are the image's own bytes, as an engine that normalizes on
    /// device takes them. Others get the wire when the caller names a dtype,
    /// else `wire_norm`'s values: the reference's bits in `bfloat16` and
    /// `float16`, and within 2^-24 of them in `float32`.
    fn emits_pixel_bytes(&self) -> bool {
        true
    }

    #[expect(
        clippy::expect_used,
        reason = "the patch buffer is written in patch order and sized by the plans it is reshaped by"
    )]
    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(images)?;

        let plans = self.plans(images)?;
        let total_patches: usize = plans.iter().map(|plan| plan.n_vit_h * plan.n_vit_w).sum();
        let p = self.patch_size;
        // Every image's patches land in the one buffer the engine reads, in
        // order; no per-image copy. The buffer comes from the byte pool, where
        // the tensor a sent request wrote out went back.
        let mut encoder_input =
            buffer_pool::take_empty(output_len(&[total_patches, 3, p, p])?).map_err(refused)?;
        for (image, plan) in images.iter().zip(&plans) {
            let transformed = self.transform(image, plan)?;
            self.patchify_into(&transformed, plan, &mut encoder_input);
        }

        // The engine consumes patches as `(np, 3, p, p)` (see its
        // `DeepseekV4VLImagePixelInputs`).
        let encoder_input = Array4::from_shape_vec((total_patches, 3, p, p), encoder_input)
            .expect("the patch buffer matches its shape by construction");
        let encoder_input = EncoderInput::bytes(encoder_input, wire_norm(p));
        Ok(with_spans(images, &plans, encoder_input))
    }

    /// The batch written once in `dtype` through the crate's writer. For
    /// `bfloat16` and `float16` the writer is that of the normalization the
    /// wire carries: every byte's value there is the reference's value
    /// narrowed. In `float32` the values of that normalization are not the
    /// reference's, so the writer is that of `value_table` itself: every
    /// element is the four bytes of the reference's value. `None` for
    /// `uint8`: `preprocess` gives the bytes.
    fn preprocess_wire(
        &self,
        images: &[&DynamicImage],
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        let writer = match dtype {
            EncoderDtype::BFloat16 | EncoderDtype::Float16 => {
                WireWriter::new(&wire_norm(self.patch_size), dtype)?
            }
            EncoderDtype::Float32 => WireWriter::of_table(&[value_table(); 3], dtype)?,
            EncoderDtype::Uint8 => return None,
        };
        Some(self.preprocess_into_wire(images, dtype, &writer))
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        Ok(self.checked_plan(width, height)?.num_image_tokens())
    }

    fn image_input_elements(&self, width: u32, height: u32) -> Option<usize> {
        if width == 0 || height == 0 {
            return None;
        }
        let plan = self.checked_plan(width, height).ok()?;
        let p = self.patch_size;
        output_len(&[plan.n_vit_h, plan.n_vit_w, 3, p, p]).ok()
    }

    fn patch_downsample_geometry(&self) -> Option<(usize, usize)> {
        Some((self.patch_size, self.downsample_ratio))
    }

    fn model_name(&self) -> &'static str {
        "deepseek_v41"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits},
        vision::transforms::RGB_PIXEL_BYTES,
        FieldLayout,
    };

    fn plan(width: u32, height: u32) -> GridPlan {
        DeepseekV41Processor::new().plan_image_grid(width, height)
    }

    /// Reference values from the checkpoint's `image_processor.py`
    /// (patch=14, downsample=3, max_n_token=1024, min_pixels=295936,
    /// max_wh_ratio=None) and DeepSeek's `deepseek-recipe` token spec; the
    /// budget is the full 1024 tokens since no alignment pad is reserved.
    #[test]
    fn plan_matches_reference_table_without_pad_reservation() {
        let cases = [
            ((100, 100), (546, 546), (13, 13), 184),
            ((640, 480), (644, 490), (16, 12), 206),
            ((1024, 768), (1036, 770), (25, 19), 496),
            ((1024, 1024), (1036, 1036), (25, 25), 652),
            ((1920, 1080), (1708, 966), (41, 23), 968),
            ((4000, 4000), (1302, 1302), (31, 31), 994),
            ((4000, 3000), (1512, 1134), (36, 27), 1001),
            ((8000, 1000), (3696, 462), (88, 11), 981),
        ];
        for ((w, h), (bw, bh), (lw, lh), tokens) in cases {
            let p = plan(w, h);
            assert_eq!((p.best_width, p.best_height), (bw, bh), "{w}x{h}");
            assert_eq!((p.n_llm_w, p.n_llm_h), (lw, lh), "{w}x{h}");
            assert_eq!(p.num_image_tokens(), tokens, "{w}x{h}");
        }
        // Small images are upscaled to min_pixels (a square of 544x544 =
        // 295936 pixels); ceil-to-patch makes the best size 546x546.
        assert_eq!((plan(100, 100).n_vit_w, plan(100, 100).n_vit_h), (39, 39));
        assert_eq!(
            (plan(4000, 4000).n_vit_w, plan(4000, 4000).n_vit_h),
            (93, 93)
        );
    }

    #[test]
    fn extreme_aspects_collapse_to_single_strip_using_the_full_budget() {
        // Extremely tall: solve_resize_ratio collapses to a single column of
        // 511 rows (511 * 2 + 2 = 1024).
        let p = plan(2, 1_000_000);
        assert_eq!((p.n_llm_w, p.n_llm_h), (1, 511));
        assert_eq!(p.num_image_tokens(), 1024);

        // Extremely wide: collapses to a single row of 1021 tokens
        // (1 * 1022 + 2 = 1024).
        let p = plan(1_000_000, 2);
        assert_eq!((p.n_llm_w, p.n_llm_h), (1021, 1));
        assert_eq!(p.num_image_tokens(), 1024);
    }

    #[test]
    fn token_types_are_reading_order_with_row_delimiters() {
        assert_eq!(
            image_token_types(2, 3),
            vec![
                IMAGE_START,
                IMAGE,
                IMAGE,
                IMAGE,
                IMAGE_NEW_LINE,
                IMAGE,
                IMAGE,
                IMAGE,
                IMAGE_NEW_LINE,
                IMAGE_END,
            ]
        );
    }

    /// `max_wh_ratio` (absent from the checkpoint, so no golden covers it)
    /// selects the reference's stretch arm with `>=` while the plan clamps
    /// with `>`: at and above the ratio a solid image fills every patch (a
    /// contain-fit would leave gray pad rows); below it the pad arm runs.
    #[test]
    fn max_wh_ratio_selects_the_stretch_arm_like_the_reference() {
        let config: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"max_wh_ratio": 2.0})).unwrap();
        let processor = DeepseekV41Processor::from_preprocessor_config(&config);
        let unbounded = DeepseekV41Processor::new();
        assert_eq!(processor.max_wh_ratio, Some(2.0));

        // Wider than the ratio: the plan clamps the width first; exactly the
        // ratio: not clamped.
        assert!(
            processor.plan_image_grid(300, 100).best_width
                < unbounded.plan_image_grid(300, 100).best_width
        );
        assert_eq!(
            processor.plan_image_grid(200, 100).best_width,
            unbounded.plan_image_grid(200, 100).best_width
        );

        let white = Rgb([255, 255, 255]);
        let fill_values = |w: u32, h: u32| -> Vec<f32> {
            use crate::test_support::assert_same_bytes;
            let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, white));
            let out = processor.preprocess(&[&image]).unwrap();
            let wire = processor
                .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                .unwrap()
                .unwrap();
            assert_same_bytes(
                &wire.encoder_input.write_as(EncoderDtype::BFloat16),
                &out.encoder_input.write_as(EncoderDtype::BFloat16),
                &format!("{w}x{h} bfloat16 wire"),
            );
            out.encoder_input.as_f32().iter().copied().collect()
        };
        for (w, h) in [(300, 100), (200, 100)] {
            assert!(
                fill_values(w, h).iter().all(|v| (v - 1.0).abs() < 1e-6),
                "{w}x{h} must be stretched, not padded"
            );
        }
        // 160x100 is below the ratio and its best box is not exactly 1.6:1,
        // so the contain-fit pads gray columns.
        assert!(
            fill_values(160, 100).iter().any(|v| *v < 0.5),
            "160x100 must be padded, not stretched"
        );
    }

    /// `patch_size` and `downsample_ratio`, the `vision_config` names, set
    /// the grid: each key moves the plan of a 640x480 image away from the
    /// checkpoint's 14 and 3 by itself, and a zero is floored at one.
    #[test]
    fn the_grid_follows_the_patch_size_and_downsample_ratio_keys() {
        let from = |value: serde_json::Value| {
            let config: PreProcessorConfig = serde_json::from_value(value).unwrap();
            DeepseekV41Processor::from_preprocessor_config(&config)
        };
        // (LLM grid, pixel box), each as (height, width).
        let grid = |p: GridPlan| ((p.n_llm_h, p.n_llm_w), (p.best_height, p.best_width));

        assert_eq!(grid(plan(640, 480)), ((12, 16), (490, 644)));
        // The patch sets the pixel box and the grid.
        let patch = from(serde_json::json!({"patch_size": 16}));
        assert_eq!(
            grid(patch.plan_image_grid(640, 480)),
            ((10, 14), (480, 640))
        );
        // The ratio sets the grid alone.
        let ratio = from(serde_json::json!({"downsample_ratio": 2}));
        assert_eq!(
            grid(ratio.plan_image_grid(640, 480)),
            ((18, 23), (490, 644))
        );

        // A zero would divide by zero (patch) or saturate the grid
        // (downsample): each key is floored at one.
        let zero = from(serde_json::json!({"patch_size": 0, "downsample_ratio": 0}));
        assert_eq!((zero.patch_size, zero.downsample_ratio), (1, 1));
    }

    /// `min_pixels` of the config sets the floor below which a small image
    /// is scaled up; a config without it keeps the default.
    #[test]
    fn the_floor_follows_the_min_pixels_key() {
        let from = |value: serde_json::Value| {
            let config: PreProcessorConfig = serde_json::from_value(value).unwrap();
            DeepseekV41Processor::from_preprocessor_config(&config)
        };

        assert_eq!(
            from(serde_json::json!({"min_pixels": 1024})).min_pixels,
            1024
        );
        assert_eq!(from(serde_json::json!({})).min_pixels, DEFAULT_MIN_PIXELS);
    }

    #[test]
    fn respects_max_image_tokens() {
        let config: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"max_image_tokens": 320})).unwrap();

        assert!(
            DeepseekV41Processor::from_preprocessor_config(&config)
                .calculate_num_tokens(4000, 4000)
                .unwrap()
                <= 320
        );
        assert!(
            DeepseekV41Processor::new()
                .calculate_num_tokens(4000, 4000)
                .unwrap()
                > 320
        );
        // A budget below the geometry's minimum is floored instead of
        // underflowing the resize maths.
        let tiny: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"max_image_tokens": 1})).unwrap();
        assert_eq!(
            DeepseekV41Processor::from_preprocessor_config(&tiny)
                .calculate_num_tokens(4000, 4000)
                .unwrap(),
            4
        );
    }

    #[test]
    fn extreme_aspect_images_error_instead_of_panicking() {
        let processor = DeepseekV41Processor::new();
        let tall = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 50_000, Rgb([0, 0, 0])));
        assert!(matches!(
            processor.preprocess(&[&tall]),
            Err(TransformError::ShapeError(_))
        ));
        let wide = DynamicImage::ImageRgb8(RgbImage::from_pixel(100_000, 1, Rgb([0, 0, 0])));
        assert!(matches!(
            processor.preprocess(&[&wide]),
            Err(TransformError::ShapeError(_))
        ));
    }

    #[test]
    fn preprocess_emits_engine_contract() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 48, Rgb([10, 200, 30])));
        let processor = DeepseekV41Processor::new();
        let out = processor.preprocess(&[&image]).unwrap();

        let plan = processor.plan_image_grid(64, 48);
        assert_eq!((plan.best_width, plan.best_height), (630, 476));
        let n_vit = plan.n_vit_h * plan.n_vit_w;
        let p = processor.patch_size;
        assert_eq!(out.encoder_input.shape(), &[n_vit, 3, p, p]);
        assert_eq!(out.feature_token_counts, vec![plan.num_image_tokens()]);
        assert_eq!(out.item_sizes, vec![(64, 48)]);

        let ModelSpecificValue::IntTensor { data, shape } = &out.model_specific["vit_grid"] else {
            panic!("vit_grid must be an int tensor");
        };
        assert_eq!(shape, &[1, 2]);
        assert_eq!(data, &[plan.n_vit_h as i64, plan.n_vit_w as i64]);

        let ModelSpecificValue::IntTensor { data, .. } = &out.model_specific["patches_per_image"]
        else {
            panic!("patches_per_image must be an int tensor");
        };
        assert_eq!(data, &[n_vit as i64]);

        let ModelSpecificValue::IntTensor { data: types, .. } = &out.model_specific["types"] else {
            panic!("types must be an int tensor");
        };
        assert_eq!(types.len(), plan.num_image_tokens());
        assert_eq!(types.first(), Some(&IMAGE_START));
        assert_eq!(types.last(), Some(&IMAGE_END));

        assert!(processor.emits_pixel_bytes());
        let EncoderInput::U8 { patches, norm } = &out.encoder_input else {
            panic!("the patches are the image's bytes");
        };
        assert_eq!(*norm, wire_norm(p));
        assert_eq!(patches[[0, 0, 0, 0]], 127);

        // The image is contain-fit into a slightly taller canvas, so the
        // top-left pixel is the gray pad color ...
        let pad_value = (127.0f32 / 255.0 - 0.5) / 0.5;
        assert!((out.encoder_input.as_f32()[[0, 0, 0, 0]] - pad_value).abs() < 1e-6);
        // ... while a center patch carries the (R=10) image content.
        let center_patch = (plan.n_vit_h / 2) * plan.n_vit_w + plan.n_vit_w / 2;
        let expected = (10.0f32 / 255.0 - 0.5) / 0.5;
        assert!((out.encoder_input.as_f32()[[center_patch, 0, 0, 0]] - expected).abs() < 0.02);
    }

    /// An image whose three channels run through the byte values at
    /// different paces.
    fn gradient(width: u32, height: u32, step: u32) -> DynamicImage {
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            Rgb([
                (x * step + y) as u8,
                (x + y * step) as u8,
                (255 - (x + y) % 256) as u8,
            ])
        }))
    }

    /// The one-pass wire against the two-pass bytes (`preprocess`, then the
    /// write in the wire's dtype): single images and a batch, padded above and
    /// below (640x480, 1920x1080, 96x48), at the sides (480x640; 965x1708 with
    /// a 1-px right pad and no resize) and at the plan's own size (546x546),
    /// in the three dtypes the wire is written in: the two narrow ones and
    /// `float32`, whose wire holds the four bytes of the reference's value of
    /// every byte. The outputs beside the patches are the two-pass path's.
    #[test]
    fn the_wire_equals_the_two_pass_bytes() {
        let processor = DeepseekV41Processor::new();
        let images = [
            gradient(640, 480, 3),
            gradient(1920, 1080, 5),
            gradient(96, 48, 9),
            gradient(546, 546, 7),
            gradient(480, 640, 3),
            gradient(965, 1708, 5),
        ];
        let own_size = processor.plan_image_grid(546, 546);
        assert_eq!((own_size.best_width, own_size.best_height), (546, 546));
        let reference = value_table();
        for dtype in [
            EncoderDtype::BFloat16,
            EncoderDtype::Float16,
            EncoderDtype::Float32,
        ] {
            for refs in [
                vec![&images[0]],
                vec![&images[3]],
                vec![&images[4]],
                vec![&images[5]],
                vec![&images[1], &images[2], &images[3], &images[0]],
            ] {
                let two_pass = processor.preprocess(&refs).unwrap();
                let wire = processor
                    .preprocess_wire(&refs, dtype)
                    .expect("this dtype is written in one pass")
                    .unwrap();
                let EncoderInput::Wire { dtype: own, .. } = &wire.encoder_input else {
                    panic!("{dtype}: the one-pass form is a wire");
                };
                assert_eq!(*own, dtype);
                assert_eq!(wire.encoder_input.shape(), two_pass.encoder_input.shape());
                let EncoderInput::U8 { patches, .. } = &two_pass.encoder_input else {
                    panic!("the two-pass form is the pixel bytes");
                };
                let expected = if dtype == EncoderDtype::Float32 {
                    patches
                        .iter()
                        .flat_map(|&byte| reference[usize::from(byte)].to_le_bytes())
                        .collect()
                } else {
                    two_pass.encoder_input.write_as(dtype)
                };
                assert!(
                    wire.encoder_input.write_as(dtype) == expected,
                    "{dtype}, {} images: the one-pass wire differs from the two-pass bytes",
                    refs.len()
                );
                if dtype == EncoderDtype::Float32 {
                    // `wire_norm` rounds once where the wire's reference rounds twice.
                    let floats = |bytes: &[u8]| -> Vec<f32> {
                        let (words, _) = bytes.as_chunks::<4>();
                        words.iter().map(|word| f32::from_le_bytes(*word)).collect()
                    };
                    let written = floats(&two_pass.encoder_input.write_as(dtype));
                    let expected = floats(&expected);
                    assert_eq!(written.len(), expected.len());
                    for (two_pass, wire) in written.iter().zip(&expected) {
                        assert!(
                            (two_pass - wire).abs() <= f32::EPSILON / 2.0,
                            "{} images: the two-pass float32 value {two_pass} is not within 2^-24 of {wire}",
                            refs.len()
                        );
                    }
                }
                assert_eq!(wire.feature_token_counts, two_pass.feature_token_counts);
                assert_eq!(wire.item_sizes, two_pass.item_sizes);
                assert_eq!(wire.model_specific.len(), two_pass.model_specific.len());
                for (key, value) in &two_pass.model_specific {
                    assert_eq!(
                        format!("{:?}", wire.model_specific[key]),
                        format!("{value:?}"),
                        "{dtype}: {key}"
                    );
                }
            }
        }
    }

    /// What the pixel cache relies on: images prepared one by one and joined equal the batch.
    #[test]
    fn images_prepared_one_by_one_and_joined_equal_the_batch() {
        let processor = DeepseekV41Processor::new();
        assert!(processor.supports_per_image_preprocessing());
        let layouts = std::collections::HashMap::from([
            ("vit_grid".to_string(), FieldLayout::Batched),
            ("llm_grid".to_string(), FieldLayout::Batched),
            ("types".to_string(), FieldLayout::flat("types_per_image")),
            ("patches_per_image".to_string(), FieldLayout::Batched),
            ("types_per_image".to_string(), FieldLayout::Batched),
        ]);
        let images = [
            gradient(640, 480, 3),
            gradient(1920, 1080, 5),
            gradient(96, 48, 9),
        ];
        let refs = [&images[0], &images[1], &images[2], &images[0]];
        let batch = processor.preprocess(&refs).unwrap();
        let parts: Vec<_> = refs
            .iter()
            .map(|image| processor.preprocess(&[*image]).unwrap())
            .collect();
        let joined =
            PreprocessedEncoderInputs::concat_refs(&parts.iter().collect::<Vec<_>>(), &layouts)
                .unwrap();
        assert_eq!(joined.encoder_input.shape(), batch.encoder_input.shape());
        assert!(
            joined.encoder_input.write_as(EncoderDtype::Uint8)
                == batch.encoder_input.write_as(EncoderDtype::Uint8)
        );
        assert_eq!(joined.feature_token_counts, batch.feature_token_counts);
        assert_eq!(joined.item_sizes, batch.item_sizes);
        for (key, value) in &batch.model_specific {
            assert_eq!(
                format!("{:?}", joined.model_specific[key]),
                format!("{value:?}"),
                "{key}"
            );
        }
    }

    /// The two roads of a band write the same bytes: the tables' walk, which
    /// every core runs for `float16` and a core without the vector unit for
    /// `bfloat16`, and the road the writer picks on this host, over an image
    /// the plan resizes and pads.
    #[test]
    fn the_tables_walk_writes_the_band_of_the_picked_road() {
        let processor = DeepseekV41Processor::new();
        let norm = wire_norm(processor.patch_size);
        let image = gradient(640, 480, 3);
        let plan = processor.plan_image_grid(image.width(), image.height());
        let transformed = processor.transform(&image, &plan).unwrap();
        for dtype in [EncoderDtype::BFloat16, EncoderDtype::Float16] {
            let writer = WireWriter::new(&norm, dtype).unwrap();
            let p = processor.patch_size;
            let band_bytes = plan.n_vit_h * plan.n_vit_w * 3 * p * p * writer.element_size();
            let mut picked = vec![0xAAu8; band_bytes];
            if writer.has_patch_formula() {
                let placed = processor.prepare_placed(&image, &plan).unwrap();
                processor.write_placed_band(&placed, &plan, &writer, PAD_COLOR.0, &mut picked);
            } else {
                processor.patchify_through_tables(&transformed, &plan, &writer, &mut picked);
            }
            let mut by_tables = vec![0x55u8; band_bytes];
            processor.patchify_through_tables(&transformed, &plan, &writer, &mut by_tables);
            assert!(picked == by_tables, "{dtype}");
        }
    }

    #[test]
    fn checked_patch_total_refuses_overflow_and_invalid_batch_matches_two_pass_error() {
        assert_eq!(checked_patch_total([Ok(3), Ok(4)]).unwrap(), 7);
        let overflow = checked_patch_total([Ok(usize::MAX - 1), Ok(2)]).unwrap_err();
        assert!(
            matches!(overflow, TransformError::ReserveRefused(ref msg) if msg.contains("overflows usize")),
            "unexpected overflow error: {overflow:?}"
        );

        let processor = DeepseekV41Processor::new();
        let good = gradient(64, 64, 1);
        let zero_height = DynamicImage::ImageRgb8(RgbImage::from_pixel(100_000, 1, Rgb([1, 2, 3])));
        let two_pass_err = processor.preprocess(&[&good, &zero_height]).unwrap_err();
        let wire_err = processor
            .preprocess_wire(&[&good, &zero_height], EncoderDtype::BFloat16)
            .unwrap()
            .unwrap_err();
        assert_eq!(format!("{wire_err:?}"), format!("{two_pass_err:?}"));
    }

    /// Why the `float32` wire is written with the reference's own table.
    /// Narrowed to `bfloat16` or `float16`, the writer's value of every byte
    /// is the reference's value narrowed. In `float32` the normalization a
    /// wire carries rounds once where the reference rounds twice, and half
    /// of the bytes differ: the writer of that dtype is the one of the
    /// reference's table, which writes the four bytes of its every value.
    /// `uint8` is not offered (`preprocess` gives the bytes). The empty batch answers
    /// as `preprocess` does.
    #[test]
    fn the_wire_is_written_only_where_its_values_are_the_float_paths() {
        let processor = DeepseekV41Processor::new();
        let norm = wire_norm(processor.patch_size);
        let reference = value_table();
        let pixels: [[u8; 3]; 256] = std::array::from_fn(|value| [value as u8; 3]);
        for (dtype, narrow) in [
            (EncoderDtype::BFloat16, f32_to_bf16_bits as fn(f32) -> u16),
            (EncoderDtype::Float16, f32_to_f16_bits),
        ] {
            let writer = WireWriter::new(&norm, dtype).unwrap();
            let expected: Vec<u8> = reference
                .iter()
                .flat_map(|&value| narrow(value).to_le_bytes())
                .collect();
            for channel in 0..3 {
                let mut written = [0u8; 512];
                writer.write_channel(&mut written, &pixels, channel);
                assert!(written[..] == expected[..], "{dtype}, channel {channel}");
            }
        }
        let differing = norm.table_f32()[0]
            .iter()
            .zip(&reference)
            .filter(|(wire, float)| wire.to_bits() != float.to_bits())
            .count();
        assert_eq!(
            differing, 128,
            "float32 values that are not the reference's"
        );

        let own = WireWriter::of_table(&[reference; 3], EncoderDtype::Float32).unwrap();
        let expected: Vec<u8> = reference
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        for channel in 0..3 {
            let mut written = [0u8; 1024];
            own.write_channel(&mut written, &pixels, channel);
            assert!(written[..] == expected[..], "float32, channel {channel}");
        }

        let image = gradient(64, 48, 1);
        assert!(processor
            .preprocess_wire(&[&image], EncoderDtype::Uint8)
            .is_none());
        assert!(matches!(
            processor.preprocess_wire(&[], EncoderDtype::BFloat16),
            Some(Err(TransformError::EmptyBatch))
        ));
    }

    /// A patch too large for the image decoder's allocation limit plans even a
    /// one-pixel image past it: the plan refuses the image in both forms of
    /// the output, alone and in a batch, before any patch output is reserved.
    #[test]
    fn a_patch_that_plans_past_the_image_decoders_allocation_limit_is_refused_by_the_plan() {
        let processor = DeepseekV41Processor {
            patch_size: 1 << 30,
            ..DeepseekV41Processor::new()
        };
        let image = gradient(1, 1, 1);
        let wire = |images: &[&DynamicImage]| {
            processor
                .preprocess_wire(images, EncoderDtype::BFloat16)
                .expect("a narrow wire")
        };

        for result in [
            wire(&[&image]),
            wire(&[&image; 3]),
            processor.preprocess(&[&image]),
        ] {
            assert!(
                matches!(&result, Err(TransformError::ShapeError(message))
                    if message.contains("the image decoder admits")),
                "{result:?}"
            );
        }
    }

    /// A patch output whose size `usize` cannot count is refused with the
    /// reservation's own error.
    #[test]
    fn a_patch_output_that_usize_cannot_count_is_refused() {
        let result = output_len(&[usize::MAX, 2]);
        assert!(
            matches!(&result, Err(TransformError::ReserveRefused(message))
                if message == "cannot reserve DeepSeek-V4.1 patch output: its size overflows usize"),
            "{result:?}"
        );
    }

    #[test]
    fn a_plan_past_the_image_decoders_allocation_limit_is_refused_before_any_buffer() {
        // A pixel floor and a token cap this large plan an ordinary image
        // whose resized image fits the limit the image decoder admits for one
        // decoded image while its float tensor passes it: the tensor is the
        // buffer held. The plan alone is read, no buffer is built.
        let config = PreProcessorConfig::from_json(
            r#"{"min_pixels":67108864,"max_image_tokens":1099511627776}"#,
        )
        .unwrap();
        let processor = DeepseekV41Processor::from_preprocessor_config(&config);
        let plan = processor.plan_image_grid(640, 480);
        let pixels = (plan.best_width * plan.best_height) as u64;
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(pixels * RGB_PIXEL_BYTES <= limit);
        assert!(pixels * TENSOR_PIXEL_BYTES > limit);
        assert!(processor.calculate_num_tokens(640, 480).is_err());
        // A config that plans within the limit reads as before.
        assert!(DeepseekV41Processor::new()
            .calculate_num_tokens(640, 480)
            .is_ok());
    }

    #[test]
    fn a_portrait_plan_is_held_to_the_limit_by_its_height() {
        // The same floor and cap plan a portrait image whose float tensor
        // passes the limit the image decoder admits for one decoded image
        // while a square of its width fits it: the plan is read by both of
        // its sides. The plan alone is read, no buffer is built.
        let config = PreProcessorConfig::from_json(
            r#"{"min_pixels":67108864,"max_image_tokens":1099511627776}"#,
        )
        .unwrap();
        let processor = DeepseekV41Processor::from_preprocessor_config(&config);
        let plan = processor.plan_image_grid(300, 900);
        let (width, height) = (plan.best_width as u64, plan.best_height as u64);
        let limit = image::Limits::default().max_alloc.unwrap();
        assert!(height > width);
        assert!(width * width * TENSOR_PIXEL_BYTES <= limit);
        assert!(width * height * TENSOR_PIXEL_BYTES > limit);
        assert!(processor.calculate_num_tokens(300, 900).is_err());
    }

    #[test]
    fn image_input_elements_matches_preprocessed_patch_tensors() {
        let default_proc = DeepseekV41Processor::new();
        for (w, h) in [(100, 100), (640, 480), (1920, 1080), (546, 546)] {
            let image = gradient(w, h, 3);
            let out = default_proc.preprocess(&[&image]).unwrap();
            assert_eq!(
                default_proc.image_input_elements(w, h),
                Some(out.encoder_input.view().len()),
                "{w}x{h}"
            );
            let wire = default_proc
                .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                .expect("bf16 wire")
                .unwrap();
            assert_eq!(
                default_proc.image_input_elements(w, h),
                Some(wire.encoder_input.view().len()),
                "{w}x{h} wire"
            );
        }

        let custom_cfg: PreProcessorConfig =
            serde_json::from_value(serde_json::json!({"patch_size": 16, "downsample_ratio": 2}))
                .unwrap();
        let custom_proc = DeepseekV41Processor::from_preprocessor_config(&custom_cfg);
        let image = gradient(640, 480, 5);
        let out = custom_proc.preprocess(&[&image]).unwrap();
        assert_eq!(
            custom_proc.image_input_elements(640, 480),
            Some(out.encoder_input.view().len())
        );
    }

    #[test]
    fn image_input_elements_rejects_zero_and_over_limit_dimensions() {
        let processor = DeepseekV41Processor::new();
        for (w, h) in [(0, 0), (0, 100), (100, 0)] {
            assert_eq!(processor.image_input_elements(w, h), None, "{w}x{h}");
        }
        let huge_plan_cfg = PreProcessorConfig::from_json(
            r#"{"min_pixels":67108864,"max_image_tokens":1099511627776}"#,
        )
        .unwrap();
        assert_eq!(
            DeepseekV41Processor::from_preprocessor_config(&huge_plan_cfg)
                .image_input_elements(640, 480),
            None
        );
        let oversized_patch = DeepseekV41Processor {
            patch_size: 1 << 30,
            ..DeepseekV41Processor::new()
        };
        assert_eq!(oversized_patch.image_input_elements(1, 1), None);
        let degenerate_grid = DeepseekV41Processor {
            downsample_ratio: 1,
            max_n_token: 5,
            min_pixels: 0,
            ..DeepseekV41Processor::new()
        };
        assert_eq!(degenerate_grid.image_input_elements(199, 100), None);
        assert!(matches!(
            degenerate_grid.calculate_num_tokens(199, 100),
            Err(TransformError::ShapeError(_))
        ));
    }

    #[test]
    fn bf16_in_writer_padding_pins_borders_channels_and_poisoned_pool() {
        use crate::buffer_pool::{self, BufferPool, SENTINEL};

        // `(127.0 - 127.5) / 127.5` -> bf16 `0xbb81`; `(255.0 - 127.5) / 127.5` -> `0x3f80`.
        const PAD_BF16: [u8; 2] = 0xbb81_u16.to_le_bytes();
        const WHITE_BF16: [u8; 2] = 0x3f80_u16.to_le_bytes();

        let processor = DeepseekV41Processor::new();
        let p = processor.patch_size;
        let pixel_bf16 = |wire: &[u8], n_vit_w: usize, x: usize, y: usize, c: usize| -> [u8; 2] {
            let idx = ((((y / p * n_vit_w + x / p) * 3 + c) * p + y % p) * p + x % p) * 2;
            [wire[idx], wire[idx + 1]]
        };

        let border_cases = [
            ("tb_even", 1708, 962, 1708, 962, 0, 2),
            ("tb_odd", 1708, 961, 1708, 961, 0, 2),
            ("resized_1080p", 1920, 1080, 1708, 961, 0, 2),
            ("lr_even", 962, 1708, 962, 1708, 2, 0),
            ("lr_odd", 961, 1708, 961, 1708, 2, 0),
            ("exact_fit", 546, 546, 546, 546, 0, 0),
        ];

        static POISON_POOL: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&POISON_POOL, || {
            for (label, w, h, tw, th, px, py) in border_cases {
                for class_bytes in [
                    buffer_pool::SMALLEST,
                    512 << 10,
                    1 << 20,
                    4 << 20,
                    8 << 20,
                    16 << 20,
                ] {
                    POISON_POOL.recycle(vec![SENTINEL; class_bytes]);
                }
                let white =
                    DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb([255, 255, 255])));
                let plan = processor.plan_image_grid(w, h);
                let out = processor
                    .preprocess_wire(&[&white], EncoderDtype::BFloat16)
                    .unwrap()
                    .unwrap();
                let bytes = out
                    .encoder_input
                    .into_wire_bytes_as(EncoderDtype::BFloat16)
                    .unwrap();
                let slice = bytes.as_slice();
                assert_eq!(
                    slice.len(),
                    plan.n_vit_h * plan.n_vit_w * 3 * p * p * 2,
                    "{label}"
                );
                let check_row = |y: usize, is_img: bool| {
                    for x in 0..plan.best_width {
                        let want = if is_img && x >= px && x < px + tw {
                            WHITE_BF16
                        } else {
                            PAD_BF16
                        };
                        for c in 0..3 {
                            assert_eq!(
                                pixel_bf16(slice, plan.n_vit_w, x, y, c),
                                want,
                                "{label} ({x},{y}) c={c}"
                            );
                        }
                    }
                };
                if py > 0 {
                    check_row(py - 1, false);
                }
                check_row(py, true);
                check_row(py + th - 1, true);
                if py + th < plan.best_height {
                    check_row(py + th, false);
                    check_row(plan.best_height - 1, false);
                }
            }
            let _ = POISON_POOL.trim_if_quiet() + POISON_POOL.trim_if_quiet();
        });

        let asym_norm = PixelNorm {
            scale: 1.0,
            offset: [10.0, 20.0, 30.0],
            divisor: [100.0, 110.0, 120.0],
            channel_block: p * p,
        };
        let asym_writer = WireWriter::new(&asym_norm, EncoderDtype::BFloat16).unwrap();
        let pad_rgb = [10u8, 120, 240];
        let mut expected_pad = [[0u8; 2]; 3];
        for (c, slot) in expected_pad.iter_mut().enumerate() {
            asym_writer.write_channel(slot, &[pad_rgb], c);
        }
        let placed = PlacedRgb {
            rgb: PlacedBytes::Unpooled(Cow::Owned(vec![200u8; 23 * 23 * 3])),
            width: 23,
            height: 23,
            pad_x: 2,
            pad_y: 2,
        };
        let asym_plan = GridPlan {
            n_vit_h: 2,
            n_vit_w: 2,
            n_llm_h: 1,
            n_llm_w: 1,
            best_height: 28,
            best_width: 28,
        };
        let mut band = vec![0xAAu8; 4 * 3 * p * p * 2];
        if asym_writer.has_patch_formula() {
            processor.write_placed_band(&placed, &asym_plan, &asym_writer, pad_rgb, &mut band);
            for (x, y) in [(0, 0), (27, 0), (0, 27), (27, 27), (14, 0), (14, 27)] {
                for (c, &want) in expected_pad.iter().enumerate() {
                    assert_eq!(pixel_bf16(&band, 2, x, y, c), want, "({x},{y}) c={c}");
                }
            }
        }
    }

    #[test]
    fn pooled_frame_recycles_on_error_hands_over_on_success_and_gates_road() {
        use crate::buffer_pool::{self, BufferPool};

        let processor = DeepseekV41Processor::new();
        let p = processor.patch_size;
        let bf16_has_formula = WireWriter::new(&wire_norm(p), EncoderDtype::BFloat16)
            .unwrap()
            .has_patch_formula();
        let good = gradient(1920, 1080, 17);
        let degenerate = DynamicImage::ImageRgb8(RgbImage::new(100_000, 1));
        let exact = gradient(546, 546, 19);

        static GUARD_POOL: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&GUARD_POOL, || {
            let drain = || {
                let _ = GUARD_POOL.trim_if_quiet() + GUARD_POOL.trim_if_quiet();
                assert_eq!(GUARD_POOL.held(), 0);
            };
            let pair_patches: usize = processor
                .plans(&[&good, &degenerate])
                .unwrap()
                .iter()
                .map(|pl| pl.n_vit_h * pl.n_vit_w)
                .sum();
            let single_plan = processor.plan_image_grid(1920, 1080);
            let single_patches = single_plan.n_vit_h * single_plan.n_vit_w;

            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float32,
                EncoderDtype::Float16,
            ] {
                drain();
                let pair_cap = buffer_pool::allocation_capacity(
                    pair_patches * 3 * p * p * dtype.element_size(),
                );
                let err = processor
                    .preprocess_wire(&[&good, &degenerate], dtype)
                    .unwrap()
                    .unwrap_err();
                assert!(matches!(err, TransformError::ShapeError(_)), "{dtype}");
                assert!(GUARD_POOL.held() >= pair_cap, "{dtype}: error recycle");

                drain();
                let wire_bytes = single_patches * 3 * p * p * dtype.element_size();
                let wire_cap = buffer_pool::allocation_capacity(wire_bytes);
                let out = processor.preprocess_wire(&[&good], dtype).unwrap().unwrap();
                let wb = out.encoder_input.into_wire_bytes_as(dtype).unwrap();
                assert_eq!(wb.as_slice().len(), wire_bytes, "{dtype}");
                let uses_placed = dtype == EncoderDtype::BFloat16 && bf16_has_formula;
                assert_eq!(GUARD_POOL.held() > 0, uses_placed, "{dtype}: road gate");
                assert!(GUARD_POOL.held() < wire_cap, "{dtype}: wire not recycled");
                drop(wb.into_payload());
                assert!(GUARD_POOL.held() >= wire_cap, "{dtype}: wire recycled");
            }
            assert!(processor
                .preprocess_wire(&[&good], EncoderDtype::Uint8)
                .is_none());

            drain();
            let exact_plan = processor.plan_image_grid(546, 546);
            let borrowed = processor.prepare_placed(&exact, &exact_plan).unwrap();
            assert!(matches!(borrowed.rgb, PlacedBytes::Unpooled(_)));
            drop(borrowed);
            assert_eq!(GUARD_POOL.held(), 0);

            let resized = processor.prepare_placed(&good, &single_plan).unwrap();
            assert!(matches!(resized.rgb, PlacedBytes::Pooled(_)));
            let resize_cap = buffer_pool::allocation_capacity(resized.width * resized.height * 3);
            drop(resized);
            assert!(GUARD_POOL.held() >= resize_cap);
            drain();
        });
    }
}
