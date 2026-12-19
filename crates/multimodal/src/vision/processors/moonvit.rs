//! Shared MoonViT preprocessing core for the Kimi vision family.
//!
//! Kimi-K2.5 and Kimi-K3 run the same MoonViT stack:
//!
//! 1. Compute scale to fit within patch limits (never upscale)
//! 2. Resize with BICUBIC interpolation
//! 3. Zero-pad to make dimensions divisible by factor (patch_size * merge_size)
//! 4. Normalize with the configured mean/std
//! 5. Extract patches as [N, C, patch_size, patch_size]
//!
//! Kimi resizes then zero-pads to make dimensions divisible by the alignment
//! factor. The model was trained with zero-padded images, so using direct
//! resize-to-aligned would degrade image quality.
//!
//! The reference `navit_resize_image`, `navit_patchify`, and `normalize` are
//! byte-identical between the two releases. The models diverge only in their
//! configured patch budget and in whether transparent pixels are composited
//! over a background before patchify — see [`MoonVitParams`] and the
//! `transparent_bg` argument to [`preprocess`].

use std::{borrow::Cow, cell::Cell, collections::TryReserveError, iter::repeat_n, sync::OnceLock};

use image::{DynamicImage, GenericImageView};

use super::glm53_flash::splits_short_rows;
use crate::{
    buffer_pool,
    encoder_inputs::{f32_to_bf16_bits, f32_to_f16_bits, EncoderDtype, EncoderInput, PixelNorm},
    pixel_convert::{F16Formula, F32PatchFormula, PatchGrid, WireWriter},
    vision::{
        preprocessor_config::PreProcessorConfig,
        processor::{ModelSpecificValue, PreprocessedEncoderInputs},
        rgb_runs::{self, RgbSplitter},
        scratch,
        transforms::{self, TransformError, TransparentBg, TransparentBgFillStage},
    },
};

/// MoonViT resize/patchify/normalize parameters for a single model.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoonVitParams {
    pub patch_size: usize,
    pub merge_size: usize,
    /// Maximum total patches before merge (`in_patch_limit`).
    pub in_patch_limit: usize,
    /// Maximum patches along one spatial dimension.
    pub patch_limit_on_one_side: usize,
    /// Normalization mean (the config's, else the processor's compiled-in default).
    pub mean: [f64; 3],
    /// Normalization std (the config's, else the processor's compiled-in default).
    pub std: [f64; 3],
}

impl MoonVitParams {
    #[inline]
    pub(crate) fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Overlay whatever the model's `preprocessor_config.json` supplies.
    ///
    /// A processor resolves this once, when it is built for the model, over
    /// its compiled-in defaults. K2.5 and K3 ship different `in_patch_limit`
    /// values (16384 vs 65536), which is exactly the kind of divergence that
    /// silently caps resolution if the defaults win.
    pub(crate) fn resolved(self, config: &PreProcessorConfig) -> Self {
        Self {
            // A zero patch or merge size would divide by zero downstream.
            patch_size: config.get_patch_size(self.patch_size).max(1),
            merge_size: config.merge_size.unwrap_or(self.merge_size).max(1),
            in_patch_limit: config
                .get_extra::<usize>("in_patch_limit")
                .unwrap_or(self.in_patch_limit)
                .max(1),
            patch_limit_on_one_side: config
                .get_extra::<usize>("patch_limit_on_one_side")
                .unwrap_or(self.patch_limit_on_one_side)
                .max(1),
            // A config that names no mean or no std keeps the family's own.
            mean: if config.image_mean.is_some() {
                config.get_image_mean()
            } else {
                self.mean
            },
            std: if config.image_std.is_some() {
                config.get_image_std()
            } else {
                self.std
            },
        }
    }

    /// Compute resize dimensions and padding, matching HF `navit_resize_image`.
    ///
    /// Never upscales (scale capped at 1.0). Pads with zeros to align to factor.
    pub(crate) fn compute_resize_config(&self, width: usize, height: usize) -> ResizeConfig {
        let ps = self.patch_size;
        let patches_w = (width / ps).max(1) as f64;
        let patches_h = (height / ps).max(1) as f64;

        let s1 = (self.in_patch_limit as f64 / (patches_w * patches_h)).sqrt();
        let s2 = (self.patch_limit_on_one_side * ps) as f64 / width as f64;
        let s3 = (self.patch_limit_on_one_side * ps) as f64 / height as f64;
        let scale = f64::min(1.0, f64::min(s1, f64::min(s2, s3)));

        let new_w = ((width as f64 * scale) as usize).max(1);
        let new_h = ((height as f64 * scale) as usize).max(1);
        let new_w = new_w.min(self.patch_limit_on_one_side * ps);
        let new_h = new_h.min(self.patch_limit_on_one_side * ps);

        let factor = self.factor();
        let pad_width = (factor - new_w % factor) % factor;
        let pad_height = (factor - new_h % factor) % factor;

        let token_height = (new_h + pad_height) / factor;
        let token_width = (new_w + pad_width) / factor;
        let num_tokens = token_height * token_width;

        ResizeConfig {
            new_width: new_w,
            new_height: new_h,
            pad_width,
            pad_height,
            num_tokens,
        }
    }
}

/// MoonViT resize configuration for a single image.
pub(crate) struct ResizeConfig {
    pub new_width: usize,
    pub new_height: usize,
    pub pad_width: usize,
    pub pad_height: usize,
    pub num_tokens: usize,
}

/// The reference's `normalize`, per channel and per 8-bit level: `x / 255.0`
/// in double precision stored as `f32`, then `x -= mean` and `x *= 1 / std`
/// with double-precision operands and an `f32` store after each step (an
/// in-place NumPy ufunc computes in the wider operand type and casts on the
/// store). A fused `x * (1 / (255 std)) - mean / std` rounds once where the
/// reference rounds three times: under the family's mean and std of 0.5 it
/// differed by one `f32` ULP on 111 of the 256 levels, which flipped the
/// bf16 rounding of 0.2-0.3 % of the values on the wire. A table of the 256
/// values per channel reproduces every rounding at one load per byte.
fn normalized_levels(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|channel| {
        let std_inv = 1.0 / std[channel];
        std::array::from_fn(|level| {
            let rescaled = (level as f64 / 255.0) as f32;
            let centred = (f64::from(rescaled) - mean[channel]) as f32;
            (f64::from(centred) * std_inv) as f32
        })
    })
}

/// Fused resize + zero-pad + normalize + patchify: hands `write` the image's
/// RGB bytes after the resize, their size and the padded grid, and `write`
/// appends the image's `[3, patch_size, patch_size]` patches, row-major over
/// that grid. Every byte of the resized image maps through its channel's table of
/// [`normalized_levels`] straight into its patch, and the cells of the padding
/// take the table's entry for a zero byte, as the reference zero-pads the
/// bytes before it normalizes.
///
/// The resize is the reference's `PIL.Image.resize(.., BICUBIC)`: Pillow's
/// separable bicubic in 22-bit fixed point (`transforms::resize_bicubic_pil_rgb`)
/// and, for an image whose alpha survives to the resize, Pillow's premultiplied
/// `RGBa` resample on the same kernel (`transforms::resize_bicubic_pil_rgba`).
/// The SIMD Catmull-Rom path of `transforms::resize` is the same filter family
/// in another quantization: it parted from the reference by one 8-bit level on
/// 12-48 % of the pixels of every image it resized. An image within the patch
/// budget keeps its size and is not resampled at all, as Pillow copies it.
///
/// Alpha handling follows the reference. With a `transparent_bg` the image is
/// composited at the configured stage; K3 ships `"after_resize"`, and the
/// ordering is load-bearing because a chessboard is generated at the resolution
/// of whatever it is painted onto. With `None` alpha is dropped *before* the
/// resize, matching the reference's `.convert("RGB")` at load time. A frame
/// carries an alpha channel here only when the gateway decoded it under
/// `TransparencyPolicy::KeepAlpha` (K3 asks for that through `keeps_alpha`;
/// otherwise the destination engine's loader rule was applied at the decode).
fn append_patches(
    image: &DynamicImage,
    cfg: &ResizeConfig,
    patch_size: usize,
    transparent_bg: Option<TransparentBg>,
    write: impl FnOnce(&[u8], (usize, usize), (usize, usize)),
) -> Result<(), TransformError> {
    // Nothing to composite over if the image has no alpha to begin with.
    let bg = transparent_bg.filter(|_| image.color().has_alpha());

    // Reduce to RGB up front unless the background is painted after the resize,
    // in which case alpha has to survive the resample.
    let pre_flattened = match bg {
        Some(b) if b.stage == TransparentBgFillStage::BeforeResize => Some(
            DynamicImage::ImageRgb8(transforms::fill_transparent_bg(image, b.config)),
        ),
        Some(_) => None,
        None if image.color().has_alpha() => Some(DynamicImage::ImageRgb8(image.to_rgb8())),
        None => None,
    };
    let source = pre_flattened.as_ref().unwrap_or(image);

    let after_resize = bg.is_some_and(|b| b.stage == TransparentBgFillStage::AfterResize);
    let (new_w, new_h) = (cfg.new_width as u32, cfg.new_height as u32);
    let resized = if source.dimensions() == (new_w, new_h) {
        None
    } else if after_resize {
        Some(DynamicImage::ImageRgba8(
            transforms::resize_bicubic_pil_rgba(source, new_w, new_h),
        ))
    } else {
        let (width, height, rgb) = transforms::rgb_bytes(source);
        Some(DynamicImage::ImageRgb8(transforms::resize_bicubic_pil_rgb(
            &rgb,
            width as u32,
            height as u32,
            new_w,
            new_h,
        )?))
    };
    let resized = resized.as_ref().unwrap_or(source);

    let post_filled = bg
        .filter(|_| after_resize)
        .map(|b| transforms::fill_transparent_bg(resized, b.config));
    let (img_w, img_h, raw): (usize, usize, Cow<'_, [u8]>) = match &post_filled {
        Some(rgb) => (
            rgb.width() as usize,
            rgb.height() as usize,
            Cow::Borrowed(rgb.as_raw().as_slice()),
        ),
        None => transforms::rgb_bytes(resized),
    };
    let grid = (
        (cfg.new_width + cfg.pad_width) / patch_size,
        (cfg.new_height + cfg.pad_height) / patch_size,
    );
    write(&raw, (img_w, img_h), grid);
    Ok(())
}

/// Append the `[3, patch, patch]` patches of a `grid_w` x `grid_h` grid laid
/// over interleaved RGB bytes: a byte maps through its channel's table, a
/// cell beyond the image through the table's entry for a zero byte.
fn write_patches(
    rgb: &[u8],
    (image_w, image_h): (usize, usize),
    (grid_w, grid_h): (usize, usize),
    patch: usize,
    levels: &[[f32; 256]; 3],
    out: &mut Vec<f32>,
) {
    let (pixels, _) = rgb.as_chunks::<3>();
    for top in (0..grid_h * patch).step_by(patch) {
        for left in (0..grid_w * patch).step_by(patch) {
            let inside = image_w.saturating_sub(left).min(patch);
            for (channel, table) in levels.iter().enumerate() {
                for y in top..top + patch {
                    let row = if y < image_h && inside > 0 {
                        &pixels[y * image_w + left..][..inside]
                    } else {
                        &[]
                    };
                    out.extend(row.iter().map(|pixel| table[usize::from(pixel[channel])]));
                    out.extend(repeat_n(table[0], patch - row.len()));
                }
            }
        }
    }
}

/// [`write_patches`] for a wire of `N`-byte elements (two in the narrow
/// dtypes, four in `float32`): the same walk, and `cells` takes the grid's
/// elements in the same order, each as the bytes of its level on the wire.
/// Out of line: its loops are compiled alone, so what the caller holds beside
/// them does not move their registers.
#[inline(never)]
fn write_wire_patches<const N: usize>(
    rgb: &[u8],
    (image_w, image_h): (usize, usize),
    (grid_w, grid_h): (usize, usize),
    patch: usize,
    levels: &[[[u8; N]; 256]; 3],
    cells: &mut [[u8; N]],
) {
    let (image, _) = rgb.as_chunks::<3>();
    let mut written = 0;
    for top in (0..grid_h * patch).step_by(patch) {
        for left in (0..grid_w * patch).step_by(patch) {
            let inside = image_w.saturating_sub(left).min(patch);
            for (channel, table) in levels.iter().enumerate() {
                for y in top..top + patch {
                    let pixels = if y < image_h && inside > 0 {
                        &image[y * image_w + left..][..inside]
                    } else {
                        &[]
                    };
                    let row = &mut cells[written..written + patch];
                    // A row the image fills at the model's patch width of 14 is
                    // walked as arrays of known length, so its lookups unroll.
                    if let (Ok(full), Ok(pixels)) = (
                        <&mut [[u8; N]; 14]>::try_from(&mut *row),
                        <&[[u8; 3]; 14]>::try_from(pixels),
                    ) {
                        for (cell, pixel) in full.iter_mut().zip(pixels) {
                            *cell = table[usize::from(pixel[channel])];
                        }
                    } else {
                        for (cell, pixel) in row.iter_mut().zip(pixels) {
                            *cell = table[usize::from(pixel[channel])];
                        }
                        row[pixels.len()..].fill(table[0]);
                    }
                    written += patch;
                }
            }
        }
    }
}

/// Each channel's 256 levels as the two bytes of their narrow word.
type WireLevels = [[[u8; 2]; 256]; 3];

/// [`on_wire`]'s dtype: `bfloat16`.
const BFLOAT16: bool = true;
/// [`on_wire`]'s dtype: `float16`.
const FLOAT16: bool = false;

/// Each channel's levels as the two bytes of their word on a narrow wire,
/// `bfloat16` where `BF16` holds and `float16` otherwise. The dtype is a
/// constant of the function: each of its loops names its conversion, and
/// none is passed in as a function pointer.
fn on_wire<const BF16: bool>(levels: [[f32; 256]; 3]) -> WireLevels {
    let narrow = |level: f32| {
        if BF16 {
            f32_to_bf16_bits(level)
        } else {
            f32_to_f16_bits(level)
        }
    };
    levels.map(|channel| channel.map(|level| narrow(level).to_le_bytes()))
}

/// How a narrow wire's patches are written, chosen once a request from the
/// converter's patch formula and the config's patch side.
enum PatchRoad {
    /// The patch rows an image fills split into planes, each plane converted
    /// in one run by the formula, and the rows below gathered
    /// ([`write_patch_planes`]): at the patch sides whose rows GLM's band
    /// writer sends to the short-row split ([`splits_short_rows`]), where
    /// that split takes a row in place. An image shorter than a patch fills
    /// no patch row and is gathered whole.
    Planes(WireWriter),
    /// The formula reads each patch row's channels from the interleaved
    /// pixels ([`WireWriter::write_patches`]): at every other patch side.
    Gathered(WireWriter),
    /// No formula for the patches: the tables' walk.
    Tables,
}

impl PatchRoad {
    fn of(formula: Option<WireWriter>, patch: usize) -> Self {
        Self::chosen(formula, patch, splits_short_rows(patch))
    }

    /// The road for a patch side of `patch` where `short_rows` says whether
    /// GLM's band writer splits rows of that side short: the planes only at
    /// a side the planes' scratch holds ([`PLANES_PATCH_MAX`]).
    fn chosen(formula: Option<WireWriter>, patch: usize, short_rows: bool) -> Self {
        match formula {
            Some(formula) if short_rows && patch <= PLANES_PATCH_MAX => Self::Planes(formula),
            Some(formula) => Self::Gathered(formula),
            None => Self::Tables,
        }
    }
}

/// The largest patch side [`PatchRoad::Planes`] takes, which sizes the
/// planes [`write_patch_planes`] splits a patch into.
const PLANES_PATCH_MAX: usize = rgb_runs::WHOLE_RUN - 1;

/// The cells the formula converts a plane in: the plane's, up to a whole
/// number of its sixteen-cell steps.
const PLANE_STEP: usize = 16;

/// The patches of `layout` over `rgb`, the image's interleaved RGB bytes,
/// as `dst`, two bytes a cell in the order [`PatchGrid`] names. The patch
/// rows the image fills from top to bottom go by planes: each patch's rows
/// are split into three planes on the stack and each plane is converted by
/// `formula` in one run. A patch whose columns all lie on the image splits
/// its rows in one [`RgbSplitter::split_rows_short`]; a patch the image's
/// right edge cuts splits each row on the image and holds zero bytes past
/// it, which convert to the word of a zero byte; a patch right of the image
/// is that word, its channel's `pad`, alone. The patch rows below them (the
/// one the image's bottom edge cuts, and those below the image) are written
/// by [`WireWriter::write_patches`], gathered from the pixels, which
/// converts only a patch's rows on the image and gives the rows below its
/// channel's pad.
///
/// A run is its plane's cells up to a whole number of sixteen-cell steps, so
/// no run ends in a part of a step: the words past it land on the cells that
/// follow it in `dst` (the next channel's plane, or the next patch's), which
/// are written after them, in this patch or the next, or by the gathered
/// rows below, which are written last. Only the last patch's blue run can
/// have fewer cells than that after it in `dst` (at the sides whose plane is
/// not a whole number of steps): it is its plane's cells alone. The words
/// past a run come from the bytes after it in the scratch: none of them
/// stays in `dst`. GLM's band writer splits its sub-patches the same way, over merged
/// blocks whose planes it copies to each temporal slot; a MoonViT image has
/// one slot and patches row by row of the grid, so the two walks stay apart.
/// Says whether it wrote every cell: `false` where `formula` holds no patch
/// formula for the rows below the planes, which its caller then rewrites
/// with the rest of the image's cells.
///
/// `#[inline(never)]`: the planes' scratch is this function's own, so a
/// request on the gathered or table roads, which never calls it, does not
/// carry it.
#[inline(never)]
fn write_patch_planes(
    dst: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    formula: &WireWriter,
    pad: [[u8; 2]; 3],
) -> bool {
    let PatchGrid {
        image: (image_w, image_h),
        grid: (grid_w, grid_h),
        patch,
    } = *layout;
    debug_assert!(
        splits_short_rows(patch) && patch <= PLANES_PATCH_MAX,
        "a patch of {patch}: the planes road takes the short-row split's sides"
    );
    debug_assert_eq!(dst.len(), grid_w * grid_h * 3 * patch * patch * 2);
    let plane = patch * patch;
    // The patch rows the image fills.
    let full = (image_h / patch).min(grid_h);
    // Three planes, and the bytes a run of the last reads past it.
    let mut scratch = [0u8; 3 * PLANES_PATCH_MAX * PLANES_PATCH_MAX + PLANE_STEP - 1];
    let splitter = RgbSplitter::detect();
    let run = plane.next_multiple_of(PLANE_STEP);
    let corners = (0..full).flat_map(|row| (0..grid_w).map(move |column| (row, column)));
    for (index, (row, column)) in corners.enumerate() {
        let left = column * patch;
        let inside = image_w.saturating_sub(left).min(patch);
        if inside == 0 {
            for (channel, pad) in pad.into_iter().enumerate() {
                let at = (3 * index + channel) * plane;
                dst[2 * at..2 * (at + plane)]
                    .as_chunks_mut::<2>()
                    .0
                    .fill(pad);
            }
            continue;
        }
        let (red, rest) = scratch[..3 * plane].split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        let first = row * patch * image_w + left;
        if inside == patch {
            // The patch's rows lie an image row apart; leaving the rest of the
            // frame in view lets the last row of a 14-pixel patch take the
            // 16-pixel step on every patch except the frame's bottom-right one.
            splitter.split_rows_short(&rgb[first * 3..], image_w, red, green, blue, patch);
        } else {
            for plane in [&mut *red, &mut *green, &mut *blue] {
                plane.fill(0);
            }
            for patch_y in 0..patch {
                let start = (first + patch_y * image_w) * 3;
                let at = patch_y * patch;
                splitter.split(
                    &rgb[start..start + inside * 3],
                    &mut red[at..at + inside],
                    &mut green[at..at + inside],
                    &mut blue[at..at + inside],
                );
            }
        }
        for channel in 0..3 {
            let at = (3 * index + channel) * plane;
            let cells = if 2 * (at + run) <= dst.len() {
                run
            } else {
                plane
            };
            let source = &scratch[channel * plane..channel * plane + cells];
            formula.write_run(&mut dst[2 * at..2 * (at + cells)], source, channel);
        }
    }
    // The patch rows below, after the planes' runs that reach into them.
    full == grid_h || {
        let below = PatchGrid {
            image: (image_w, image_h - full * patch),
            grid: (grid_w, grid_h - full),
            patch,
        };
        let cells = &mut dst[2 * full * grid_w * 3 * plane..];
        formula.write_patches(cells, &rgb[full * patch * image_w * 3..], &below)
    }
}

/// Validated `float16` wire formula decided once at processor construction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoonVitF16Road(Option<(F16Formula, [[u8; 2]; 3])>);

impl MoonVitF16Road {
    /// Validates `params`'s `float16` formula once against its wire levels.
    pub(crate) fn for_params(params: &MoonVitParams) -> Self {
        let norm = wire_norm(params);
        let levels = on_wire::<FLOAT16>(normalized_levels(&params.mean, &params.std));
        if levels != on_wire::<FLOAT16>(norm.table_f32()) {
            return Self(None);
        }
        let pad = [levels[0][0], levels[1][0], levels[2][0]];
        Self(F16Formula::reproducing(&norm, &levels).map(|formula| (formula, pad)))
    }

    #[cfg(test)]
    pub(crate) fn is_formula(self) -> bool {
        self.0.is_some()
    }
}

/// Planes-then-gathered `float16` patch writer for short-row patch sides.
#[inline(never)]
fn write_f16_patch_planes(
    dst: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    formula: F16Formula,
    pad: [[u8; 2]; 3],
) {
    let PatchGrid {
        image: (image_w, image_h),
        grid: (grid_w, grid_h),
        patch,
    } = *layout;
    debug_assert!(
        splits_short_rows(patch) && patch <= PLANES_PATCH_MAX,
        "a patch of {patch}: the planes road takes the short-row split's sides"
    );
    debug_assert_eq!(dst.len(), grid_w * grid_h * 3 * patch * patch * 2);
    let plane = patch * patch;
    let full = (image_h / patch).min(grid_h);
    let mut scratch = [0u8; 3 * PLANES_PATCH_MAX * PLANES_PATCH_MAX + PLANE_STEP - 1];
    let splitter = RgbSplitter::detect();
    let run = plane.next_multiple_of(PLANE_STEP);
    let corners = (0..full).flat_map(|row| (0..grid_w).map(move |column| (row, column)));
    for (index, (row, column)) in corners.enumerate() {
        let left = column * patch;
        let inside = image_w.saturating_sub(left).min(patch);
        if inside == 0 {
            for (channel, pad) in pad.into_iter().enumerate() {
                let at = (3 * index + channel) * plane;
                dst[2 * at..2 * (at + plane)]
                    .as_chunks_mut::<2>()
                    .0
                    .fill(pad);
            }
            continue;
        }
        let (red, rest) = scratch[..3 * plane].split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        let first = row * patch * image_w + left;
        if inside == patch {
            splitter.split_rows_short(&rgb[first * 3..], image_w, red, green, blue, patch);
        } else {
            for channel_plane in [&mut *red, &mut *green, &mut *blue] {
                channel_plane.fill(0);
            }
            for patch_y in 0..patch {
                let start = (first + patch_y * image_w) * 3;
                let at = patch_y * patch;
                splitter.split(
                    &rgb[start..start + inside * 3],
                    &mut red[at..at + inside],
                    &mut green[at..at + inside],
                    &mut blue[at..at + inside],
                );
            }
        }
        for channel in 0..3 {
            let at = (3 * index + channel) * plane;
            let cells = if 2 * (at + run) <= dst.len() {
                run
            } else {
                plane
            };
            let source = &scratch[channel * plane..channel * plane + cells];
            formula.write_run(&mut dst[2 * at..2 * (at + cells)], source, channel);
        }
    }
    if full < grid_h {
        let below = PatchGrid {
            image: (image_w, image_h - full * patch),
            grid: (grid_w, grid_h - full),
            patch,
        };
        let cells = &mut dst[2 * full * grid_w * 3 * plane..];
        formula.write_patches(cells, &rgb[full * patch * image_w * 3..], &below, pad);
    }
}

/// Out-of-line `float16` wire writer using a verified [`F16Formula`].
#[inline(never)]
fn preprocess_float16_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    formula: F16Formula,
    pad: [[u8; 2]; 3],
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let norm = wire_norm(&params);
    let patch = params.patch_size;
    let use_planes = splits_short_rows(patch) && patch <= PLANES_PATCH_MAX;
    let written = Cell::new(0);
    batch(
        params,
        images,
        transparent_bg,
        |elements| {
            let Some(bytes) = elements.checked_mul(2) else {
                return buffer_pool::try_take(usize::MAX).map_err(refused);
            };
            buffer_pool::try_take(bytes).map_err(refused)
        },
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[2 * written.get()..][..2 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            if use_planes && size.1 >= patch {
                write_f16_patch_planes(cells, rgb, &layout, formula, pad);
            } else {
                formula.write_patches(cells, rgb, &layout, pad);
            }
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 2 * written.get())?;
            EncoderInput::wire(
                wire,
                EncoderDtype::Float16,
                vec![total_patches, 3, patch, patch],
                norm,
            )
            .map_err(TransformError::ShapeError)
        },
    )
}

/// Run the full MoonViT pipeline over a batch of images.
pub(crate) fn preprocess(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let levels = normalized_levels(&params.mean, &params.std);
    batch(
        params,
        images,
        transparent_bg,
        |elements| {
            // `scratch::try_take_f32_cap`'s two steps, written out: with its
            // result mapped (`.map_err(..)`, the buffer inside), the writer
            // takes about 1 % more instructions.
            let mut out = scratch::take_kept_f32(elements);
            out.try_reserve(elements).map_err(refused)?;
            Ok(out)
        },
        |out, rgb, size, grid| write_patches(rgb, size, grid, params.patch_size, &levels, out),
        |patches, total_patches| {
            ndarray::Array4::from_shape_vec(
                (total_patches, 3, params.patch_size, params.patch_size),
                patches,
            )
            .map(EncoderInput::from)
            .map_err(|e| {
                TransformError::ShapeError(format!(
                    "Failed to create encoder_input [{total_patches}, 3, {}, {}]: {e}",
                    params.patch_size, params.patch_size
                ))
            })
        },
    )
}

/// The normalization of [`normalized_levels`] in the form a wire names: the
/// byte less the mean, over the std, both in byte units.
fn wire_norm(params: &MoonVitParams) -> PixelNorm {
    PixelNorm {
        scale: 1.0,
        offset: params.mean.map(|mean| mean as f32 * 255.0),
        divisor: params.std.map(|std| std as f32 * 255.0),
        channel_block: params.patch_size * params.patch_size,
    }
}

/// The pipeline of [`preprocess`] written once in `dtype`, the wire's dtype,
/// into a buffer of the pool: a byte maps through its channel's table to the
/// bytes of its level on the wire, so neither the float tensor nor the pass
/// that narrows it is made.
///
/// A wire names the normalization its values were written with. The levels
/// are the reference's, which rounds three times with double-precision
/// operands (`normalized_levels`), and a [`PixelNorm`] rounds as its `f32`
/// arithmetic does. Under the family's mean and std of 0.5 the two give the
/// same value for every byte once narrowed to `bfloat16` or `float16`, and
/// differ in `float32`. So a narrow wire is written only when every level of
/// every channel is its norm's; `None` otherwise, which leaves the caller the
/// float tensor and its write. A `float32` wire holds the reference's levels
/// themselves, each as its four bytes ([`preprocess_float32_wire`]): the
/// float tensor's write under any mean and std, named by the norm that
/// approximates it. `None` for a byte wire (the pipeline emits floats).
///
/// Where the converter holds a vector formula for a patch layout it writes
/// the patches, in the same words: by planes at the patch sides of
/// [`splits_short_rows`], gathered from the pixels at the others
/// ([`PatchRoad`]); a `float32` wire's verified formula gathers at every
/// side (`PatchRoadF32`). The tables' walk is the road elsewhere.
pub(crate) fn preprocess_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    dtype: EncoderDtype,
    f32_road: &MoonVitF32Road,
    f16_road: MoonVitF16Road,
) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
    let on_wire: fn([[f32; 256]; 3]) -> WireLevels = match dtype {
        EncoderDtype::BFloat16 => on_wire::<BFLOAT16>,
        EncoderDtype::Float16 => {
            if let Some((formula, pad)) = f16_road.0 {
                return Some(preprocess_float16_wire(
                    params,
                    images,
                    transparent_bg,
                    formula,
                    pad,
                ));
            }
            on_wire::<FLOAT16>
        }
        EncoderDtype::Float32 => {
            return Some(preprocess_float32_wire(
                params,
                images,
                transparent_bg,
                f32_road,
            ));
        }
        EncoderDtype::Uint8 => return None,
    };
    let norm = wire_norm(&params);
    let levels = on_wire(normalized_levels(&params.mean, &params.std));
    if levels != on_wire(norm.table_f32()) {
        return None;
    }
    // The converter's vector formula for the patches, where it holds one: its
    // words are the norm's levels on the wire, the reference's by the check
    // above.
    let patch = params.patch_size;
    let road = PatchRoad::of(WireWriter::for_patches(&norm, dtype), patch);
    let written = Cell::new(0);
    Some(batch(
        params,
        images,
        transparent_bg,
        // A buffer of the pool: its bytes are a previous request's until the
        // patches cover it, and `covered` refuses it otherwise.
        |elements| buffer_pool::try_take(elements.saturating_mul(2)).map_err(refused),
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[2 * written.get()..][..2 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            write_image_wire(cells, rgb, &layout, &road, &levels);
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 2 * written.get())?;
            EncoderInput::wire(wire, dtype, vec![total_patches, 3, patch, patch], norm)
                .map_err(TransformError::ShapeError)
        },
    ))
}

/// One image's patches of `layout` over `rgb` as `cells`, two bytes a cell,
/// by `road`: the planes for an image at least a patch high on the planes
/// road, the gathered formula otherwise, and the tables' walk over every
/// cell wherever the road's writer says it did not write them all.
#[inline]
fn write_image_wire(
    cells: &mut [u8],
    rgb: &[u8],
    layout: &PatchGrid,
    road: &PatchRoad,
    levels: &WireLevels,
) {
    let PatchGrid {
        image: size,
        grid,
        patch,
    } = *layout;
    let by_formula = match road {
        // An image shorter than a patch fills no patch row: its patches are
        // gathered, as at every other side.
        PatchRoad::Planes(formula) if size.1 >= patch => {
            let pad = [0, 1, 2].map(|channel| levels[channel][0]);
            write_patch_planes(cells, rgb, layout, formula, pad)
        }
        PatchRoad::Planes(formula) | PatchRoad::Gathered(formula) => {
            formula.write_patches(cells, rgb, layout)
        }
        PatchRoad::Tables => false,
    };
    if !by_formula {
        let (cells, _) = cells.as_chunks_mut::<2>();
        write_wire_patches(rgb, size, grid, patch, levels, cells);
    }
}

/// Road selected once per processor for a `float32` patch wire.
#[derive(Debug)]
enum PatchRoadF32 {
    Gathered(F32PatchFormula),
    Tables,
}

type F32Levels = [[[u8; 4]; 256]; 3];
type F32RoadKey = ([[u64; 3]; 2], usize);

/// Lazy per-processor cache of `float32` wire road and level table; cloning resets.
#[derive(Default)]
pub(crate) struct MoonVitF32Road(OnceLock<(F32RoadKey, PatchRoadF32, F32Levels)>);

impl std::fmt::Debug for MoonVitF32Road {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MoonVitF32Road").finish_non_exhaustive()
    }
}

impl Clone for MoonVitF32Road {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl MoonVitF32Road {
    fn get_or_init(&self, params: &MoonVitParams) -> Option<(&PatchRoadF32, &F32Levels)> {
        let key = (
            [params.mean, params.std].map(|a| a.map(f64::to_bits)),
            params.patch_size,
        );
        let (cached, road, levels) = self.0.get_or_init(|| {
            #[cfg(test)]
            tests::F32_PROOF_CALLS.with(|c| c.set(c.get() + 1));
            let levels =
                normalized_levels(&params.mean, &params.std).map(|c| c.map(f32::to_le_bytes));
            let road = match F32PatchFormula::reproducing(params.mean, params.std, &levels) {
                Some(formula) => PatchRoadF32::Gathered(formula),
                None => PatchRoadF32::Tables,
            };
            (key, road, levels)
        });
        (*cached == key).then_some((road, levels))
    }
}

/// The pipeline of [`preprocess`] written once as a `float32` wire into a
/// buffer of the pool: a byte becomes the four bytes of the level the float
/// tensor holds for it, through its channel's table or through the formula
/// `MoonVitF32Road` proved equal to that table on all 768 bytes, so the
/// float tensor itself is never made.
fn preprocess_float32_wire(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    f32_road: &MoonVitF32Road,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    let (road, levels) = f32_road
        .get_or_init(&params)
        .ok_or_else(|| TransformError::ShapeError("MoonViT f32 road params mismatch".into()))?;
    let norm = wire_norm(&params);
    let patch = params.patch_size;
    let written = Cell::new(0);
    batch(
        params,
        images,
        transparent_bg,
        // A buffer of the pool: its bytes are a previous request's until the
        // patches cover it, and `covered` refuses it otherwise.
        |elements| buffer_pool::try_take(elements.saturating_mul(4)).map_err(refused),
        |wire: &mut Vec<u8>, rgb, size, grid: (usize, usize)| {
            let elements = grid.0 * grid.1 * 3 * patch * patch;
            let cells = &mut wire[4 * written.get()..][..4 * elements];
            let layout = PatchGrid {
                image: size,
                grid,
                patch,
            };
            match road {
                PatchRoadF32::Gathered(formula) => {
                    formula.write_patches(cells, rgb, &layout);
                }
                PatchRoadF32::Tables => {
                    let (cells, _) = cells.as_chunks_mut::<4>();
                    write_wire_patches(rgb, size, grid, patch, levels, cells);
                }
            }
            written.set(written.get() + elements);
        },
        |wire, total_patches| {
            let wire = covered(wire, 4 * written.get())?;
            EncoderInput::wire(
                wire,
                EncoderDtype::Float32,
                vec![total_patches, 3, patch, patch],
                norm,
            )
            .map_err(TransformError::ShapeError)
        },
    )
}

/// A buffer of the pool goes out as a wire only when the patches covered
/// every byte of it: until then its bytes are a previous request's.
fn covered(wire: Vec<u8>, written: usize) -> Result<Vec<u8>, TransformError> {
    if written == wire.len() {
        Ok(wire)
    } else {
        Err(TransformError::ShapeError(format!(
            "MoonViT wire: {written} of {} bytes written",
            wire.len()
        )))
    }
}

/// The request's error for a patch output that cannot be reserved.
fn refused(error: TryReserveError) -> TransformError {
    TransformError::ReserveRefused(format!("cannot reserve MoonViT patch output: {error}"))
}

/// The pipeline over a batch of images, for either form of the encoder input:
/// `take` hands out the batch's buffer for a count of elements (or the
/// request's error when it cannot be reserved), `write` puts one image's
/// patches into it (from the image's RGB bytes after the resize, their size
/// and the padded grid), and `wrap` makes the encoder input of the buffer and
/// the count of patches.
fn batch<B>(
    params: MoonVitParams,
    images: &[&DynamicImage],
    transparent_bg: Option<TransparentBg>,
    take: impl FnOnce(usize) -> Result<B, TransformError>,
    mut write: impl FnMut(&mut B, &[u8], (usize, usize), (usize, usize)),
    wrap: impl FnOnce(B, usize) -> Result<EncoderInput, TransformError>,
) -> Result<PreprocessedEncoderInputs, TransformError> {
    TransformError::if_empty(images)?;

    let item_sizes: Vec<(u32, u32)> = images.iter().map(|img| img.dimensions()).collect();

    // Pre-size the pooled batch buffer exactly (patch_features per patch =
    // 3 * patch_size^2; this is the data plane's hottest allocation). A size
    // `usize` cannot count saturates, here and where a wire widens it (two or
    // four bytes an element), and the take refuses it.
    let patch_features = (3 * params.patch_size).saturating_mul(params.patch_size);
    let mut estimated_total = 0usize;
    for image in images {
        let (w, h) = image.dimensions();
        let cfg = params.compute_resize_config(w as usize, h as usize);
        let grid_h = (cfg.new_height + cfg.pad_height) / params.patch_size;
        let grid_w = (cfg.new_width + cfg.pad_width) / params.patch_size;
        estimated_total =
            estimated_total.saturating_add((grid_h * grid_w).saturating_mul(patch_features));
    }
    let mut all_patches = take(estimated_total)?;
    let mut patches_per_image: Vec<i64> = Vec::with_capacity(images.len());
    let mut grid_thw_data = Vec::with_capacity(images.len() * 3);
    let mut feature_token_counts = Vec::with_capacity(images.len());

    for image in images {
        let (w, h) = image.dimensions();
        let cfg = params.compute_resize_config(w as usize, h as usize);

        append_patches(
            image,
            &cfg,
            params.patch_size,
            transparent_bg,
            |rgb, size, grid| write(&mut all_patches, rgb, size, grid),
        )?;

        let padded_h = cfg.new_height + cfg.pad_height;
        let padded_w = cfg.new_width + cfg.pad_width;
        let grid_h = padded_h / params.patch_size;
        let grid_w = padded_w / params.patch_size;
        let grid_t = 1usize;

        grid_thw_data.push(grid_t as i64);
        grid_thw_data.push(grid_h as i64);
        grid_thw_data.push(grid_w as i64);

        let num_patches = grid_h * grid_w;
        feature_token_counts.push(cfg.num_tokens);

        patches_per_image.push(num_patches as i64);
    }

    let total_patches: usize = patches_per_image.iter().map(|&n| n as usize).sum();
    let encoder_input = wrap(all_patches, total_patches)?;

    Ok(
        PreprocessedEncoderInputs::new(encoder_input, feature_token_counts, item_sizes)
            .with_extra(
                "grid_thws",
                ModelSpecificValue::int_2d(grid_thw_data, images.len(), 3),
            )
            .with_extra(
                "patches_per_image",
                ModelSpecificValue::int_1d(patches_per_image),
            ),
    )
}

#[cfg(test)]
mod tests {
    use image::{Rgb, RgbImage};

    use super::*;
    use crate::test_support::hex;

    fn preprocess_wire(
        params: MoonVitParams,
        images: &[&DynamicImage],
        transparent_bg: Option<TransparentBg>,
        dtype: EncoderDtype,
    ) -> Option<Result<PreprocessedEncoderInputs, TransformError>> {
        super::preprocess_wire(
            params,
            images,
            transparent_bg,
            dtype,
            &MoonVitF32Road::default(),
            MoonVitF16Road::for_params(&params),
        )
    }

    /// The reference's three steps, each stored as `f32`.
    fn reference_level(level: u8, mean: f64, std: f64) -> f32 {
        let rescaled = (f64::from(level) / 255.0) as f32;
        let centred = (f64::from(rescaled) - mean) as f32;
        (f64::from(centred) * (1.0 / std)) as f32
    }

    /// The bits the checkpoints' own `normalize` gives a byte (NumPy 2.2,
    /// read back as `f32`): under the family's mean and std of 0.5, and under
    /// a mean and std no `f32` holds exactly, where the double-precision
    /// operands show. The fused multiply-add read `0xbb808000`, `0x3f119194`
    /// and `0x3f7dfe00` at levels 127, 200 and 254 of the first table.
    #[test]
    fn normalized_levels_carry_the_reference_bits() {
        let half = normalized_levels(&[0.5; 3], &[0.5; 3]);
        for (level, bits) in [
            (0, 0xbf80_0000),
            (1, 0xbf7d_fdfe),
            (2, 0xbf7b_fbfc),
            (3, 0xbf79_f9fa),
            (127, 0xbb80_8080),
            (128, 0x3b80_8100),
            (200, 0x3f11_9192),
            (254, 0x3f7d_fdfe),
            (255, 0x3f80_0000),
        ] {
            for (channel, table) in half.iter().enumerate() {
                assert_eq!(
                    table[level].to_bits(),
                    bits,
                    "level {level} channel {channel}"
                );
            }
        }

        let clip = normalized_levels(
            &[0.48145466, 0.4578275, 0.40821073],
            &[0.26862954, 0.26130258, 0.27577711],
        );
        for (level, bits) in [
            (0, [0xbfe5_68dc, 0xbfe0_44b8, 0xbfbd_77d7]),
            (1, [0xbfe3_8a80, 0xbfde_58f2, 0xbfbb_a5e1]),
            (2, [0xbfe1_ac23, 0xbfdc_6d2c, 0xbfb9_d3ea]),
            (3, [0xbfdf_cdc7, 0xbfda_8165, 0xbfb8_01f4]),
            (127, [0x3d7c_e09e, 0x3e1d_9533, 0x3ea6_c5e5]),
            (128, [0x3d9c_5626, 0x3e2c_f36d, 0x3eae_0dc3]),
            (200, [0x3f90_4f64, 0x3f9f_ee32, 0x3fae_90c9]),
            (254, [0x3ff5_36e5, 0x4003_d502, 0x4008_6d65]),
            (255, [0x3ff7_1542, 0x4004_cae5, 0x4009_5660]),
        ] {
            for (channel, (table, expected)) in clip.iter().zip(bits).enumerate() {
                assert_eq!(
                    table[level].to_bits(),
                    expected,
                    "level {level} channel {channel}"
                );
            }
        }
    }

    /// Every level a byte can take, through the whole image path: the bytes
    /// after the resize, the zero padding and the normalization land on the
    /// reference's bits. The fused multiply-add this replaces differed on 111
    /// of the 256 levels.
    #[test]
    fn every_byte_level_normalizes_as_the_reference_does() {
        let params = MoonVitParams {
            patch_size: 14,
            merge_size: 2,
            in_patch_limit: 65536,
            patch_limit_on_one_side: 512,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        // 256 x 28: every level in every channel, under the patch budget, so
        // the resize is the identity; 24 columns of zero padding follow.
        let level_at = |x: usize, channel: usize| -> u8 {
            let x = x as u8;
            [x, 255 - x, x.wrapping_mul(7)][channel]
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 28, |x, _| {
            Rgb([
                level_at(x as usize, 0),
                level_at(x as usize, 1),
                level_at(x as usize, 2),
            ])
        }));

        let inputs = preprocess(params, &[&image], None).unwrap();

        let (grid_h, grid_w, patch) = (2, 20, 14);
        assert_eq!(
            inputs.encoder_input.shape(),
            &[grid_h * grid_w, 3, patch, patch]
        );
        let got = inputs.encoder_input_flat();
        let mut index = 0;
        for gh in 0..grid_h {
            for gw in 0..grid_w {
                for channel in 0..3 {
                    for py in 0..patch {
                        for px in 0..patch {
                            let x = gw * patch + px;
                            let level = if x < 256 { level_at(x, channel) } else { 0 };
                            let expected = reference_level(level, 0.5, 0.5);
                            assert_eq!(
                                got[index].to_bits(),
                                expected.to_bits(),
                                "patch ({gh}, {gw}) channel {channel} at ({px}, {py}): level {level}"
                            );
                            index += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(index, got.len());
    }

    /// Bytes from the generator the kernel pins share: a 32-bit linear
    /// congruential step per byte, the top byte of the state taken.
    fn generated_bytes(count: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    /// The SHA-256 of the tensor's little-endian f32 bits, in hex.
    fn digest_of(values: &[f32]) -> String {
        use sha2::{Digest, Sha256};

        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        hex(&Sha256::digest(&bytes))
    }

    /// A budget of three patches: a 60x40 image is resized to 36x24 (a ratio
    /// of 5/3 on both axes) and zero padded to 56x28, eight patches.
    fn params_with_a_budget_of_three_patches() -> MoonVitParams {
        MoonVitParams {
            patch_size: 14,
            merge_size: 2,
            in_patch_limit: 3,
            patch_limit_on_one_side: 512,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }

    /// An image above the patch budget is resized with the reference's
    /// kernel. Pillow 12.3.0's `Image.resize(BICUBIC)` of the same 60x40
    /// bytes, zero padded and normalized in the reference's arithmetic, gives
    /// these bits: the digest of the whole tensor and six of its values. The
    /// SIMD Catmull-Rom resize this replaces lands one 8-bit level away on
    /// part of the pixels.
    #[test]
    fn an_image_above_the_patch_budget_is_resized_as_the_reference_resizes_it() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );

        let inputs = preprocess(params_with_a_budget_of_three_patches(), &[&image], None).unwrap();

        assert_eq!(inputs.encoder_input.shape(), &[8, 3, 14, 14]);
        let got = inputs.encoder_input_flat();
        for (index, bits) in [
            (0, 0xbeda_dada),
            (1, 0x3e0c_8c90),
            (17, 0x3e1c_9ca0),
            (500, 0x3e14_9498),
            (1000, 0x3e9a_9a9c),
            (4703, 0xbf80_0000),
        ] {
            assert_eq!(got[index].to_bits(), bits, "element {index}");
        }
        assert_eq!(
            digest_of(&got[..]),
            "2e7a80e6a16c2eeac525b208f17be6f3f508841d3dd322619ca2d6264b1b2283"
        );
    }

    /// With the background painted after the resize, an alpha-carrying image
    /// is resized premultiplied, as Pillow resizes `RGBA`, and composited at
    /// the new size. The same 60x40 geometry with its first ten columns
    /// transparent, its last ten opaque and the generator's alpha between,
    /// over the 8-pixel chessboard, gives these bits (Pillow 12.3.0 and the
    /// reference's float32 composite). Resampling the four channels without
    /// the premultiplication differs on 1,795 of the 4,704 elements.
    #[test]
    fn an_alpha_image_resized_before_its_background_is_painted_matches_the_reference() {
        use crate::vision::transforms::{TransparentBgConfig, TransparentBgPattern};

        let mut rgba = generated_bytes(60 * 40 * 4, 11);
        for (index, pixel) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            match index % 60 {
                column if column < 10 => pixel[3] = 0,
                column if column >= 50 => pixel[3] = 255,
                _ => {}
            }
        }
        let image = DynamicImage::ImageRgba8(image::RgbaImage::from_raw(60, 40, rgba).unwrap());
        let chessboard = TransparentBg {
            config: TransparentBgConfig {
                pattern: TransparentBgPattern::Chessboard,
                chessboard_square_size: 8,
                chessboard_square_on_top_left: true,
                chessboard_white_value: 255,
                chessboard_gray_value: 180,
            },
            stage: TransparentBgFillStage::AfterResize,
        };

        let inputs = preprocess(
            params_with_a_budget_of_three_patches(),
            &[&image],
            Some(chessboard),
        )
        .unwrap();

        assert_eq!(inputs.encoder_input.shape(), &[8, 3, 14, 14]);
        let got = inputs.encoder_input_flat();
        for (index, bits) in [
            (0, 0x3f80_0000),
            (1, 0x3f80_0000),
            (17, 0x3f80_0000),
            (500, 0x3e24_a4a8),
            (1000, 0x3efe_ff00),
            (4703, 0xbf80_0000),
        ] {
            assert_eq!(got[index].to_bits(), bits, "element {index}");
        }
        assert_eq!(
            digest_of(&got[..]),
            "47e02f6a5305085afa077da8ab756e1380052bea0a4433ce584c1f1f7e972a50"
        );
    }

    /// A 20x16 image on a 2x2 grid of 14-pixel patches: the right patch
    /// column holds 6 image columns then 8 of padding, the bottom patch row 2
    /// image rows then 12 of padding. The tables tell the channels and the
    /// levels apart.
    #[test]
    fn write_patches_maps_each_channel_through_its_own_table_and_pads_with_its_zero() {
        let (image_w, image_h, patch) = (20, 16, 14);
        let rgb = generated_bytes(image_w * image_h * 3, 3);
        let levels: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|level| (c * 1000 + level) as f32));
        let mut out = Vec::new();
        write_patches(&rgb, (image_w, image_h), (2, 2), patch, &levels, &mut out);
        assert_eq!(out.len(), 4 * 3 * patch * patch);
        let mut index = 0;
        for gh in 0..2 {
            for gw in 0..2 {
                for c in 0..3 {
                    for py in 0..patch {
                        for px in 0..patch {
                            let (x, y) = (gw * patch + px, gh * patch + py);
                            let level = if x < image_w && y < image_h {
                                rgb[(y * image_w + x) * 3 + c]
                            } else {
                                0
                            };
                            assert_eq!(
                                out[index].to_bits(),
                                levels[c][usize::from(level)].to_bits(),
                                "patch ({gh}, {gw}) channel {c} at ({px}, {py})"
                            );
                            index += 1;
                        }
                    }
                }
            }
        }
    }

    /// The one-pass wire holds the bytes the float tensor writes, in the two
    /// narrow dtypes and in `float32`: for an image under the patch budget,
    /// for one above it (resized and zero padded), for the two as a batch,
    /// and for a batch whose first image has its background painted after
    /// the resize. The shape, the counts, the sizes and the grids are the
    /// float tensor's, and the wire names its norm. A byte wire is not
    /// offered, so its caller takes the float tensor.
    #[test]
    fn the_one_pass_wire_is_the_float_tensors_write_in_every_float_dtype() {
        use crate::vision::transforms::{TransparentBgConfig, TransparentBgPattern};

        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let large = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );
        let alpha = DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(60, 40, generated_bytes(60 * 40 * 4, 11)).unwrap(),
        );
        let painted = TransparentBg {
            config: TransparentBgConfig {
                pattern: TransparentBgPattern::Chessboard,
                chessboard_square_size: 8,
                chessboard_square_on_top_left: true,
                chessboard_white_value: 255,
                chessboard_gray_value: 180,
            },
            stage: TransparentBgFillStage::AfterResize,
        };
        let params = params_with_a_budget_of_three_patches();
        let cases: [(Vec<&DynamicImage>, Option<TransparentBg>); 4] = [
            (vec![&small], None),
            (vec![&large], None),
            (vec![&small, &large], None),
            (vec![&alpha, &small], Some(painted)),
        ];
        for (images, background) in cases {
            let floats = preprocess(params, &images, background).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let wire = preprocess_wire(params, &images, background, dtype)
                    .unwrap()
                    .unwrap();
                assert!(
                    matches!(
                        &wire.encoder_input,
                        EncoderInput::Wire { dtype: stored, norm, .. }
                            if *stored == dtype && *norm == wire_norm(&params)
                    ),
                    "{dtype}"
                );
                assert_eq!(
                    wire.encoder_input.write_as(dtype),
                    floats.encoder_input.write_as(dtype),
                    "{dtype}"
                );
                assert_eq!(wire.encoder_input.shape(), floats.encoder_input.shape());
                assert_eq!(wire.feature_token_counts, floats.feature_token_counts);
                assert_eq!(wire.item_sizes, floats.item_sizes);
                assert_eq!(wire.model_specific.len(), floats.model_specific.len());
                for (name, value) in &floats.model_specific {
                    assert_eq!(
                        format!("{:?}", wire.model_specific.get(name)),
                        format!("{:?}", Some(value)),
                        "{name}"
                    );
                }
            }
            assert!(
                preprocess_wire(params, &images, background, EncoderDtype::Uint8).is_none(),
                "uint8"
            );
        }
    }

    /// The two roads of a wire write the same bytes: the tables' walk, which
    /// every core runs for `float16` and a core without the vector unit for
    /// `bfloat16`, and the road the wire picks on this host, over a batch of
    /// two images whose grids pad, inside a patch and by whole patches.
    #[test]
    fn the_tables_walk_writes_the_wire_of_the_picked_road() {
        let small = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let large = DynamicImage::ImageRgb8(
            RgbImage::from_raw(60, 40, generated_bytes(60 * 40 * 3, 7)).unwrap(),
        );
        let params = params_with_a_budget_of_three_patches();
        let patch = params.patch_size;
        let dtypes = [EncoderDtype::BFloat16, EncoderDtype::Float16];
        let narrow: [fn(f32) -> u16; 2] = [f32_to_bf16_bits, f32_to_f16_bits];
        for (dtype, narrow) in dtypes.into_iter().zip(narrow) {
            let levels = normalized_levels(&params.mean, &params.std)
                .map(|channel| channel.map(|level| narrow(level).to_le_bytes()));
            let mut by_tables = Vec::new();
            let mut padded = 0;
            for image in [&small, &large] {
                let (width, height) = image.dimensions();
                let cfg = params.compute_resize_config(width as usize, height as usize);
                append_patches(image, &cfg, patch, None, |rgb, size, grid| {
                    let mut cells = vec![[0x55u8; 2]; grid.0 * grid.1 * 3 * patch * patch];
                    write_wire_patches(rgb, size, grid, patch, &levels, &mut cells);
                    by_tables.extend_from_slice(cells.as_flattened());
                    padded += usize::from(grid.0 * patch > size.0 || grid.1 * patch > size.1);
                })
                .unwrap();
            }
            assert_eq!(padded, 2, "{dtype}: both grids reach beyond their image");
            let picked = preprocess_wire(params, &[&small, &large], None, dtype)
                .unwrap()
                .unwrap();
            assert!(picked.encoder_input.write_as(dtype) == by_tables, "{dtype}");
        }
    }

    /// The norm the wire names gives every level it carries: narrowed to
    /// `bfloat16` or to `float16`, each of the 256 levels of each channel is
    /// the reference's level narrowed, under the family's mean and std of 0.5.
    /// In `float32` half of the levels differ, which is why that wire holds
    /// the reference's levels themselves and not its norm's.
    #[test]
    fn the_wires_norm_gives_every_narrow_level_and_not_the_float32_ones() {
        let params = params_with_a_budget_of_three_patches();
        let reference = normalized_levels(&params.mean, &params.std);
        let named = wire_norm(&params).table_f32();
        let narrow: [fn(f32) -> u16; 2] = [f32_to_bf16_bits, f32_to_f16_bits];
        for (channel, (reference, named)) in reference.iter().zip(&named).enumerate() {
            for (level, (reference, named)) in reference.iter().zip(named).enumerate() {
                for narrow in narrow {
                    assert_eq!(
                        narrow(*reference),
                        narrow(*named),
                        "channel {channel}, level {level}"
                    );
                }
            }
            let differing = reference
                .iter()
                .zip(named)
                .filter(|(reference, named)| reference.to_bits() != named.to_bits())
                .count();
            assert_eq!(differing, 128, "channel {channel}");
        }
    }

    /// A narrow wire is written in one pass exactly where its norm gives every
    /// level. Over a grid of means and stds, a pair is offered in a narrow
    /// dtype when its 256 levels agree there, and then its bytes are the float
    /// tensor's write; a pair with one level the norm does not give keeps the
    /// float tensor. The grid holds pairs of both kinds in each dtype, and its
    /// mixed cases take one channel from a pair of the other kind: one channel
    /// that misses a level keeps the float tensor too. A last case gives each
    /// channel an offered pair of its own: the wire is the float tensor's
    /// write through three different tables.
    #[test]
    fn a_narrow_wire_is_offered_exactly_where_its_norm_gives_every_level() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        for (dtype, narrow) in [
            (EncoderDtype::BFloat16, f32_to_bf16_bits as fn(f32) -> u16),
            (EncoderDtype::Float16, f32_to_f16_bits),
        ] {
            let (mut offered, mut kept) = (0, 0);
            let (mut offered_pairs, mut kept_pair) = (Vec::new(), None);
            // Every level of every channel, narrowed, is its norm's.
            let agree = |params: &MoonVitParams| {
                let reference = normalized_levels(&params.mean, &params.std);
                let named = wire_norm(params).table_f32();
                reference.iter().zip(&named).all(|(reference, named)| {
                    reference
                        .iter()
                        .zip(named)
                        .all(|(reference, named)| narrow(*reference) == narrow(*named))
                })
            };
            for mean in [0.2, 0.4, 0.5, 0.48145466] {
                for std in [0.1, 0.25, 0.5, 0.26862954] {
                    let params = MoonVitParams {
                        mean: [mean; 3],
                        std: [std; 3],
                        ..params_with_a_budget_of_three_patches()
                    };
                    let wire = preprocess_wire(params, &[&image], None, dtype);
                    assert_eq!(
                        wire.is_some(),
                        agree(&params),
                        "{dtype}, mean {mean}, std {std}"
                    );
                    if let Some(wire) = wire {
                        let floats = preprocess(params, &[&image], None).unwrap();
                        assert_eq!(
                            wire.unwrap().encoder_input.write_as(dtype),
                            floats.encoder_input.write_as(dtype),
                            "{dtype}, mean {mean}, std {std}"
                        );
                        offered += 1;
                        offered_pairs.push((mean, std));
                    } else {
                        kept += 1;
                        kept_pair = Some((mean, std));
                    }
                }
            }
            assert!(
                offered > 0 && kept > 0,
                "{dtype}: {offered} pairs offered, {kept} kept"
            );
            // A mixed case: one channel from a pair the wire is not offered
            // for among two from a pair it is offered for, in each position.
            let (offered_pair, kept_pair) = (
                *offered_pairs.last().expect("an offered pair"),
                kept_pair.expect("a kept pair"),
            );
            for odd in 0..3 {
                let (mut mean, mut std) = ([offered_pair.0; 3], [offered_pair.1; 3]);
                mean[odd] = kept_pair.0;
                std[odd] = kept_pair.1;
                let params = MoonVitParams {
                    mean,
                    std,
                    ..params_with_a_budget_of_three_patches()
                };
                assert!(!agree(&params), "{dtype}: channel {odd} misses a level");
                assert!(
                    preprocess_wire(params, &[&image], None, dtype).is_none(),
                    "{dtype}: no wire with channel {odd} of mean {mean:?}, std {std:?}"
                );
            }
            // A mixed case of the other kind: three pairs the wire is offered
            // for, one a channel. The wire is offered, and its bytes are the
            // float tensor's write through three different tables.
            let pairs = offered_pairs.len();
            assert!(pairs >= 3, "{dtype}: {pairs} offered pairs");
            let [a, b, c] = [
                offered_pairs[0],
                offered_pairs[pairs / 2],
                offered_pairs[pairs - 1],
            ];
            let params = MoonVitParams {
                mean: [a.0, b.0, c.0],
                std: [a.1, b.1, c.1],
                ..params_with_a_budget_of_three_patches()
            };
            assert!(agree(&params), "{dtype}: three offered channels");
            let wire = preprocess_wire(params, &[&image], None, dtype)
                .expect("offered with three tables")
                .unwrap();
            assert!(
                matches!(&wire.encoder_input, EncoderInput::Wire { .. }),
                "{dtype}: offered input is not a wire"
            );
            assert_eq!(
                wire.encoder_input.pixel_norm(),
                Some(wire_norm(&params)),
                "{dtype}: wire norm"
            );
            let floats = preprocess(params, &[&image], None).unwrap();
            let wire_bytes = wire
                .encoder_input
                .view()
                .try_write_as(dtype)
                .expect("wire writes");
            let float_bytes = floats
                .encoder_input
                .view()
                .try_write_as(dtype)
                .expect("float tensor writes");
            assert_eq!(
                wire_bytes, float_bytes,
                "{dtype}: mean {:?}, std {:?}",
                params.mean, params.std
            );
        }
    }

    /// A `float32` wire is the float tensor's write under every mean and std
    /// of that grid, also where no narrow wire is offered, and where each
    /// channel has a pair of its own: it holds the levels themselves, each as
    /// its four bytes, and names the norm of its mean and std.
    #[test]
    fn a_float32_wire_is_the_float_tensors_write_under_every_mean_and_std() {
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(28, 14, generated_bytes(28 * 14 * 3, 3)).unwrap(),
        );
        let mut cases = vec![([0.2, 0.5, 0.48145466], [0.26862954, 0.5, 0.1])];
        for mean in [0.2, 0.4, 0.5, 0.48145466] {
            for std in [0.1, 0.25, 0.5, 0.26862954] {
                cases.push(([mean; 3], [std; 3]));
            }
        }
        for (mean, std) in cases {
            let params = MoonVitParams {
                mean,
                std,
                ..params_with_a_budget_of_three_patches()
            };
            let floats = preprocess(params, &[&image], None).unwrap();
            let wire = preprocess_wire(params, &[&image], None, EncoderDtype::Float32)
                .expect("a float32 wire is offered under every mean and std")
                .unwrap();
            assert!(
                matches!(
                    &wire.encoder_input,
                    EncoderInput::Wire { dtype: EncoderDtype::Float32, norm, .. }
                        if *norm == wire_norm(&params)
                ),
                "mean {mean:?}, std {std:?}"
            );
            assert_eq!(
                wire.encoder_input.write_as(EncoderDtype::Float32),
                floats.encoder_input.write_as(EncoderDtype::Float32),
                "mean {mean:?}, std {std:?}"
            );
        }
    }

    /// A buffer of the pool that the patches did not cover is refused: its
    /// other bytes are a previous request's.
    #[test]
    fn a_wire_buffer_the_patches_did_not_cover_is_refused() {
        assert_eq!(covered(vec![7; 8], 8).expect("covered"), vec![7; 8]);
        for written in [0, 6, 10] {
            let error = covered(vec![7; 8], written).expect_err("not covered");
            assert!(
                error
                    .to_string()
                    .contains(&format!("{written} of 8 bytes written")),
                "{error}"
            );
        }
    }

    /// A patch too large for any allocation, and a batch of them too large
    /// for `usize` to count: the request reads an error in both forms of the
    /// output.
    #[test]
    fn a_patch_output_that_cannot_be_reserved_is_an_error() {
        let params = MoonVitParams {
            patch_size: 1 << 30,
            merge_size: 1,
            ..params_with_a_budget_of_three_patches()
        };
        let image = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
        let wire = |images: &[&DynamicImage]| {
            preprocess_wire(params, images, None, EncoderDtype::BFloat16).expect("a narrow wire")
        };

        for result in [
            wire(&[&image]),
            wire(&[&image; 6]),
            preprocess(params, &[&image], None),
        ] {
            assert!(
                matches!(&result, Err(TransformError::ReserveRefused(message))
                    if message
                        .strip_prefix("cannot reserve MoonViT patch output: ")
                        .is_some_and(|cause| !cause.is_empty())),
                "{result:?}"
            );
        }
    }

    /// MoonViT's parameters at a patch side of `patch`, with budgets no test
    /// image reaches, so an image keeps its size.
    fn params_with_patch(patch: usize) -> MoonVitParams {
        MoonVitParams {
            patch_size: patch,
            in_patch_limit: 1 << 20,
            ..params_with_a_budget_of_three_patches()
        }
    }

    /// The planes road writes the tables' words for every cell: at each patch
    /// side it takes (8 to 15), over images of every width from 1 to two
    /// patches and two pixels and of heights that cut the last patch row at
    /// one row, one row short, exactly and one row past, on grids that end
    /// at the image's last patch and one patch beyond it. Patches the image
    /// fills, patches its edge cuts after a whole one (whose planes the cut
    /// patch must not keep) and patches wholly beyond it are all among them.
    /// Under the family's norm, and under one whose three channels differ,
    /// so a word written by another channel's formula shows. The reference
    /// is the tables' walk and the gathering formula's bytes. It runs where
    /// the converter holds the patch formula (x86-64 with AVX2), as the
    /// planes road does; elsewhere it checks that no case ran.
    #[test]
    fn the_planes_road_writes_the_tables_words_at_each_cut_of_the_last_patch() {
        let clip = MoonVitParams {
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.26130258, 0.27577711],
            ..params_with_patch(14)
        };
        let mut cases = 0;
        for (norm, distinct) in [
            (wire_norm(&params_with_patch(14)), false),
            (wire_norm(&clip), true),
        ] {
            let levels = norm
                .table_f32()
                .map(|channel| channel.map(|level| f32_to_bf16_bits(level).to_le_bytes()));
            assert_eq!(
                levels[0] != levels[2],
                distinct,
                "the channels' words differ"
            );
            let pad = [0, 1, 2].map(|channel| levels[channel][0]);
            // The planes road holds the patch formula, which writes its rows
            // below the planes: off x86-64 with AVX2 there is neither.
            let Some(writer) = WireWriter::for_patches(&norm, EncoderDtype::BFloat16) else {
                continue;
            };
            for patch in 8..16 {
                for image_w in 1..=2 * patch + 2 {
                    for image_h in [1, patch - 1, patch, patch + 1, 2 * patch - 1, 2 * patch + 1] {
                        let seed = (image_w * 31 + image_h) as u32;
                        let rgb = generated_bytes(image_w * image_h * 3, seed);
                        for beyond in [0, 1] {
                            let grid = (
                                image_w.div_ceil(patch) + beyond,
                                image_h.div_ceil(patch) + beyond,
                            );
                            let layout = PatchGrid {
                                image: (image_w, image_h),
                                grid,
                                patch,
                            };
                            let label =
                                format!("patch {patch} image {image_w}x{image_h} grid {grid:?}");
                            let cells = grid.0 * grid.1 * 3 * patch * patch;
                            let mut by_tables = vec![[0x55u8; 2]; cells];
                            let size = (image_w, image_h);
                            write_wire_patches(&rgb, size, grid, patch, &levels, &mut by_tables);
                            let mut by_planes = vec![0xAAu8; 2 * cells];
                            assert!(write_patch_planes(
                                &mut by_planes,
                                &rgb,
                                &layout,
                                &writer,
                                pad
                            ));
                            assert!(by_planes == by_tables.as_flattened(), "{label}");
                            let mut by_gathering = vec![0x33u8; 2 * cells];
                            assert!(writer.write_patches(&mut by_gathering, &rgb, &layout));
                            assert!(by_planes == by_gathering, "{label}: gathered");
                            cases += 1;
                        }
                    }
                }
            }
        }
        let formula =
            WireWriter::for_patches(&wire_norm(&params_with_patch(14)), EncoderDtype::BFloat16)
                .is_some();
        assert_eq!(
            cases,
            if formula {
                2 * (8..16).map(|patch| (2 * patch + 2) * 6 * 2).sum::<usize>()
            } else {
                0
            }
        );
    }

    /// A request's bfloat16 wire splits each patch the image fills into its
    /// planes, one `split_rows_short` a patch, at the patch sides GLM's band
    /// writer splits short (8 to 15) and at no other side from 1 to 20, and
    /// its `float16` and `float32` wires never do: counted through
    /// `preprocess_wire`, the entry a request takes, on the calling thread's
    /// own counter over work that runs on that thread (`on_caller`), so no
    /// other test's splits reach it. The images are five patches and three
    /// pixels wide and three patches and one row, one patch, or one row
    /// short of a patch high: fifteen, five and no whole patches (an image
    /// shorter than a patch is gathered whole), and from a side of four up
    /// patches its edges cut, which are not split short; every wire is the
    /// float tensor's write. The planes road needs the converter's patch
    /// formula (x86-64 with AVX2); where the writer holds none, no side
    /// takes it and the count is zero.
    #[test]
    fn a_request_splits_its_patches_into_planes_where_its_patch_side_and_dtype_choose() {
        use crate::vision::{execution, rgb_runs::split_counts};
        let kernels = cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
            && RgbSplitter::detect().is_vector();
        let formula =
            WireWriter::for_patches(&wire_norm(&params_with_patch(14)), EncoderDtype::BFloat16)
                .is_some();
        for patch in 0..=20 {
            assert!(
                matches!(PatchRoad::of(None, patch), PatchRoad::Tables),
                "patch {patch}: no formula, the tables"
            );
        }
        let sizes = (1..=20usize).flat_map(|patch| {
            [3 * patch + 1, patch, patch - 1]
                .into_iter()
                .filter(|&height| height > 0)
                .map(move |height| (patch, 5 * patch + 3, height))
        });
        for (patch, width, height) in sizes {
            let params = params_with_patch(patch);
            let image = DynamicImage::ImageRgb8(
                RgbImage::from_raw(
                    width as u32,
                    height as u32,
                    generated_bytes(width * height * 3, patch as u32),
                )
                .unwrap(),
            );
            let cfg = params.compute_resize_config(width, height);
            assert_eq!(
                (cfg.new_width, cfg.new_height),
                (width, height),
                "patch {patch} height {height}"
            );
            let whole = (width / patch) * (height / patch);
            if patch > 3 {
                assert_eq!(whole, 5 * (height / patch), "patch {patch} height {height}");
            }
            let floats = preprocess(params, &[&image], None).unwrap();
            for dtype in [
                EncoderDtype::BFloat16,
                EncoderDtype::Float16,
                EncoderDtype::Float32,
            ] {
                let label = format!("patch {patch} height {height} {dtype}");
                let has_formula = match dtype {
                    EncoderDtype::BFloat16 => formula,
                    EncoderDtype::Float16 => MoonVitF16Road::for_params(&params).is_formula(),
                    _ => false,
                };
                let planes = has_formula && (8..16).contains(&patch);
                let before = split_counts();
                let wire = execution::on_caller(|| preprocess_wire(params, &[&image], None, dtype))
                    .unwrap()
                    .unwrap();
                let after = split_counts();
                assert_eq!(
                    (after.short - before.short, after.whole - before.whole),
                    (if planes { whole } else { 0 }, 0),
                    "{label}: (short, whole) splits"
                );
                if kernels && planes {
                    // The 5 * patch + 3 width leaves at least 51 bytes on the
                    // rightmost whole patch's last row at patch 14 (0 tails);
                    // slicing at each patch's last pixel would take whole * 2.
                    let expected_steps = if patch == 14 {
                        0
                    } else {
                        whole * patch * if patch > 8 { 2 } else { 1 }
                    };
                    assert_eq!(
                        after.eight_steps - before.eight_steps,
                        expected_steps,
                        "{label}: in-place eight-pixel steps"
                    );
                }
                assert!(
                    wire.encoder_input.write_as(dtype) == floats.encoder_input.write_as(dtype),
                    "{label}"
                );
            }
        }
    }

    /// The planes road is chosen only where GLM's band writer splits rows
    /// short and the planes' scratch holds the side: a side past
    /// [`PLANES_PATCH_MAX`] goes gathered even where the short-row predicate
    /// would admit it, and no formula is the tables at every side.
    #[test]
    fn the_planes_road_is_chosen_only_at_a_side_its_scratch_holds() {
        let norm = wire_norm(&params_with_patch(14));
        let writer = || WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16);
        for patch in 1..=2 * PLANES_PATCH_MAX {
            for short_rows in [false, true] {
                let planes = short_rows && patch <= PLANES_PATCH_MAX;
                let road = PatchRoad::chosen(writer(), patch, short_rows);
                assert_eq!(
                    (
                        matches!(road, PatchRoad::Planes(_)),
                        matches!(road, PatchRoad::Gathered(_))
                    ),
                    (planes, !planes),
                    "patch {patch}, short rows {short_rows}"
                );
                assert!(matches!(
                    PatchRoad::chosen(None, patch, short_rows),
                    PatchRoad::Tables
                ));
            }
            assert_eq!(
                matches!(PatchRoad::of(writer(), patch), PatchRoad::Planes(_)),
                splits_short_rows(patch) && patch <= PLANES_PATCH_MAX,
                "patch {patch}"
            );
        }
    }

    /// The planes writer says whether it wrote every cell: with a writer
    /// that holds no patch formula it writes the planes of the filled patch
    /// rows and says `false` where rows lie below them (the image's bottom
    /// edge cuts a patch row, or the grid reaches past the image), and
    /// `true`, with the tables' words in every cell, where none do. The
    /// image's wire as a request writes it ([`write_image_wire`] on the
    /// planes road holding that writer) has the tables' word in every cell
    /// either way.
    #[test]
    fn the_planes_writer_says_false_where_it_cannot_gather_the_rows_below() {
        let norm = wire_norm(&params_with_patch(14));
        let levels = norm
            .table_f32()
            .map(|channel| channel.map(|level| f32_to_bf16_bits(level).to_le_bytes()));
        let pad = [0, 1, 2].map(|channel| levels[channel][0]);
        let writer = WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16).unwrap();
        let patch = 14;
        for (image, grid, whole) in [
            ((28, 14), (2, 1), true),
            ((29, 28), (3, 2), true),
            ((28, 20), (2, 2), false),
            ((28, 14), (2, 2), false),
        ] {
            let rgb = generated_bytes(image.0 * image.1 * 3, (image.0 + image.1) as u32);
            let layout = PatchGrid { image, grid, patch };
            let cells = grid.0 * grid.1 * 3 * patch * patch;
            let mut by_tables = vec![[0x55u8; 2]; cells];
            write_wire_patches(&rgb, image, grid, patch, &levels, &mut by_tables);
            let mut by_planes = vec![0xAAu8; 2 * cells];
            let label = format!("image {image:?} grid {grid:?}");
            assert_eq!(
                write_patch_planes(&mut by_planes, &rgb, &layout, &writer, pad),
                whole,
                "{label}"
            );
            if whole {
                assert!(by_planes == by_tables.as_flattened(), "{label}");
            } else {
                assert!(
                    by_planes != by_tables.as_flattened(),
                    "{label}: rows left as they were"
                );
            }
            // The image's wire as the request writes it, through the road
            // that holds this writer: every cell the tables' word.
            let road = PatchRoad::chosen(
                WireWriter::of_table(&norm.table_f32(), EncoderDtype::BFloat16),
                patch,
                true,
            );
            assert!(matches!(road, PatchRoad::Planes(_)), "{label}");
            let mut wire = vec![0xAAu8; 2 * cells];
            write_image_wire(&mut wire, &rgb, &layout, &road, &levels);
            assert!(
                wire == by_tables.as_flattened(),
                "{label}: the request's wire"
            );
        }
    }

    /// Pins `float32` formula road selection, dirty-buffer parity, and zero-sided errors.
    #[test]
    fn float32_wire_formula_matches_tables_across_roads_edges_and_dirty_buffers() {
        let clip_mean = [0.48145466, 0.4578275, 0.40821073];
        let clip_std = [0.26862954, 0.26130258, 0.27577711];
        let clip_levels =
            normalized_levels(&clip_mean, &clip_std).map(|ch| ch.map(f32::to_le_bytes));
        assert!(F32PatchFormula::reproducing(clip_mean, clip_std, &clip_levels).is_none());

        let norms = [
            ([0.5_f64; 3], [0.5_f64; 3]),
            ([0.5_f64, 0.25, 0.75], [0.5_f64, 0.5, 0.25]),
        ];
        for (mean, std) in norms {
            let f32_levels = normalized_levels(&mean, &std);
            for patch in [1usize, 7, 8, 14, 15, 16, 17] {
                let mut params = params_with_patch(patch);
                params.mean = mean;
                params.std = std;
                let cache = MoonVitF32Road::default();
                let (road, levels) = cache.get_or_init(&params).unwrap();
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    assert!(matches!(road, PatchRoadF32::Gathered(_)), "patch={patch}");
                }
                for (w, h, extra_col) in [
                    (1usize, 1usize, 0usize),
                    (1, 30, 0),
                    (30, 1, 0),
                    (patch, patch, 0),
                    (patch, patch, 1),
                    (patch.saturating_sub(1).max(1), patch, 0),
                    (patch, patch.saturating_sub(1).max(1), 0),
                    (patch + 1, patch + 1, 0),
                    (2 * patch + 5, 2 * patch + 3, 0),
                ] {
                    let gw = w.div_ceil(patch) + extra_col;
                    let gh = h.div_ceil(patch);
                    let layout = PatchGrid {
                        image: (w, h),
                        grid: (gw, gh),
                        patch,
                    };
                    let rgb = generated_bytes(w * h * 3, (patch * 101 + w * 7 + h) as u32);
                    let elems = gw * gh * 3 * patch * patch;
                    let mut got = vec![0xA5u8; elems * 4];
                    match road {
                        PatchRoadF32::Gathered(formula) => {
                            formula.write_patches(&mut got, &rgb, &layout);
                        }
                        PatchRoadF32::Tables => {
                            write_wire_patches(
                                &rgb,
                                (w, h),
                                (gw, gh),
                                patch,
                                levels,
                                got.as_chunks_mut::<4>().0,
                            );
                        }
                    }
                    // Independent expected bytes via `write_patches` prove Tables overwrites.
                    let mut want_f32 = Vec::with_capacity(elems);
                    write_patches(&rgb, (w, h), (gw, gh), patch, &f32_levels, &mut want_f32);
                    let want: Vec<u8> = want_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert_eq!(
                        got, want,
                        "dirty 0xA5 f32 wire mismatch patch={patch} {w}x{h} extra={extra_col}"
                    );
                }
            }
        }

        // Mixed-size batches (1, 2, 10) and zero-sided refusals match `preprocess`.
        let p14 = params_with_patch(14);
        let imgs: Vec<DynamicImage> = [
            (1u32, 1u32),
            (1, 29),
            (29, 1),
            (14, 14),
            (15, 13),
            (28, 28),
            (37, 29),
            (56, 42),
            (63, 19),
            (80, 50),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, (w, h))| {
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(w, h, generated_bytes((w * h * 3) as usize, i as u32 + 3))
                    .unwrap(),
            )
        })
        .collect();
        for count in [1usize, 2, 10] {
            let refs: Vec<&DynamicImage> = imgs[..count].iter().collect();
            let got = preprocess_wire(p14, &refs, None, EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            let want = preprocess(p14, &refs, None)
                .unwrap()
                .encoder_input
                .write_as(EncoderDtype::Float32);
            assert_eq!(got, want, "mixed batch count={count}");
        }
        for (w, h) in [(0u32, 0u32), (0, 14), (14, 0)] {
            let empty = DynamicImage::ImageRgb8(RgbImage::new(w, h));
            let wire_err = preprocess_wire(p14, &[&empty], None, EncoderDtype::Float32)
                .unwrap()
                .unwrap_err()
                .to_string();
            let ref_err = preprocess(p14, &[&empty], None).unwrap_err().to_string();
            assert_eq!(wire_err, ref_err, "zero-sided {w}x{h}");
        }
    }

    thread_local! {
        /// Count of `F32PatchFormula::reproducing` proofs run on this thread.
        pub(super) static F32_PROOF_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    /// Pins that `float32` road proof runs once per processor across many requests
    /// and that two processors with distinct configs alive at once keep separate roads.
    #[test]
    fn float32_road_proves_once_and_isolates_distinct_processor_configs() {
        use crate::vision::{
            processors::{KimiK25Processor, KimiK3Processor},
            VisionPreProcessor,
        };

        let img = DynamicImage::ImageRgb8(
            RgbImage::from_raw(31, 29, generated_bytes(31 * 29 * 3, 19)).unwrap(),
        );
        let custom_cfg = PreProcessorConfig {
            image_mean: Some(vec![0.481_454_66, 0.457_827_5, 0.408_210_73]),
            image_std: Some(vec![0.268_629_54, 0.261_302_58, 0.275_777_11]),
            ..Default::default()
        };

        let k25_def = KimiK25Processor::new();
        let k25_cus = KimiK25Processor::from_preprocessor_config(&custom_cfg);
        let k3_def = KimiK3Processor::new();
        let k3_cus = KimiK3Processor::from_preprocessor_config(&custom_cfg);

        // Non-float32 requests must not run the float32 proof.
        let before = F32_PROOF_CALLS.get();
        let _ = k25_def.preprocess_wire(&[&img], EncoderDtype::BFloat16);
        let _ = k3_def.preprocess_wire(&[&img], EncoderDtype::Float16);
        assert_eq!(F32_PROOF_CALLS.get() - before, 0);

        let want_k25_def = k25_def
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k25_cus = k25_cus
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k3_def = k3_def
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        let want_k3_cus = k3_cus
            .preprocess(&[&img])
            .unwrap()
            .encoder_input
            .write_as(EncoderDtype::Float32);
        assert_ne!(want_k25_def, want_k25_cus);

        // Interleave 6 requests across all four processors: exactly 4 proofs total (1 each).
        let before = F32_PROOF_CALLS.get();
        for rep in 0..6 {
            for (label, proc, want) in [
                (
                    "k25_def",
                    &k25_def as &dyn VisionPreProcessor,
                    &want_k25_def,
                ),
                (
                    "k25_cus",
                    &k25_cus as &dyn VisionPreProcessor,
                    &want_k25_cus,
                ),
                ("k3_def", &k3_def as &dyn VisionPreProcessor, &want_k3_def),
                ("k3_cus", &k3_cus as &dyn VisionPreProcessor, &want_k3_cus),
            ] {
                let got = proc
                    .preprocess_wire(&[&img], EncoderDtype::Float32)
                    .unwrap()
                    .unwrap()
                    .encoder_input
                    .into_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                assert_eq!(&got, want, "{label} rep={rep}");
            }
        }
        assert_eq!(
            F32_PROOF_CALLS.get() - before,
            4,
            "must prove once per processor"
        );

        // Cloning a processor starts an empty cache and produces identical bytes.
        let k25_clone = k25_def.clone();
        let before_clone = F32_PROOF_CALLS.get();
        for _ in 0..3 {
            let got = k25_clone
                .preprocess_wire(&[&img], EncoderDtype::Float32)
                .unwrap()
                .unwrap()
                .encoder_input
                .into_bytes_as(EncoderDtype::Float32)
                .unwrap();
            assert_eq!(got, want_k25_def);
        }
        assert_eq!(F32_PROOF_CALLS.get() - before_clone, 1);

        // Debug output omits the 3 KiB level table (~14 KB) once initialized.
        assert!(format!("{k25_def:?}").len() < 1024);
        assert!(format!("{k3_def:?}").len() < 1024);

        // Reusing a cached road with any mismatched mean[0..3], std[0..3], or patch_size refuses.
        for base_mean in [[0.5_f64; 3], [0.481_454_66, 0.457_827_5, 0.408_210_73]] {
            let mut base = params_with_patch(14);
            base.mean = base_mean;
            let road = MoonVitF32Road::default();
            let f16_road = MoonVitF16Road::for_params(&base);
            super::preprocess_wire(base, &[&img], None, EncoderDtype::Float32, &road, f16_road)
                .unwrap()
                .unwrap();
            let mut cases = Vec::with_capacity(7);
            for ch in 0..3 {
                let mut m = base;
                m.mean[ch] += 0.1;
                cases.push(("mean", ch, m));
                let mut s = base;
                s.std[ch] += 0.1;
                cases.push(("std", ch, s));
            }
            let mut bad_patch = base;
            bad_patch.patch_size = 16;
            cases.push(("patch_size", 0, bad_patch));
            for (field, ch, other) in cases {
                let err = super::preprocess_wire(
                    other,
                    &[&img],
                    None,
                    EncoderDtype::Float32,
                    &road,
                    f16_road,
                )
                .unwrap()
                .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("params mismatch")),
                    "{field}[{ch}]: expected mismatch refusal, got {err:?}"
                );
            }
        }
    }

    /// MoonViT `float16` verdict matches target capability and rejects non-reproducing norms;
    /// planes (`patch=14`), gathered (`patch=16`, height `<14`), and dirty buffers match tables.
    #[test]
    fn float16_formula_verdict_and_roads_match_table() {
        #[cfg(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        ))]
        let expect_formula = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(not(all(
            target_arch = "x86_64",
            not(all(target_feature = "avx2", target_feature = "f16c"))
        )))]
        let expect_formula = false;

        let default_params = params_with_patch(14);
        let default_road = MoonVitF16Road::for_params(&default_params);
        assert_eq!(
            default_road.is_formula(),
            expect_formula,
            "default MoonViT f16 verdict must match target capability"
        );

        // Non-reproducing config: `normalized_levels` equals `wire_norm.table_f32()` on all
        // 768 float16 words, yet both FMA and mul+add affine rounding disagree with the table.
        let mut mismatch = default_params;
        mismatch.mean = [18.0 / 255.0; 3];
        mismatch.std = [0.118; 3];
        let mm_norm = wire_norm(&mismatch);
        assert_eq!(
            on_wire::<FLOAT16>(normalized_levels(&mismatch.mean, &mismatch.std)),
            on_wire::<FLOAT16>(mm_norm.table_f32()),
            "mismatch fixture must reach F16Formula::reproducing"
        );
        assert!(
            !MoonVitF16Road::for_params(&mismatch).is_formula(),
            "non-reproducing norm must decline float16 formula"
        );
        // Non-finite std must also decline cleanly.
        let mut bad_std = default_params;
        bad_std.std = [0.0; 3];
        assert!(!MoonVitF16Road::for_params(&bad_std).is_formula());

        // Compare formula road against explicit table road (`MoonVitF16Road(None)`) across
        // planes (`patch=14`, height>=14), bottom partial rows (`15x15`, `29x27`), sub-patch
        // height (`30x5`), gathered (`patch=16`), mixed batch, and non-reproducing fallback.
        let mk_img = |w: u32, h: u32, seed: u8| {
            DynamicImage::ImageRgb8(RgbImage::from_fn(w, h, |x, y| {
                Rgb([
                    ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) as u8).wrapping_add(seed),
                    ((x.wrapping_add(y.wrapping_mul(7))) as u8).wrapping_add(seed),
                    ((x.wrapping_mul(13).wrapping_sub(y)) as u8).wrapping_add(seed),
                ])
            }))
        };
        let sizes = [
            (1, 1),
            (13, 13),
            (14, 14),
            (15, 15),
            (30, 5),
            (5, 30),
            (43, 37),
        ];
        for patch in [14usize, 16usize] {
            let p = params_with_patch(patch);
            let f16_road = MoonVitF16Road::for_params(&p);
            assert_eq!(f16_road.is_formula(), expect_formula);
            for (idx, &(w, h)) in sizes.iter().enumerate() {
                let img = mk_img(w, h, idx as u8 * 19);
                let got = super::preprocess_wire(
                    p,
                    &[&img],
                    None,
                    EncoderDtype::Float16,
                    &MoonVitF32Road::default(),
                    f16_road,
                )
                .expect("f16 wire")
                .expect("formula ok")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .expect("f16 bytes");
                let want = super::preprocess_wire(
                    p,
                    &[&img],
                    None,
                    EncoderDtype::Float16,
                    &MoonVitF32Road::default(),
                    MoonVitF16Road(None),
                )
                .expect("f16 table wire")
                .expect("table ok")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .expect("table bytes");
                assert_eq!(got, want, "patch={patch} size={w}x{h}");
            }
        }

        // Dirty 0xA5 buffer directly into write_f16_patch_planes and F16Formula::write_patches.
        if let Some((formula, pad)) = default_road.0 {
            for (patch, w, h) in [(14usize, 29usize, 27usize), (14, 15, 5), (16, 17, 19)] {
                let grid = (w.div_ceil(patch), h.div_ceil(patch));
                let rgb: Vec<u8> = (0..w * h * 3)
                    .map(|i| ((i * 37 + 11) & 255) as u8)
                    .collect();
                let layout = PatchGrid {
                    image: (w, h),
                    grid,
                    patch,
                };
                let levels = on_wire::<FLOAT16>(normalized_levels(
                    &default_params.mean,
                    &default_params.std,
                ));
                let bytes = grid.0 * grid.1 * 3 * patch * patch * 2;
                let mut want = vec![0xA5u8; bytes];
                let (want_cells, _) = want.as_chunks_mut::<2>();
                write_wire_patches(&rgb, (w, h), grid, patch, &levels, want_cells);

                let mut got_gather = vec![0xA5u8; bytes];
                formula.write_patches(&mut got_gather, &rgb, &layout, pad);
                assert_eq!(got_gather, want, "gathered patch={patch} {w}x{h}");

                if splits_short_rows(patch) && h >= patch {
                    let mut got_planes = vec![0xA5u8; bytes];
                    write_f16_patch_planes(&mut got_planes, &rgb, &layout, formula, pad);
                    assert_eq!(got_planes, want, "planes patch={patch} {w}x{h}");
                }
            }
        }

        // Non-reproducing norm still matches reference `preprocess` bytes via table/fallback road.
        let img = mk_img(29, 27, 3);
        let want_mm = preprocess(mismatch, &[&img], None)
            .expect("mismatch preprocess")
            .encoder_input
            .write_as(EncoderDtype::Float16);
        if let Some(res) = super::preprocess_wire(
            mismatch,
            &[&img],
            None,
            EncoderDtype::Float16,
            &MoonVitF32Road::default(),
            MoonVitF16Road::for_params(&mismatch),
        ) {
            let got_mm = res
                .expect("mismatch wire")
                .encoder_input
                .into_bytes_as(EncoderDtype::Float16)
                .expect("mismatch f16");
            assert_eq!(got_mm, want_mm);
        }

        // Overflowing element count (`elements * 2`) refuses with ReserveRefused.
        let mut huge = default_params;
        huge.patch_size = 1 << 31;
        huge.merge_size = 1;
        huge.in_patch_limit = 1;
        huge.patch_limit_on_one_side = 1;
        let err = super::preprocess_wire(
            huge,
            &[&img],
            None,
            EncoderDtype::Float16,
            &MoonVitF32Road::default(),
            default_road,
        )
        .expect("huge f16 wire")
        .unwrap_err();
        assert!(
            matches!(err, TransformError::ReserveRefused(_)),
            "got {err:?}"
        );
    }
}
