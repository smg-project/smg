//! Image transforms that match HuggingFace image processor behavior.

use std::{
    cell::RefCell,
    f64::consts::PI,
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, TryLockError,
    },
};

use fast_image_resize::{
    images::{Image as FirImage, ImageRef as FirImageRef},
    IntoImageView, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgb, RgbImage};
use ndarray::{s, Array3, Array4, Axis};

use super::{
    execution::{scope as parallel_scope, task_count, task_count_above},
    scratch,
};
use crate::buffer_pool;
pub use crate::error::TransformError;

pub(crate) type Result<T> = std::result::Result<T, TransformError>;

/// Returns exactly `3 * width * height` bytes: an RGB8 container may be longer than its pixels, and
/// the bytes behind them are not the image.
pub fn rgb_bytes(image: &DynamicImage) -> (usize, usize, std::borrow::Cow<'_, [u8]>) {
    match image {
        DynamicImage::ImageRgb8(rgb) => {
            let (w, h) = (rgb.width() as usize, rgb.height() as usize);
            (w, h, std::borrow::Cow::Borrowed(&rgb.as_raw()[..3 * w * h]))
        }
        DynamicImage::ImageLuma8(grey) => {
            let (w, h) = (grey.width() as usize, grey.height() as usize);
            let mut rgb = plain_buffer(3 * w * h);
            spread_grey(&grey.as_raw()[..w * h], &mut rgb);
            (w, h, std::borrow::Cow::Owned(rgb))
        }
        _ => {
            let rgb = image.to_rgb8();
            let w = rgb.width() as usize;
            let h = rgb.height() as usize;
            (w, h, std::borrow::Cow::Owned(rgb.into_raw()))
        }
    }
}

/// Background pattern composited underneath a transparent image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TransparentBgPattern {
    White,
    Black,
    Gray,
    Chessboard,
}

/// Field names and defaults mirror the reference `TransparentBgConfig` so a model's
/// `preprocessor_config.json` deserializes straight into this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(default)]
pub struct TransparentBgConfig {
    pub pattern: TransparentBgPattern,
    pub chessboard_square_size: u32,
    pub chessboard_square_on_top_left: bool,
    pub chessboard_white_value: u8,
    pub chessboard_gray_value: u8,
}

impl Default for TransparentBgConfig {
    fn default() -> Self {
        Self {
            pattern: TransparentBgPattern::Black,
            chessboard_square_size: 16,
            chessboard_square_on_top_left: true,
            chessboard_white_value: 255,
            chessboard_gray_value: 200,
        }
    }
}

impl TransparentBgConfig {
    fn flat_level(self) -> Option<u8> {
        match self.pattern {
            TransparentBgPattern::White => Some(255),
            TransparentBgPattern::Black => Some(0),
            TransparentBgPattern::Gray => Some(128),
            TransparentBgPattern::Chessboard => None,
        }
    }
}

/// For the chessboard the board is generated at the resolution it is composited onto, so flattening
/// before or after the resize gives different square sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransparentBgFillStage {
    #[default]
    BeforeResize,
    AfterResize,
}

/// A model's complete alpha-flattening behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TransparentBg {
    pub config: TransparentBgConfig,
    pub stage: TransparentBgFillStage,
}

const TABLE_MIN_PIXELS_PER_LEVEL: usize = 2 * 256 * 256;

/// Dropping alpha is not equivalent: a fully transparent pixel usually stores RGB `(0,0,0)` and
/// would read as solid black instead of background.
pub(crate) fn fill_transparent_bg(image: &DynamicImage, config: TransparentBgConfig) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }

    let converted;
    let rgba = match image {
        DynamicImage::ImageRgba8(rgba) => rgba,
        other => {
            converted = other.to_rgba8();
            &converted
        }
    };
    let (width, height) = rgba.dimensions();
    let (w, h) = (width as usize, height as usize);
    // A container may be longer than the image: the fill ends at the image's own pixels.
    let pixels = &rgba.as_raw()[..4 * w * h];
    let opaque = pixels
        .as_chunks::<4>()
        .0
        .chunks(16)
        .all(|run| run.iter().fold(u8::MAX, |alpha, px| alpha & px[3]) == u8::MAX);
    if opaque {
        let rgb = pixels.as_chunks::<4>().0.iter();
        let rgb: Vec<[u8; 3]> = rgb.map(|px| [px[0], px[1], px[2]]).collect();
        #[expect(
            clippy::expect_used,
            reason = "rgb holds exactly width*height pixels by construction"
        )]
        return RgbImage::from_raw(width, height, rgb.into_flattened())
            .expect("buffer matches image dimensions");
    }

    let mut alpha = [0f32; 256];
    for (a, level) in alpha.iter_mut().zip(0u8..=255) {
        *a = f32::from(level) / 255.0;
    }
    let background_share = |level: u8| alpha.map(|a| (1.0 - a) * f32::from(level));
    // numpy's `.astype(np.uint8)` truncates rather than rounds, and so does an `as` cast; keep them
    // consistent.
    let blend_table = |level: u8| -> Box<[[u8; 256]; 256]> {
        let share = background_share(level);
        let mut table = Box::new([[0u8; 256]; 256]);
        for ((row, &a), &s) in table.iter_mut().zip(&alpha).zip(&share) {
            for (out, value) in row.iter_mut().zip(0u8..=255) {
                *out = (a * f32::from(value) + s) as u8;
            }
        }
        table
    };

    let level_count = if config.flat_level().is_some() { 1 } else { 2 };
    let out = if w * h >= level_count * TABLE_MIN_PIXELS_PER_LEVEL {
        paint_levels(pixels, w, config, blend_table, |px, table| {
            let row = &table[usize::from(px[3])];
            [px[0], px[1], px[2]].map(|value| row[usize::from(value)])
        })
    } else {
        let blend = |px: &[u8; 4], share: &[f32; 256]| {
            let a = usize::from(px[3]);
            [px[0], px[1], px[2]].map(|value| (alpha[a] * f32::from(value) + share[a]) as u8)
        };
        paint_levels(pixels, w, config, background_share, blend)
    };

    #[expect(
        clippy::expect_used,
        reason = "out holds exactly width*height pixels by construction"
    )]
    RgbImage::from_raw(width, height, out.into_flattened())
        .expect("buffer matches image dimensions")
}

fn paint_levels<L>(
    pixels: &[u8],
    w: usize,
    config: TransparentBgConfig,
    level_of: impl Fn(u8) -> L,
    blend: impl Fn(&[u8; 4], &L) -> [u8; 3],
) -> Vec<[u8; 3]> {
    let mut out = Vec::with_capacity(pixels.len() / 4);
    match config.flat_level() {
        Some(level) => {
            let level = level_of(level);
            out.extend(pixels.as_chunks::<4>().0.iter().map(|px| blend(px, &level)));
        }
        None => {
            // A square size of 0 would divide by zero; the reference raises on the same input, so
            // clamp instead of panicking.
            let size = config.chessboard_square_size.max(1) as usize;
            let gray_cell = usize::from(config.chessboard_square_on_top_left);
            let levels = [
                level_of(config.chessboard_white_value),
                level_of(config.chessboard_gray_value),
            ];
            // An image with no width has no rows, and a chunk of no bytes panics.
            let stride = w.max(1);
            for (y, row) in pixels.chunks_exact(4 * stride).enumerate() {
                for (square, run) in row.chunks(4 * size).enumerate() {
                    let level = &levels[usize::from((y / size + square) % 2 == gray_cell)];
                    out.extend(run.as_chunks::<4>().0.iter().map(|px| blend(px, level)));
                }
            }
        }
    }
    out
}

pub(crate) fn deinterleave_rgb_to_planes(
    rgb: &[u8],
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    scale: [f32; 3],
    bias: [f32; 3],
) {
    deinterleave_banded(rgb, r_plane, g_plane, b_plane, move |rgb, r, g, b| {
        deinterleave_contiguous(rgb, r, g, b, scale, bias);
    });
}

fn deinterleave_rgb_to_planes_by_table(
    rgb: &[u8],
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    table: &[[f32; 256]; 3],
) {
    deinterleave_banded(rgb, r_plane, g_plane, b_plane, move |rgb, r, g, b| {
        deinterleave_contiguous_by_table(rgb, r, g, b, table);
    });
}

/// Minimum output bytes for splitting RGB-to-f32 deinterleave across the pool (12 MiB,
/// ~1,048,576 pixels), keeping sub-millisecond 336x336/672x672 tile passes serial across both
/// SIMD and generic scalar/table kernels on all targets.
pub(super) const DEINTERLEAVE_SPLIT_MIN_BYTES: usize = 12 << 20;

/// Minimum pixels per pool task once RGB-to-f32 deinterleave crosses its byte gate.
pub(super) const DEINTERLEAVE_GRAIN: usize = 32;

fn deinterleave_banded<K>(
    rgb: &[u8],
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    kernel: K,
) where
    K: Fn(&[u8], &mut [f32], &mut [f32], &mut [f32]) + Copy + Send + Sync,
{
    let pixels = r_plane.len();
    debug_assert_eq!(pixels, g_plane.len());
    debug_assert_eq!(pixels, b_plane.len());
    debug_assert!(rgb.len() >= pixels * 3);

    let nthreads = task_count_above(
        DEINTERLEAVE_SPLIT_MIN_BYTES,
        pixels.saturating_mul(3 * 4),
        pixels,
        DEINTERLEAVE_GRAIN,
    );
    if nthreads <= 1 {
        kernel(rgb, r_plane, g_plane, b_plane);
        return;
    }
    let chunk = pixels.div_ceil(nthreads);
    let (mut rr, mut gg, mut bb) = (r_plane, g_plane, b_plane);
    parallel_scope(|s| {
        let mut p0 = 0usize;
        while p0 < pixels {
            let n = chunk.min(pixels - p0);
            let (rb, rt) = rr.split_at_mut(n);
            let (gb, gt) = gg.split_at_mut(n);
            let (bbnd, bt) = bb.split_at_mut(n);
            rr = rt;
            gg = gt;
            bb = bt;
            let rgb_band = &rgb[p0 * 3..(p0 + n) * 3];
            s.spawn(move |_| kernel(rgb_band, rb, gb, bbnd));
            p0 += n;
        }
    });
}

fn deinterleave_contiguous(
    rgb: &[u8],
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    scale: [f32; 3],
    bias: [f32; 3],
) {
    let pixels = r_plane.len();
    let full_blocks = pixels / 8;
    let remainder = pixels % 8;

    for block in 0..full_blocks {
        let dst = block * 8;
        let src_base = dst * 3;
        let src = &rgb[src_base..src_base + 24];
        let rd = &mut r_plane[dst..dst + 8];
        let gd = &mut g_plane[dst..dst + 8];
        let bd = &mut b_plane[dst..dst + 8];

        for i in 0..8 {
            let s = i * 3;
            rd[i] = src[s] as f32 * scale[0] + bias[0];
            gd[i] = src[s + 1] as f32 * scale[1] + bias[1];
            bd[i] = src[s + 2] as f32 * scale[2] + bias[2];
        }
    }

    let tail_dst = full_blocks * 8;
    let tail_src = tail_dst * 3;
    for i in 0..remainder {
        let s = tail_src + i * 3;
        r_plane[tail_dst + i] = rgb[s] as f32 * scale[0] + bias[0];
        g_plane[tail_dst + i] = rgb[s + 1] as f32 * scale[1] + bias[1];
        b_plane[tail_dst + i] = rgb[s + 2] as f32 * scale[2] + bias[2];
    }
}

#[inline(always)]
fn deinterleave_contiguous_by_table(
    rgb: &[u8],
    r_plane: &mut [f32],
    g_plane: &mut [f32],
    b_plane: &mut [f32],
    table: &[[f32; 256]; 3],
) {
    let [red, green, blue] = table;
    let (pixels, _) = rgb.as_chunks::<3>();
    for (((pixel, r), g), b) in pixels.iter().zip(r_plane).zip(g_plane).zip(b_plane) {
        *r = red[usize::from(pixel[0])];
        *g = green[usize::from(pixel[1])];
        *b = blue[usize::from(pixel[2])];
    }
}

pub(crate) fn extend_planes_by_table(out: &mut Vec<f32>, rgb: &[u8], table: &[[f32; 256]; 3]) {
    let [red, green, blue] = table;
    let (pixels, _) = rgb.as_chunks::<3>();
    out.extend(pixels.iter().map(|pixel| red[usize::from(pixel[0])]));
    out.extend(pixels.iter().map(|pixel| green[usize::from(pixel[1])]));
    out.extend(pixels.iter().map(|pixel| blue[usize::from(pixel[2])]));
}

/// The unfilled take is safe only where `raw` holds exactly the pixels, so the kernels write every
/// float.
fn planar_storage(raw: &[u8], pixels: usize) -> Vec<f32> {
    if raw.len() == 3 * pixels {
        scratch::take_f32_for_whole_write(3 * pixels)
    } else {
        scratch::take_f32(3 * pixels)
    }
}

fn build_planar_tensor(
    raw: &[u8],
    w: usize,
    h: usize,
    scale: [f32; 3],
    bias: [f32; 3],
) -> Array3<f32> {
    let pixels = h * w;
    let mut data = planar_storage(raw, pixels);
    let (r_plane, rest) = data.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);

    deinterleave_rgb_to_planes(raw, r_plane, g_plane, b_plane, scale, bias);

    #[expect(
        clippy::expect_used,
        reason = "data has exactly 3*h*w elements by construction"
    )]
    Array3::from_shape_vec((3, h, w), data).expect("shape matches pre-allocated buffer")
}

fn build_planar_tensor_by_table(
    raw: &[u8],
    w: usize,
    h: usize,
    table: &[[f32; 256]; 3],
) -> Array3<f32> {
    let pixels = h * w;
    let mut data = planar_storage(raw, pixels);
    let (r_plane, rest) = data.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);

    deinterleave_rgb_to_planes_by_table(raw, r_plane, g_plane, b_plane, table);

    #[expect(
        clippy::expect_used,
        reason = "data has exactly 3*h*w elements by construction"
    )]
    Array3::from_shape_vec((3, h, w), data).expect("shape matches pre-allocated buffer")
}

/// Paints interleaved RGB bytes onto the top-left of `planes`, the canvas's R, G and B planes back
/// to back, mapping each byte to `byte * scale[c] + bias[c]` and filling the rest with `bias[c]`.
pub fn paint_rgb_onto_planes(
    rgb: &[u8],
    image_size: (usize, usize),
    canvas_size: (usize, usize),
    scale: [f32; 3],
    bias: [f32; 3],
    planes: &mut [f32],
) {
    paint_onto_planes(
        rgb,
        image_size,
        canvas_size,
        bias,
        planes,
        |row, r, g, b| {
            deinterleave_rgb_to_planes(row, r, g, b, scale, bias);
        },
    );
}

/// [`paint_rgb_onto_planes`] through a per-channel table instead of a scale and a bias: every
/// painted byte maps to `table[c][byte]`, and the margin holds the mapped black, `table[c][0]`.
pub fn paint_rgb_onto_planes_by_table(
    rgb: &[u8],
    image_size: (usize, usize),
    canvas_size: (usize, usize),
    table: &[[f32; 256]; 3],
    planes: &mut [f32],
) {
    let black = std::array::from_fn(|c| table[c][0]);
    paint_onto_planes(
        rgb,
        image_size,
        canvas_size,
        black,
        planes,
        |row, r, g, b| {
            deinterleave_rgb_to_planes_by_table(row, r, g, b, table);
        },
    );
}

fn paint_onto_planes(
    rgb: &[u8],
    (image_w, image_h): (usize, usize),
    (canvas_w, canvas_h): (usize, usize),
    black: [f32; 3],
    planes: &mut [f32],
    deinterleave: impl Fn(&[u8], &mut [f32], &mut [f32], &mut [f32]),
) {
    let canvas_pixels = canvas_w * canvas_h;
    debug_assert_eq!(planes.len(), 3 * canvas_pixels);
    debug_assert!(rgb.len() >= image_w * image_h * 3);
    let (r_plane, rest) = planes.split_at_mut(canvas_pixels);
    let (g_plane, b_plane) = rest.split_at_mut(canvas_pixels);

    r_plane.fill(black[0]);
    g_plane.fill(black[1]);
    b_plane.fill(black[2]);

    let painted_w = image_w.min(canvas_w);
    let painted_h = image_h.min(canvas_h);
    for y in 0..painted_h {
        let src_row = &rgb[y * image_w * 3..(y * image_w + painted_w) * 3];
        let dst = y * canvas_w;
        deinterleave(
            src_row,
            &mut r_plane[dst..dst + painted_w],
            &mut g_plane[dst..dst + painted_w],
            &mut b_plane[dst..dst + painted_w],
        );
    }
}

/// Converts an image to an RGB tensor of shape `(3, H, W)` with values scaled to `0..=1`.
pub fn to_tensor(image: &DynamicImage) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    let s = 1.0 / 255.0;
    build_planar_tensor(&raw, w, h, [s, s, s], [0.0, 0.0, 0.0])
}

pub(crate) fn to_tensor_by_table(image: &DynamicImage, table: &[[f32; 256]; 3]) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor_by_table(&raw, w, h, table)
}

pub(crate) fn to_tensor_by_table_under_white_rows(
    image: &DynamicImage,
    table: &[[f32; 256]; 3],
    white: [f32; 3],
    white_above: usize,
    white_below: usize,
) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    debug_assert!(
        white_above + white_below <= h,
        "{white_above} + {white_below} white rows past an image {h} rows high"
    );
    let pixels = h * w;
    let (top, bottom) = (white_above * w, (h - white_below) * w);
    debug_assert!(
        raw[..top * 3].iter().chain(&raw[bottom * 3..]).all(|&byte| byte == 255),
        "a row of the {white_above} above or {white_below} below is not white: its fill differs from the table"
    );
    let mut data = planar_storage(&raw, pixels);
    for (plane, white) in data.chunks_exact_mut(pixels).zip(white) {
        plane[..top].fill(white);
        plane[bottom..].fill(white);
    }
    let (r_plane, rest) = data.split_at_mut(pixels);
    let (g_plane, b_plane) = rest.split_at_mut(pixels);
    // Copied on purpose: a third caller of `deinterleave_rgb_to_planes_by_table` keeps the compiler
    // from inlining it into the whole-image table walks.
    deinterleave_banded(
        &raw[top * 3..bottom * 3],
        &mut r_plane[top..bottom],
        &mut g_plane[top..bottom],
        &mut b_plane[top..bottom],
        move |rgb, r, g, b| deinterleave_contiguous_by_table(rgb, r, g, b, table),
    );

    #[expect(
        clippy::expect_used,
        reason = "data has exactly 3*h*w elements by construction"
    )]
    Array3::from_shape_vec((3, h, w), data).expect("shape matches pre-allocated buffer")
}

#[cfg(test)]
pub fn to_tensor_no_norm(image: &DynamicImage) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor(&raw, w, h, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
}

/// Normalize tensor per channel: (x - mean) / std.
pub fn normalize(tensor: &mut Array3<f32>, mean: &[f64; 3], std: &[f64; 3]) {
    let [h, w] = [tensor.shape()[1], tensor.shape()[2]];
    let pixels = h * w;

    if let Some(flat) = tensor.as_slice_mut() {
        for c in 0..3 {
            let mean_c = mean[c] as f32;
            let inv_std_c = 1.0 / std[c] as f32;
            let plane = &mut flat[c * pixels..(c + 1) * pixels];
            for v in plane.iter_mut() {
                *v = (*v - mean_c) * inv_std_c;
            }
        }
    } else {
        for c in 0..3 {
            let mean_c = mean[c] as f32;
            let std_c = std[c] as f32;
            tensor
                .slice_mut(s![c, .., ..])
                .mapv_inplace(|v| (v - mean_c) / std_c);
        }
    }
}

/// A multiply-add by `1 / (255 * std)` differs in the last bit from the reference's
/// subtract-then-divide, which can move the value across a bf16 rounding tie.
pub fn to_tensor_and_normalize(
    image: &DynamicImage,
    mean: &[f64; 3],
    std: &[f64; 3],
) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor_by_table(&raw, w, h, &to_tensor_and_normalize_table(mean, std))
}

pub(crate) fn to_tensor_and_normalize_table(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|c| {
        let (offset, divisor) = (mean[c] as f32 * 255.0, std[c] as f32 * 255.0);
        std::array::from_fn(|byte| (byte as f32 - offset) / divisor)
    })
}

pub(crate) fn to_tensor_then_normalize_table(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|c| {
        let (mean, std) = (mean[c] as f32, std[c] as f32);
        std::array::from_fn(|byte| (byte as f32 / 255.0 - mean) / std)
    })
}

pub(crate) const RGB_PIXEL_BYTES: u64 = 3;

pub(crate) const TENSOR_PIXEL_BYTES: u64 = 3 * size_of::<f32>() as u64;

pub(crate) fn buffer_over_decoder_limit(
    width: u64,
    height: u64,
    pixel_bytes: u64,
) -> Option<(u64, u64)> {
    let bytes = width.saturating_mul(height).saturating_mul(pixel_bytes);
    image::Limits::default()
        .max_alloc
        .filter(|limit| *limit < bytes)
        .map(|limit| (bytes, limit))
}

/// Matches Python's `round()` (half to even), unlike `f64::round()` which rounds half away from
/// zero.
#[inline]
pub(crate) fn round_half_to_even(x: f64) -> f64 {
    let rounded = x.round();
    if (x - x.floor() - 0.5).abs() < 1e-9 {
        // Halfway between two integers: take the even one.
        if rounded as i64 % 2 != 0 {
            return rounded - 1.0;
        }
    }
    rounded
}

fn to_fir_algorithm(filter: FilterType) -> ResizeAlg {
    use fast_image_resize::FilterType as FirFilter;
    match filter {
        FilterType::Nearest => ResizeAlg::Nearest,
        FilterType::Triangle => ResizeAlg::Convolution(FirFilter::Bilinear),
        FilterType::CatmullRom => ResizeAlg::Convolution(FirFilter::CatmullRom),
        FilterType::Gaussian => ResizeAlg::Convolution(FirFilter::Gaussian),
        FilterType::Lanczos3 => ResizeAlg::Convolution(FirFilter::Lanczos3),
    }
}

/// A plain allocation, never a zeroed one: allocators serve large zeroed blocks by page faults,
/// which cost more than the kernel's own pass.
#[expect(
    clippy::slow_vector_initialization,
    reason = "the zero-filled `vec!` is the calloc this helper exists to avoid; see its doc comment"
)]
pub(crate) fn plain_buffer(len: usize) -> Vec<u8> {
    let mut buffer = Vec::with_capacity(len);
    buffer.resize(len, 0);
    buffer
}

#[derive(Clone, Copy)]
enum Buffers {
    Fresh,
    Pooled,
}

impl Buffers {
    fn output(self, len: usize) -> Vec<u8> {
        match self {
            Self::Fresh => plain_buffer(len),
            Self::Pooled => buffer_pool::take_kept(len),
        }
    }

    fn band(self, bound: impl FnOnce() -> usize) -> Vec<u8> {
        match self {
            Self::Fresh => Vec::new(),
            Self::Pooled => buffer_pool::try_take_kept_at_least(bound()).unwrap_or_default(),
        }
    }

    fn release(self, band: Vec<u8>) {
        if matches!(self, Self::Pooled) {
            buffer_pool::recycle(band);
        }
    }
}

fn try_reserve_or_refuse<T>(v: &mut Vec<T>, n: usize, refused: Option<&AtomicBool>) -> bool {
    refused.is_none_or(|r| {
        v.try_reserve_exact(n)
            .map_err(|_| r.store(true, Ordering::Relaxed))
            .is_ok()
    })
}

fn zeroed_i32(len: usize, refused: Option<&AtomicBool>) -> Option<Vec<i32>> {
    if refused.is_none() {
        return Some(vec![0_i32; len]);
    }
    let mut v = Vec::new();
    try_reserve_or_refuse(&mut v, len, refused).then(|| {
        v.resize(len, 0);
        v
    })
}

fn plain_f32(len: usize) -> Vec<f32> {
    let mut buffer = Vec::with_capacity(len);
    buffer.resize(len, 0.0);
    buffer
}

fn fir_destination(width: u32, height: u32, pixel_type: PixelType) -> FirImage<'static> {
    let len = width as usize * height as usize * pixel_type.size();
    FirImage::from_vec_u8(width, height, plain_buffer(len), pixel_type)
        .unwrap_or_else(|_| FirImage::new(width, height, pixel_type))
}

thread_local! {
    static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

const RESIZER_KEEPS: usize = 32 << 20;

fn on_resizer<T>(resize: impl FnOnce(&mut Resizer) -> T) -> T {
    RESIZER.with(|cell| {
        let mut resizer = cell.borrow_mut();
        let out = resize(&mut resizer);
        if resizer.size_of_internal_buffers() > RESIZER_KEEPS {
            resizer.reset_internal_buffers();
        }
        out
    })
}

/// Alpha-carrying input is premultiplied and un-multiplied (`fast_image_resize` defaults
/// `mul_div_alpha` to `true`), as `PIL.Image.resize` does for `RGBA`.
pub fn resize(image: &DynamicImage, width: u32, height: u32, filter: FilterType) -> DynamicImage {
    let pixel_type = match image.pixel_type() {
        Some(pt) => pt,
        None => return image.resize_exact(width, height, filter),
    };
    let mut dst = fir_destination(width, height, pixel_type);
    let options = ResizeOptions::new().resize_alg(to_fir_algorithm(filter));
    let ok = on_resizer(|r| r.resize(image, &mut dst, &options).is_ok());
    if !ok {
        return image.resize_exact(width, height, filter);
    }
    fir_image_to_dynamic(dst, width, height, image, filter)
}

// Match image 0.25's f32 Catmull-Rom weights, normalization, and sample order.
fn catmull_rom_weights(input: u32, output: u32) -> Vec<(usize, Vec<f32>)> {
    let ratio = input as f32 / output as f32;
    let scale = ratio.max(1.0);
    (0..output)
        .map(|i| {
            let center = (i as f32 + 0.5) * ratio;
            let left = ((center - 2.0 * scale).floor() as i64).clamp(0, input as i64 - 1) as usize;
            let right = ((center + 2.0 * scale).ceil() as i64).clamp(left as i64 + 1, input as i64)
                as usize;
            let mut weights: Vec<_> = (left..right)
                .map(|j| {
                    let a = ((j as f32 - (center - 0.5)) / scale).abs();
                    (if a < 1.0 {
                        9.0 * a.powi(3) - 15.0 * a.powi(2) + 6.0
                    } else if a < 2.0 {
                        -3.0 * a.powi(3) + 15.0 * a.powi(2) - 24.0 * a + 12.0
                    } else {
                        0.0
                    }) / 6.0
                })
                .collect();
            let sum: f32 = weights.iter().sum();
            for w in &mut weights {
                *w /= sum;
            }
            (left, weights)
        })
        .collect()
}

/// Run on the caller: lazy decode holds an ImageFrame initialization cell, and pool workers may
/// already be waiting for that cell.
pub(crate) fn resize_catmull_rom_rgb(src: &RgbImage, width: u32, height: u32) -> RgbImage {
    if src.width() == 0 || src.height() == 0 || width == 0 || height == 0 {
        return image::imageops::resize(src, width, height, FilterType::CatmullRom);
    }
    let xs = catmull_rom_weights(src.width(), width);
    let ys = catmull_rom_weights(src.height(), height);
    let src_stride = src.width() as usize * 3;
    let dst_stride = width as usize * 3;
    let Some(mut dst) =
        RgbImage::from_raw(width, height, plain_buffer(dst_stride * height as usize))
    else {
        return image::imageops::resize(src, width, height, FilterType::CatmullRom);
    };
    if dst.set_color_space(src.color_space()).is_err() {
        return image::imageops::resize(src, width, height, FilterType::CatmullRom);
    }
    let mut row = vec![0.0f32; src_stride];
    for (index, dst_row) in dst.as_mut().chunks_mut(dst_stride).enumerate() {
        row.fill(0.0);
        let (top, weights) = &ys[index];
        for (dy, w) in weights.iter().enumerate() {
            let start = (top + dy) * src_stride;
            for (out, &value) in row.iter_mut().zip(&src.as_raw()[start..start + src_stride]) {
                *out += value as f32 * w;
            }
        }
        for (pixel, (left, weights)) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(&xs) {
            let mut sums = [0.0f32; 3];
            for (dx, w) in weights.iter().enumerate() {
                for c in 0..3 {
                    sums[c] += row[(left + dx) * 3 + c] * w;
                }
            }
            for c in 0..3 {
                pixel[c] = sums[c].clamp(0.0, 255.0).round() as u8;
            }
        }
    }
    dst
}

pub(crate) fn resize_rgb_bytes(
    data: &[u8],
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
    filter: FilterType,
) -> Result<RgbImage> {
    let src = FirImageRef::new(width, height, data, PixelType::U8x3)
        .map_err(|e| TransformError::ShapeError(format!("invalid RGB source image: {e}")))?;
    let mut dst = fir_destination(target_width, target_height, PixelType::U8x3);
    let options = ResizeOptions::new().resize_alg(to_fir_algorithm(filter));
    on_resizer(|r| r.resize(&src, &mut dst, &options))
        .map_err(|e| TransformError::ShapeError(format!("RGB resize failed: {e}")))?;

    RgbImage::from_raw(target_width, target_height, dst.into_vec()).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build resized RGB image for {target_width}x{target_height}"
        ))
    })
}

fn fir_image_to_dynamic(
    img: FirImage<'_>,
    width: u32,
    height: u32,
    source: &DynamicImage,
    filter: FilterType,
) -> DynamicImage {
    let buf = img.into_vec();
    match source {
        DynamicImage::ImageRgb8(_) => {
            RgbImage::from_raw(width, height, buf).map(DynamicImage::ImageRgb8)
        }
        DynamicImage::ImageRgba8(_) => {
            image::RgbaImage::from_raw(width, height, buf).map(DynamicImage::ImageRgba8)
        }
        DynamicImage::ImageLuma8(_) => {
            image::GrayImage::from_raw(width, height, buf).map(DynamicImage::ImageLuma8)
        }
        _ => None,
    }
    .unwrap_or_else(|| source.resize_exact(width, height, filter))
}

// Pillow-exact bicubic: `fast_image_resize` is the same filter family but diverges bit-wise on
// non-integer ratios, which the vision encoder amplifies.
const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;
const PIL_BICUBIC_SUPPORT: f64 = 2.0;
const PIL_LANCZOS_SUPPORT: f64 = 3.0;
const PIL_BILINEAR_SUPPORT: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PilResizeFilter {
    Bicubic,
    Lanczos,
    Bilinear,
}

impl PilResizeFilter {
    fn support(self) -> f64 {
        match self {
            Self::Bicubic => PIL_BICUBIC_SUPPORT,
            Self::Lanczos => PIL_LANCZOS_SUPPORT,
            Self::Bilinear => PIL_BILINEAR_SUPPORT,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Bicubic => pil_cubic(x),
            Self::Lanczos => pil_lanczos(x),
            Self::Bilinear => pil_bilinear(x),
        }
    }
}

#[inline]
fn pil_cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

#[inline]
fn pil_sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * PI;
        x.sin() / x
    }
}

#[inline]
fn pil_lanczos(x: f64) -> f64 {
    let x = x.abs();
    if x < PIL_LANCZOS_SUPPORT {
        pil_sinc(x) * pil_sinc(x / PIL_LANCZOS_SUPPORT)
    } else {
        0.0
    }
}

#[inline]
fn pil_bilinear(x: f64) -> f64 {
    let x = x.abs();
    if x < PIL_BILINEAR_SUPPORT {
        1.0 - x
    } else {
        0.0
    }
}

fn pil_normalized_weights(
    in_size: usize,
    out_size: usize,
    filter: PilResizeFilter,
) -> (Vec<(usize, usize)>, Vec<f64>, Vec<usize>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale >= 1.0 { scale } else { 1.0 };
    let support = filter.support() * filterscale;
    let inv = 1.0 / filterscale;

    let reach = ((2.0 * support).ceil() as usize)
        .saturating_add(1)
        .min(in_size);
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = Vec::with_capacity(out_size.saturating_mul(reach));
    let mut starts = Vec::with_capacity(out_size + 1);
    starts.push(0);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let xmin = xmin as usize;
        let xmax = (xmax as usize).saturating_sub(xmin);

        let start = weights.len();
        let mut tot = 0.0;
        for x in 0..xmax {
            let v = filter.weight(((x + xmin) as f64 - center + 0.5) * inv);
            weights.push(v);
            tot += v;
        }
        if tot != 0.0 {
            for wx in &mut weights[start..] {
                *wx /= tot;
            }
        }
        bounds.push((xmin, xmax));
        starts.push(weights.len());
    }
    (bounds, weights, starts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelQuantization {
    Pillow,
    /// PyTorch's `uint8` resampler: 16-bit taps at the finest scale that keeps the largest weight
    /// below 2^15.
    TorchUint8,
}

/// Sums fit 32 bits: a pixel is below 2^8 and one output's Σ|tap| is at most twice the scale, so
/// `half + Σ pixel · tap` stays below 2^31.
pub(super) struct FixedKernel {
    pub(super) bounds: Vec<(usize, usize)>,
    pub(super) taps: KernelTaps,
    pub(super) precision: u32,
}

pub(super) struct KernelTaps {
    values: Vec<i32>,
    starts: Vec<usize>,
}

impl KernelTaps {
    pub(super) fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub(super) fn iter(&self) -> TapRows<'_> {
        self.rows(0..self.len())
    }

    pub(super) fn rows(&self, outputs: Range<usize>) -> TapRows<'_> {
        let starts = &self.starts[outputs.start..=outputs.end];
        TapRows {
            values: &self.values[starts[0]..starts[starts.len() - 1]],
            starts,
        }
    }

    fn keep(&mut self, outputs: Range<usize>) {
        let (first, end) = (self.starts[outputs.start], self.starts[outputs.end]);
        self.values.truncate(end);
        self.values.drain(..first);
        self.starts.truncate(outputs.end + 1);
        self.starts.drain(..outputs.start);
        for start in &mut self.starts {
            *start -= first;
        }
    }
}

impl std::ops::Index<usize> for KernelTaps {
    type Output = [i32];

    fn index(&self, output: usize) -> &[i32] {
        &self.values[self.starts[output]..self.starts[output + 1]]
    }
}

impl<'a> IntoIterator for &'a KernelTaps {
    type Item = &'a [i32];
    type IntoIter = TapRows<'a>;

    fn into_iter(self) -> TapRows<'a> {
        self.iter()
    }
}

#[cfg(test)]
impl From<Vec<Vec<i32>>> for KernelTaps {
    fn from(rows: Vec<Vec<i32>>) -> Self {
        let mut starts = vec![0];
        starts.extend(rows.iter().scan(0, |end, taps| {
            *end += taps.len();
            Some(*end)
        }));
        Self {
            values: rows.concat(),
            starts,
        }
    }
}

#[derive(Clone)]
pub(super) struct TapRows<'a> {
    values: &'a [i32],
    starts: &'a [usize],
}

impl<'a> Iterator for TapRows<'a> {
    type Item = &'a [i32];

    fn next(&mut self) -> Option<&'a [i32]> {
        let &[start, end, ..] = self.starts else {
            return None;
        };
        let (taps, rest) = self.values.split_at(end - start);
        self.values = rest;
        self.starts = &self.starts[1..];
        Some(taps)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.starts.len().saturating_sub(1);
        (len, Some(len))
    }
}

impl ExactSizeIterator for TapRows<'_> {}

impl FixedKernel {
    pub(super) fn new(
        in_size: usize,
        out_size: usize,
        filter: PilResizeFilter,
        quantization: KernelQuantization,
    ) -> Self {
        let (bounds, weights, starts) = pil_normalized_weights(in_size, out_size, filter);
        let precision = match quantization {
            KernelQuantization::Pillow => PIL_PRECISION_BITS,
            KernelQuantization::TorchUint8 => {
                let max_weight = weights.iter().fold(0.0_f64, |max, &weight| max.max(weight));
                let mut precision = 0;
                while precision < PIL_PRECISION_BITS {
                    let next = (0.5 + max_weight * f64::from(1_u32 << (precision + 1))) as i64;
                    if next >= 1 << 15 {
                        break;
                    }
                    precision += 1;
                }
                precision
            }
        };
        let coeff_scale = f64::from(1_u32 << precision);
        // Round half away from zero into fixed point (Pillow and PyTorch alike).
        let values = weights
            .iter()
            .map(|&c| {
                if c < 0.0 {
                    (-0.5 + c * coeff_scale) as i32
                } else {
                    (0.5 + c * coeff_scale) as i32
                }
            })
            .collect();
        Self {
            bounds,
            taps: KernelTaps { values, starts },
            precision,
        }
    }

    fn window(mut self, window: Range<usize>) -> Self {
        self.bounds.truncate(window.end);
        self.bounds.drain(..window.start);
        self.taps.keep(window);
        self
    }

    fn heap_bytes(&self) -> usize {
        let taps = &self.taps;
        capacity_bytes(&self.bounds) + capacity_bytes(&taps.values) + capacity_bytes(&taps.starts)
    }

    #[inline]
    fn half(&self) -> i32 {
        1_i32 << (self.precision - 1)
    }

    #[inline]
    fn clip8(&self, sum: i32) -> u8 {
        (sum >> self.precision).clamp(0, 255) as u8
    }
}

#[cfg(test)]
pub(super) fn per_sample_reference_channels<const C: usize>(
    data: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    filter: PilResizeFilter,
    quantization: KernelQuantization,
) -> Vec<u8> {
    fn clip(kernel: &FixedKernel, v: i64) -> u8 {
        (v >> kernel.precision).clamp(0, 255) as u8
    }
    let mut mid = data.to_vec();
    if in_w != out_w {
        let k = FixedKernel::new(in_w, out_w, filter, quantization);
        let half = 1_i64 << (k.precision - 1);
        let mut out = vec![0u8; in_h * out_w * C];
        for y in 0..in_h {
            for xx in 0..out_w {
                let (x0, n) = k.bounds[xx];
                for c in 0..C {
                    let mut s = half;
                    for x in 0..n {
                        s +=
                            i64::from(data[(y * in_w + x0 + x) * C + c]) * i64::from(k.taps[xx][x]);
                    }
                    out[(y * out_w + xx) * C + c] = clip(&k, s);
                }
            }
        }
        mid = out;
    }
    if in_h == out_h {
        return mid;
    }
    let k = FixedKernel::new(in_h, out_h, filter, quantization);
    let half = 1_i64 << (k.precision - 1);
    let mut out = vec![0u8; out_h * out_w * C];
    for yy in 0..out_h {
        let (y0, n) = k.bounds[yy];
        for x in 0..out_w * C {
            let mut s = half;
            for y in 0..n {
                s += i64::from(mid[(y0 + y) * out_w * C + x]) * i64::from(k.taps[yy][y]);
            }
            out[yy * out_w * C + x] = clip(&k, s);
        }
    }
    out
}

pub(crate) fn par_threads(out_bytes: usize, out_rows: usize) -> usize {
    task_count(out_bytes, out_rows, 32)
}

fn pil_h_band<const C: usize>(
    src: &[u8],
    kernel: &FixedKernel,
    in_w: usize,
    out_w: usize,
    y0: usize,
    band: &mut [u8],
) {
    let row_in = in_w * C;
    for (i, out_row) in band.chunks_exact_mut(out_w * C).enumerate() {
        let row = &src[(y0 + i) * row_in..(y0 + i + 1) * row_in];
        pil_h_outputs::<C>(row, kernel, 0, out_row);
    }
}

fn pil_h_outputs<const C: usize>(row: &[u8], kernel: &FixedKernel, first: usize, out: &mut [u8]) {
    let half = kernel.half();
    for ((out, &(x0, n)), taps) in out
        .as_chunks_mut::<C>()
        .0
        .iter_mut()
        .zip(&kernel.bounds[first..])
        .zip(kernel.taps.rows(first..kernel.taps.len()))
    {
        let mut sums = [half; C];
        for (pixel, &tap) in row[x0 * C..(x0 + n) * C]
            .as_chunks::<C>()
            .0
            .iter()
            .zip(taps)
        {
            for (sum, &value) in sums.iter_mut().zip(pixel) {
                *sum += i32::from(value) * tap;
            }
        }
        *out = sums.map(|sum| kernel.clip8(sum));
    }
}

enum WidthPass {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2(SplitTaps),
    #[cfg(target_arch = "x86_64")]
    Avx512(Avx512Taps),
}

#[cfg(target_arch = "x86_64")]
enum Avx512Taps {
    Groups(GroupTaps),
    Long(LongTaps),
}

#[cfg(target_arch = "x86_64")]
impl Avx512Taps {
    fn new<const C: usize>(kernel: &FixedKernel) -> Self {
        match GroupTaps::new::<C>(kernel) {
            Some(groups) if groups.outputs > LongTaps::GROUP_FLOOR => Self::Groups(groups),
            _ => Self::Long(LongTaps::new::<C>(kernel)),
        }
    }
}

#[derive(Default)]
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(dead_code, reason = "the portable width kernel keeps no scratch")
)]
struct BandScratch {
    bytes: Vec<u8>,
    fallible: bool,
    refused: bool,
}

#[cfg(target_arch = "x86_64")]
impl BandScratch {
    fn try_prepare(&mut self, refused: Option<&AtomicBool>, len: usize) -> bool {
        self.fallible = refused.is_some();
        try_reserve_or_refuse(&mut self.bytes, len, refused)
    }

    fn flush_refused(&self, refused: Option<&AtomicBool>) -> bool {
        if let (true, Some(r)) = (self.refused, refused) {
            r.store(true, Ordering::Relaxed);
        }
        self.refused
    }

    /// `len` bytes, zeroed when the length is new to this scratch; returns `None` on fallible OOM.
    fn bytes(&mut self, len: usize) -> Option<&mut [u8]> {
        if self.bytes.len() != len {
            self.bytes.clear();
            if self.fallible && self.bytes.try_reserve_exact(len).is_err() {
                self.refused = true;
                return None;
            }
            self.bytes.resize(len, 0);
        }
        Some(&mut self.bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WidthArm {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl WidthArm {
    #[cfg(target_arch = "x86_64")]
    fn here() -> Self {
        if avx512::detected() {
            Self::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2") {
            Self::Avx2
        } else {
            Self::Portable
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn here() -> Self {
        Self::Portable
    }
}

impl WidthPass {
    fn new<const C: usize>(
        #[cfg_attr(not(target_arch = "x86_64"), expect(unused_variables))] kernel: &FixedKernel,
    ) -> Self {
        match WidthArm::here() {
            WidthArm::Portable => Self::Portable,
            #[cfg(target_arch = "x86_64")]
            WidthArm::Avx2 => Self::Avx2(SplitTaps::of_width::<C>(kernel)),
            #[cfg(target_arch = "x86_64")]
            WidthArm::Avx512 => Self::Avx512(Avx512Taps::new::<C>(kernel)),
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn scratch_need<const C: usize>(&self, in_w: usize) -> usize {
        let row_in = in_w.saturating_mul(C);
        match self {
            Self::Portable => 0,
            Self::Avx2(_) => 4_usize.saturating_mul(row_in.saturating_add(64).max(in_w * 2 + 32)),
            Self::Avx512(Avx512Taps::Groups(g)) => g.scratch_len(row_in),
            Self::Avx512(Avx512Taps::Long(l)) => l.scratch_len(row_in),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Portable => 0,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(split) => {
                let words = [&split.hi, &split.lo, &split.wide].map(capacity_bytes);
                words.into_iter().sum::<usize>() + capacity_bytes(&split.fours)
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512(Avx512Taps::Groups(groups)) => {
                capacity_bytes(&groups.table) + capacity_bytes(&groups.steps)
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512(Avx512Taps::Long(long)) => capacity_bytes(&long.table),
        }
    }

    fn runs_avx2_rows() -> bool {
        match WidthArm::here() {
            #[cfg(target_arch = "x86_64")]
            WidthArm::Avx2 => true,
            _ => false,
        }
    }

    #[cfg_attr(
        target_arch = "x86_64",
        expect(
            unsafe_code,
            reason = "the target-feature function runs only after this function detected its features"
        )
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn rows<const C: usize>(
        &self,
        src: &[u8],
        kernel: &FixedKernel,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        #[cfg_attr(
            not(target_arch = "x86_64"),
            expect(
                unused_variables,
                reason = "the portable width kernel keeps no scratch"
            )
        )]
        scratch: &mut BandScratch,
    ) {
        match self {
            Self::Portable => pil_h_band::<C>(src, kernel, in_w, out_w, y0, band),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2(split) => {
                if !std::arch::is_x86_feature_detected!("avx2") {
                    return pil_h_band::<C>(src, kernel, in_w, out_w, y0, band);
                }
                // SAFETY: `is_x86_feature_detected!("avx2")` answered true just above, the only
                // requirement of a `target_feature(enable = "avx2")` function.
                unsafe { avx2::h_band::<C>(src, kernel, split, in_w, out_w, y0, band, scratch) }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512(taps) => {
                if !avx512::detected() {
                    return pil_h_band::<C>(src, kernel, in_w, out_w, y0, band);
                }
                // SAFETY: `avx512::detected()` answered true just above: the processor reports
                // every feature the `target_feature` function enables, its only requirement.
                unsafe { avx512::h_band::<C>(src, kernel, taps, in_w, out_w, y0, band, scratch) }
            }
        }
    }
}

/// A tap is split as `hi = (t + 2^10) >> 11` and `lo = t - (hi << 11)`; the rounded split keeps
/// both halves and partial sums inside their lanes.
#[cfg(any(target_arch = "x86_64", test))]
const SPLIT_LOW_BITS: u32 = 11;

#[cfg(any(target_arch = "x86_64", test))]
fn split_tap(tap: i32) -> (i16, i16) {
    let hi = (tap + (1 << (SPLIT_LOW_BITS - 1))) >> SPLIT_LOW_BITS;
    debug_assert!(i16::try_from(hi).is_ok(), "tap {tap} exceeds the split");
    (hi as i16, (tap - (hi << SPLIT_LOW_BITS)) as i16)
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct SplitTaps {
    hi: Vec<i32>,
    lo: Vec<i32>,
    wide: Vec<i32>,
    fours: Vec<FourStarts>,
    pairs: usize,
    whole: bool,
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FourStarts {
    base: u32,
    steps: [u8; 3],
}

#[cfg(target_arch = "x86_64")]
const NEAR_STEPS: usize = u8::MAX as usize;

#[cfg(target_arch = "x86_64")]
const SPLIT_FOURS_MAX_GROUPS: usize = 6;

#[cfg(target_arch = "x86_64")]
fn four_starts<const C: usize>(bounds: &[(usize, usize)]) -> Vec<FourStarts> {
    let fours = bounds.as_chunks::<4>().0;
    let mut starts = Vec::with_capacity(fours.len());
    for four in fours {
        let Some(start) = four_start::<C>(four) else {
            return Vec::new();
        };
        starts.push(start);
    }
    starts
}

#[cfg(target_arch = "x86_64")]
fn four_start<const C: usize>(
    &[(first, _), rest @ ..]: &[(usize, usize); 4],
) -> Option<FourStarts> {
    let mut steps = [0_u8; 3];
    for (step, (x0, _)) in steps.iter_mut().zip(rest) {
        *step = u8::try_from(x0.checked_sub(first)? * C).ok()?;
    }
    Some(FourStarts {
        base: u32::try_from(first * C).ok()?,
        steps,
    })
}

#[cfg(target_arch = "x86_64")]
impl SplitTaps {
    fn of_width<const C: usize>(kernel: &FixedKernel) -> Self {
        let whole_step = if C == 1 { 16 } else { 4 };
        let n = kernel.bounds.len();
        let mut split = Self::build(kernel, 0, n, 4, whole_step, C != 1, None);
        if split.whole && C != 1 {
            let pairs = split.pairs;
            let mut wide = Vec::with_capacity(kernel.bounds.len().div_ceil(2) * pairs * 8);
            wide.extend(split.lo.chunks(2 * pairs).flat_map(|two| {
                let (even, odd) = two.split_at(pairs);
                even.iter().enumerate().flat_map(move |(pair, &a)| {
                    let b = odd.get(pair).copied().unwrap_or(0);
                    [a, a, a, a, b, b, b, b]
                })
            }));
            split.wide = wide;
        }
        if (C == 1 && split.whole && split.pairs / 8 <= 4)
            || (C != 1 && split.pairs / 2 <= SPLIT_FOURS_MAX_GROUPS)
        {
            split.fours = four_starts::<C>(&kernel.bounds);
        }
        split
    }

    #[cfg(test)]
    fn new(
        kernel: &FixedKernel,
        first: usize,
        count: usize,
        step: usize,
        whole_step: usize,
    ) -> Self {
        Self::build(kernel, first, count, step, whole_step, false, None)
    }

    fn build(
        kernel: &FixedKernel,
        first: usize,
        count: usize,
        step: usize,
        whole_step: usize,
        interleave: bool,
        refused: Option<&AtomicBool>,
    ) -> Self {
        let outputs = kernel.taps.rows(first..first + count);
        let longest = outputs.clone().map(<[i32]>::len).max().unwrap_or(0);
        let whole = outputs
            .clone()
            .flatten()
            .all(|&tap| i16::try_from(tap).is_ok());
        if whole {
            let pairs = longest.max(1).next_multiple_of(whole_step) / 2;
            let Some(mut lo) = zeroed_i32(count * pairs, refused) else {
                return Self::default();
            };
            for (lo, taps) in lo.chunks_exact_mut(pairs).zip(outputs) {
                for (lo, pair) in lo.iter_mut().zip(taps.chunks(2)) {
                    *lo = lane_pair(pair[0] as i16, pair.get(1).map_or(0, |&tap| tap as i16));
                }
            }
            return Self {
                hi: Vec::new(),
                lo,
                wide: Vec::new(),
                fours: Vec::new(),
                pairs,
                whole,
            };
        }
        let pairs = longest.max(1).next_multiple_of(step) / 2;
        if interleave {
            let Some(mut lo) = zeroed_i32(count * 2 * pairs, refused) else {
                return Self::default();
            };
            for (dst, taps) in lo.chunks_exact_mut(2 * pairs).zip(outputs) {
                for (slot, pair) in dst.as_chunks_mut::<2>().0.iter_mut().zip(taps.chunks(2)) {
                    let (hi0, lo0) = split_tap(pair[0]);
                    let (hi1, lo1) = pair.get(1).map_or((0, 0), |&tap| split_tap(tap));
                    slot[0] = lane_pair(hi0, hi1);
                    slot[1] = lane_pair(lo0, lo1);
                }
            }
            return Self {
                hi: Vec::new(),
                lo,
                wide: Vec::new(),
                fours: Vec::new(),
                pairs,
                whole,
            };
        }
        let (Some(mut hi), Some(mut lo)) = (
            zeroed_i32(count * pairs, refused),
            zeroed_i32(count * pairs, refused),
        ) else {
            return Self::default();
        };
        for ((hi, lo), taps) in hi
            .chunks_exact_mut(pairs)
            .zip(lo.chunks_exact_mut(pairs))
            .zip(outputs)
        {
            for ((hi, lo), pair) in hi.iter_mut().zip(lo.iter_mut()).zip(taps.chunks(2)) {
                let (hi0, lo0) = split_tap(pair[0]);
                let (hi1, lo1) = pair.get(1).map_or((0, 0), |&tap| split_tap(tap));
                *hi = lane_pair(hi0, hi1);
                *lo = lane_pair(lo0, lo1);
            }
        }
        Self {
            hi,
            lo,
            wide: Vec::new(),
            fours: Vec::new(),
            pairs,
            whole,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn lane_pair(low: i16, high: i16) -> i32 {
    let ([a, b], [c, d]) = (low.to_le_bytes(), high.to_le_bytes());
    i32::from_le_bytes([a, b, c, d])
}

/// A tap is three signed byte chunks `c2 · 2^16 + c1 · 2^8 + c0`; every partial sum and
/// recombination stage stays inside `i32`.
#[cfg(any(target_arch = "x86_64", test))]
const CHUNK_BITS: u32 = 8;

#[cfg(any(target_arch = "x86_64", test))]
fn tap_chunks(tap: i32) -> [i8; 3] {
    let c0 = tap as i8;
    let rest = (tap - i32::from(c0)) >> CHUNK_BITS;
    let c1 = rest as i8;
    let c2 = (rest - i32::from(c1)) >> CHUNK_BITS;
    debug_assert!(
        i8::try_from(c2).is_ok(),
        "tap {tap} exceeds three byte chunks"
    );
    [c0, c1, c2 as i8]
}

#[cfg(target_arch = "x86_64")]
struct GroupTaps {
    outputs: usize,
    levels: usize,
    stride: usize,
    table: Vec<u8>,
    steps: Vec<usize>,
    tail: usize,
    narrow: bool,
}

#[cfg(target_arch = "x86_64")]
impl GroupTaps {
    const WINDOW: usize = 128;

    fn scratch_len(&self, row_in: usize) -> usize {
        avx512::ROWS * (self.tail.min(row_in) + Self::WINDOW)
    }

    fn new<const C: usize>(kernel: &FixedKernel) -> Option<Self> {
        let count = kernel.bounds.len();
        let longest = kernel
            .taps
            .iter()
            .map(<[i32]>::len)
            .max()
            .unwrap_or(0)
            .max(1);
        let most_steps = longest.div_ceil(4);
        let outputs = (2..=16 / C).rev().find(|&outputs| {
            kernel.bounds.chunks(outputs).all(|group| {
                let span = group[group.len() - 1].0 - group[0].0;
                (span + 4) * C <= Self::WINDOW
            })
        })?;
        let narrow = kernel.bounds.chunks(outputs).all(|group| {
            let span = group[group.len() - 1].0 - group[0].0;
            (span + 4) * C <= 64
        });
        let groups = count.div_ceil(outputs);
        let levels = chunk_levels(kernel);
        let stride = 64 * (1 + levels * most_steps);
        let mut table = vec![0_u8; groups * stride];
        let mut steps = Vec::with_capacity(groups);
        for ((g, group), block) in kernel
            .bounds
            .chunks(outputs)
            .enumerate()
            .zip(table.chunks_exact_mut(stride))
        {
            let first_start = group[0].0;
            let (indices, blocks) = block.split_at_mut(64);
            let mut group_longest = 1;
            for (o, &(start, n)) in group.iter().enumerate() {
                group_longest = group_longest.max(n);
                for c in 0..C {
                    let lane = o * C + c;
                    for (b, index) in indices[4 * lane..4 * lane + 4].iter_mut().enumerate() {
                        *index = ((start - first_start + b) * C + c) as u8;
                    }
                }
                for (k, &tap) in kernel.taps[g * outputs + o].iter().enumerate() {
                    for (level, chunk) in tap_chunks(tap).into_iter().take(levels).enumerate() {
                        let block = &mut blocks[64 * (levels * (k / 4) + level)..][..64];
                        for c in 0..C {
                            block[4 * (o * C + c) + k % 4] = chunk as u8;
                        }
                    }
                }
            }
            steps.push(group_longest.div_ceil(4));
        }
        Some(Self {
            outputs,
            levels,
            stride,
            table,
            steps,
            tail: Self::WINDOW + 4 * C * most_steps,
            narrow,
        })
    }
}

#[cfg(any(target_arch = "x86_64", test))]
fn chunk_levels(kernel: &FixedKernel) -> usize {
    let two = kernel
        .taps
        .iter()
        .flatten()
        .all(|&tap| tap_chunks(tap)[2] == 0);
    if two {
        2
    } else {
        3
    }
}

#[cfg(target_arch = "x86_64")]
struct LongTaps {
    levels: usize,
    stride: usize,
    table: Vec<u8>,
    tail: usize,
}

#[cfg(target_arch = "x86_64")]
impl LongTaps {
    const TAPS: usize = 16;
    const LOAD: usize = 64;
    const GROUP_FLOOR: usize = 2;

    fn scratch_len(&self, row_in: usize) -> usize {
        avx512::ROWS * (self.tail.min(row_in) + Self::LOAD)
    }

    fn new<const C: usize>(kernel: &FixedKernel) -> Self {
        let longest = kernel
            .taps
            .iter()
            .map(<[i32]>::len)
            .max()
            .unwrap_or(0)
            .max(1);
        let most_steps = longest.div_ceil(Self::TAPS);
        let levels = chunk_levels(kernel);
        let stride = 64 * levels * most_steps;
        let mut table = vec![0_u8; kernel.taps.len() * stride];
        for (taps, blocks) in kernel.taps.iter().zip(table.chunks_exact_mut(stride)) {
            for (k, &tap) in taps.iter().enumerate() {
                let (step, quarter, at) = (k / Self::TAPS, k % Self::TAPS / 4, k % 4);
                for (level, chunk) in tap_chunks(tap).into_iter().take(levels).enumerate() {
                    let block = &mut blocks[64 * (levels * step + level)..][..64];
                    for c in 0..C {
                        block[16 * quarter + 4 * c + at] = chunk as u8;
                    }
                }
            }
        }
        Self {
            levels,
            stride,
            table,
            tail: Self::LOAD + Self::TAPS * C * most_steps,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct ChunkTaps {
    words: Vec<i32>,
    steps: usize,
}

#[cfg(target_arch = "x86_64")]
impl ChunkTaps {
    fn new(kernel: &FixedKernel, first: usize, count: usize, refused: Option<&AtomicBool>) -> Self {
        let outputs = kernel.taps.rows(first..first + count);
        let steps = outputs
            .clone()
            .map(<[i32]>::len)
            .max()
            .unwrap_or(0)
            .max(1)
            .div_ceil(4);
        let Some(mut words) = zeroed_i32(count * steps * 3, refused) else {
            return Self::default();
        };
        for (words, taps) in words.chunks_exact_mut(steps * 3).zip(outputs) {
            for (k, &tap) in taps.iter().enumerate() {
                for (level, chunk) in tap_chunks(tap).into_iter().enumerate() {
                    words[(k / 4) * 3 + level] |= i32::from(chunk as u8) << (8 * (k % 4));
                }
            }
        }
        Self { words, steps }
    }
}

fn pil_v_band(
    src: &[u8],
    first_row: usize,
    kernel: &FixedKernel,
    row_len: usize,
    y0: usize,
    band: &mut [u8],
    refused: Option<&AtomicBool>,
) {
    let half = kernel.half();
    let Some(mut sums) = zeroed_i32(row_len, refused) else {
        return;
    };
    for (i, out_row) in band.chunks_exact_mut(row_len).enumerate() {
        let (start, n) = kernel.bounds[y0 + i];
        let start = start - first_row;
        sums.fill(half);
        for (k, &tap) in kernel.taps[y0 + i].iter().take(n).enumerate() {
            let row = &src[(start + k) * row_len..(start + k + 1) * row_len];
            for (sum, &value) in sums.iter_mut().zip(row) {
                *sum += i32::from(value) * tap;
            }
        }
        for (out, &sum) in out_row.iter_mut().zip(&sums) {
            *out = kernel.clip8(sum);
        }
    }
}

#[derive(Clone, Copy)]
enum HeightPass {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl HeightPass {
    #[cfg(target_arch = "x86_64")]
    fn new() -> Self {
        if avx512::detected() {
            Self::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2") {
            Self::Avx2
        } else {
            Self::Portable
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn new() -> Self {
        Self::Portable
    }

    #[cfg(test)]
    fn rows(self, s: &[u8], f: usize, k: &FixedKernel, r: usize, y: usize, b: &mut [u8]) {
        self.rows_in(s, f, k, r, y, b, None);
    }

    #[cfg_attr(
        target_arch = "x86_64",
        expect(
            unsafe_code,
            reason = "the target-feature function runs only after this function detected its features"
        )
    )]
    #[expect(clippy::too_many_arguments, reason = "carries fallible buffer policy")]
    fn rows_in(
        self,
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
        refused: Option<&AtomicBool>,
    ) {
        match self {
            Self::Portable => pil_v_band(src, first_row, kernel, row_len, y0, band, refused),
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => {
                if row_len == 1 {
                    let half = kernel.half();
                    for (i, out) in band.iter_mut().enumerate() {
                        let (start, n) = kernel.bounds[y0 + i];
                        let start = start - first_row;
                        let mut sum = half;
                        for (k, &tap) in kernel.taps[y0 + i].iter().take(n).enumerate() {
                            sum += i32::from(src[start + k]) * tap;
                        }
                        *out = kernel.clip8(sum);
                    }
                    return;
                }
                if row_len < 32 || !std::arch::is_x86_feature_detected!("avx2") {
                    return pil_v_band(src, first_row, kernel, row_len, y0, band, refused);
                }
                let n = band.len() / row_len;
                let split = SplitTaps::build(kernel, y0, n, 2, 2, false, refused);
                if split.pairs == 0 {
                    return;
                }
                // SAFETY: `is_x86_feature_detected!("avx2")` answered true just above, the only
                // requirement of a `target_feature(enable = "avx2")` function.
                unsafe { avx2::v_band(src, first_row, kernel, &split, row_len, y0, band) }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                if !avx512::detected() {
                    return pil_v_band(src, first_row, kernel, row_len, y0, band, refused);
                }
                let chunks = ChunkTaps::new(kernel, y0, band.len() / row_len, refused);
                if chunks.steps == 0 {
                    return;
                }
                // SAFETY: `avx512::detected()` answered true just above: the processor reports
                // every feature the `target_feature` function enables, its only requirement.
                unsafe { avx512::v_band(src, first_row, kernel, &chunks, row_len, y0, band) }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    #![expect(
        unsafe_code,
        reason = "the vector loads and stores; every pointer is bounded by an exact-size chunk of a slice"
    )]

    use std::{
        arch::x86_64::{
            __m128i, __m256i, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
            _mm256_extracti128_si256, _mm256_hadd_epi32, _mm256_madd_epi16, _mm256_packs_epi32,
            _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32,
            _mm256_set1_epi32, _mm256_set_m128i, _mm256_setr_epi32, _mm256_setr_epi8,
            _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_sra_epi32,
            _mm256_storeu_si256, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm_add_epi32,
            _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_setr_epi8,
            _mm_shuffle_epi32, _mm_shuffle_epi8, _mm_storeu_si128,
        },
        ops::Range,
    };

    use super::{BandScratch, FixedKernel, SplitTaps, NEAR_STEPS, SPLIT_LOW_BITS};

    const PADDING_PIXELS: usize = 4;

    #[target_feature(enable = "avx2")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    pub(super) fn h_band<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        if split.whole {
            const _: () = assert!(super::SPLIT_FOURS_MAX_GROUPS >= 4);
            if C != 1 {
                let groups = split.pairs / 2;
                if groups == 1 || groups > super::SPLIT_FOURS_MAX_GROUPS {
                    return h_whole_band_special::<C>(
                        src, kernel, split, in_w, out_w, y0, band, scratch,
                    );
                }
                if (2..=4).contains(&groups) {
                    return h_whole_band_g24::<C>(
                        src, kernel, split, in_w, out_w, y0, band, scratch,
                    );
                }
            }
            return h_whole_band::<C, PAIR_SINGLE>(
                src, kernel, split, in_w, out_w, y0, band, scratch,
            );
        }
        if C != 1 {
            return h_split_band::<C>(src, kernel, split, in_w, out_w, y0, band, scratch);
        }
        let row_in = in_w * C;
        let row_out = out_w * C;
        let scratch_len = (in_w + PADDING_PIXELS) * 4;
        let Some(scratch) = scratch.bytes(2 * scratch_len) else {
            return;
        };
        let (first, second) = scratch.split_at_mut(scratch_len);
        // The spread rows are read PADDING_PIXELS past their end as zeros; zero that padding here,
        // so the kernel owes nothing to what the scratch held.
        first[in_w * 4..].fill(0);
        second[in_w * 4..].fill(0);
        let mut pairs = band.chunks_exact_mut(2 * row_out);
        let mut y = y0;
        for pair in pairs.by_ref() {
            spread(&src[y * row_in..(y + 1) * row_in], first);
            spread(&src[(y + 1) * row_in..(y + 2) * row_in], second);
            let (out_a, out_b) = pair.split_at_mut(row_out);
            h_outputs::<C>(first, second, kernel, split, out_a, Some(out_b));
            y += 2;
        }
        let rest = pairs.into_remainder();
        if !rest.is_empty() {
            spread(&src[y * row_in..(y + 1) * row_in], first);
            h_outputs::<C>(first, first, kernel, split, rest, None);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_split_band<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        debug_assert!(
            C == 3 || C == 4,
            "h_split_band takes three- or four-channel pixels"
        );
        debug_assert!(
            split.pairs >= 2 && split.pairs.is_multiple_of(2),
            "split width taps are padded to groups of four (even pair count >= 2)"
        );
        let row_in = in_w * C;
        let row_out = out_w * C;
        let reach = 4 * C * (split.pairs / 2 - 1) + 16;
        let safe = kernel
            .bounds
            .iter()
            .position(|&(x0, _)| x0 * C + reach > row_in)
            .unwrap_or(out_w);
        let fours = safe - safe % 4;
        let near = 4 * split
            .fours
            .iter()
            .take(fours / 4)
            .take_while(|four| four.base as usize + NEAR_STEPS + reach <= row_in)
            .count();
        let tail_from = kernel.bounds[safe..]
            .iter()
            .map(|&(x0, _)| x0)
            .min()
            .unwrap_or(in_w);
        let kept = (in_w - tail_from) * C;
        let tail_len = kept + reach;
        let Some(tails) = scratch.bytes(2 * tail_len) else {
            return;
        };
        let (tail_a, tail_b) = tails.split_at_mut(tail_len);
        // The zeros behind the copied pixels, so the kernel owes nothing to
        // what the scratch held before this band.
        tail_a[kept..].fill(0);
        tail_b[kept..].fill(0);
        let mut steps = band.chunks_exact_mut(2 * row_out);
        let mut y = y0;
        for step in steps.by_ref() {
            let rows = src[y * row_in..(y + 2) * row_in].split_at(row_in);
            tail_a[..kept].copy_from_slice(&rows.0[tail_from * C..]);
            tail_b[..kept].copy_from_slice(&rows.1[tail_from * C..]);
            let (out_a, out_b) = step.split_at_mut(row_out);
            h_split_fours::<C, true>(rows, (fours, near), kernel, split, (out_a, out_b));
            h_split_outputs::<C>(rows, 0, fours..safe, kernel, split, out_a, Some(out_b));
            let tails = (&*tail_a, &*tail_b);
            h_split_outputs::<C>(
                tails,
                tail_from * C,
                safe..out_w,
                kernel,
                split,
                out_a,
                Some(out_b),
            );
            y += 2;
        }
        let rest = steps.into_remainder();
        if !rest.is_empty() {
            let row_a = &src[y * row_in..(y + 1) * row_in];
            tail_a[..kept].copy_from_slice(&row_a[tail_from * C..]);
            let rows = (row_a, row_a);
            h_split_fours::<C, false>(rows, (fours, near), kernel, split, (rest, &mut []));
            h_split_outputs::<C>(rows, 0, fours..safe, kernel, split, rest, None);
            h_split_outputs::<C>(
                (tail_a, tail_a),
                tail_from * C,
                safe..out_w,
                kernel,
                split,
                rest,
                None,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_split_fours<const C: usize, const TWO_ROWS: bool>(
        rows: (&[u8], &[u8]),
        counts: (usize, usize),
        kernel: &FixedKernel,
        split: &SplitTaps,
        outs: (&mut [u8], &mut [u8]),
    ) {
        if counts.0 == 0 {
            return;
        }
        // The fixed-group arms below must match `SPLIT_FOURS_MAX_GROUPS`.
        const _: () = assert!(super::SPLIT_FOURS_MAX_GROUPS == 6);
        match split.pairs / 2 {
            1 => h_split_fours_of::<C, 1, TWO_ROWS>(rows, counts, kernel, split, outs),
            2 => h_split_fours_of::<C, 2, TWO_ROWS>(rows, counts, kernel, split, outs),
            3 => h_split_fours_of::<C, 3, TWO_ROWS>(rows, counts, kernel, split, outs),
            4 => h_split_fours_of::<C, 4, TWO_ROWS>(rows, counts, kernel, split, outs),
            5 => h_split_fours_of::<C, 5, TWO_ROWS>(rows, counts, kernel, split, outs),
            6 => h_split_fours_of::<C, 6, TWO_ROWS>(rows, counts, kernel, split, outs),
            _ => h_split_fours_of::<C, 0, TWO_ROWS>(rows, counts, kernel, split, outs),
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn h_split_fours_of<const C: usize, const G: usize, const TWO_ROWS: bool>(
        (row_a, row_b): (&[u8], &[u8]),
        (fours, near): (usize, usize),
        kernel: &FixedKernel,
        split: &SplitTaps,
        (out_a, out_b): (&mut [u8], &mut [u8]),
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let groups = if G == 0 { split.pairs / 2 } else { G };
        let stride = 4 * groups;
        let reach = 4 * C * (groups - 1) + 16;
        let row_len = row_a.len().min(row_b.len());
        let (row_a, row_b) = (&row_a[..row_len], &row_b[..row_len]);
        let out_len = if TWO_ROWS {
            out_a.len().min(out_b.len())
        } else {
            out_a.len()
        };
        let mut place_a = &mut out_a[..out_len];
        let mut place_b = if TWO_ROWS {
            &mut out_b[..out_len]
        } else {
            out_b
        };
        let near = if G == 0 { 0 } else { near.min(fours) };
        let (taps_near, taps_far) = split.lo[..fours * stride].split_at(near * stride);
        for (four, taps_four) in split.fours[..near / 4]
            .iter()
            .zip(taps_near.chunks_exact(4 * stride))
        {
            let base = four.base as usize;
            let (ra, rb) = (
                &row_a[base..base + NEAR_STEPS + reach],
                &row_b[base..base + NEAR_STEPS + reach],
            );
            let [s1, s2, s3] = four.steps;
            let (s1, s2, s3) = (usize::from(s1), usize::from(s2), usize::from(s3));
            let r0 = split_two_rows_of::<C, G>(
                &ra[..reach],
                &rb[..reach],
                &taps_four[..stride],
                shuffles,
                half,
                shift,
            );
            let r1 = split_two_rows_of::<C, G>(
                &ra[s1..s1 + reach],
                &rb[s1..s1 + reach],
                &taps_four[stride..2 * stride],
                shuffles,
                half,
                shift,
            );
            let r2 = split_two_rows_of::<C, G>(
                &ra[s2..s2 + reach],
                &rb[s2..s2 + reach],
                &taps_four[2 * stride..3 * stride],
                shuffles,
                half,
                shift,
            );
            let r3 = split_two_rows_of::<C, G>(
                &ra[s3..s3 + reach],
                &rb[s3..s3 + reach],
                &taps_four[3 * stride..4 * stride],
                shuffles,
                half,
                shift,
            );
            let (bytes_a, bytes_b) = two_rows_of_four::<C>([r0, r1, r2, r3]);
            place_a = put_four::<C>(place_a, bytes_a);
            if TWO_ROWS {
                place_b = put_four::<C>(place_b, bytes_b);
            }
        }
        for (bounds, taps_four) in kernel.bounds[near..fours]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(taps_far.chunks_exact(4 * stride))
        {
            let mut rows = [_mm256_setzero_si256(); 4];
            for k in 0..4 {
                let (x0, n) = bounds[k];
                let at = x0 * C;
                if G == 0 {
                    let g = n.div_ceil(4);
                    let span = if g == 0 { 0 } else { 4 * C * (g - 1) + 16 };
                    let (wa, wb) = (&row_a[at..at + span], &row_b[at..at + span]);
                    let t = &taps_four[k * stride..k * stride + 4 * g];
                    rows[k] = split_two_rows::<C>(wa, wb, t, shuffles, half, shift);
                } else {
                    let (wa, wb) = (&row_a[at..at + reach], &row_b[at..at + reach]);
                    let t = &taps_four[k * stride..(k + 1) * stride];
                    rows[k] = split_two_rows_of::<C, G>(wa, wb, t, shuffles, half, shift);
                }
            }
            let (bytes_a, bytes_b) = two_rows_of_four::<C>(rows);
            place_a = put_four::<C>(place_a, bytes_a);
            if TWO_ROWS {
                place_b = put_four::<C>(place_b, bytes_b);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn two_rows_of_four<const C: usize>([r0, r1, r2, r3]: [__m256i; 4]) -> (__m128i, __m128i) {
        let bytes = _mm256_packus_epi16(_mm256_packs_epi32(r0, r1), _mm256_packs_epi32(r2, r3));
        let packed = if C == 4 {
            bytes
        } else {
            let closed = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
            _mm256_shuffle_epi8(bytes, _mm256_set_m128i(closed, closed))
        };
        (
            _mm256_castsi256_si128(packed),
            _mm256_extracti128_si256::<1>(packed),
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn split_two_rows_of<const C: usize, const G: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        (first, second): (__m256i, __m256i),
        half: __m256i,
        shift: __m128i,
    ) -> __m256i {
        let (mut sum_hi, mut sum_lo) = (_mm256_setzero_si256(), half);
        for group in 0..G {
            let (Some(a), Some(b), Some(&[h0, l0, h1, l1])) = (
                window_a[group * 4 * C..].first_chunk::<16>(),
                window_b[group * 4 * C..].first_chunk::<16>(),
                taps[group * 4..].first_chunk::<4>(),
            ) else {
                break;
            };
            let pixels = _mm256_set_m128i(load16(b), load16(a));
            let p01 = _mm256_shuffle_epi8(pixels, first);
            let p23 = _mm256_shuffle_epi8(pixels, second);
            sum_hi = _mm256_add_epi32(sum_hi, _mm256_madd_epi16(p01, _mm256_set1_epi32(h0)));
            sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(p01, _mm256_set1_epi32(l0)));
            sum_hi = _mm256_add_epi32(sum_hi, _mm256_madd_epi16(p23, _mm256_set1_epi32(h1)));
            sum_lo = _mm256_add_epi32(sum_lo, _mm256_madd_epi16(p23, _mm256_set1_epi32(l1)));
        }
        recombined(sum_hi, sum_lo, shift)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn split_group_madd(
        a: &[u8; 16],
        b: &[u8; 16],
        taps: &[i32; 4],
        (first, second): (__m256i, __m256i),
        sum_hi: &mut __m256i,
        sum_lo: &mut __m256i,
    ) {
        let pixels = _mm256_set_m128i(load16(b), load16(a));
        let p01 = _mm256_shuffle_epi8(pixels, first);
        let p23 = _mm256_shuffle_epi8(pixels, second);
        *sum_hi = _mm256_add_epi32(*sum_hi, _mm256_madd_epi16(p01, _mm256_set1_epi32(taps[0])));
        *sum_lo = _mm256_add_epi32(*sum_lo, _mm256_madd_epi16(p01, _mm256_set1_epi32(taps[1])));
        *sum_hi = _mm256_add_epi32(*sum_hi, _mm256_madd_epi16(p23, _mm256_set1_epi32(taps[2])));
        *sum_lo = _mm256_add_epi32(*sum_lo, _mm256_madd_epi16(p23, _mm256_set1_epi32(taps[3])));
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn split_two_rows<const C: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        shuffles: (__m256i, __m256i),
        half: __m256i,
        shift: __m128i,
    ) -> __m256i {
        debug_assert!(
            {
                let span = (taps.len() / 4)
                    .checked_sub(1)
                    .map_or(0, |groups| 4 * C * groups + 16);
                window_a.len() == span && window_b.len() == span
            },
            "split_two_rows reads windows sized to their taps"
        );
        let (mut sum_hi, mut sum_lo) = (_mm256_setzero_si256(), half);
        if C == 4 {
            for ((a, b), t) in window_a
                .as_chunks::<16>()
                .0
                .iter()
                .zip(window_b.as_chunks::<16>().0)
                .zip(taps.as_chunks::<4>().0)
            {
                split_group_madd(a, b, t, shuffles, &mut sum_hi, &mut sum_lo);
            }
            return recombined(sum_hi, sum_lo, shift);
        }
        let shuffles_hi = (paired_shifted::<3>(0, 4), paired_shifted::<3>(1, 4));
        let (a_quads, a_rem) = window_a.as_chunks::<48>();
        let (b_quads, b_rem) = window_b.as_chunks::<48>();
        let (t_quads, t_rem) = taps.as_chunks::<16>();
        for ((a48, b48), t16) in a_quads.iter().zip(b_quads).zip(t_quads) {
            let tg = t16.as_chunks::<4>().0;
            if let (Some(a), Some(b)) = (a48.first_chunk::<16>(), b48.first_chunk::<16>()) {
                split_group_madd(a, b, &tg[0], shuffles, &mut sum_hi, &mut sum_lo);
            }
            if let (Some(a), Some(b)) =
                (a48[12..].first_chunk::<16>(), b48[12..].first_chunk::<16>())
            {
                split_group_madd(a, b, &tg[1], shuffles, &mut sum_hi, &mut sum_lo);
            }
            if let (Some(a), Some(b)) =
                (a48[24..].first_chunk::<16>(), b48[24..].first_chunk::<16>())
            {
                split_group_madd(a, b, &tg[2], shuffles, &mut sum_hi, &mut sum_lo);
            }
            if let (Some(a), Some(b)) =
                (a48[32..].first_chunk::<16>(), b48[32..].first_chunk::<16>())
            {
                split_group_madd(a, b, &tg[3], shuffles_hi, &mut sum_hi, &mut sum_lo);
            }
        }
        for (group, t) in t_rem.as_chunks::<4>().0.iter().enumerate() {
            let (Some(a), Some(b)) = (
                a_rem[group * 12..].first_chunk::<16>(),
                b_rem[group * 12..].first_chunk::<16>(),
            ) else {
                break;
            };
            split_group_madd(a, b, t, shuffles, &mut sum_hi, &mut sum_lo);
        }
        recombined(sum_hi, sum_lo, shift)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_split_outputs<const C: usize>(
        (row_a, row_b): (&[u8], &[u8]),
        origin: usize,
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out_a: &mut [u8],
        mut out_b: Option<&mut [u8]>,
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm256_setzero_si256();
        let stride = 2 * split.pairs;
        for x in outputs {
            let (x0, n) = kernel.bounds[x];
            let groups = n.div_ceil(4);
            let at = x0 * C - origin;
            let span = if groups == 0 {
                0
            } else {
                4 * C * (groups - 1) + 16
            };
            let (window_a, window_b) = (&row_a[at..at + span], &row_b[at..at + span]);
            let taps = &split.lo[x * stride..x * stride + 4 * groups];
            let shifted = split_two_rows::<C>(window_a, window_b, taps, shuffles, half, shift);
            let bytes = _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), zero);
            store::<C>(
                out_a,
                x,
                _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes(),
            );
            if let Some(out_b) = out_b.as_deref_mut() {
                store::<C>(
                    out_b,
                    x,
                    _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes)).to_le_bytes(),
                );
            }
        }
    }

    /// Closed pair-mode discriminants for `h_whole_band`: single-row (`0`), one-group pair (`1`),
    /// and two-to-four-group pair (`2`).
    const PAIR_SINGLE: u8 = 0;
    const PAIR_G1: u8 = 1;
    const PAIR_G24: u8 = 2;

    #[target_feature(enable = "avx2")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_whole_band<const C: usize, const PAIR_MODE: u8>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        const { assert!(PAIR_MODE <= PAIR_G24, "invalid h_whole_band pair mode") };
        let row_in = in_w * C;
        let row_out = out_w * C;
        let reach = if C == 1 {
            2 * split.pairs
        } else if PAIR_MODE == PAIR_G1 {
            16
        } else {
            4 * C * (split.pairs / 2 - 1) + 16
        };
        let safe = kernel
            .bounds
            .iter()
            .position(|&(x0, _)| x0 * C + reach > row_in)
            .unwrap_or(out_w);
        let fours = safe - safe % 4;
        let near = 4 * split
            .fours
            .iter()
            .take(fours / 4)
            .take_while(|four| four.base as usize + NEAR_STEPS + reach <= row_in)
            .count();
        let tail_from = kernel.bounds[safe..]
            .iter()
            .map(|&(x0, _)| x0)
            .min()
            .unwrap_or(in_w);
        let kept = (in_w - tail_from) * C;
        let tail_len = kept + reach;
        let Some(tails) = scratch.bytes(2 * tail_len) else {
            return;
        };
        let (tail_a, tail_b) = tails.split_at_mut(tail_len);
        // The zeros behind the copied pixels, so the kernel owes nothing to
        // what the scratch held before this band.
        tail_a[kept..].fill(0);
        tail_b[kept..].fill(0);
        let rows = if C == 1 { 1 } else { 2 };
        let mut steps = band.chunks_exact_mut(rows * row_out);
        let mut y = y0;
        for step in steps.by_ref() {
            let row_a = &src[y * row_in..(y + 1) * row_in];
            tail_a[..kept].copy_from_slice(&row_a[tail_from * C..]);
            if C == 1 {
                let done = h_near_levels(row_a, near, kernel, split, step);
                h_whole_levels(row_a, 0, done..safe, kernel, split, step);
                h_whole_levels(tail_a, tail_from, safe..out_w, kernel, split, step);
            } else {
                let row_b = &src[(y + 1) * row_in..(y + 2) * row_in];
                tail_b[..kept].copy_from_slice(&row_b[tail_from * C..]);
                let (out_a, out_b) = step.split_at_mut(row_out);
                match PAIR_MODE {
                    PAIR_G1 => {
                        h_whole_fours_pair_g1::<C>(
                            (row_a, row_b),
                            fours,
                            near,
                            kernel,
                            split,
                            (out_a, out_b),
                        );
                    }
                    PAIR_G24 => match split.pairs / 2 {
                        2 => h_whole_fours_pair_g::<C, 2>(
                            (row_a, row_b),
                            fours,
                            near,
                            kernel,
                            split,
                            (out_a, out_b),
                        ),
                        3 => h_whole_fours_pair_g::<C, 3>(
                            (row_a, row_b),
                            fours,
                            near,
                            kernel,
                            split,
                            (out_a, out_b),
                        ),
                        // `h_whole_band_g24` asserts `split.pairs / 2` is in `2..=4`.
                        _ => h_whole_fours_pair_g::<C, 4>(
                            (row_a, row_b),
                            fours,
                            near,
                            kernel,
                            split,
                            (out_a, out_b),
                        ),
                    },
                    _ => {
                        h_whole_fours::<C>(row_a, 0..fours, near, kernel, split, out_a);
                        h_whole_fours::<C>(row_b, 0..fours, near, kernel, split, out_b);
                    }
                }
                h_whole_outputs::<C>(
                    row_a,
                    row_b,
                    0,
                    fours..safe,
                    kernel,
                    split,
                    out_a,
                    Some(out_b),
                );
                h_whole_outputs::<C>(
                    tail_a,
                    tail_b,
                    tail_from * C,
                    safe..out_w,
                    kernel,
                    split,
                    out_a,
                    Some(out_b),
                );
            }
            y += rows;
        }
        let rest = steps.into_remainder();
        if !rest.is_empty() {
            let row_a = &src[y * row_in..(y + 1) * row_in];
            tail_a[..kept].copy_from_slice(&row_a[tail_from * C..]);
            if PAIR_MODE == PAIR_G1 {
                h_whole_fours_of::<C, 1>(row_a, 0..fours, near, kernel, split, rest);
            } else {
                h_whole_fours::<C>(row_a, 0..fours, near, kernel, split, rest);
            }
            h_whole_outputs::<C>(row_a, row_a, 0, fours..safe, kernel, split, rest, None);
            h_whole_outputs::<C>(
                tail_a,
                tail_a,
                tail_from * C,
                safe..out_w,
                kernel,
                split,
                rest,
                None,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_whole_band_special<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        if split.pairs / 2 == 1 {
            h_whole_band::<C, PAIR_G1>(src, kernel, split, in_w, out_w, y0, band, scratch);
        } else {
            h_whole_band_long::<C>(src, kernel, split, in_w, out_w, y0, band, scratch);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_whole_band_g24<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        assert!(
            (2..=4).contains(&(split.pairs / 2)),
            "h_whole_band_g24 requires two to four tap groups"
        );
        h_whole_band::<C, PAIR_G24>(src, kernel, split, in_w, out_w, y0, band, scratch);
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_whole_band_long<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        let row_in = in_w * C;
        let row_out = out_w * C;
        let reach = 4 * C * (split.pairs / 2 - 1) + 16;
        let safe = kernel
            .bounds
            .iter()
            .position(|&(x0, _)| x0 * C + reach > row_in)
            .unwrap_or(out_w);
        let fours = safe - safe % 4;
        let has_tail = safe < out_w;
        let (tail_from, kept, tail_len) = if has_tail {
            let tail_from = kernel.bounds[safe..]
                .iter()
                .map(|&(x0, _)| x0)
                .min()
                .unwrap_or(in_w);
            let kept = (in_w - tail_from) * C;
            (tail_from, kept, kept + reach)
        } else {
            (in_w, 0, 0)
        };
        let mut steps = band.chunks_exact_mut(2 * row_out);
        let mut y = y0;
        let has_pairs = steps.len() > 0;
        let tails = if has_tail {
            let n_tails = if has_pairs { 2 } else { 1 };
            let Some(buf) = scratch.bytes(n_tails * tail_len) else {
                return;
            };
            buf[kept..tail_len].fill(0);
            if has_pairs {
                buf[tail_len + kept..].fill(0);
            }
            buf
        } else {
            &mut []
        };
        if has_pairs {
            let (tail_a, tail_b) = if has_tail {
                tails.split_at_mut(tail_len)
            } else {
                (&mut [][..], &mut [][..])
            };
            for step in steps.by_ref() {
                let row_a = &src[y * row_in..(y + 1) * row_in];
                let row_b = &src[(y + 1) * row_in..(y + 2) * row_in];
                let (out_a, out_b) = step.split_at_mut(row_out);
                if fours > 0 {
                    h_whole_fours_two_long::<C>(
                        row_a,
                        row_b,
                        0..fours,
                        kernel,
                        split,
                        out_a,
                        out_b,
                    );
                }
                if fours < safe {
                    h_whole_outputs_long::<C>(
                        row_a,
                        row_b,
                        0,
                        fours..safe,
                        kernel,
                        split,
                        out_a,
                        Some(out_b),
                    );
                }
                if has_tail {
                    tail_a[..kept].copy_from_slice(&row_a[tail_from * C..]);
                    tail_b[..kept].copy_from_slice(&row_b[tail_from * C..]);
                    h_whole_outputs_long::<C>(
                        tail_a,
                        tail_b,
                        tail_from * C,
                        safe..out_w,
                        kernel,
                        split,
                        out_a,
                        Some(out_b),
                    );
                }
                y += 2;
            }
        }
        let rest = steps.into_remainder();
        if !rest.is_empty() {
            let row_a = &src[y * row_in..(y + 1) * row_in];
            if fours > 0 {
                h_whole_fours_one_long::<C>(row_a, 0..fours, kernel, split, rest);
            }
            if fours < safe {
                h_whole_outputs_long::<C>(row_a, row_a, 0, fours..safe, kernel, split, rest, None);
            }
            if has_tail {
                let tail_a = &mut tails[..tail_len];
                tail_a[..kept].copy_from_slice(&row_a[tail_from * C..]);
                h_whole_outputs_long::<C>(
                    tail_a,
                    tail_a,
                    tail_from * C,
                    safe..out_w,
                    kernel,
                    split,
                    rest,
                    None,
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn paired<const C: usize>(pair: usize) -> __m256i {
        paired_shifted::<C>(pair, 0)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn paired_shifted<const C: usize>(pair: usize, offset: usize) -> __m256i {
        let mut b = [-1_i8; 16];
        for channel in 0..C {
            b[4 * channel] = (offset + 2 * pair * C + channel) as i8;
            b[4 * channel + 2] = (offset + (2 * pair + 1) * C + channel) as i8;
        }
        let half = _mm_setr_epi8(
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        );
        _mm256_set_m128i(half, half)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn whole_output_madd(
        a: &[u8; 16],
        b: &[u8; 16],
        pair: [i32; 2],
        (first, second): (__m256i, __m256i),
        sum01: &mut __m256i,
        sum23: &mut __m256i,
    ) {
        let pixels = _mm256_set_m128i(load16(b), load16(a));
        *sum01 = _mm256_add_epi32(
            *sum01,
            _mm256_madd_epi16(
                _mm256_shuffle_epi8(pixels, first),
                _mm256_set1_epi32(pair[0]),
            ),
        );
        *sum23 = _mm256_add_epi32(
            *sum23,
            _mm256_madd_epi16(
                _mm256_shuffle_epi8(pixels, second),
                _mm256_set1_epi32(pair[1]),
            ),
        );
    }

    macro_rules! whole_rem_3ch {
        ($t_rem:expr, ($($w:expr),+), |$($c:ident),+; $t:ident| $body:expr) => {
            match $t_rem {
                [t0] => {
                    if let ($(Some($c)),+) = ($($w.first_chunk::<16>()),+) {
                        let $t = t0;
                        $body
                    }
                }
                [t0, t1] => {
                    if let ($(Some($c)),+) = ($($w.first_chunk::<28>()),+) {
                        for (off, $t) in [(0, t0), (12, t1)] {
                            if let ($(Some($c)),+) = ($($c[off..].first_chunk::<16>()),+) {
                                $body
                            }
                        }
                    }
                }
                [t0, t1, t2] => {
                    if let ($(Some($c)),+) = ($($w.first_chunk::<40>()),+) {
                        for (off, $t) in [(0, t0), (12, t1), (24, t2)] {
                            if let ($(Some($c)),+) = ($($c[off..].first_chunk::<16>()),+) {
                                $body
                            }
                        }
                    }
                }
                _ => {}
            }
        };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn whole_output_two_rows<const C: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        shuffles: (__m256i, __m256i),
        half: __m256i,
    ) -> __m256i {
        debug_assert!(
            {
                let span = (taps.len() / 2)
                    .checked_sub(1)
                    .map_or(0, |groups| 4 * C * groups + 16);
                window_a.len() == span && window_b.len() == span
            },
            "whole_output_two_rows reads windows sized to their taps"
        );
        let (mut sum01, mut sum23) = (half, _mm256_setzero_si256());
        if C == 4 {
            for ((a, b), &pair) in window_a
                .as_chunks::<16>()
                .0
                .iter()
                .zip(window_b.as_chunks::<16>().0)
                .zip(taps.as_chunks::<2>().0)
            {
                whole_output_madd(a, b, pair, shuffles, &mut sum01, &mut sum23);
            }
            return _mm256_add_epi32(sum01, sum23);
        }
        let shuffles_hi = (paired_shifted::<3>(0, 4), paired_shifted::<3>(1, 4));
        let (a_quads, a_rem) = window_a.as_chunks::<48>();
        let (b_quads, b_rem) = window_b.as_chunks::<48>();
        let (t_quads, t_rem) = taps.as_chunks::<8>();
        for ((a48, b48), t8) in a_quads.iter().zip(b_quads).zip(t_quads) {
            let tg = t8.as_chunks::<2>().0;
            if let (Some(a), Some(b)) = (a48.first_chunk::<16>(), b48.first_chunk::<16>()) {
                whole_output_madd(a, b, tg[0], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[12..].first_chunk::<16>(), b48[12..].first_chunk::<16>())
            {
                whole_output_madd(a, b, tg[1], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[24..].first_chunk::<16>(), b48[24..].first_chunk::<16>())
            {
                whole_output_madd(a, b, tg[2], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[32..].first_chunk::<16>(), b48[32..].first_chunk::<16>())
            {
                whole_output_madd(a, b, tg[3], shuffles_hi, &mut sum01, &mut sum23);
            }
        }
        whole_rem_3ch!(t_rem.as_chunks::<2>().0, (a_rem, b_rem), |a, b; pair| {
            whole_output_madd(a, b, *pair, shuffles, &mut sum01, &mut sum23);
        });
        _mm256_add_epi32(sum01, sum23)
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "two rows, their outputs and the kernel's two forms of its taps"
    )]
    fn h_whole_outputs_long<const C: usize>(
        row_a: &[u8],
        row_b: &[u8],
        origin: usize,
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out_a: &mut [u8],
        mut out_b: Option<&mut [u8]>,
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm256_setzero_si256();
        for x in outputs {
            let (x0, n) = kernel.bounds[x];
            let at = x0 * C - origin;
            let g = n.div_ceil(4);
            let span = if g == 0 { 0 } else { 4 * C * (g - 1) + 16 };
            let (window_a, window_b) = (&row_a[at..at + span], &row_b[at..at + span]);
            let taps = &split.lo[x * split.pairs..x * split.pairs + 2 * g];
            let total = whole_output_two_rows::<C>(window_a, window_b, taps, shuffles, half);
            let shifted = _mm256_sra_epi32(total, shift);
            let bytes = _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), zero);
            store::<C>(
                out_a,
                x,
                _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes(),
            );
            if let Some(out_b) = out_b.as_deref_mut() {
                store::<C>(
                    out_b,
                    x,
                    _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes)).to_le_bytes(),
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "two rows, their outputs and the kernel's two forms of its taps"
    )]
    fn h_whole_outputs<const C: usize>(
        row_a: &[u8],
        row_b: &[u8],
        origin: usize,
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out_a: &mut [u8],
        mut out_b: Option<&mut [u8]>,
    ) {
        let (first, second) = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm256_setzero_si256();
        let reach = 4 * C * (split.pairs / 2 - 1) + 16;
        for x in outputs {
            let at = kernel.bounds[x].0 * C - origin;
            let (window_a, window_b) = (&row_a[at..at + reach], &row_b[at..at + reach]);
            let taps = &split.lo[x * split.pairs..(x + 1) * split.pairs];
            let (mut sum01, mut sum23) = (half, zero);
            for (group, pair) in taps.as_chunks::<2>().0.iter().enumerate() {
                let (Some(a), Some(b)) = (
                    window_a[group * 4 * C..].first_chunk::<16>(),
                    window_b[group * 4 * C..].first_chunk::<16>(),
                ) else {
                    break;
                };
                let pixels = _mm256_set_m128i(load16(b), load16(a));
                sum01 = _mm256_add_epi32(
                    sum01,
                    _mm256_madd_epi16(
                        _mm256_shuffle_epi8(pixels, first),
                        _mm256_set1_epi32(pair[0]),
                    ),
                );
                sum23 = _mm256_add_epi32(
                    sum23,
                    _mm256_madd_epi16(
                        _mm256_shuffle_epi8(pixels, second),
                        _mm256_set1_epi32(pair[1]),
                    ),
                );
            }
            let shifted = _mm256_sra_epi32(_mm256_add_epi32(sum01, sum23), shift);
            let bytes = _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), zero);
            store::<C>(
                out_a,
                x,
                _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes(),
            );
            if let Some(out_b) = out_b.as_deref_mut() {
                store::<C>(
                    out_b,
                    x,
                    _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes)).to_le_bytes(),
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_whole_fours<const C: usize>(
        row: &[u8],
        outputs: Range<usize>,
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) {
        const _: () = assert!(super::SPLIT_FOURS_MAX_GROUPS == 6);
        match split.pairs / 2 {
            1 => h_whole_fours_of::<C, 1>(row, outputs, near, kernel, split, out),
            2 => h_whole_fours_of::<C, 2>(row, outputs, near, kernel, split, out),
            3 => h_whole_fours_of::<C, 3>(row, outputs, near, kernel, split, out),
            4 => h_whole_fours_of::<C, 4>(row, outputs, near, kernel, split, out),
            5 => h_whole_fours_of::<C, 5>(row, outputs, near, kernel, split, out),
            6 => h_whole_fours_of::<C, 6>(row, outputs, near, kernel, split, out),
            _ => {
                debug_assert!(
                    false,
                    "long 3/4-channel whole-tap windows dispatch to h_whole_band_long"
                );
                h_whole_fours_of::<C, 0>(row, outputs, near, kernel, split, out);
            }
        }
    }

    /// `G = 0` is unreachable for three- and four-channel callers, kept only to preserve the
    /// fixed-group codegen of `h_whole_fours`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_whole_fours_of<const C: usize, const G: usize>(
        row: &[u8],
        outputs: Range<usize>,
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let groups = if G == 0 { split.pairs / 2 } else { G };
        let reach = 4 * C * (groups - 1) + 16;
        let per_two = 16 * groups;
        let mut taps = split.wide[outputs.start / 2 * per_two..outputs.end / 2 * per_two]
            .chunks_exact(2 * per_two);
        let mut place = &mut out[outputs.start * C..];
        let near = if G == 0 {
            outputs.start
        } else {
            near.clamp(outputs.start, outputs.end)
        };
        for (four, taps) in split.fours[outputs.start / 4..near / 4]
            .iter()
            .zip(taps.by_ref())
        {
            let (taps01, taps23) = taps.split_at(per_two);
            let base = four.base as usize;
            let read = &row[base..base + NEAR_STEPS + reach];
            let window = |step: u8| &read[usize::from(step)..usize::from(step) + reach];
            let [step1, step2, step3] = four.steps;
            let sums01 = pair_sums_of::<C, G>(window(0), window(step1), taps01, shuffles, half);
            let sums23 = pair_sums_of::<C, G>(window(step2), window(step3), taps23, shuffles, half);
            place = put_four::<C>(place, four_pixels::<C>(sums01, sums23, shift));
        }
        for (bounds, taps) in kernel.bounds[near..outputs.end]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(taps)
        {
            let (taps01, taps23) = taps.split_at(per_two);
            let window = |output: usize| {
                let at = bounds[output].0 * C;
                &row[at..at + reach]
            };
            let (sums01, sums23) = if G == 0 {
                (
                    pair_sums::<C>(window(0), window(1), taps01, shuffles, half),
                    pair_sums::<C>(window(2), window(3), taps23, shuffles, half),
                )
            } else {
                (
                    pair_sums_of::<C, G>(window(0), window(1), taps01, shuffles, half),
                    pair_sums_of::<C, G>(window(2), window(3), taps23, shuffles, half),
                )
            };
            place = put_four::<C>(place, four_pixels::<C>(sums01, sums23, shift));
        }
    }

    #[cfg(test)]
    thread_local! {
        static PAIRED_G1_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static PAIRED_G1_FAST_ITERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static PAIRED_G24_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static PAIRED_G24_FAST_ITERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static PAIRED_G24_FAR_ITERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair_sum_g1(
        a: &[u8; 16],
        b: &[u8; 16],
        taps01: &[i32; 8],
        taps23: &[i32; 8],
        (first, second): (__m256i, __m256i),
        half: __m256i,
    ) -> __m256i {
        let pixels = _mm256_set_m128i(load16(b), load16(a));
        let sum01 = _mm256_add_epi32(
            half,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, first), lanes(taps01)),
        );
        let sum23 = _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, second), lanes(taps23));
        _mm256_add_epi32(sum01, sum23)
    }

    #[inline]
    fn slice16(row: &[u8], at: usize) -> &[u8; 16] {
        assert!(
            at.checked_add(16).is_some_and(|end| end <= row.len()),
            "paired width-pass input row too short for 16-byte window"
        );
        &row[at..at + 16].as_chunks::<16>().0[0]
    }

    /// Near fours the fast loop may take: for `C == 3` the final four is held back when fewer than
    /// four trailing bytes follow it in the row so 16-byte stores stay inside `out_a`/`out_b`.
    #[inline(always)]
    fn fast_fours_count<const C: usize>(
        near_quads: usize,
        tap_quads: usize,
        out_len: usize,
    ) -> usize {
        near_quads
            .min(tap_quads)
            .min(out_len.saturating_sub(16 - 4 * C) / (4 * C))
    }

    /// Bytes touched by `fast_n` 16-byte stores of `fast_fours_count::<C>`.
    #[inline(always)]
    fn fast_fours_bytes<const C: usize>(fast_n: usize) -> usize {
        if fast_n == 0 {
            0
        } else {
            fast_n * (4 * C) + (16 - 4 * C)
        }
    }

    /// Writes `0..fours` for two rows of a one-group (`split.pairs / 2 == 1`) whole-tap pass.
    /// For `C == 3`, 16-byte stores write up to four trailing zero bytes past `fours * 3` inside
    /// `out_a`/`out_b`; the caller must write `fours..out_w` afterward.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn h_whole_fours_pair_g1<const C: usize>(
        (row_a, row_b): (&[u8], &[u8]),
        fours: usize,
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        (out_a, out_b): (&mut [u8], &mut [u8]),
    ) {
        if fours == 0 {
            return;
        }
        #[cfg(test)]
        PAIRED_G1_CALLS.with(|calls| calls.set(calls.get() + 1));
        debug_assert_eq!(split.pairs / 2, 1);
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        const PER_TWO: usize = 16;
        const NEAR_READ: usize = NEAR_STEPS + 16;
        let row_len = row_a.len().min(row_b.len());
        let (row_a, row_b) = (&row_a[..row_len], &row_b[..row_len]);
        let out_len = out_a.len().min(out_b.len());
        let out_a = &mut out_a[..out_len];
        let out_b = &mut out_b[..out_len];
        let taps_all = split.wide[..fours / 2 * PER_TWO]
            .as_chunks::<8>()
            .0
            .as_chunks::<4>()
            .0;
        let near = near.min(fours);
        let fast_n = fast_fours_count::<C>(near / 4, taps_all.len(), out_a.len());
        let near_fours = &split.fours[..fast_n];
        let (near_taps, far_taps) = taps_all.split_at(fast_n);
        let fast_bytes = fast_fours_bytes::<C>(fast_n);
        let dst_a = &mut out_a[..fast_bytes];
        let dst_b = &mut out_b[..fast_bytes];
        for (idx, (four, [t01_a, t01_b, t23_a, t23_b])) in
            near_fours.iter().zip(near_taps).enumerate()
        {
            #[cfg(test)]
            PAIRED_G1_FAST_ITERS.with(|iters| iters.set(iters.get() + 1));
            let base = four.base as usize;
            let [s1, s2, s3] = four.steps;
            let (s1, s2, s3) = (usize::from(s1), usize::from(s2), usize::from(s3));
            let read_a = &row_a[base..base + NEAR_READ];
            let (a0, a1, a2, a3) = (
                slice16(read_a, 0),
                slice16(read_a, s1),
                slice16(read_a, s2),
                slice16(read_a, s3),
            );
            let sums01_a = pair_sum_g1(a0, a1, t01_a, t01_b, shuffles, half);
            let sums23_a = pair_sum_g1(a2, a3, t23_a, t23_b, shuffles, half);
            let px_a = four_pixels::<C>(sums01_a, sums23_a, shift);
            let read_b = &row_b[base..base + NEAR_READ];
            let (b0, b1, b2, b3) = (
                slice16(read_b, 0),
                slice16(read_b, s1),
                slice16(read_b, s2),
                slice16(read_b, s3),
            );
            let sums01_b = pair_sum_g1(b0, b1, t01_a, t01_b, shuffles, half);
            let sums23_b = pair_sum_g1(b2, b3, t23_a, t23_b, shuffles, half);
            let px_b = four_pixels::<C>(sums01_b, sums23_b, shift);
            let at = idx * (4 * C);
            let da = &mut dst_a[at..at + 16];
            let db = &mut dst_b[at..at + 16];
            if let (Some(da), Some(db)) = (da.first_chunk_mut::<16>(), db.first_chunk_mut::<16>()) {
                store16(da, px_a);
                store16(db, px_b);
            }
        }
        let mut place_a = &mut out_a[fast_n * (4 * C)..];
        let mut place_b = &mut out_b[fast_n * (4 * C)..];
        let far_start = fast_n * 4;
        for (bounds, [t01_a, t01_b, t23_a, t23_b]) in kernel.bounds[far_start..fours]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(far_taps)
        {
            let (x0, x1, x2, x3) = (
                bounds[0].0 * C,
                bounds[1].0 * C,
                bounds[2].0 * C,
                bounds[3].0 * C,
            );
            let (a0, a1, a2, a3) = (
                slice16(row_a, x0),
                slice16(row_a, x1),
                slice16(row_a, x2),
                slice16(row_a, x3),
            );
            let sums01_a = pair_sum_g1(a0, a1, t01_a, t01_b, shuffles, half);
            let sums23_a = pair_sum_g1(a2, a3, t23_a, t23_b, shuffles, half);
            place_a = put_four::<C>(place_a, four_pixels::<C>(sums01_a, sums23_a, shift));
            let (b0, b1, b2, b3) = (
                slice16(row_b, x0),
                slice16(row_b, x1),
                slice16(row_b, x2),
                slice16(row_b, x3),
            );
            let sums01_b = pair_sum_g1(b0, b1, t01_a, t01_b, shuffles, half);
            let sums23_b = pair_sum_g1(b2, b3, t23_a, t23_b, shuffles, half);
            place_b = put_four::<C>(place_b, four_pixels::<C>(sums01_b, sums23_b, shift));
        }
    }

    /// Writes `0..fours` for two rows of a `G`-group (`2..=4`) whole-tap pass, sharing
    /// window bounds and tap loads across the pair without spilling vector registers.
    /// For `C == 3`, 16-byte stores write up to four trailing bytes past `fours * 3` inside
    /// `out_a`/`out_b`; the caller must write `fours..out_w` afterward.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn h_whole_fours_pair_g<const C: usize, const G: usize>(
        (row_a, row_b): (&[u8], &[u8]),
        fours: usize,
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        (out_a, out_b): (&mut [u8], &mut [u8]),
    ) {
        if fours == 0 {
            return;
        }
        #[cfg(test)]
        PAIRED_G24_CALLS.with(|calls| calls.set(calls.get() + 1));
        debug_assert_eq!(split.pairs / 2, G);
        debug_assert_eq!(row_a.len(), row_b.len());
        debug_assert_eq!(out_a.len(), out_b.len());
        let (first, second) = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let reach = 4 * C * (G - 1) + 16;
        let near_read = NEAR_STEPS + reach;
        let per_two = 16 * G;
        let row_len = row_a.len().min(row_b.len());
        let (row_a, row_b) = (&row_a[..row_len], &row_b[..row_len]);
        let out_len = out_a.len().min(out_b.len());
        let out_a = &mut out_a[..out_len];
        let out_b = &mut out_b[..out_len];
        let mut taps = split.wide[..fours / 2 * per_two]
            .as_chunks::<8>()
            .0
            .as_chunks::<2>()
            .0
            .chunks_exact(2 * G);
        let near = near.min(fours);
        let fast_n = fast_fours_count::<C>(near / 4, taps.len(), out_a.len());
        let fast_bytes = fast_fours_bytes::<C>(fast_n);
        let dst_a = &mut out_a[..fast_bytes];
        let dst_b = &mut out_b[..fast_bytes];

        macro_rules! sum_one_pair {
            ($p0:expr, $p1:expr, $pair_taps:expr) => {{
                let (mut sum01, mut sum23) = (half, _mm256_setzero_si256());
                for (g, [t01, t23]) in $pair_taps.iter().enumerate() {
                    let off = g * (4 * C);
                    let pixels =
                        _mm256_set_m128i(load16(slice16($p1, off)), load16(slice16($p0, off)));
                    sum01 = _mm256_add_epi32(
                        sum01,
                        _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, first), lanes(t01)),
                    );
                    sum23 = _mm256_add_epi32(
                        sum23,
                        _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, second), lanes(t23)),
                    );
                }
                _mm256_add_epi32(sum01, sum23)
            }};
        }

        macro_rules! eval_four {
            ($w0:expr, $w1:expr, $w2:expr, $w3:expr, $t01:expr, $t23:expr) => {{
                let s01 = sum_one_pair!($w0, $w1, $t01);
                let s23 = sum_one_pair!($w2, $w3, $t23);
                four_pixels::<C>(s01, s23, shift)
            }};
        }

        for (idx, (four, quad_taps)) in split.fours[..fast_n].iter().zip(taps.by_ref()).enumerate()
        {
            #[cfg(test)]
            PAIRED_G24_FAST_ITERS.with(|iters| iters.set(iters.get() + 1));
            let (taps01, taps23) = quad_taps.split_at(G);
            let base = four.base as usize;
            let [s1, s2, s3] = four.steps;
            let (s1, s2, s3) = (usize::from(s1), usize::from(s2), usize::from(s3));
            let at = idx * (4 * C);
            let read_a = &row_a[base..base + near_read];
            let px_a = eval_four!(
                &read_a[..reach],
                &read_a[s1..s1 + reach],
                &read_a[s2..s2 + reach],
                &read_a[s3..s3 + reach],
                taps01,
                taps23
            );
            if let Some(da) = dst_a[at..at + 16].first_chunk_mut::<16>() {
                store16(da, px_a);
            }
            let read_b = &row_b[base..base + near_read];
            let px_b = eval_four!(
                &read_b[..reach],
                &read_b[s1..s1 + reach],
                &read_b[s2..s2 + reach],
                &read_b[s3..s3 + reach],
                taps01,
                taps23
            );
            if let Some(db) = dst_b[at..at + 16].first_chunk_mut::<16>() {
                store16(db, px_b);
            }
        }
        let mut place_a = &mut out_a[fast_n * (4 * C)..];
        let mut place_b = &mut out_b[fast_n * (4 * C)..];
        for (bounds, quad_taps) in kernel.bounds[fast_n * 4..fours]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(taps)
        {
            #[cfg(test)]
            PAIRED_G24_FAR_ITERS.with(|iters| iters.set(iters.get() + 1));
            let (taps01, taps23) = quad_taps.split_at(G);
            let (x0, x1, x2, x3) = (
                bounds[0].0 * C,
                bounds[1].0 * C,
                bounds[2].0 * C,
                bounds[3].0 * C,
            );
            let px_a = eval_four!(
                &row_a[x0..x0 + reach],
                &row_a[x1..x1 + reach],
                &row_a[x2..x2 + reach],
                &row_a[x3..x3 + reach],
                taps01,
                taps23
            );
            place_a = put_four::<C>(place_a, px_a);
            let px_b = eval_four!(
                &row_b[x0..x0 + reach],
                &row_b[x1..x1 + reach],
                &row_b[x2..x2 + reach],
                &row_b[x3..x3 + reach],
                taps01,
                taps23
            );
            place_b = put_four::<C>(place_b, px_b);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn four_pixels<const C: usize>(sums01: __m256i, sums23: __m256i, shift: __m128i) -> __m128i {
        let words = _mm256_packs_epi32(
            _mm256_sra_epi32(sums01, shift),
            _mm256_sra_epi32(sums23, shift),
        );
        let in_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let pixels = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(words, _mm256_setzero_si256()),
            in_order,
        ));
        if C == 4 {
            pixels
        } else {
            let closed = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
            _mm_shuffle_epi8(pixels, closed)
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn put_four<const C: usize>(place: &mut [u8], bytes: __m128i) -> &mut [u8] {
        if let Some(sixteen) = place.first_chunk_mut::<16>() {
            // The bytes past three-channel pixels fall on the place of the
            // next outputs, which the pass writes after these.
            store16(sixteen, bytes);
        } else {
            let mut last = [0_u8; 16];
            store16(&mut last, bytes);
            place[..4 * C].copy_from_slice(&last[..4 * C]);
        }
        &mut place[4 * C..]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair_sums_of<const C: usize, const G: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        (first, second): (__m256i, __m256i),
        half: __m256i,
    ) -> __m256i {
        let (mut sum01, mut sum23) = (half, _mm256_setzero_si256());
        for group in 0..G {
            let (Some(a), Some(b), Some(taps01), Some(taps23)) = (
                window_a[group * 4 * C..].first_chunk::<16>(),
                window_b[group * 4 * C..].first_chunk::<16>(),
                taps[group * 16..].first_chunk::<8>(),
                taps[group * 16 + 8..].first_chunk::<8>(),
            ) else {
                break;
            };
            let pixels = _mm256_set_m128i(load16(b), load16(a));
            sum01 = _mm256_add_epi32(
                sum01,
                _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, first), lanes(taps01)),
            );
            sum23 = _mm256_add_epi32(
                sum23,
                _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, second), lanes(taps23)),
            );
        }
        _mm256_add_epi32(sum01, sum23)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn whole_pair_madd(
        a: &[u8; 16],
        b: &[u8; 16],
        taps01: &[i32; 8],
        taps23: &[i32; 8],
        (first, second): (__m256i, __m256i),
        sum01: &mut __m256i,
        sum23: &mut __m256i,
    ) {
        let pixels = _mm256_set_m128i(load16(b), load16(a));
        *sum01 = _mm256_add_epi32(
            *sum01,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, first), lanes(taps01)),
        );
        *sum23 = _mm256_add_epi32(
            *sum23,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, second), lanes(taps23)),
        );
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "two rows' source loads, shared taps, shuffles, and accumulators"
    )]
    fn whole_pair_madd_two(
        a0: &[u8; 16],
        a1: &[u8; 16],
        b0: &[u8; 16],
        b1: &[u8; 16],
        taps01: &[i32; 8],
        taps23: &[i32; 8],
        (first, second): (__m256i, __m256i),
        sa01: &mut __m256i,
        sa23: &mut __m256i,
        sb01: &mut __m256i,
        sb23: &mut __m256i,
    ) {
        let w01 = lanes(taps01);
        let w23 = lanes(taps23);
        let pa = _mm256_set_m128i(load16(a1), load16(a0));
        let pb = _mm256_set_m128i(load16(b1), load16(b0));
        *sa01 = _mm256_add_epi32(
            *sa01,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pa, first), w01),
        );
        *sa23 = _mm256_add_epi32(
            *sa23,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pa, second), w23),
        );
        *sb01 = _mm256_add_epi32(
            *sb01,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pb, first), w01),
        );
        *sb23 = _mm256_add_epi32(
            *sb23,
            _mm256_madd_epi16(_mm256_shuffle_epi8(pb, second), w23),
        );
    }

    /// Unreachable, retained only for the `G = 0` arm of `h_whole_fours_of` so the fixed-group
    /// codegen stays identical.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair_sums<const C: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        (first, second): (__m256i, __m256i),
        half: __m256i,
    ) -> __m256i {
        let (mut sum01, mut sum23) = (half, _mm256_setzero_si256());
        let groups = taps.as_chunks::<8>().0.as_chunks::<2>().0;
        for (group, [taps01, taps23]) in groups.iter().enumerate() {
            let (Some(a), Some(b)) = (
                window_a[group * 4 * C..].first_chunk::<16>(),
                window_b[group * 4 * C..].first_chunk::<16>(),
            ) else {
                break;
            };
            let pixels = _mm256_set_m128i(load16(b), load16(a));
            sum01 = _mm256_add_epi32(
                sum01,
                _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, first), lanes(taps01)),
            );
            sum23 = _mm256_add_epi32(
                sum23,
                _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, second), lanes(taps23)),
            );
        }
        _mm256_add_epi32(sum01, sum23)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair_sums_one_long<const C: usize>(
        window_a: &[u8],
        window_b: &[u8],
        taps: &[i32],
        shuffles: (__m256i, __m256i),
        half: __m256i,
    ) -> __m256i {
        debug_assert!(
            {
                let span = (taps.len() / 16)
                    .checked_sub(1)
                    .map_or(0, |groups| 4 * C * groups + 16);
                window_a.len() == span && window_b.len() == span
            },
            "pair_sums_one_long reads windows sized to their taps"
        );
        let (mut sum01, mut sum23) = (half, _mm256_setzero_si256());
        if C == 4 {
            for ((a, b), [t01, t23]) in window_a
                .as_chunks::<16>()
                .0
                .iter()
                .zip(window_b.as_chunks::<16>().0)
                .zip(taps.as_chunks::<8>().0.as_chunks::<2>().0)
            {
                whole_pair_madd(a, b, t01, t23, shuffles, &mut sum01, &mut sum23);
            }
            return _mm256_add_epi32(sum01, sum23);
        }
        let shuffles_hi = (paired_shifted::<3>(0, 4), paired_shifted::<3>(1, 4));
        let (a_quads, a_rem) = window_a.as_chunks::<48>();
        let (b_quads, b_rem) = window_b.as_chunks::<48>();
        let (t_quads, t_rem) = taps.as_chunks::<64>();
        for ((a48, b48), t64) in a_quads.iter().zip(b_quads).zip(t_quads) {
            let tg = t64.as_chunks::<8>().0.as_chunks::<2>().0;
            if let (Some(a), Some(b)) = (a48.first_chunk::<16>(), b48.first_chunk::<16>()) {
                whole_pair_madd(a, b, &tg[0][0], &tg[0][1], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[12..].first_chunk::<16>(), b48[12..].first_chunk::<16>())
            {
                whole_pair_madd(a, b, &tg[1][0], &tg[1][1], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[24..].first_chunk::<16>(), b48[24..].first_chunk::<16>())
            {
                whole_pair_madd(a, b, &tg[2][0], &tg[2][1], shuffles, &mut sum01, &mut sum23);
            }
            if let (Some(a), Some(b)) =
                (a48[32..].first_chunk::<16>(), b48[32..].first_chunk::<16>())
            {
                whole_pair_madd(
                    a,
                    b,
                    &tg[3][0],
                    &tg[3][1],
                    shuffles_hi,
                    &mut sum01,
                    &mut sum23,
                );
            }
        }
        whole_rem_3ch!(
            t_rem.as_chunks::<8>().0.as_chunks::<2>().0,
            (a_rem, b_rem),
            |a, b; pair| {
                whole_pair_madd(a, b, &pair[0], &pair[1], shuffles, &mut sum01, &mut sum23);
            }
        );
        _mm256_add_epi32(sum01, sum23)
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn h_whole_fours_one_long<const C: usize>(
        row: &[u8],
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let groups = split.pairs / 2;
        let per_two = 16 * groups;
        let taps = split.wide[outputs.start / 2 * per_two..outputs.end / 2 * per_two]
            .chunks_exact(2 * per_two);
        let mut place = &mut out[outputs.start * C..];
        for (bounds, taps) in kernel.bounds[outputs.start..outputs.end]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(taps)
        {
            let (taps01, taps23) = taps.split_at(per_two);
            let g01 = bounds[0].1.max(bounds[1].1).div_ceil(4);
            let g23 = bounds[2].1.max(bounds[3].1).div_ceil(4);
            let span01 = if g01 == 0 { 0 } else { 4 * C * (g01 - 1) + 16 };
            let span23 = if g23 == 0 { 0 } else { 4 * C * (g23 - 1) + 16 };
            let (at0, at1, at2, at3) = (
                bounds[0].0 * C,
                bounds[1].0 * C,
                bounds[2].0 * C,
                bounds[3].0 * C,
            );
            let sums01 = pair_sums_one_long::<C>(
                &row[at0..at0 + span01],
                &row[at1..at1 + span01],
                &taps01[..16 * g01],
                shuffles,
                half,
            );
            let sums23 = pair_sums_one_long::<C>(
                &row[at2..at2 + span23],
                &row[at3..at3 + span23],
                &taps23[..16 * g23],
                shuffles,
                half,
            );
            place = put_four::<C>(place, four_pixels::<C>(sums01, sums23, shift));
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn pair_sums_two_long<const C: usize>(
        win_a0: &[u8],
        win_a1: &[u8],
        win_b0: &[u8],
        win_b1: &[u8],
        taps: &[i32],
        shuffles: (__m256i, __m256i),
        half: __m256i,
    ) -> (__m256i, __m256i) {
        debug_assert!(
            {
                let span = (taps.len() / 16)
                    .checked_sub(1)
                    .map_or(0, |groups| 4 * C * groups + 16);
                win_a0.len() == span
                    && win_a1.len() == span
                    && win_b0.len() == span
                    && win_b1.len() == span
            },
            "pair_sums_two_long reads windows sized to their taps"
        );
        let (mut sa01, mut sa23) = (half, _mm256_setzero_si256());
        let (mut sb01, mut sb23) = (half, _mm256_setzero_si256());
        if C == 4 {
            for ((((a0, a1), b0), b1), [t01, t23]) in win_a0
                .as_chunks::<16>()
                .0
                .iter()
                .zip(win_a1.as_chunks::<16>().0)
                .zip(win_b0.as_chunks::<16>().0)
                .zip(win_b1.as_chunks::<16>().0)
                .zip(taps.as_chunks::<8>().0.as_chunks::<2>().0)
            {
                whole_pair_madd_two(
                    a0, a1, b0, b1, t01, t23, shuffles, &mut sa01, &mut sa23, &mut sb01, &mut sb23,
                );
            }
            return (_mm256_add_epi32(sa01, sa23), _mm256_add_epi32(sb01, sb23));
        }
        let shuffles_hi = (paired_shifted::<3>(0, 4), paired_shifted::<3>(1, 4));
        let (a0_q, a0_r) = win_a0.as_chunks::<48>();
        let (a1_q, a1_r) = win_a1.as_chunks::<48>();
        let (b0_q, b0_r) = win_b0.as_chunks::<48>();
        let (b1_q, b1_r) = win_b1.as_chunks::<48>();
        let (t_q, t_r) = taps.as_chunks::<64>();
        for ((((a0, a1), b0), b1), t64) in a0_q.iter().zip(a1_q).zip(b0_q).zip(b1_q).zip(t_q) {
            let tg = t64.as_chunks::<8>().0.as_chunks::<2>().0;
            if let (Some(ca0), Some(ca1), Some(cb0), Some(cb1)) = (
                a0.first_chunk::<16>(),
                a1.first_chunk::<16>(),
                b0.first_chunk::<16>(),
                b1.first_chunk::<16>(),
            ) {
                whole_pair_madd_two(
                    ca0, ca1, cb0, cb1, &tg[0][0], &tg[0][1], shuffles, &mut sa01, &mut sa23,
                    &mut sb01, &mut sb23,
                );
            }
            if let (Some(ca0), Some(ca1), Some(cb0), Some(cb1)) = (
                a0[12..].first_chunk::<16>(),
                a1[12..].first_chunk::<16>(),
                b0[12..].first_chunk::<16>(),
                b1[12..].first_chunk::<16>(),
            ) {
                whole_pair_madd_two(
                    ca0, ca1, cb0, cb1, &tg[1][0], &tg[1][1], shuffles, &mut sa01, &mut sa23,
                    &mut sb01, &mut sb23,
                );
            }
            if let (Some(ca0), Some(ca1), Some(cb0), Some(cb1)) = (
                a0[24..].first_chunk::<16>(),
                a1[24..].first_chunk::<16>(),
                b0[24..].first_chunk::<16>(),
                b1[24..].first_chunk::<16>(),
            ) {
                whole_pair_madd_two(
                    ca0, ca1, cb0, cb1, &tg[2][0], &tg[2][1], shuffles, &mut sa01, &mut sa23,
                    &mut sb01, &mut sb23,
                );
            }
            if let (Some(ca0), Some(ca1), Some(cb0), Some(cb1)) = (
                a0[32..].first_chunk::<16>(),
                a1[32..].first_chunk::<16>(),
                b0[32..].first_chunk::<16>(),
                b1[32..].first_chunk::<16>(),
            ) {
                whole_pair_madd_two(
                    ca0,
                    ca1,
                    cb0,
                    cb1,
                    &tg[3][0],
                    &tg[3][1],
                    shuffles_hi,
                    &mut sa01,
                    &mut sa23,
                    &mut sb01,
                    &mut sb23,
                );
            }
        }
        whole_rem_3ch!(
            t_r.as_chunks::<8>().0.as_chunks::<2>().0,
            (a0_r, a1_r, b0_r, b1_r),
            |ca0, ca1, cb0, cb1; pair| {
                whole_pair_madd_two(
                    ca0, ca1, cb0, cb1, &pair[0], &pair[1], shuffles, &mut sa01, &mut sa23,
                    &mut sb01, &mut sb23,
                );
            }
        );
        (_mm256_add_epi32(sa01, sa23), _mm256_add_epi32(sb01, sb23))
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn h_whole_fours_two_long<const C: usize>(
        row_a: &[u8],
        row_b: &[u8],
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out_a: &mut [u8],
        out_b: &mut [u8],
    ) {
        let shuffles = (paired::<C>(0), paired::<C>(1));
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let groups = split.pairs / 2;
        let per_two = 16 * groups;
        let taps = split.wide[outputs.start / 2 * per_two..outputs.end / 2 * per_two]
            .chunks_exact(2 * per_two);
        let mut place_a = &mut out_a[outputs.start * C..];
        let mut place_b = &mut out_b[outputs.start * C..];
        for (bounds, taps) in kernel.bounds[outputs.start..outputs.end]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(taps)
        {
            let (taps01, taps23) = taps.split_at(per_two);
            let mut sa = [_mm256_setzero_si256(); 2];
            let mut sb = [_mm256_setzero_si256(); 2];
            for (slot, (pair_bounds, pair_taps)) in bounds
                .as_chunks::<2>()
                .0
                .iter()
                .zip([taps01, taps23])
                .enumerate()
            {
                let g = pair_bounds[0].1.max(pair_bounds[1].1).div_ceil(4);
                let span = if g == 0 { 0 } else { 4 * C * (g - 1) + 16 };
                let (at0, at1) = (pair_bounds[0].0 * C, pair_bounds[1].0 * C);
                (sa[slot], sb[slot]) = pair_sums_two_long::<C>(
                    &row_a[at0..at0 + span],
                    &row_a[at1..at1 + span],
                    &row_b[at0..at0 + span],
                    &row_b[at1..at1 + span],
                    &pair_taps[..16 * g],
                    shuffles,
                    half,
                );
            }
            place_a = put_four::<C>(place_a, four_pixels::<C>(sa[0], sa[1], shift));
            place_b = put_four::<C>(place_b, four_pixels::<C>(sb[0], sb[1], shift));
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn lanes(&[a, b, c, d, e, f, g, h]: &[i32; 8]) -> __m256i {
        _mm256_setr_epi32(a, b, c, d, e, f, g, h)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_whole_levels(
        row: &[u8],
        origin: usize,
        outputs: Range<usize>,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) {
        let half = kernel.half();
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let halves = _mm256_set1_epi32(half);
        let mut next = outputs.start;
        while next + 4 <= outputs.end {
            let sums = |x: usize| level_sums(row, origin, x, kernel, split);
            let folded = _mm256_hadd_epi32(
                _mm256_hadd_epi32(sums(next), sums(next + 1)),
                _mm256_hadd_epi32(sums(next + 2), sums(next + 3)),
            );
            out[next..next + 4].copy_from_slice(&four_levels(folded, halves, shift));
            next += 4;
        }
        while next < outputs.end {
            let sums = level_sums(row, origin, next, kernel, split);
            let four = _mm_add_epi32(
                _mm256_castsi256_si128(sums),
                _mm256_extracti128_si256::<1>(sums),
            );
            let two = _mm_add_epi32(four, _mm_shuffle_epi32::<0b00_00_11_10>(four));
            let one = _mm_add_epi32(two, _mm_shuffle_epi32::<0b00_00_00_01>(two));
            out[next] = kernel.clip8(half + _mm_cvtsi128_si32(one));
            next += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn four_levels(folded: __m256i, halves: __m256i, shift: __m128i) -> [u8; 4] {
        let four = _mm256_add_epi32(folded, _mm256_permute4x64_epi64::<0b01_00_11_10>(folded));
        let shifted = _mm256_sra_epi32(_mm256_add_epi32(four, halves), shift);
        let bytes =
            _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), _mm256_setzero_si256());
        _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes()
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_near_levels(
        row: &[u8],
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) -> usize {
        match split.pairs / 8 {
            1 => h_near_levels_of::<1>(row, near, kernel, split, out),
            2 => h_near_levels_of::<2>(row, near, kernel, split, out),
            3 => h_near_levels_of::<3>(row, near, kernel, split, out),
            4 => h_near_levels_of::<4>(row, near, kernel, split, out),
            _ => return 0,
        }
        near
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_near_levels_of<const L: usize>(
        row: &[u8],
        near: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        out: &mut [u8],
    ) {
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let halves = _mm256_set1_epi32(kernel.half());
        let reach = 16 * L;
        let fours = split.fours[..near / 4].iter();
        let taps = split.lo[..near * 8 * L].chunks_exact(32 * L);
        let places = out[..near].as_chunks_mut::<4>().0;
        for ((four, taps), place) in fours.zip(taps).zip(places) {
            let base = four.base as usize;
            let read = &row[base..base + NEAR_STEPS + reach];
            let sums = |output: usize, step: u8| {
                let from = usize::from(step);
                level_sums_of::<L>(
                    &read[from..from + reach],
                    &taps[output * 8 * L..(output + 1) * 8 * L],
                )
            };
            let [step1, step2, step3] = four.steps;
            let folded = _mm256_hadd_epi32(
                _mm256_hadd_epi32(sums(0, 0), sums(1, step1)),
                _mm256_hadd_epi32(sums(2, step2), sums(3, step3)),
            );
            *place = four_levels(folded, halves, shift);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn level_sums_of<const L: usize>(window: &[u8], taps: &[i32]) -> __m256i {
        let mut sums = _mm256_setzero_si256();
        for sixteen in 0..L {
            let (Some(levels), Some(taps)) = (
                window[16 * sixteen..].first_chunk::<16>(),
                taps[8 * sixteen..].first_chunk::<8>(),
            ) else {
                break;
            };
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(widened(levels), lanes(taps)));
        }
        sums
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn level_sums(
        row: &[u8],
        origin: usize,
        x: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
    ) -> __m256i {
        let at = kernel.bounds[x].0 - origin;
        let window = &row[at..at + 2 * split.pairs];
        let taps = &split.lo[x * split.pairs..(x + 1) * split.pairs];
        let mut sums = _mm256_setzero_si256();
        for (levels, taps) in window
            .as_chunks::<16>()
            .0
            .iter()
            .zip(taps.as_chunks::<8>().0)
        {
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(widened(levels), lanes(taps)));
        }
        sums
    }

    #[inline]
    fn spread(row: &[u8], rgbx: &mut [u8]) {
        let (wide, _) = rgbx.split_at_mut(4 * row.len());
        for (wide, &level) in wide.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            *wide = u32::from(level).to_le_bytes();
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store16(out: &mut [u8; 16], bytes: __m128i) {
        // SAFETY: the array is exactly 16 bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), bytes) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn h_outputs<const C: usize>(
        row_a: &[u8],
        row_b: &[u8],
        kernel: &FixedKernel,
        split: &SplitTaps,
        out_a: &mut [u8],
        mut out_b: Option<&mut [u8]>,
    ) {
        let first = _mm256_setr_epi8(
            0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1, 0, -1, 4, -1, 1, -1, 5, -1, 2,
            -1, 6, -1, 3, -1, 7, -1,
        );
        let second = _mm256_setr_epi8(
            8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, 11, -1, 15, -1, 8, -1, 12, -1, 9, -1, 13,
            -1, 10, -1, 14, -1, 11, -1, 15, -1,
        );
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm256_setzero_si256();
        for (x, &(x0, n)) in kernel.bounds.iter().enumerate() {
            let groups = n.div_ceil(4);
            let hi = &split.hi[x * split.pairs..x * split.pairs + 2 * groups];
            let lo = &split.lo[x * split.pairs..x * split.pairs + 2 * groups];
            let source_a = &row_a[x0 * 4..(x0 + 4 * groups) * 4];
            let source_b = &row_b[x0 * 4..(x0 + 4 * groups) * 4];
            let mut sum_hi = zero;
            let mut sum_lo = half;
            for (((a, b), hi), lo) in source_a
                .as_chunks::<16>()
                .0
                .iter()
                .zip(source_b.as_chunks::<16>().0)
                .zip(hi.as_chunks::<2>().0)
                .zip(lo.as_chunks::<2>().0)
            {
                let pixels = _mm256_set_m128i(load16(b), load16(a));
                let pixels01 = _mm256_shuffle_epi8(pixels, first);
                let pixels23 = _mm256_shuffle_epi8(pixels, second);
                sum_hi = _mm256_add_epi32(
                    sum_hi,
                    _mm256_madd_epi16(pixels01, _mm256_set1_epi32(hi[0])),
                );
                sum_lo = _mm256_add_epi32(
                    sum_lo,
                    _mm256_madd_epi16(pixels01, _mm256_set1_epi32(lo[0])),
                );
                sum_hi = _mm256_add_epi32(
                    sum_hi,
                    _mm256_madd_epi16(pixels23, _mm256_set1_epi32(hi[1])),
                );
                sum_lo = _mm256_add_epi32(
                    sum_lo,
                    _mm256_madd_epi16(pixels23, _mm256_set1_epi32(lo[1])),
                );
            }
            let shifted = recombined(sum_hi, sum_lo, shift);
            let bytes = _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), zero);
            store::<C>(
                out_a,
                x,
                _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes(),
            );
            if let Some(out_b) = out_b.as_deref_mut() {
                store::<C>(
                    out_b,
                    x,
                    _mm_cvtsi128_si32(_mm256_extracti128_si256::<1>(bytes)).to_le_bytes(),
                );
            }
        }
    }

    /// A four-byte write when the bytes behind the pixel's own are in the row (the next outputs
    /// write them again), else the pixel's own `C`.
    #[inline]
    fn store<const C: usize>(out_row: &mut [u8], x: usize, word: [u8; 4]) {
        let at = x * C;
        if C == 4 || at + 4 <= out_row.len() {
            out_row[at..at + 4].copy_from_slice(&word);
        } else {
            out_row[at..at + C].copy_from_slice(&word[..C]);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn recombined(sum_hi: __m256i, sum_lo: __m256i, shift: __m128i) -> __m256i {
        _mm256_sra_epi32(
            _mm256_add_epi32(
                _mm256_slli_epi32::<{ SPLIT_LOW_BITS as i32 }>(sum_hi),
                sum_lo,
            ),
            shift,
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load16(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: the array is exactly 16 bytes.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) }
    }

    const V_BAND_WIDE_MIN_ROW: usize = 64;
    const V_CONST_MAX_PAIRS: usize = 4;
    const V_WHOLE_WIDE_MIN_PAIRS: usize = V_CONST_MAX_PAIRS + 1;
    const V_WHOLE_WIDE_MAX_PAIRS: usize = 7;
    const _: () = assert!(V_WHOLE_WIDE_MIN_PAIRS == 5 && V_WHOLE_WIDE_MAX_PAIRS == 7);

    const V_PACK_PERMUTE: i32 = 0b11_01_10_00;

    #[target_feature(enable = "avx2")]
    pub(super) fn v_band(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        if row_len >= V_BAND_WIDE_MIN_ROW {
            if split.whole
                && (V_WHOLE_WIDE_MIN_PAIRS..=V_WHOLE_WIDE_MAX_PAIRS).contains(&split.pairs)
            {
                v_band_wide_whole_57(src, first_row, kernel, split, row_len, y0, band);
            } else {
                v_band_wide(src, first_row, kernel, split, row_len, y0, band);
            }
        } else {
            v_band_narrow(src, first_row, kernel, split, row_len, y0, band);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn v_band_narrow(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        if split.whole {
            v_rows_narrow::<true>(src, first_row, kernel, split, row_len, y0, band);
        } else {
            v_rows_narrow::<false>(src, first_row, kernel, split, row_len, y0, band);
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_rows_narrow<const WHOLE: bool>(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        let half = _mm256_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm256_setzero_si256();
        for (i, out_row) in band.chunks_exact_mut(row_len).enumerate() {
            let (start, n) = kernel.bounds[y0 + i];
            let start = start - first_row;
            let pairs = n.div_ceil(2);
            let lo = &split.lo[i * split.pairs..i * split.pairs + pairs];
            let hi = if WHOLE {
                lo
            } else {
                &split.hi[i * split.pairs..i * split.pairs + pairs]
            };
            let (chunks, rest) = out_row.as_chunks_mut::<32>();
            for (x, out) in chunks.iter_mut().enumerate() {
                let mut sums_hi = [zero; 4];
                let mut sums_lo = [half; 4];
                for (k, (&hi, &lo)) in hi.iter().zip(lo).enumerate() {
                    let row_a = start + 2 * k;
                    let row_b = (row_a + 1).min(start + n - 1);
                    let a = src[row_a * row_len + x * 32..][..32].as_chunks::<16>().0;
                    let b = src[row_b * row_len + x * 32..][..32].as_chunks::<16>().0;
                    let (a0, a1) = (widened(&a[0]), widened(&a[1]));
                    let (b0, b1) = (widened(&b[0]), widened(&b[1]));
                    // Each unpack interleaves columns (0..4, 8..12) then (4..8, 12..16)
                    // within each 16-byte half; V_PACK_PERMUTE restores sequential order.
                    let columns = [
                        _mm256_unpacklo_epi16(a0, b0),
                        _mm256_unpackhi_epi16(a0, b0),
                        _mm256_unpacklo_epi16(a1, b1),
                        _mm256_unpackhi_epi16(a1, b1),
                    ];
                    let (hi, lo) = (_mm256_set1_epi32(hi), _mm256_set1_epi32(lo));
                    for ((sum_hi, sum_lo), columns) in
                        sums_hi.iter_mut().zip(&mut sums_lo).zip(columns)
                    {
                        if !WHOLE {
                            *sum_hi = _mm256_add_epi32(*sum_hi, _mm256_madd_epi16(columns, hi));
                        }
                        *sum_lo = _mm256_add_epi32(*sum_lo, _mm256_madd_epi16(columns, lo));
                    }
                }
                let [s0, s1, s2, s3] = std::array::from_fn(|q| {
                    if WHOLE {
                        _mm256_sra_epi32(sums_lo[q], shift)
                    } else {
                        recombined(sums_hi[q], sums_lo[q], shift)
                    }
                });
                let bytes =
                    _mm256_packus_epi16(_mm256_packs_epi32(s0, s1), _mm256_packs_epi32(s2, s3));
                store32(out, _mm256_permute4x64_epi64::<V_PACK_PERMUTE>(bytes));
            }
            let done = chunks.len() * 32;
            for (j, out) in rest.iter_mut().enumerate() {
                let column = done + j;
                let mut sum = kernel.half();
                for (k, &tap) in kernel.taps[y0 + i].iter().take(n).enumerate() {
                    sum += i32::from(src[(start + k) * row_len + column]) * tap;
                }
                *out = kernel.clip8(sum);
            }
        }
    }

    #[cfg(test)]
    thread_local! {
        static V_ROW_CONST_14_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static V_ROW_P57_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static V_ROW_P57_SUB5_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static V_ROW_GENERAL_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static V_ROW_FALLBACK_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn v_band_wide(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        if row_len < V_BAND_WIDE_MIN_ROW {
            debug_assert!(false, "row_len < V_BAND_WIDE_MIN_ROW");
            v_band_narrow(src, first_row, kernel, split, row_len, y0, band);
            return;
        }
        if split.whole {
            v_rows::<true>(src, first_row, kernel, split, row_len, y0, band);
        } else {
            v_rows::<false>(src, first_row, kernel, split, row_len, y0, band);
        }
    }

    /// Shared constant-pair vertical row body expanded into both `v_row_const` and
    /// `v_row_const_whole_57` so each keeps a single caller (avoiding LLVM un-inlining `P = 4`
    /// out of `v_band_wide` under Cargo's default release profile).
    macro_rules! v_row_const_body {
        ($whole:expr, $p:ident, $src:expr, $row_len:expr, $start:expr, $n:expr, $hi:expr, $lo:expr, $half:expr, $shift:expr, $chunks:expr) => {{
            let mut rem = &$src[$start * $row_len..][..$n * $row_len];
            let mut pairs_a: [&[[u8; 32]]; $p] = [&[]; $p];
            let mut pairs_b: [&[[u8; 32]]; $p] = [&[]; $p];
            for k in 0..$p {
                if rem.len() < $row_len {
                    debug_assert!(false, "short window");
                    return false;
                }
                let (ra, after_a) = rem.split_at($row_len);
                let (rb, next) = if after_a.len() >= $row_len {
                    after_a.split_at($row_len)
                } else {
                    (ra, after_a)
                };
                rem = next;
                pairs_a[k] = ra.as_chunks::<32>().0;
                pairs_b[k] = rb.as_chunks::<32>().0;
            }
            let n_chunks = $chunks.len();
            if (0..$p).any(|k| pairs_a[k].len() < n_chunks || pairs_b[k].len() < n_chunks) {
                debug_assert!(false, "short row");
                return false;
            }
            let zero = _mm256_setzero_si256();
            let tap_lo: [__m256i; $p] = std::array::from_fn(|k| _mm256_set1_epi32($lo[k]));
            let tap_hi: [__m256i; $p] = std::array::from_fn(|k| {
                if $whole {
                    zero
                } else {
                    _mm256_set1_epi32($hi[k])
                }
            });
            for (x, out) in $chunks.iter_mut().enumerate() {
                let (mut sums_hi, mut sums_lo) = ([zero; 4], [$half; 4]);
                for k in 0..$p {
                    let cols = v_pair_cols(v_widen_32(&pairs_a[k][x]), v_widen_32(&pairs_b[k][x]));
                    v_madd_cols::<$whole>(cols, tap_hi[k], tap_lo[k], &mut sums_hi, &mut sums_lo);
                }
                store32(out, v_pack_32::<$whole>(sums_hi, sums_lo, $shift));
            }
            true
        }};
    }

    /// Whole-tap constant-pair row kernel owned exclusively by `v_band_wide_whole_57`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_row_const_whole_57<const P: usize>(
        src: &[u8],
        row_len: usize,
        (start, n): (usize, usize),
        lo: &[i32],
        (half, shift): (__m256i, __m128i),
        chunks: &mut [[u8; 32]],
    ) -> bool {
        v_row_const_body!(true, P, src, row_len, start, n, lo, lo, half, shift, chunks)
    }

    /// Out-of-line whole-tap vertical band pass for kernels with 5 to 7 tap pairs, kept separate
    /// from `v_rows` so `v_band_wide`'s 1-to-4-pair codegen compiles unchanged.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn v_band_wide_whole_57(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        assert!(
            row_len >= V_BAND_WIDE_MIN_ROW
                && split.whole
                && (V_WHOLE_WIDE_MIN_PAIRS..=V_WHOLE_WIDE_MAX_PAIRS).contains(&split.pairs),
            "v_band_wide_whole_57 requires wide rows and whole taps with 5 to 7 pairs"
        );
        let round = (
            _mm256_set1_epi32(kernel.half()),
            _mm_cvtsi32_si128(kernel.precision as i32),
        );
        let (mut rest_band, mut i, mut tap_off) = (band, 0, 0);
        while rest_band.len() >= row_len {
            let (start, n) = kernel.bounds[y0 + i];
            let (start, pairs) = (start - first_row, n.div_ceil(2));
            let lo = &split.lo[tap_off..tap_off + pairs];
            let (out_row, next) = rest_band.split_at_mut(row_len);
            rest_band = next;
            let wrote = {
                let (chunks, rest) = out_row.as_chunks_mut::<32>();
                let row = (start, n);
                let ok = match pairs {
                    1 => {
                        let ok = v_row_const_whole_57::<1>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_SUB5_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    2 => {
                        let ok = v_row_const_whole_57::<2>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_SUB5_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    3 => {
                        let ok = v_row_const_whole_57::<3>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_SUB5_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    4 => {
                        let ok = v_row_const_whole_57::<4>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_SUB5_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    5 => {
                        let ok = v_row_const_whole_57::<5>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    6 => {
                        let ok = v_row_const_whole_57::<6>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    7 => {
                        let ok = v_row_const_whole_57::<7>(src, row_len, row, lo, round, chunks);
                        #[cfg(test)]
                        if ok {
                            V_ROW_P57_CALLS.with(|c| c.set(c.get() + 1));
                        }
                        ok
                    }
                    _ => {
                        debug_assert_eq!(pairs, 0, "v_band_wide_whole_57 covers 1..=7 pairs");
                        false
                    }
                };
                if ok && !rest.is_empty() {
                    let done = chunks.len() * 32;
                    v_row_tail(src, kernel, row_len, (start, n, y0 + i, done), rest);
                }
                ok
            };
            if !wrote {
                v_band_fallback(src, kernel, (first_row, row_len, y0 + i), out_row);
            }
            i += 1;
            tap_off += split.pairs;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_pack_32<const WHOLE: bool>(
        sums_hi: [__m256i; 4],
        sums_lo: [__m256i; 4],
        shift: __m128i,
    ) -> __m256i {
        let [s0, s1, s2, s3] = std::array::from_fn(|q| {
            if WHOLE {
                _mm256_sra_epi32(sums_lo[q], shift)
            } else {
                recombined(sums_hi[q], sums_lo[q], shift)
            }
        });
        let bytes = _mm256_packus_epi16(_mm256_packs_epi32(s0, s1), _mm256_packs_epi32(s2, s3));
        _mm256_permute4x64_epi64::<V_PACK_PERMUTE>(bytes)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_widen_32(chunk: &[u8; 32]) -> (__m256i, __m256i) {
        let halves = chunk.as_chunks::<16>().0;
        (widened(&halves[0]), widened(&halves[1]))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_pair_cols(a: (__m256i, __m256i), b: (__m256i, __m256i)) -> [__m256i; 4] {
        [
            _mm256_unpacklo_epi16(a.0, b.0),
            _mm256_unpackhi_epi16(a.0, b.0),
            _mm256_unpacklo_epi16(a.1, b.1),
            _mm256_unpackhi_epi16(a.1, b.1),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_madd_cols<const WHOLE: bool>(
        cols: [__m256i; 4],
        hi: __m256i,
        lo: __m256i,
        sums_hi: &mut [__m256i; 4],
        sums_lo: &mut [__m256i; 4],
    ) {
        for q in 0..4 {
            if !WHOLE {
                sums_hi[q] = _mm256_add_epi32(sums_hi[q], _mm256_madd_epi16(cols[q], hi));
            }
            sums_lo[q] = _mm256_add_epi32(sums_lo[q], _mm256_madd_epi16(cols[q], lo));
        }
    }

    /// Returns `false` if a slice invariant fails so the caller falls back rather than leaving
    /// chunks unwritten.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_row_const<const WHOLE: bool, const P: usize>(
        src: &[u8],
        row_len: usize,
        (start, n): (usize, usize),
        (hi, lo): (&[i32], &[i32]),
        (half, shift): (__m256i, __m128i),
        chunks: &mut [[u8; 32]],
    ) -> bool {
        v_row_const_body!(WHOLE, P, src, row_len, start, n, hi, lo, half, shift, chunks)
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_two_rows_4tap_same(
        src: &[u8],
        row_len: usize,
        start: usize,
        (lo_a, lo_b): (&[i32], &[i32]),
        (half, shift): (__m256i, __m128i),
        (out_a, out_b): (&mut [[u8; 32]], &mut [[u8; 32]]),
    ) -> bool {
        let win = &src[start * row_len..][..4 * row_len];
        let (r0_bytes, win) = win.split_at(row_len);
        let (r1_bytes, win) = win.split_at(row_len);
        let (r2_bytes, r3_bytes) = win.split_at(row_len);
        let r0 = r0_bytes.as_chunks::<32>().0;
        let r1 = r1_bytes.as_chunks::<32>().0;
        let r2 = r2_bytes.as_chunks::<32>().0;
        let r3 = r3_bytes.as_chunks::<32>().0;
        let n_chunks = out_a.len().min(out_b.len());
        if r0.len() < n_chunks || r1.len() < n_chunks || r2.len() < n_chunks || r3.len() < n_chunks
        {
            debug_assert!(false, "v_two_rows_4tap_same source row shorter than chunks");
            return false;
        }
        let (ta0, ta1) = (_mm256_set1_epi32(lo_a[0]), _mm256_set1_epi32(lo_a[1]));
        let (tb0, tb1) = (_mm256_set1_epi32(lo_b[0]), _mm256_set1_epi32(lo_b[1]));
        let zero = _mm256_setzero_si256();
        for x in 0..n_chunks {
            let mut sa = [half; 4];
            let mut sb = [half; 4];
            let mut dummy = [zero; 4];
            let c01 = v_pair_cols(v_widen_32(&r0[x]), v_widen_32(&r1[x]));
            v_madd_cols::<true>(c01, zero, ta0, &mut dummy, &mut sa);
            v_madd_cols::<true>(c01, zero, tb0, &mut dummy, &mut sb);
            let c23 = v_pair_cols(v_widen_32(&r2[x]), v_widen_32(&r3[x]));
            v_madd_cols::<true>(c23, zero, ta1, &mut dummy, &mut sa);
            v_madd_cols::<true>(c23, zero, tb1, &mut dummy, &mut sb);
            store32(&mut out_a[x], v_pack_32::<true>(dummy, sa, shift));
            store32(&mut out_b[x], v_pack_32::<true>(dummy, sb, shift));
        }
        true
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_row_general<const WHOLE: bool>(
        src: &[u8],
        row_len: usize,
        (start, n): (usize, usize),
        (hi, lo): (&[i32], &[i32]),
        (half, shift): (__m256i, __m128i),
        chunks: &mut [[u8; 32]],
    ) -> bool {
        let n_chunks = chunks.len();
        if n_chunks == 0 || row_len < 32 {
            debug_assert!(false, "v_row_general requires chunks and row_len >= 32");
            return false;
        }
        let (full_pairs, has_odd) = (n / 2, n & 1 != 0);
        let win = &src[start * row_len..(start + n) * row_len];
        let (stride2, last_idx) = (2 * row_len, full_pairs - 1);
        let [last_a, last_b, odd_row] = [2 * last_idx, 2 * last_idx + 1, n - 1]
            .map(|r| win[r * row_len..][..row_len].as_chunks::<32>().0);
        if [last_a, last_b, odd_row].iter().any(|r| r.len() < n_chunks) {
            debug_assert!(false, "short general row");
            return false;
        }
        let zero = _mm256_setzero_si256();
        let (lead_lo, lead_hi) = (&lo[..last_idx], &hi[..last_idx]);
        let (last_lo, last_hi) = (
            _mm256_set1_epi32(lo[last_idx]),
            if WHOLE {
                zero
            } else {
                _mm256_set1_epi32(hi[last_idx])
            },
        );
        let (odd_lo, odd_hi) = if has_odd {
            (
                _mm256_set1_epi32(lo[full_pairs]),
                if WHOLE {
                    zero
                } else {
                    _mm256_set1_epi32(hi[full_pairs])
                },
            )
        } else {
            (zero, zero)
        };
        for (x, out) in chunks.iter_mut().enumerate() {
            let (mut sums_hi, mut sums_lo) = ([zero; 4], [half; 4]);
            for (pair_bytes, (&hi_w, &lo_w)) in win[x * 32..]
                .chunks_exact(stride2)
                .zip(lead_hi.iter().zip(lead_lo))
            {
                let (ra, rb) = pair_bytes.split_at(row_len);
                let (Some(a), Some(b)) = (ra.first_chunk::<32>(), rb.first_chunk::<32>()) else {
                    debug_assert!(false, "v_row_general pair slice shorter than 32 bytes");
                    return false;
                };
                let cols = v_pair_cols(v_widen_32(a), v_widen_32(b));
                let tap_hi = if WHOLE { zero } else { _mm256_set1_epi32(hi_w) };
                v_madd_cols::<WHOLE>(
                    cols,
                    tap_hi,
                    _mm256_set1_epi32(lo_w),
                    &mut sums_hi,
                    &mut sums_lo,
                );
            }
            let cols = v_pair_cols(v_widen_32(&last_a[x]), v_widen_32(&last_b[x]));
            v_madd_cols::<WHOLE>(cols, last_hi, last_lo, &mut sums_hi, &mut sums_lo);
            if has_odd {
                let w = v_widen_32(&odd_row[x]);
                v_madd_cols::<WHOLE>(
                    v_pair_cols(w, w),
                    odd_hi,
                    odd_lo,
                    &mut sums_hi,
                    &mut sums_lo,
                );
            }
            store32(out, v_pack_32::<WHOLE>(sums_hi, sums_lo, shift));
        }
        true
    }

    #[inline(always)]
    fn v_row_tail(
        src: &[u8],
        kernel: &FixedKernel,
        row_len: usize,
        (start, n, y, done): (usize, usize, usize, usize),
        rest: &mut [u8],
    ) {
        for (j, out) in rest.iter_mut().enumerate() {
            let column = done + j;
            let mut sum = kernel.half();
            for (k, &tap) in kernel.taps[y].iter().take(n).enumerate() {
                sum += i32::from(src[(start + k) * row_len + column]) * tap;
            }
            *out = kernel.clip8(sum);
        }
    }

    #[cold]
    #[inline(never)]
    fn v_band_fallback(
        src: &[u8],
        kernel: &FixedKernel,
        (first_row, row_len, y): (usize, usize, usize),
        band: &mut [u8],
    ) {
        #[cfg(test)]
        V_ROW_FALLBACK_CALLS.with(|c| c.set(c.get() + 1));
        super::pil_v_band(src, first_row, kernel, row_len, y, band, None);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_rows<const WHOLE: bool>(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        split: &SplitTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        let round = (
            _mm256_set1_epi32(kernel.half()),
            _mm_cvtsi32_si128(kernel.precision as i32),
        );
        let (mut rest_band, mut i, mut tap_off, two_rows) = (band, 0, 0, 2 * row_len);
        while rest_band.len() >= row_len {
            let (start, n) = kernel.bounds[y0 + i];
            let (start, pairs) = (start - first_row, n.div_ceil(2));
            let lo = &split.lo[tap_off..tap_off + pairs];
            let hi = if WHOLE {
                lo
            } else {
                &split.hi[tap_off..tap_off + pairs]
            };
            if WHOLE && n == 4 && rest_band.len() >= two_rows {
                let (sb, nb) = kernel.bounds[y0 + i + 1];
                let start_b = sb - first_row;
                if nb == 4 && start_b == start {
                    let lo_b = &split.lo[tap_off + split.pairs..tap_off + split.pairs + 2];
                    let (pair_band, next) = rest_band.split_at_mut(two_rows);
                    rest_band = next;
                    let wrote = {
                        let (ra, rb) = pair_band.split_at_mut(row_len);
                        let ((ca, resta), (cb, restb)) =
                            (ra.as_chunks_mut::<32>(), rb.as_chunks_mut::<32>());
                        let ok =
                            v_two_rows_4tap_same(src, row_len, start, (lo, lo_b), round, (ca, cb));
                        if ok && !resta.is_empty() {
                            let done = ca.len() * 32;
                            v_row_tail(src, kernel, row_len, (start, 4, y0 + i, done), resta);
                            v_row_tail(src, kernel, row_len, (start_b, 4, y0 + i + 1, done), restb);
                        }
                        ok
                    };
                    if !wrote {
                        v_band_fallback(src, kernel, (first_row, row_len, y0 + i), pair_band);
                    }
                    i += 2;
                    tap_off += 2 * split.pairs;
                    continue;
                }
            }
            let (out_row, next) = rest_band.split_at_mut(row_len);
            rest_band = next;
            let wrote = {
                let (chunks, rest) = out_row.as_chunks_mut::<32>();
                let (row, taps) = ((start, n), (hi, lo));
                let ok = match pairs {
                    0 => false,
                    1 => {
                        #[cfg(test)]
                        V_ROW_CONST_14_CALLS.with(|c| c.set(c.get() + 1));
                        v_row_const::<WHOLE, 1>(src, row_len, row, taps, round, chunks)
                    }
                    2 => {
                        #[cfg(test)]
                        V_ROW_CONST_14_CALLS.with(|c| c.set(c.get() + 1));
                        v_row_const::<WHOLE, 2>(src, row_len, row, taps, round, chunks)
                    }
                    3 => {
                        #[cfg(test)]
                        V_ROW_CONST_14_CALLS.with(|c| c.set(c.get() + 1));
                        v_row_const::<WHOLE, 3>(src, row_len, row, taps, round, chunks)
                    }
                    4 => {
                        #[cfg(test)]
                        V_ROW_CONST_14_CALLS.with(|c| c.set(c.get() + 1));
                        v_row_const::<WHOLE, 4>(src, row_len, row, taps, round, chunks)
                    }
                    _ => {
                        #[cfg(test)]
                        V_ROW_GENERAL_CALLS.with(|c| c.set(c.get() + 1));
                        v_row_general::<WHOLE>(src, row_len, row, taps, round, chunks)
                    }
                };
                if ok && !rest.is_empty() {
                    let done = chunks.len() * 32;
                    v_row_tail(src, kernel, row_len, (start, n, y0 + i, done), rest);
                }
                ok
            };
            if !wrote {
                v_band_fallback(src, kernel, (first_row, row_len, y0 + i), out_row);
            }
            i += 1;
            tap_off += split.pairs;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn widened(bytes: &[u8; 16]) -> __m256i {
        _mm256_cvtepu8_epi16(load16(bytes))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store32(out: &mut [u8; 32], bytes: __m256i) {
        // SAFETY: the array is exactly 32 bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), bytes) }
    }

    #[cfg(test)]
    mod v_rows_p57_tests {
        use super::{
            super::{
                buffer_pool, resize_pil_bytes_in, Buffers, FixedKernel, HeightPass,
                KernelQuantization, PilResizeFilter, SplitTaps,
            },
            V_CONST_MAX_PAIRS, V_ROW_CONST_14_CALLS, V_ROW_FALLBACK_CALLS, V_ROW_GENERAL_CALLS,
            V_ROW_P57_CALLS, V_ROW_P57_SUB5_CALLS, V_WHOLE_WIDE_MAX_PAIRS, V_WHOLE_WIDE_MIN_PAIRS,
        };

        fn make_rows(in_h: usize, row_len: usize, seed: usize) -> Vec<u8> {
            let mut out = Vec::with_capacity(in_h * row_len);
            for y in 0..in_h {
                for x in 0..row_len {
                    let v =
                        (x.wrapping_mul(37) ^ y.wrapping_mul(103) ^ seed.wrapping_mul(19)) as u8;
                    out.push(v);
                }
            }
            out
        }

        struct BandCounts {
            pairs: usize,
            whole: bool,
            c14: usize,
            c_sub5: usize,
            c57: usize,
            cgen: usize,
            cfb: usize,
        }

        fn check_v_band(
            (in_h, out_h, row_len): (usize, usize, usize),
            (y0, rows): (usize, usize),
            filter: PilResizeFilter,
            quant: KernelQuantization,
            seed: usize,
        ) -> BandCounts {
            let kernel = FixedKernel::new(in_h, out_h, filter, quant);
            let split = SplitTaps::new(&kernel, y0, rows, 2, 2);
            let full_src = make_rows(in_h, row_len, seed);
            // Exercise `first_row > 0` whenever `y0 > 0`, matching `BandedPasses::rows`.
            let first_row = if y0 > 0 { kernel.bounds[y0].0 } else { 0 };
            let src = &full_src[first_row * row_len..];

            let mut want = vec![0x5a_u8; rows * row_len];
            HeightPass::Portable.rows(src, first_row, &kernel, row_len, y0, &mut want);

            V_ROW_CONST_14_CALLS.with(|c| c.set(0));
            V_ROW_P57_CALLS.with(|c| c.set(0));
            V_ROW_P57_SUB5_CALLS.with(|c| c.set(0));
            V_ROW_GENERAL_CALLS.with(|c| c.set(0));
            V_ROW_FALLBACK_CALLS.with(|c| c.set(0));
            let mut got = vec![0xa5_u8; rows * row_len];
            HeightPass::Avx2.rows(src, first_row, &kernel, row_len, y0, &mut got);
            let c14 = V_ROW_CONST_14_CALLS.with(std::cell::Cell::get);
            let c57 = V_ROW_P57_CALLS.with(std::cell::Cell::get);
            let c_sub5 = V_ROW_P57_SUB5_CALLS.with(std::cell::Cell::get);
            let cgen = V_ROW_GENERAL_CALLS.with(std::cell::Cell::get);
            let cfb = V_ROW_FALLBACK_CALLS.with(std::cell::Cell::get);

            assert_eq!(
                got, want,
                "portable height parity in_h={in_h} out_h={out_h} row_len={row_len} first_row={first_row} y0={y0} rows={rows} pairs={} whole={} filter={filter:?} quant={quant:?}",
                split.pairs, split.whole
            );

            let takes_p57 = row_len >= 64
                && split.whole
                && (V_WHOLE_WIDE_MIN_PAIRS..=V_WHOLE_WIDE_MAX_PAIRS).contains(&split.pairs);
            if takes_p57 {
                let want_p57 = kernel.bounds[y0..y0 + rows]
                    .iter()
                    .filter(|&&(_, n)| {
                        (V_WHOLE_WIDE_MIN_PAIRS..=V_WHOLE_WIDE_MAX_PAIRS).contains(&n.div_ceil(2))
                    })
                    .count();
                let want_sub5 = kernel.bounds[y0..y0 + rows]
                    .iter()
                    .filter(|&&(_, n)| (1..=V_CONST_MAX_PAIRS).contains(&n.div_ceil(2)))
                    .count();
                assert_eq!(
                    (c_sub5, c57, cgen, cfb),
                    (want_sub5, want_p57, 0, 0),
                    "p57 row counts in_h={in_h} out_h={out_h} row_len={row_len} pairs={} y0={y0} rows={rows}",
                    split.pairs
                );
            } else {
                assert_eq!(
                    (c_sub5, c57),
                    (0, 0),
                    "non-p57 band entered p57 path in_h={in_h} out_h={out_h} row_len={row_len} pairs={} whole={}",
                    split.pairs, split.whole
                );
            }
            BandCounts {
                pairs: split.pairs,
                whole: split.whole,
                c14,
                c_sub5,
                c57,
                cgen,
                cfb,
            }
        }

        #[test]
        fn v_rows_p57_matches_portable_across_pairs_channels_widths_and_clamped_rows() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut saw_p = [0usize; 8];
            let mut saw_tail = [false; 32];
            let mut saw_h = [false; 10];
            // Covers P = 5, 6, 7 across full outputs and every output height 1..=9 (10->2 and 9->1
            // reach P = 5; 6->2 and 3->1 below stay at P <= 3 on the non-p57 path).
            let pair_shapes: &[(usize, usize)] = &[
                (100, 46),
                (120, 42),
                (140, 44),
                (26, 9),
                (24, 8),
                (21, 7),
                (18, 6),
                (15, 5),
                (12, 4),
                (9, 3),
                (10, 2),
                (9, 1),
            ];
            for (idx, &(in_h, out_h)) in pair_shapes.iter().enumerate() {
                for rem in 0..32usize {
                    let row_len = 64 + rem + if idx % 2 == 1 { 32 } else { 0 };
                    let b = check_v_band(
                        (in_h, out_h, row_len),
                        (0, out_h),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        idx * 37 + rem,
                    );
                    if b.whole && (5..=7).contains(&b.pairs) && b.c57 > 0 {
                        saw_p[b.pairs] += 1;
                        saw_tail[row_len % 32] = true;
                        if out_h < saw_h.len() {
                            saw_h[out_h] = true;
                        }
                    }
                }
            }
            for (idx, &(in_h, out_h, want_pairs)) in
                [(6usize, 2usize, 3usize), (3, 1, 2)].iter().enumerate()
            {
                for rem in 0..32usize {
                    let row_len = 64 + rem;
                    let b = check_v_band(
                        (in_h, out_h, row_len),
                        (0, out_h),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        900 + idx * 37 + rem,
                    );
                    assert_eq!(
                        (b.pairs, b.c14, b.c_sub5, b.c57, b.cgen, b.cfb),
                        (want_pairs, out_h, 0, 0, 0, 0),
                        "short non-p57 height {in_h}->{out_h} row_len={row_len}"
                    );
                }
            }
            // Pin both sides of `V_BAND_WIDE_MIN_ROW` (63 narrow vs 64 wide) plus `first_row > 0` sub-bands.
            for &(in_h, out_h) in &[(720usize, 336usize), (1080, 378), (1080, 336)] {
                let b63 = check_v_band(
                    (in_h, out_h, 63),
                    (0, 8),
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                    in_h + 63,
                );
                assert_eq!((b63.c_sub5, b63.c57), (0, 0));
                for &row_len in &[64usize, 67, 96, 128, 131, 160] {
                    for (y0, rows) in [
                        (0, 1),
                        (0, 3),
                        (0, 8),
                        (out_h / 2, 7),
                        (out_h - 5, 5),
                        (out_h - 1, 1),
                    ] {
                        check_v_band(
                            (in_h, out_h, row_len),
                            (y0, rows),
                            PilResizeFilter::Bicubic,
                            KernelQuantization::TorchUint8,
                            in_h + y0 + row_len,
                        );
                    }
                }
            }
            // Bilinear whole-tap in P = 5..=7 (support = 1.0 -> 5x..7x downscale on out_h = 40).
            let mut saw_bilinear = false;
            for in_h in (180..=300).step_by(12) {
                let b = check_v_band(
                    (in_h, 40, 99),
                    (0, 40),
                    PilResizeFilter::Bilinear,
                    KernelQuantization::TorchUint8,
                    in_h,
                );
                if b.whole && (5..=7).contains(&b.pairs) && b.c57 > 0 {
                    saw_bilinear = true;
                }
            }
            assert!(saw_bilinear, "Bilinear never reached p57 path");
            for (p, &count) in saw_p.iter().enumerate().skip(5) {
                assert!(count > 0, "P={p} never ran through v_band_wide_whole_57");
            }
            for (h, &hit) in saw_h.iter().enumerate().skip(1) {
                assert!(
                    hit,
                    "output height {h} never ran through v_band_wide_whole_57"
                );
            }
            for (r, &hit) in saw_tail.iter().enumerate() {
                assert!(hit, "trailing byte remainder {r} never covered");
            }
        }

        #[test]
        fn v_rows_p57_gates_isolate_p4_p57_and_p8() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut crossed_45 = false;
            let mut crossed_78 = false;
            let mut prev_p = None;
            for in_h in 45..=220usize {
                let k = FixedKernel::new(
                    in_h,
                    40,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let s = SplitTaps::new(&k, 0, 40, 2, 2);
                if !s.whole {
                    continue;
                }
                let p = s.pairs;
                if prev_p == Some(4) && p == 5 {
                    crossed_45 = true;
                    let b4 = check_v_band(
                        (in_h - 1, 40, 99),
                        (0, 40),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        in_h,
                    );
                    assert_eq!((b4.pairs, b4.c57, b4.cgen), (4, 0, 0));
                    assert!(b4.c14 > 0, "P=4 must hit V_ROW_CONST_14_CALLS");
                    let b5 = check_v_band(
                        (in_h, 40, 99),
                        (0, 40),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        in_h + 1,
                    );
                    assert_eq!((b5.pairs, b5.cgen, b5.cfb), (5, 0, 0));
                    assert!(b5.c57 > 0, "P=5 must hit V_ROW_P57_CALLS");
                }
                if prev_p == Some(7) && p == 8 {
                    crossed_78 = true;
                    let b7 = check_v_band(
                        (in_h - 1, 40, 99),
                        (0, 40),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        in_h + 2,
                    );
                    assert_eq!((b7.pairs, b7.cgen, b7.cfb), (7, 0, 0));
                    assert!(b7.c57 > 0, "P=7 must hit V_ROW_P57_CALLS");
                    let b8 = check_v_band(
                        (in_h, 40, 99),
                        (0, 40),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        in_h + 3,
                    );
                    assert_eq!((b8.pairs, b8.c57), (8, 0));
                    assert!(b8.cgen > 0, "P=8 must hit V_ROW_GENERAL_CALLS");
                }
                prev_p = Some(p);
            }
            assert!(crossed_45, "never crossed 4|5 boundary");
            assert!(crossed_78, "never crossed 7|8 boundary");

            // Mixed-pair bands across dispatch edges: bicubic 1080->504 mixes 2 P=3, 178 P=4,
            // 324 P=5 rows; bicubic 1080->300 mixes 2 P=5, 180 P=7, 118 P=8 rows; Lanczos 96->40
            // mixes 2 P=4, 2 P=6, 22 P=7, 14 P=8 rows so both 1..=4 const and general arms run.
            let b_mix5 = check_v_band(
                (1080, 504, 131),
                (0, 504),
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                1584,
            );
            assert_eq!(
                (b_mix5.pairs, b_mix5.c_sub5, b_mix5.c57, b_mix5.cfb),
                (5, 180, 324, 0),
                "1080->504 mixed 3/4/5-pair rows must stay on const kernels with 0 fallbacks"
            );
            let b_mix8 = check_v_band(
                (1080, 300, 131),
                (0, 300),
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                1380,
            );
            assert_eq!(
                (
                    b_mix8.pairs,
                    b_mix8.c14,
                    b_mix8.c_sub5,
                    b_mix8.c57,
                    b_mix8.cgen,
                    b_mix8.cfb,
                ),
                (8, 0, 0, 0, 300, 0)
            );
            let b_lanczos8 = check_v_band(
                (96, 40, 131),
                (0, 40),
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
                136,
            );
            assert_eq!(
                (
                    b_lanczos8.pairs,
                    b_lanczos8.c14,
                    b_lanczos8.c_sub5,
                    b_lanczos8.c57,
                    b_lanczos8.cgen,
                    b_lanczos8.cfb,
                ),
                (8, 2, 0, 0, 38, 0),
                "Lanczos 96->40 must split 2 P=4 const rows and 38 general rows with 0 p57/fallback"
            );

            let mut saw_nonwhole = false;
            for in_h in [100usize, 120, 140] {
                let b = check_v_band(
                    (in_h, 40, 99),
                    (0, 40),
                    PilResizeFilter::Bicubic,
                    KernelQuantization::Pillow,
                    in_h + 9,
                );
                if !b.whole {
                    saw_nonwhole = true;
                    assert_eq!((b.c_sub5, b.c57), (0, 0));
                }
            }
            assert!(
                saw_nonwhole,
                "never exercised non-whole Pillow height kernel"
            );
        }

        #[test]
        fn v_rows_p57_dirty_pooled_public_resize_matches_portable() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
            // Width 261 makes every 3-channel output >= 256 KiB (336 * 261 * 3 = 263,088 B).
            for &(in_h, out_h) in &[(720usize, 336usize), (1080, 378), (1080, 336)] {
                let w = 261usize;
                let src = make_rows(in_h, w * 3, in_h);
                let k = FixedKernel::new(
                    in_h,
                    out_h,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let mut want = vec![0x5a_u8; out_h * w * 3];
                HeightPass::Portable.rows(&src, 0, &k, w * 3, 0, &mut want);
                buffer_pool::with_pool(&POOL, || {
                    let len = out_h * w * 3;
                    let mut dirty = Buffers::Pooled.output(len);
                    dirty.fill(0xa5);
                    let addr = dirty.as_ptr();
                    buffer_pool::recycle(dirty);
                    V_ROW_P57_CALLS.with(|c| c.set(0));
                    V_ROW_FALLBACK_CALLS.with(|c| c.set(0));
                    let got = resize_pil_bytes_in::<3>(
                        &src,
                        (w as u32, in_h as u32),
                        (w as u32, out_h as u32),
                        (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                        Buffers::Pooled,
                    );
                    assert_eq!(
                        got.as_ptr(),
                        addr,
                        "pooled output not reused {in_h}->{out_h}"
                    );
                    if !super::super::avx512::detected() {
                        assert!(
                            V_ROW_P57_CALLS.with(std::cell::Cell::get) > 0,
                            "pooled resize did not enter v_band_wide_whole_57 for {in_h}->{out_h}"
                        );
                        assert_eq!(V_ROW_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
                    }
                    assert_eq!(got, want, "pooled resize mismatch {in_h}->{out_h}");
                    buffer_pool::recycle(got);
                });
            }

            // 2D multi-band `BandedPasses` resize (`520x1080 -> 261x378`, `first_row > 0`, pooled `mid` + output).
            let src2 = make_rows(1080, 520 * 3, 777);
            let fresh = resize_pil_bytes_in::<3>(
                &src2,
                (520, 1080),
                (261, 378),
                (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                Buffers::Fresh,
            );
            buffer_pool::with_pool(&POOL, || {
                let len = 378 * 261 * 3;
                let mut dirty = Buffers::Pooled.output(len);
                dirty.fill(0xa5);
                let addr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                V_ROW_P57_CALLS.with(|c| c.set(0));
                V_ROW_FALLBACK_CALLS.with(|c| c.set(0));
                let got = resize_pil_bytes_in::<3>(
                    &src2,
                    (520, 1080),
                    (261, 378),
                    (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                    Buffers::Pooled,
                );
                assert_eq!(got.as_ptr(), addr, "2D banded pooled output not reused");
                if !super::super::avx512::detected() {
                    assert!(
                        V_ROW_P57_CALLS.with(std::cell::Cell::get) > 0,
                        "2D banded resize did not enter v_band_wide_whole_57"
                    );
                    assert_eq!(V_ROW_FALLBACK_CALLS.with(std::cell::Cell::get), 0);
                }
                assert_eq!(
                    got, fresh,
                    "2D banded dirty pooled resize diverged from fresh"
                );
                buffer_pool::recycle(got);
            });
        }
    }
    #[cfg(test)]
    mod paired_g1_tests {
        use super::{
            super::{
                BandScratch, FixedKernel, KernelQuantization, PilResizeFilter, SplitTaps, WidthPass,
            },
            NEAR_STEPS, PAIRED_G1_CALLS, PAIRED_G1_FAST_ITERS,
        };

        #[cfg(not(target_feature = "avx2"))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        fn invoke_pair_g1_c3(
            rows: (&[u8], &[u8]),
            fours: usize,
            near: usize,
            kernel: &FixedKernel,
            split: &SplitTaps,
            outs: (&mut [u8], &mut [u8]),
        ) {
            multiversion::target::match_target! {
                "x86_64+avx2" => {
                    super::h_whole_fours_pair_g1::<3>(rows, fours, near, kernel, split, outs);
                }
                _ => {
                    let _ = (rows, fours, near, kernel, split, outs);
                }
            }
        }

        pub(super) fn make_pixels<const C: usize>(w: usize, h: usize, seed: usize) -> Vec<u8> {
            let mut out = Vec::with_capacity(w * h * C);
            for y in 0..h {
                for x in 0..w {
                    for ch in 0..C {
                        let v = (x.wrapping_mul(29)
                            ^ y.wrapping_mul(97)
                            ^ ch.wrapping_mul(53)
                            ^ seed.wrapping_mul(17)) as u8;
                        out.push(v);
                    }
                }
            }
            out
        }

        pub(super) fn near_and_fours<const C: usize>(
            in_w: usize,
            out_w: usize,
            kernel: &FixedKernel,
            split: &SplitTaps,
        ) -> (usize, usize) {
            let row_in = in_w * C;
            let reach = 4 * C * (split.pairs / 2 - 1) + 16;
            let safe = kernel
                .bounds
                .iter()
                .position(|&(x0, _)| x0 * C + reach > row_in)
                .unwrap_or(out_w);
            let fours = safe - safe % 4;
            let near = 4 * split
                .fours
                .iter()
                .take(fours / 4)
                .take_while(|four| four.base as usize + NEAR_STEPS + reach <= row_in)
                .count();
            (near, fours)
        }

        fn check_with_kernel<const C: usize>(
            (in_w, out_w): (usize, usize),
            (total_h, y0, rows): (usize, usize, usize),
            kernel: &FixedKernel,
            label: &str,
            seed: usize,
        ) -> (usize, usize, usize, usize) {
            let split = SplitTaps::of_width::<C>(kernel);
            let groups = split.pairs / 2;
            let whole = split.whole;
            let (near, fours) = if whole {
                near_and_fours::<C>(in_w, out_w, kernel, &split)
            } else {
                (0, 0)
            };
            let src = make_pixels::<C>(in_w, total_h, seed);

            let mut want = vec![0x5a_u8; rows * out_w * C];
            let mut sc_ref = BandScratch::default();
            WidthPass::Portable.rows::<C>(&src, kernel, in_w, out_w, y0, &mut want, &mut sc_ref);

            let avx = WidthPass::Avx2(split);
            PAIRED_G1_CALLS.with(|c| c.set(0));
            let mut got = vec![0xa5_u8; rows * out_w * C];
            let mut sc_avx = BandScratch::default();
            avx.rows::<C>(&src, kernel, in_w, out_w, y0, &mut got, &mut sc_avx);
            let paired_calls = PAIRED_G1_CALLS.with(std::cell::Cell::get);

            let expected_calls = if whole && groups == 1 && fours > 0 {
                rows / 2
            } else {
                0
            };
            assert_eq!(
                paired_calls, expected_calls,
                "paired call count C={C} in_w={in_w} out_w={out_w} y0={y0} rows={rows} {label}"
            );
            assert_eq!(
                got, want,
                "portable parity C={C} in_w={in_w} out_w={out_w} y0={y0} rows={rows} {label}"
            );

            // Cross-check against single-row AVX2 (`rows == 1` takes `rest`).
            if rows >= 2 {
                let row_out = out_w * C;
                let mut sc_single = BandScratch::default();
                for r in 0..rows {
                    let mut single = vec![0xa5_u8; row_out];
                    avx.rows::<C>(
                        &src,
                        kernel,
                        in_w,
                        out_w,
                        y0 + r,
                        &mut single,
                        &mut sc_single,
                    );
                    assert_eq!(
                        &got[r * row_out..(r + 1) * row_out],
                        &single[..],
                        "single-row AVX2 C={C} row={r}/{rows} y0={y0} in_w={in_w} out_w={out_w} {label}"
                    );
                }
            }
            (groups, paired_calls, near, fours)
        }

        fn check_case<const C: usize>(
            dims: (usize, usize),
            band: (usize, usize, usize),
            filter: PilResizeFilter,
            quant: KernelQuantization,
            seed: usize,
        ) -> (usize, usize, usize, usize) {
            let kernel = FixedKernel::new(dims.0, dims.1, filter, quant);
            let label = format!("filter={filter:?} quant={quant:?}");
            check_with_kernel::<C>(dims, band, &kernel, &label, seed)
        }

        #[test]
        fn paired_g1_matches_portable_across_channels_widths_near_and_odd_rows() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut saw_paired_c3 = 0usize;
            let mut saw_paired_c4 = 0usize;
            let mut saw_near_zero = false;
            let mut saw_near_mid = false;
            // Source widths 1..=5, out_w in {2, 3}, 8x upscale, and all 0..=9 tails past a four.
            let dims: &[(usize, usize)] = &[
                (1, 1),
                (1, 8),
                (2, 2),
                (2, 3),
                (2, 7),
                (3, 12),
                (4, 15),
                (5, 19),
                (6, 3),
                (8, 8),
                (16, 17),
                (16, 25),
                (16, 128),
                (33, 33),
                (64, 64),
                (64, 65),
                (64, 66),
                (64, 67),
                (64, 68),
                (64, 69),
                (64, 70),
                (64, 71),
                (64, 72),
                (64, 73),
                (64, 128),
                (64, 512),
                (129, 130),
                (129, 137),
                (320, 321),
                (320, 329),
                (640, 640),
            ];
            for (i, &(in_w, out_w)) in dims.iter().enumerate() {
                for rows in [1, 2, 3, 4, 5] {
                    let y0 = usize::from(rows > 1);
                    let total_h = y0 + rows;
                    for filter in [PilResizeFilter::Bicubic, PilResizeFilter::Bilinear] {
                        for quant in [KernelQuantization::Pillow, KernelQuantization::TorchUint8] {
                            let (g3, c3, n3, f3) = check_case::<3>(
                                (in_w, out_w),
                                (total_h, y0, rows),
                                filter,
                                quant,
                                i + 1,
                            );
                            let (g4, c4, _, _) = check_case::<4>(
                                (in_w, out_w),
                                (total_h, y0, rows),
                                filter,
                                quant,
                                i + 9,
                            );
                            if g3 == 1 && rows >= 2 && f3 > 0 {
                                saw_paired_c3 += c3;
                                if n3 == 0 {
                                    saw_near_zero = true;
                                } else if n3 < f3 {
                                    saw_near_mid = true;
                                }
                            }
                            if g4 == 1 && rows >= 2 {
                                saw_paired_c4 += c4;
                            }
                        }
                    }
                }
            }
            let (g3_ni, c3_ni, _, _) = check_case::<3>(
                (10_000, 10_001),
                (3, 0, 3),
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                77,
            );
            let (g4_ni, c4_ni, _, _) = check_case::<4>(
                (10_000, 10_001),
                (3, 0, 3),
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                79,
            );
            assert_eq!((g3_ni, g4_ni, c3_ni, c4_ni), (1, 1, 1, 1));
            // Span `w = 16..=19` on `in_w = 200` so `w = 16..=17` clamp C=3 fast iterations to 3 and `w = 18..=19` run all 4.
            for (w, expected_fast_c3) in [(16, 3), (17, 3), (18, 4), (19, 4)] {
                let k_full = FixedKernel::new(
                    w,
                    w,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let label = format!("k_full w={w}");
                PAIRED_G1_FAST_ITERS.with(|iters| iters.set(0));
                let (g_full3, c_full3, n_full3, f_full3) =
                    check_with_kernel::<3>((200, w), (3, 0, 3), &k_full, &label, 111 + w);
                assert_eq!(
                    PAIRED_G1_FAST_ITERS.with(std::cell::Cell::get),
                    expected_fast_c3,
                    "C=3 fast loop iterations {label}"
                );
                PAIRED_G1_FAST_ITERS.with(|iters| iters.set(0));
                let (g_full4, c_full4, n_full4, f_full4) =
                    check_with_kernel::<4>((200, w), (3, 0, 3), &k_full, &label, 121 + w);
                assert_eq!(
                    PAIRED_G1_FAST_ITERS.with(std::cell::Cell::get),
                    4,
                    "C=4 fast loop iterations {label}"
                );
                assert_eq!(
                    (g_full3, g_full4, c_full3, c_full4),
                    (1, 1, 1, 1),
                    "{label}"
                );
                assert_eq!((n_full3, n_full4), (f_full3, f_full4), "{label}");
            }

            assert!(saw_paired_c3 > 0, "C=3 paired G==1 walk never ran");
            assert!(saw_paired_c4 > 0, "C=4 paired G==1 walk never ran");
            assert!(saw_near_zero, "never covered near == 0");
            assert!(saw_near_mid, "never covered 0 < near < fours");
        }

        #[test]
        fn paired_g1_c3_store16_preserves_row_b_first_pixel_and_band_ends() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            for out_w in [4usize, 8, 16, 20, 64] {
                let in_w = out_w;
                let k = FixedKernel::new(
                    in_w,
                    out_w,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                // 2-row band, even/odd multi-row bands, and last band ending at exact `total_h`.
                for (total_h, y0, rows) in [(2, 0, 2), (4, 0, 4), (3, 0, 3), (4, 2, 2), (5, 2, 3)] {
                    let label =
                        format!("store16 out_w={out_w} total_h={total_h} y0={y0} rows={rows}");
                    check_with_kernel::<3>(
                        (in_w, out_w),
                        (total_h, y0, rows),
                        &k,
                        &label,
                        out_w + y0,
                    );
                    check_with_kernel::<4>(
                        (in_w, out_w),
                        (total_h, y0, rows),
                        &k,
                        &label,
                        out_w + y0 + 7,
                    );
                    // Explicitly verify row B's first pixel in a 2-row band is untouched by row A's stores.
                    let split3 = SplitTaps::of_width::<3>(&k);
                    let src = make_pixels::<3>(in_w, total_h, out_w + 33);
                    let mut want = vec![0x5a_u8; rows * out_w * 3];
                    let mut got = vec![0xa5_u8; rows * out_w * 3];
                    WidthPass::Portable.rows::<3>(
                        &src,
                        &k,
                        in_w,
                        out_w,
                        y0,
                        &mut want,
                        &mut BandScratch::default(),
                    );
                    WidthPass::Avx2(split3).rows::<3>(
                        &src,
                        &k,
                        in_w,
                        out_w,
                        y0,
                        &mut got,
                        &mut BandScratch::default(),
                    );
                    let row_out = out_w * 3;
                    assert_eq!(
                        &got[row_out..row_out + 3],
                        &want[row_out..row_out + 3],
                        "row B first pixel clobbered {label}"
                    );
                }
            }
        }

        #[test]
        #[cfg_attr(
            target_feature = "avx2",
            ignore = "requires runtime AVX2 dispatch for the target_feature(avx2) kernel; runs on default build"
        )]
        fn paired_g1_panics_on_short_row_instead_of_skipping_outputs() {
            #[cfg(not(target_feature = "avx2"))]
            {
                if !std::arch::is_x86_feature_detected!("avx2") {
                    return;
                }
                let k = FixedKernel::new(
                    64,
                    64,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let split = SplitTaps::of_width::<3>(&k);
                // Pass `near = 0` so all 4-output groups enter the far loop, with rows cut short of `x3 + 16`.
                let short = vec![0x33_u8; 8];
                let mut out_a = vec![0xa5_u8; 64 * 3];
                let mut out_b = vec![0xa5_u8; 64 * 3];
                PAIRED_G1_CALLS.with(|c| c.set(0));
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    invoke_pair_g1_c3((&short, &short), 8, 0, &k, &split, (&mut out_a, &mut out_b));
                }));
                assert!(
                    caught.is_err(),
                    "short row must panic inside h_whole_fours_pair_g1"
                );
                if let Err(payload) = caught {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("");
                    assert!(
                        msg.contains("paired width-pass input row too short"),
                        "unexpected panic payload: {msg}"
                    );
                }
                assert_eq!(
                    PAIRED_G1_CALLS.with(std::cell::Cell::get),
                    1,
                    "panic must come from h_whole_fours_pair_g1"
                );
            }
        }

        #[test]
        fn paired_g1_gate_stops_at_second_group_threshold() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            for filter in [PilResizeFilter::Bicubic, PilResizeFilter::Bilinear] {
                let mut prev_g = None;
                let mut found_exact_edge = false;
                for out_w in (40..=200).rev() {
                    let k = FixedKernel::new(200, out_w, filter, KernelQuantization::TorchUint8);
                    let s = SplitTaps::of_width::<3>(&k);
                    if !s.whole {
                        continue;
                    }
                    let g = s.pairs / 2;
                    if prev_g == Some(1) && g == 2 {
                        for (w, want_g) in [(out_w + 1, 1usize), (out_w, 2usize)] {
                            let (g3, c3, _, _) = check_case::<3>(
                                (200, w),
                                (4, 0, 4),
                                filter,
                                KernelQuantization::TorchUint8,
                                w,
                            );
                            let (g4, c4, _, _) = check_case::<4>(
                                (200, w),
                                (4, 0, 4),
                                filter,
                                KernelQuantization::TorchUint8,
                                w + 3,
                            );
                            assert_eq!(
                                (g3, g4),
                                (want_g, want_g),
                                "filter={filter:?} out_w={w} expected group count {want_g}"
                            );
                            let want_calls = if want_g == 1 { 2 } else { 0 };
                            assert_eq!(
                                (c3, c4),
                                (want_calls, want_calls),
                                "filter={filter:?} out_w={w} G={want_g} paired calls"
                            );
                        }
                        found_exact_edge = true;
                        break;
                    }
                    prev_g = Some(g);
                }
                assert!(
                    found_exact_edge,
                    "filter={filter:?} did not cross G==1 -> G==2 boundary"
                );
            }
        }

        #[test]
        fn paired_g1_group_dispatch_1_to_8() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            // Wide source row keeps `safe == out_w` (`has_tail == false`), where `h_whole_band`
            // allocates `2 * reach` scratch bytes while `h_whole_band_long` leaves scratch empty.
            let out_w = 100usize;
            for target_g in 1..=8usize {
                let mut found = false;
                for k_in_w in (out_w..=1_200).step_by(8) {
                    let k = FixedKernel::new(
                        k_in_w,
                        out_w,
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                    );
                    let split = SplitTaps::of_width::<3>(&k);
                    if !split.whole || split.pairs / 2 != target_g {
                        continue;
                    }
                    let reach = 4 * 3 * (target_g - 1) + 16;
                    let in_w = k_in_w + reach;
                    let src = make_pixels::<3>(in_w, 4, target_g);
                    let mut want = vec![0x5a_u8; 4 * out_w * 3];
                    WidthPass::Portable.rows::<3>(
                        &src,
                        &k,
                        in_w,
                        out_w,
                        0,
                        &mut want,
                        &mut BandScratch::default(),
                    );
                    let mut got = vec![0xa5_u8; 4 * out_w * 3];
                    let mut sc = BandScratch::default();
                    PAIRED_G1_CALLS.with(|c| c.set(0));
                    WidthPass::Avx2(split).rows::<3>(&src, &k, in_w, out_w, 0, &mut got, &mut sc);
                    let calls = PAIRED_G1_CALLS.with(std::cell::Cell::get);
                    assert_eq!(got, want, "G={target_g} k_in_w={k_in_w} parity mismatch");
                    let want_calls = if target_g == 1 { 2 } else { 0 };
                    assert_eq!(calls, want_calls, "G={target_g} paired call count");
                    let want_scratch = if target_g <= super::super::SPLIT_FOURS_MAX_GROUPS {
                        2 * reach
                    } else {
                        0
                    };
                    assert_eq!(
                        sc.bytes.len(),
                        want_scratch,
                        "G={target_g} took wrong band walk (expected scratch={want_scratch})"
                    );
                    found = true;
                    break;
                }
                assert!(found, "did not construct G={target_g} whole-tap kernel");
            }
        }
    }

    #[cfg(test)]
    mod paired_g24_tests {
        use super::{
            super::{
                buffer_pool, resize_pil_bytes_in, BandScratch, Buffers, FixedKernel,
                KernelQuantization, PilResizeFilter, SplitTaps, WidthPass,
            },
            paired_g1_tests::{make_pixels, near_and_fours},
            NEAR_STEPS, PAIRED_G1_CALLS, PAIRED_G24_CALLS, PAIRED_G24_FAR_ITERS,
            PAIRED_G24_FAST_ITERS,
        };

        #[cfg(not(target_feature = "avx2"))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        fn invoke_pair_g2_c3(
            rows: (&[u8], &[u8]),
            fours: usize,
            near: usize,
            kernel: &FixedKernel,
            split: &SplitTaps,
            outs: (&mut [u8], &mut [u8]),
        ) {
            multiversion::target::match_target! {
                "x86_64+avx2" => {
                    super::h_whole_fours_pair_g::<3, 2>(rows, fours, near, kernel, split, outs);
                }
                _ => {
                    let _ = (rows, fours, near, kernel, split, outs);
                }
            }
        }

        fn check_with_kernel<const C: usize>(
            (in_w, out_w): (usize, usize),
            (total_h, y0, rows): (usize, usize, usize),
            kernel: &FixedKernel,
            label: &str,
            seed: usize,
            scratch: Option<&mut BandScratch>,
        ) -> (usize, usize, usize, usize, usize, usize, usize) {
            let split = SplitTaps::of_width::<C>(kernel);
            let groups = split.pairs / 2;
            let whole = split.whole;
            let (near, fours) = if whole && groups >= 1 {
                near_and_fours::<C>(in_w, out_w, kernel, &split)
            } else {
                (0, 0)
            };
            let src = make_pixels::<C>(in_w, total_h, seed);

            let mut want = vec![0x5a_u8; rows * out_w * C];
            WidthPass::Portable.rows::<C>(
                &src,
                kernel,
                in_w,
                out_w,
                y0,
                &mut want,
                &mut BandScratch::default(),
            );

            let avx = WidthPass::Avx2(split);
            PAIRED_G1_CALLS.with(|c| c.set(0));
            PAIRED_G24_CALLS.with(|c| c.set(0));
            PAIRED_G24_FAST_ITERS.with(|c| c.set(0));
            PAIRED_G24_FAR_ITERS.with(|c| c.set(0));
            let mut got = vec![0xa5_u8; rows * out_w * C];
            let mut own_scratch = BandScratch::default();
            let sc = scratch.unwrap_or(&mut own_scratch);
            avx.rows::<C>(&src, kernel, in_w, out_w, y0, &mut got, sc);
            let g1_calls = PAIRED_G1_CALLS.with(std::cell::Cell::get);
            let g24_calls = PAIRED_G24_CALLS.with(std::cell::Cell::get);
            let fast_iters = PAIRED_G24_FAST_ITERS.with(std::cell::Cell::get);
            let far_iters = PAIRED_G24_FAR_ITERS.with(std::cell::Cell::get);

            let want_g1 = if C != 1 && whole && groups == 1 && fours > 0 {
                rows / 2
            } else {
                0
            };
            let want_g24 = if C != 1 && whole && (2..=4).contains(&groups) && fours > 0 {
                rows / 2
            } else {
                0
            };
            assert_eq!(
                (g1_calls, g24_calls),
                (want_g1, want_g24),
                "calls C={C} in_w={in_w} out_w={out_w} G={groups} rows={rows} {label}"
            );
            if want_g24 > 0 {
                let want_fast_per_pair = (near / 4)
                    .min(fours / 4)
                    .min((out_w * C).saturating_sub(16 - 4 * C) / (4 * C));
                let want_far_per_pair = fours / 4 - want_fast_per_pair;
                assert_eq!(
                    (fast_iters, far_iters),
                    (want_g24 * want_fast_per_pair, want_g24 * want_far_per_pair),
                    "fast/far loop counts C={C} in_w={in_w} out_w={out_w} G={groups} {label}"
                );
            }
            assert_eq!(
                got, want,
                "portable parity C={C} in_w={in_w} out_w={out_w} G={groups} y0={y0} rows={rows} {label}"
            );

            if rows >= 2 {
                let row_out = out_w * C;
                let mut sc_single = BandScratch::default();
                for r in 0..rows {
                    let mut single = vec![0xa5_u8; row_out];
                    avx.rows::<C>(
                        &src,
                        kernel,
                        in_w,
                        out_w,
                        y0 + r,
                        &mut single,
                        &mut sc_single,
                    );
                    assert_eq!(
                        &got[r * row_out..(r + 1) * row_out],
                        &single[..],
                        "single-row AVX2 C={C} row={r}/{rows} in_w={in_w} out_w={out_w} G={groups} {label}"
                    );
                }
            }
            (
                groups, g1_calls, g24_calls, fast_iters, far_iters, near, fours,
            )
        }

        fn check_case<const C: usize>(
            dims: (usize, usize),
            band: (usize, usize, usize),
            filter: PilResizeFilter,
            quant: KernelQuantization,
            seed: usize,
        ) -> (usize, usize, usize, usize, usize, usize, usize) {
            let kernel = FixedKernel::new(dims.0, dims.1, filter, quant);
            let label = format!("filter={filter:?} quant={quant:?}");
            check_with_kernel::<C>(dims, band, &kernel, &label, seed, None)
        }

        #[test]
        fn paired_g24_matches_portable_across_channels_groups_widths_near_and_odd_rows() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut saw_g_c3 = [0usize; 5];
            let mut saw_g_c4 = [0usize; 5];
            let mut saw_near_zero = false;
            let mut saw_near_mid = false;
            let mut saw_near_full = false;
            let mut saw_fast = 0usize;
            let mut saw_far = 0usize;
            let shapes: &[(usize, usize)] = &[
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 2),
                (5, 2),
                (6, 3),
                (7, 3),
                (8, 3),
                (9, 4),
                // G = 2 with output-width remainders 0..=3 across widths 64..=73
                (120, 64),
                (120, 65),
                (120, 66),
                (120, 67),
                (120, 68),
                (120, 69),
                (120, 70),
                (120, 71),
                (120, 72),
                (120, 73),
                // G = 3
                (300, 100),
                (300, 101),
                (300, 102),
                (300, 103),
                (1920, 672),
                // G = 4
                (400, 100),
                (400, 101),
                (400, 102),
                (400, 103),
                (1080, 336),
                // (384, 96) hits 0 < near < fours; (80, 20) hits near == 0 (row_in < NEAR_STEPS + reach)
                (384, 96),
                (80, 20),
            ];
            for (i, &dims) in shapes.iter().enumerate() {
                for band in [(1, 0, 1), (2, 0, 2), (3, 0, 3), (5, 2, 3), (4, 0, 4)] {
                    let (g3, _, c3, f3_fast, f3_far, n3, f3) = check_case::<3>(
                        dims,
                        band,
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        i + band.2,
                    );
                    if (2..=4).contains(&g3) && c3 > 0 {
                        saw_g_c3[g3] += 1;
                        saw_fast += f3_fast;
                        saw_far += f3_far;
                        if n3 == 0 {
                            saw_near_zero = true;
                        } else if n3 < f3 {
                            saw_near_mid = true;
                        } else {
                            saw_near_full = true;
                        }
                    }
                    let (g4, _, c4, f4_fast, f4_far, _, _) = check_case::<4>(
                        dims,
                        band,
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        i + band.2 + 50,
                    );
                    if (2..=4).contains(&g4) && c4 > 0 {
                        saw_g_c4[g4] += 1;
                        saw_fast += f4_fast;
                        saw_far += f4_far;
                    }
                }
            }
            // Cropped-window shapes (`near == fours == 16`) for each G in 2..=4 across w = 16..=19:
            // C = 3 clamps fast iterations to [3, 3, 4, 4] (far [1, 1, 0, 0]); C = 4 runs [4, 4, 4, 4].
            for target_g in 2..=4usize {
                for (w, expected_fast_c3) in [(16usize, 3usize), (17, 3), (18, 4), (19, 4)] {
                    let mut found = false;
                    for k_in_w in (w + 1)..=(w * 5) {
                        let k = FixedKernel::new(
                            k_in_w,
                            w,
                            PilResizeFilter::Bicubic,
                            KernelQuantization::TorchUint8,
                        );
                        let s = SplitTaps::of_width::<3>(&k);
                        if !s.whole || s.pairs / 2 != target_g {
                            continue;
                        }
                        let reach4 = 4 * 4 * (target_g - 1) + 16;
                        let in_w = k_in_w + NEAR_STEPS + reach4;
                        let label = format!("near_full G={target_g} k_in_w={k_in_w} w={w}");
                        let (g3, _, c3, fast3, far3, n3, f3) =
                            check_with_kernel::<3>((in_w, w), (3, 0, 3), &k, &label, 200 + w, None);
                        assert_eq!((g3, c3, n3, f3), (target_g, 1, 16, 16), "{label} C=3");
                        assert_eq!(
                            (fast3, far3),
                            (expected_fast_c3, 4 - expected_fast_c3),
                            "{label} C=3 fast/far clamp"
                        );
                        let (g4, _, c4, fast4, far4, n4, f4) =
                            check_with_kernel::<4>((in_w, w), (3, 0, 3), &k, &label, 300 + w, None);
                        assert_eq!((g4, c4, n4, f4), (target_g, 1, 16, 16), "{label} C=4");
                        assert_eq!((fast4, far4), (4, 0), "{label} C=4 fast/far");
                        saw_near_full = true;
                        saw_fast += fast3 + fast4;
                        saw_far += far3 + far4;
                        found = true;
                        break;
                    }
                    assert!(
                        found,
                        "did not construct near==fours kernel for G={target_g} w={w}"
                    );
                }
            }
            for g in 2..=4 {
                assert!(saw_g_c3[g] > 0, "C=3 G={g} never hit paired path");
                assert!(saw_g_c4[g] > 0, "C=4 G={g} never hit paired path");
            }
            assert!(saw_near_zero, "never covered near == 0");
            assert!(saw_near_mid, "never covered 0 < near < fours");
            assert!(saw_near_full, "never covered near == fours");
            assert!(saw_fast > 0, "fast loop never ran");
            assert!(saw_far > 0, "far loop never ran");
        }

        #[test]
        fn paired_g24_gates_isolate_g1_g24_and_g5_to_g8() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut crossed = [false; 5];
            let mut prev_g = None;
            for out_w in (60..=399).rev() {
                let k = FixedKernel::new(
                    400,
                    out_w,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let s = SplitTaps::of_width::<3>(&k);
                if !s.whole {
                    continue;
                }
                let g = s.pairs / 2;
                if let Some(pg) = prev_g {
                    if pg < g && (1..=4).contains(&pg) && g == pg + 1 {
                        crossed[pg] = true;
                        for w in [out_w + 1, out_w] {
                            check_case::<3>(
                                (400, w),
                                (4, 0, 4),
                                PilResizeFilter::Bicubic,
                                KernelQuantization::TorchUint8,
                                w,
                            );
                            check_case::<4>(
                                (400, w),
                                (4, 0, 4),
                                PilResizeFilter::Bicubic,
                                KernelQuantization::TorchUint8,
                                w + 7,
                            );
                        }
                    }
                }
                prev_g = Some(g);
            }
            for (edge, &hit) in crossed.iter().enumerate().skip(1) {
                assert!(hit, "never crossed G={edge} -> G={}", edge + 1);
            }

            for want_g in 5..=8usize {
                let mut found = false;
                for in_w in (400..=1_200).step_by(8) {
                    let k = FixedKernel::new(
                        in_w,
                        100,
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                    );
                    let s = SplitTaps::of_width::<3>(&k);
                    if !s.whole || s.pairs / 2 != want_g {
                        continue;
                    }
                    let (g, g1, g24, _, _, _, _) = check_case::<3>(
                        (in_w, 100),
                        (4, 0, 4),
                        PilResizeFilter::Bicubic,
                        KernelQuantization::TorchUint8,
                        want_g,
                    );
                    assert_eq!(g, want_g);
                    assert_eq!((g1, g24), (0, 0), "G={want_g} must stay off paired paths");
                    found = true;
                    break;
                }
                assert!(found, "did not construct G={want_g} whole-tap kernel");
            }
        }

        #[test]
        fn paired_g24_c3_store16_preserves_row_b_and_c4_alpha_stays_per_row() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            for (in_w, out_w) in [(240, 128), (360, 128), (480, 128)] {
                let k = FixedKernel::new(
                    in_w,
                    out_w,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let src3 = make_pixels::<3>(in_w, 5, in_w);
                let mut want3 = vec![0x5a_u8; 5 * out_w * 3];
                let mut got3 = vec![0xa5_u8; 5 * out_w * 3];
                WidthPass::Portable.rows::<3>(
                    &src3,
                    &k,
                    in_w,
                    out_w,
                    0,
                    &mut want3,
                    &mut BandScratch::default(),
                );
                WidthPass::Avx2(SplitTaps::of_width::<3>(&k)).rows::<3>(
                    &src3,
                    &k,
                    in_w,
                    out_w,
                    0,
                    &mut got3,
                    &mut BandScratch::default(),
                );
                assert_eq!(got3, want3, "C=3 {in_w}->{out_w}");

                let mut src4 = make_pixels::<4>(in_w, 3, in_w + 11);
                for x in 0..in_w {
                    src4[x * 4 + 3] = 10;
                    src4[(in_w + x) * 4 + 3] = 240;
                    src4[(2 * in_w + x) * 4 + 3] = 125;
                }
                let mut want4 = vec![0x5a_u8; 3 * out_w * 4];
                let mut got4 = vec![0xa5_u8; 3 * out_w * 4];
                WidthPass::Portable.rows::<4>(
                    &src4,
                    &k,
                    in_w,
                    out_w,
                    0,
                    &mut want4,
                    &mut BandScratch::default(),
                );
                WidthPass::Avx2(SplitTaps::of_width::<4>(&k)).rows::<4>(
                    &src4,
                    &k,
                    in_w,
                    out_w,
                    0,
                    &mut got4,
                    &mut BandScratch::default(),
                );
                assert_eq!(got4, want4, "C=4 alpha per-row {in_w}->{out_w}");
            }
        }

        #[test]
        #[cfg_attr(
            target_feature = "avx2",
            ignore = "requires runtime AVX2 dispatch for the target_feature(avx2) kernel; runs on default build"
        )]
        fn paired_g24_panics_on_short_row_instead_of_skipping_outputs() {
            #[cfg(not(target_feature = "avx2"))]
            {
                if !std::arch::is_x86_feature_detected!("avx2") {
                    return;
                }
                let k = FixedKernel::new(
                    120,
                    64,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let split = SplitTaps::of_width::<3>(&k);
                assert_eq!(split.pairs / 2, 2);
                let short = vec![0x33_u8; 8];
                let mut out_a = vec![0xa5_u8; 64 * 3];
                let mut out_b = vec![0xa5_u8; 64 * 3];
                PAIRED_G24_CALLS.with(|c| c.set(0));
                let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    invoke_pair_g2_c3((&short, &short), 8, 0, &k, &split, (&mut out_a, &mut out_b));
                }));
                assert!(
                    caught.is_err(),
                    "short row must panic inside h_whole_fours_pair_g"
                );
                assert_eq!(
                    PAIRED_G24_CALLS.with(std::cell::Cell::get),
                    1,
                    "panic must come from h_whole_fours_pair_g"
                );
            }
        }

        #[test]
        fn paired_g24_bilinear_pillow_c1_and_dirty_scratch() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut dirty_sc = BandScratch::default();
            let mut saw_bilinear_paired = false;
            let mut saw_nonwhole = false;
            for filter in [PilResizeFilter::Bicubic, PilResizeFilter::Bilinear] {
                for quant in [KernelQuantization::TorchUint8, KernelQuantization::Pillow] {
                    for &(in_w, out_w) in &[(240usize, 128usize), (360, 100), (480, 100)] {
                        let k = FixedKernel::new(in_w, out_w, filter, quant);
                        let s = SplitTaps::of_width::<3>(&k);
                        let label = format!("filter={filter:?} quant={quant:?}");
                        let (_, _, g24_c3, _, _, _, _) = check_with_kernel::<3>(
                            (in_w, out_w),
                            (3, 0, 3),
                            &k,
                            &label,
                            in_w,
                            Some(&mut dirty_sc),
                        );
                        let c3_len = dirty_sc.bytes.len();
                        assert!(c3_len > 0, "C=3 case did not size scratch: {label}");
                        dirty_sc.bytes.fill(0xcd);
                        let (_, _, g24_c3_dirty, _, _, _, _) = check_with_kernel::<3>(
                            (in_w, out_w),
                            (3, 0, 3),
                            &k,
                            &label,
                            in_w,
                            Some(&mut dirty_sc),
                        );
                        assert_eq!(
                            dirty_sc.bytes.len(),
                            c3_len,
                            "C=3 dirty repeat resized scratch: {label}"
                        );
                        if s.whole {
                            let half = c3_len / 2;
                            assert!(
                                dirty_sc.bytes[half - 16..half].iter().all(|&b| b == 0)
                                    && dirty_sc.bytes[c3_len - 16..].iter().all(|&b| b == 0),
                                "C=3 h_whole_band left poisoned bytes in tail padding: {label}"
                            );
                        }
                        assert_eq!(g24_c3_dirty, g24_c3);
                        if matches!(filter, PilResizeFilter::Bilinear) && g24_c3 > 0 {
                            saw_bilinear_paired = true;
                        }
                        if !s.whole {
                            saw_nonwhole = true;
                            assert_eq!(g24_c3, 0, "non-whole split must not call paired G24");
                        }
                        let (_, g1_c1, g24_c1, _, _, _, _) = check_with_kernel::<1>(
                            (in_w, out_w),
                            (3, 0, 3),
                            &k,
                            &label,
                            in_w + 5,
                            Some(&mut dirty_sc),
                        );
                        let c1_len = dirty_sc.bytes.len();
                        assert!(c1_len > 0, "C=1 case did not size scratch: {label}");
                        dirty_sc.bytes.fill(0xcd);
                        let (_, g1_c1_dirty, g24_c1_dirty, _, _, _, _) = check_with_kernel::<1>(
                            (in_w, out_w),
                            (3, 0, 3),
                            &k,
                            &label,
                            in_w + 5,
                            Some(&mut dirty_sc),
                        );
                        assert_eq!(
                            dirty_sc.bytes.len(),
                            c1_len,
                            "C=1 dirty repeat resized scratch: {label}"
                        );
                        if SplitTaps::of_width::<1>(&k).whole {
                            let half = c1_len / 2;
                            assert!(
                                dirty_sc.bytes[half - 16..half].iter().all(|&b| b == 0)
                                    && dirty_sc.bytes[c1_len - 16..].iter().all(|&b| b == 0),
                                "C=1 h_whole_band left poisoned bytes in tail padding: {label}"
                            );
                        }
                        assert_eq!((g1_c1, g24_c1), (0, 0), "C=1 must never call paired paths");
                        assert_eq!(
                            (g1_c1_dirty, g24_c1_dirty),
                            (0, 0),
                            "C=1 dirty repeat must never call paired paths"
                        );
                    }
                }
            }
            assert!(
                saw_bilinear_paired,
                "Bilinear whole-tap never hit paired G24"
            );
            assert!(saw_nonwhole, "never exercised non-whole Pillow split");
        }

        #[test]
        fn paired_g24_dirty_pooled_resize_reuses_buffer_and_matches_portable() {
            let runs_avx2_rows = WidthPass::runs_avx2_rows();
            static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
            // 960x320 -> 320x320 (307,200 B >= 256 KiB, G = 3 whole-tap bicubic).
            let (in_w, in_h, out_w, out_h) = (960usize, 320usize, 320usize, 320usize);
            let src = make_pixels::<3>(in_w, in_h, 42);
            let k = FixedKernel::new(
                in_w,
                out_w,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            let split = SplitTaps::of_width::<3>(&k);
            assert!(split.whole && (2..=4).contains(&(split.pairs / 2)));
            let mut want = vec![0x5a_u8; out_w * out_h * 3];
            WidthPass::Portable.rows::<3>(
                &src,
                &k,
                in_w,
                out_w,
                0,
                &mut want,
                &mut BandScratch::default(),
            );
            buffer_pool::with_pool(&POOL, || {
                let len = out_w * out_h * 3;
                let mut dirty = Buffers::Pooled.output(len);
                dirty.fill(0xa5);
                let addr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                PAIRED_G24_CALLS.with(|c| c.set(0));
                let got = resize_pil_bytes_in::<3>(
                    &src,
                    (in_w as u32, in_h as u32),
                    (out_w as u32, out_h as u32),
                    (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                    Buffers::Pooled,
                );
                assert_eq!(
                    got.as_ptr(),
                    addr,
                    "pooled output did not reuse dirty buffer"
                );
                if runs_avx2_rows {
                    assert!(
                        PAIRED_G24_CALLS.with(std::cell::Cell::get) > 0,
                        "pooled resize did not run paired G24 path"
                    );
                }
                assert_eq!(
                    got, want,
                    "dirty pooled resize diverged from portable width pass"
                );
                buffer_pool::recycle(got);

                // Two-dimensional banded resize through pooled `mid` and output buffers (>= 256 KiB).
                let src2 = make_pixels::<3>(960, 640, 99);
                let fresh = resize_pil_bytes_in::<3>(
                    &src2,
                    (960, 640),
                    (320, 320),
                    (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                    Buffers::Fresh,
                );
                let mut dirty_out = Buffers::Pooled.output(320 * 320 * 3);
                dirty_out.fill(0xa5);
                let out_addr = dirty_out.as_ptr();
                buffer_pool::recycle(dirty_out);
                PAIRED_G24_CALLS.with(|c| c.set(0));
                let pooled = resize_pil_bytes_in::<3>(
                    &src2,
                    (960, 640),
                    (320, 320),
                    (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                    Buffers::Pooled,
                );
                assert_eq!(
                    pooled.as_ptr(),
                    out_addr,
                    "2D banded pooled output not reused"
                );
                if runs_avx2_rows {
                    assert!(
                        PAIRED_G24_CALLS.with(std::cell::Cell::get) > 0,
                        "2D banded resize did not run paired G24 path"
                    );
                }
                assert_eq!(
                    pooled, fresh,
                    "2D banded dirty pooled resize diverged from fresh"
                );
                buffer_pool::recycle(pooled);
            });
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    #![expect(
        unsafe_code,
        reason = "the vector loads and stores; every pointer is bounded by an exact-size chunk of a slice or by a mask over the bytes of a slice"
    )]

    use std::arch::x86_64::{
        __m128i, __m512i, __mmask64, _mm256_add_epi32, _mm256_castsi256_si128,
        _mm256_extracti128_si256, _mm512_add_epi32, _mm512_castsi512_si256, _mm512_cvtusepi32_epi8,
        _mm512_dpbusd_epi32, _mm512_extracti64x4_epi64, _mm512_loadu_epi8, _mm512_mask_storeu_epi8,
        _mm512_maskz_loadu_epi8, _mm512_max_epi32, _mm512_packus_epi16, _mm512_packus_epi32,
        _mm512_permutex2var_epi8, _mm512_permutexvar_epi8, _mm512_set1_epi32, _mm512_setzero_si512,
        _mm512_slli_epi32, _mm512_sra_epi32, _mm512_storeu_epi8, _mm512_unpackhi_epi16,
        _mm512_unpackhi_epi8, _mm512_unpacklo_epi16, _mm512_unpacklo_epi8, _mm512_zextsi128_si512,
        _mm_add_epi32, _mm_cvtsi128_si32, _mm_cvtsi32_si128, _mm_packs_epi32, _mm_packus_epi16,
        _mm_set1_epi32, _mm_sra_epi32,
    };

    use super::{Avx512Taps, BandScratch, ChunkTaps, FixedKernel, GroupTaps, LongTaps, CHUNK_BITS};

    pub(super) fn detected() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    }

    pub(super) const ROWS: usize = 4;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    pub(super) fn h_band<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        taps: &Avx512Taps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        match taps {
            Avx512Taps::Groups(groups) => {
                h_group_band::<C>(src, kernel, groups, in_w, out_w, y0, band, scratch);
            }
            Avx512Taps::Long(long) => {
                h_long_band::<C>(src, kernel, long, in_w, out_w, y0, band, scratch);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_group_band<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        groups: &GroupTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        let row_in = in_w * C;
        let row_out = out_w * C;
        let tail_len = groups.tail.min(row_in);
        let Some(tails) = scratch.bytes(groups.scratch_len(row_in)) else {
            return;
        };
        // Each tail row is read WINDOW bytes past its end as zeros; zero that padding here.
        for tail in tails.chunks_exact_mut(tail_len + GroupTaps::WINDOW) {
            tail[tail_len..].fill(0);
        }
        let mut blocks = band.chunks_exact_mut(ROWS * row_out);
        let mut y = y0;
        let two_levels = groups.levels == 2;
        for block in blocks.by_ref() {
            if two_levels {
                h_rows::<C, ROWS, 2>(src, kernel, groups, row_in, y, block, tails);
            } else {
                h_rows::<C, ROWS, 3>(src, kernel, groups, row_in, y, block, tails);
            }
            y += ROWS;
        }
        for out_row in blocks.into_remainder().chunks_exact_mut(row_out) {
            if two_levels {
                h_rows::<C, 1, 2>(src, kernel, groups, row_in, y, out_row, tails);
            } else {
                h_rows::<C, 1, 3>(src, kernel, groups, row_in, y, out_row, tails);
            }
            y += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_long_band<const C: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        long: &LongTaps,
        in_w: usize,
        out_w: usize,
        y0: usize,
        band: &mut [u8],
        scratch: &mut BandScratch,
    ) {
        let row_in = in_w * C;
        let row_out = out_w * C;
        let tail_len = long.tail.min(row_in);
        let Some(tails) = scratch.bytes(long.scratch_len(row_in)) else {
            return;
        };
        // Each tail row is read one load past its end as zeros; zero that
        // padding here, as the gather's band does.
        for tail in tails.chunks_exact_mut(tail_len + LongTaps::LOAD) {
            tail[tail_len..].fill(0);
        }
        let two_levels = long.levels == 2;
        let mut blocks = band.chunks_exact_mut(ROWS * row_out);
        let mut y = y0;
        for block in blocks.by_ref() {
            if two_levels {
                h_long_rows::<C, ROWS, 2>(src, kernel, long, row_in, y, block, tails);
            } else {
                h_long_rows::<C, ROWS, 3>(src, kernel, long, row_in, y, block, tails);
            }
            y += ROWS;
        }
        for out_row in blocks.into_remainder().chunks_exact_mut(row_out) {
            if two_levels {
                h_long_rows::<C, 1, 2>(src, kernel, long, row_in, y, out_row, tails);
            } else {
                h_long_rows::<C, 1, 3>(src, kernel, long, row_in, y, out_row, tails);
            }
            y += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn h_long_rows<const C: usize, const R: usize, const L: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        long: &LongTaps,
        row_in: usize,
        y0: usize,
        out: &mut [u8],
        tails: &mut [u8],
    ) {
        let row_out = out.len() / R;
        let tail_stride = tails.len() / ROWS;
        let tail_len = tail_stride - LongTaps::LOAD;
        // The rounding term once per channel: in the first quarter alone.
        let half = _mm512_zextsi128_si512(_mm_set1_epi32(kernel.half()));
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm512_setzero_si512();
        let mut order = [0_u8; 64];
        for (at, index) in order.iter_mut().enumerate() {
            let (quarter, channel, tap) = (at / 16, at % 16 / 4, at % 4);
            if channel < C {
                *index = ((4 * quarter + tap) * C + channel) as u8;
            }
        }
        let order = load64(&order);
        let mut rows: [&[u8]; R] = [&[]; R];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = &src[(y0 + r) * row_in..(y0 + r + 1) * row_in];
        }
        for (tail, row) in tails.chunks_exact_mut(tail_stride).zip(&rows) {
            tail[..tail_len].copy_from_slice(&row[row_in - tail_len..]);
        }
        let tails: &[u8] = tails;
        let mut padded: [&[u8]; R] = [&[]; R];
        for (r, padded) in padded.iter_mut().enumerate() {
            *padded = &tails[r * tail_stride..(r + 1) * tail_stride];
        }
        for ((x, block), &(x0, n)) in long
            .table
            .chunks_exact(long.stride)
            .enumerate()
            .zip(&kernel.bounds)
        {
            let steps = n.div_ceil(LongTaps::TAPS).max(1);
            let begin = x0 * C;
            let (sources, base) =
                if begin + LongTaps::TAPS * C * (steps - 1) + LongTaps::LOAD <= row_in {
                    (&rows, begin)
                } else {
                    (&padded, begin - (row_in - tail_len))
                };
            let mut acc = [[zero; L]; R];
            for row in &mut acc {
                row[0] = half;
            }
            for (s, levels) in block.chunks_exact(64 * L).take(steps).enumerate() {
                let at = base + LongTaps::TAPS * C * s;
                let mut chunks = [zero; L];
                for (chunks, level) in chunks.iter_mut().zip(levels.as_chunks::<64>().0) {
                    *chunks = load64(level);
                }
                for (source, acc) in sources.iter().zip(&mut acc) {
                    let window = &source[at..at + LongTaps::LOAD].as_chunks::<64>().0[0];
                    let pixels = _mm512_permutexvar_epi8(order, load64(window));
                    for (sum, &chunks) in acc.iter_mut().zip(&chunks) {
                        *sum = _mm512_dpbusd_epi32(*sum, pixels, chunks);
                    }
                }
            }
            for (acc, out_row) in acc.iter().zip(out.chunks_exact_mut(row_out)) {
                let sum = folded(acc);
                let halves = _mm256_add_epi32(
                    _mm512_castsi512_si256(sum),
                    _mm512_extracti64x4_epi64::<1>(sum),
                );
                let quarter = _mm_add_epi32(
                    _mm256_castsi256_si128(halves),
                    _mm256_extracti128_si256::<1>(halves),
                );
                let shifted = _mm_sra_epi32(quarter, shift);
                let narrow = _mm_packs_epi32(shifted, shifted);
                let word = _mm_cvtsi128_si32(_mm_packus_epi16(narrow, narrow)).to_le_bytes();
                out_row[x * C..(x + 1) * C].copy_from_slice(&word[..C]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn folded<const L: usize>(levels: &[__m512i; L]) -> __m512i {
        let mut sum = levels[L - 1];
        for &level in levels[..L - 1].iter().rev() {
            sum = _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(sum), level);
        }
        sum
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn h_rows<const C: usize, const R: usize, const L: usize>(
        src: &[u8],
        kernel: &FixedKernel,
        groups: &GroupTaps,
        row_in: usize,
        y0: usize,
        out: &mut [u8],
        tails: &mut [u8],
    ) {
        let row_out = out.len() / R;
        let tail_stride = tails.len() / ROWS;
        let tail_len = tail_stride - GroupTaps::WINDOW;
        let half = _mm512_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm512_setzero_si512();
        let mut rows: [&[u8]; R] = [&[]; R];
        for (r, row) in rows.iter_mut().enumerate() {
            *row = &src[(y0 + r) * row_in..(y0 + r + 1) * row_in];
        }
        for (tail, row) in tails.chunks_exact_mut(tail_stride).zip(&rows) {
            tail[..tail_len].copy_from_slice(&row[row_in - tail_len..]);
        }
        let tails: &[u8] = tails;
        let mut padded: [&[u8]; R] = [&[]; R];
        for (r, padded) in padded.iter_mut().enumerate() {
            *padded = &tails[r * tail_stride..(r + 1) * tail_stride];
        }
        let narrow = groups.narrow;
        for ((g, block), &steps) in groups
            .table
            .chunks_exact(groups.stride)
            .enumerate()
            .zip(&groups.steps)
        {
            let first = g * groups.outputs;
            let begin = kernel.bounds[first].0 * C;
            let (sources, base) = if begin + 4 * C * (steps - 1) + GroupTaps::WINDOW <= row_in {
                (&rows, begin)
            } else {
                (&padded, begin - (row_in - tail_len))
            };
            let (indices, blocks) = block.split_at(64);
            let indices = load64(&indices.as_chunks::<64>().0[0]);
            let mut acc = [[zero; L]; R];
            for row in &mut acc {
                row[0] = half;
            }
            for (s, levels) in blocks.chunks_exact(64 * L).take(steps).enumerate() {
                let at = base + 4 * C * s;
                let mut chunks = [zero; L];
                for (chunks, level) in chunks.iter_mut().zip(levels.as_chunks::<64>().0) {
                    *chunks = load64(level);
                }
                for (source, acc) in sources.iter().zip(&mut acc) {
                    let window = source[at..at + GroupTaps::WINDOW].as_chunks::<64>().0;
                    let pixels = if narrow {
                        _mm512_permutexvar_epi8(indices, load64(&window[0]))
                    } else {
                        _mm512_permutex2var_epi8(load64(&window[0]), indices, load64(&window[1]))
                    };
                    for (sum, &chunks) in acc.iter_mut().zip(&chunks) {
                        *sum = _mm512_dpbusd_epi32(*sum, pixels, chunks);
                    }
                }
            }
            let at = first * C;
            let lanes = (groups.outputs * C).min(row_out - at);
            for (acc, out_row) in acc.iter().zip(out.chunks_exact_mut(row_out)) {
                let sums = _mm512_max_epi32(_mm512_sra_epi32(folded(acc), shift), zero);
                store_masked(
                    &mut out_row[at..at + lanes],
                    _mm512_zextsi128_si512(_mm512_cvtusepi32_epi8(sums)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    pub(super) fn v_band(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        chunks: &ChunkTaps,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        for (i, out_row) in band.chunks_exact_mut(row_len).enumerate() {
            let (start, n) = kernel.bounds[y0 + i];
            let start = start - first_row;
            let window = (start, start + n - 1);
            let words = &chunks.words[i * chunks.steps * 3..][..n.div_ceil(4) * 3];
            let (full, rest) = out_row.as_chunks_mut::<64>();
            for (x, out) in full.iter_mut().enumerate() {
                v_tile::<false>(src, kernel, row_len, window, words, x * 64, out);
            }
            if !rest.is_empty() {
                v_tile::<true>(src, kernel, row_len, window, words, full.len() * 64, rest);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn v_tile<const MASKED: bool>(
        src: &[u8],
        kernel: &FixedKernel,
        row_len: usize,
        rows: (usize, usize),
        words: &[i32],
        column: usize,
        out: &mut [u8],
    ) {
        let half = _mm512_set1_epi32(kernel.half());
        let shift = _mm_cvtsi32_si128(kernel.precision as i32);
        let zero = _mm512_setzero_si512();
        let (start, last) = rows;
        let mut sums = [[half; 4], [zero; 4], [zero; 4]];
        for (s, levels) in words.as_chunks::<3>().0.iter().enumerate() {
            let mut rows = [zero; 4];
            for (j, row) in rows.iter_mut().enumerate() {
                let y = (start + 4 * s + j).min(last);
                let bytes = &src[y * row_len + column..][..out.len()];
                *row = if MASKED {
                    load_masked(bytes)
                } else {
                    load64(&bytes.as_chunks::<64>().0[0])
                };
            }
            let (ab_lo, ab_hi) = (
                _mm512_unpacklo_epi8(rows[0], rows[1]),
                _mm512_unpackhi_epi8(rows[0], rows[1]),
            );
            let (cd_lo, cd_hi) = (
                _mm512_unpacklo_epi8(rows[2], rows[3]),
                _mm512_unpackhi_epi8(rows[2], rows[3]),
            );
            let tiles = [
                _mm512_unpacklo_epi16(ab_lo, cd_lo),
                _mm512_unpackhi_epi16(ab_lo, cd_lo),
                _mm512_unpacklo_epi16(ab_hi, cd_hi),
                _mm512_unpackhi_epi16(ab_hi, cd_hi),
            ];
            for (sums, &word) in sums.iter_mut().zip(levels) {
                let taps = _mm512_set1_epi32(word);
                for (sum, &tile) in sums.iter_mut().zip(&tiles) {
                    *sum = _mm512_dpbusd_epi32(*sum, tile, taps);
                }
            }
        }
        let [sum0, sum1, sum2] = sums;
        let (s0, s1, s2, s3) = (
            recombined(sum0[0], sum1[0], sum2[0], shift),
            recombined(sum0[1], sum1[1], sum2[1], shift),
            recombined(sum0[2], sum1[2], sum2[2], shift),
            recombined(sum0[3], sum1[3], sum2[3], shift),
        );
        let bytes = _mm512_packus_epi16(_mm512_packus_epi32(s0, s1), _mm512_packus_epi32(s2, s3));
        if MASKED {
            store_masked(out, bytes);
        } else {
            store64(&mut out.as_chunks_mut::<64>().0[0], bytes);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn recombined(sum0: __m512i, sum1: __m512i, sum2: __m512i, shift: __m128i) -> __m512i {
        let high = _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(sum2), sum1);
        _mm512_sra_epi32(
            _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(high), sum0),
            shift,
        )
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn load64(bytes: &[u8; 64]) -> __m512i {
        // SAFETY: the array is exactly 64 bytes.
        unsafe { _mm512_loadu_epi8(bytes.as_ptr().cast::<i8>()) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn store64(out: &mut [u8; 64], bytes: __m512i) {
        // SAFETY: the array is exactly 64 bytes.
        unsafe { _mm512_storeu_epi8(out.as_mut_ptr().cast::<i8>(), bytes) }
    }

    #[inline]
    fn mask64(len: usize) -> __mmask64 {
        debug_assert!(len <= 64, "{len} bytes exceed a vector");
        if len >= 64 {
            !0
        } else {
            (1_u64 << len) - 1
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn load_masked(bytes: &[u8]) -> __m512i {
        // SAFETY: the mask selects exactly the slice's bytes and a masked
        // load reads no byte outside its mask.
        unsafe { _mm512_maskz_loadu_epi8(mask64(bytes.len()), bytes.as_ptr().cast::<i8>()) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn store_masked(out: &mut [u8], bytes: __m512i) {
        // SAFETY: the mask selects exactly the slice's bytes and a masked
        // store writes no byte outside its mask.
        unsafe { _mm512_mask_storeu_epi8(out.as_mut_ptr().cast::<i8>(), mask64(out.len()), bytes) }
    }
}

fn pil_resample_horizontal_into<const C: usize>(
    src: &[u8],
    rows: usize,
    in_w: usize,
    out_w: usize,
    (kernel, pass): (&FixedKernel, &WidthPass),
    refused: Option<&AtomicBool>,
    out: &mut [u8],
) {
    let row_out = out_w * C;
    let tasks = par_threads(out.len(), rows);
    let run = |start, band: &mut [u8]| {
        let mut scratch = BandScratch::default();
        #[cfg(target_arch = "x86_64")]
        if !scratch.try_prepare(refused, pass.scratch_need::<C>(in_w)) {
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = refused;
        pass.rows::<C>(src, kernel, in_w, out_w, start, band, &mut scratch);
        #[cfg(target_arch = "x86_64")]
        scratch.flush_refused(refused);
    };
    if tasks <= 1 {
        run(0, out);
        return;
    }
    let band_rows = rows.div_ceil(tasks);
    parallel_scope(|scope| {
        let mut rest = out;
        let mut y0 = 0;
        while y0 < rows {
            let n = band_rows.min(rows - y0);
            let (band, tail) = rest.split_at_mut(n * row_out);
            rest = tail;
            let start = y0;
            scope.spawn(move |_| run(start, band));
            y0 += n;
        }
    });
}

fn pil_resample_vertical<const C: usize>(
    src: &[u8],
    out_h: usize,
    width: usize,
    kernel: &FixedKernel,
    buffers: Buffers,
) -> Vec<u8> {
    let mut out = buffers.output(out_h * width * C);
    pil_resample_vertical_into::<C>(src, out_h, width, kernel, None, &mut out);
    out
}

fn pil_resample_vertical_into<const C: usize>(
    src: &[u8],
    out_h: usize,
    width: usize,
    kernel: &FixedKernel,
    refused: Option<&AtomicBool>,
    out: &mut [u8],
) {
    let row_len = width * C;
    let pass = HeightPass::new();
    let tasks = par_threads(out.len(), out_h);
    if tasks <= 1 {
        pass.rows_in(src, 0, kernel, row_len, 0, out, refused);
        return;
    }
    let band_rows = out_h.div_ceil(tasks);
    parallel_scope(|scope| {
        let mut rest = out;
        let mut y0 = 0;
        while y0 < out_h {
            let n = band_rows.min(out_h - y0);
            let (band, tail) = rest.split_at_mut(n * row_len);
            rest = tail;
            let start = y0;
            scope.spawn(move |_| pass.rows_in(src, 0, kernel, row_len, start, band, refused));
            y0 += n;
        }
    });
}

const PIL_BAND_BYTES: usize = 512 * 1024;

/// Source rows the width pass's vector arms take per block; a band's new
/// rows end on a block so that no band ends in an arm's one-row tail.
const PIL_WIDTH_ROWS: usize = 4;

struct BandedPasses<'a, const C: usize> {
    src: &'a [u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    width: &'a FixedKernel,
    height: &'a FixedKernel,
    width_pass: &'a WidthPass,
    height_pass: HeightPass,
    band_bytes: usize,
    buffers: Buffers,
    refused: Option<&'a AtomicBool>,
}

impl<const C: usize> BandedPasses<'_, C> {
    fn band_rows(&self) -> usize {
        let window = self.height.bounds.iter().map(|&(_, taps)| taps).max();
        let budget = self.band_bytes / (self.out_w * C);
        let rows = window.unwrap_or(0).max(budget);
        rows.saturating_add(PIL_WIDTH_ROWS - 1).min(self.in_h)
    }

    fn rows(&self, y0: usize, mut out: &mut [u8], shared_mid: Option<&mut Vec<u8>>) {
        let row_len = self.out_w * C;
        let mut owned = if shared_mid.is_none() {
            self.buffers
                .band(|| self.band_rows().saturating_mul(row_len))
        } else {
            Vec::new()
        };
        let mid = shared_mid.unwrap_or(&mut owned);
        let mut scratch = BandScratch::default();
        #[cfg(target_arch = "x86_64")]
        if !scratch.try_prepare(self.refused, self.width_pass.scratch_need::<C>(self.in_w)) {
            if owned.capacity() > 0 {
                self.buffers.release(owned);
            }
            return;
        }
        let (mut mid_start, mut mid_end) = (0, 0);
        let mut y = y0;
        let end = y0 + out.len() / row_len;
        while y < end {
            let (start, n) = self.height.bounds[y];
            let mut stop = start + n;
            let mut y1 = y + 1;
            while y1 < end {
                let (next_start, next_n) = self.height.bounds[y1];
                let next_stop = stop.max(next_start + next_n);
                if (next_stop - start) * row_len > self.band_bytes {
                    break;
                }
                stop = next_stop;
                y1 += 1;
            }
            // Windows start in order, so the band starts at or after the buffer's rows.
            let stop = stop.next_multiple_of(PIL_WIDTH_ROWS).min(self.in_h);
            let kept = mid_end.clamp(start, stop);
            if kept > start {
                mid.copy_within(
                    (start - mid_start) * row_len..(kept - mid_start) * row_len,
                    0,
                );
            }
            let needed = (stop - start) * row_len;
            if mid.len() < needed {
                if !try_reserve_or_refuse(mid, needed - mid.len(), self.refused) {
                    break;
                }
                mid.resize(needed, 0);
            }
            if kept < stop {
                self.width_pass.rows::<C>(
                    self.src,
                    self.width,
                    self.in_w,
                    self.out_w,
                    kept,
                    &mut mid[(kept - start) * row_len..needed],
                    &mut scratch,
                );
                #[cfg(target_arch = "x86_64")]
                if scratch.flush_refused(self.refused) {
                    break;
                }
            }
            (mid_start, mid_end) = (start, stop);
            let (band, rest) = out.split_at_mut((y1 - y) * row_len);
            let r = self.refused;
            self.height_pass
                .rows_in(&mid[..needed], mid_start, self.height, row_len, y, band, r);
            out = rest;
            y = y1;
        }
        if owned.capacity() > 0 {
            self.buffers.release(owned);
        }
    }
}

/// Reference tap count (4-tap bicubic) for scaling two-pass PIL resize work against the pool floor.
pub(super) const PIL_RESAMPLE_REF_TAPS: usize = 4;

/// Average taps per output pixel, rounded to the nearest whole tap, on the axis with more.
fn pil_avg_taps(width: &FixedKernel, out_w: usize, height: &FixedKernel, out_h: usize) -> usize {
    let avg = |taps: usize, outputs: usize| {
        let outputs = outputs.max(1);
        (taps + outputs / 2) / outputs
    };
    avg(width.taps.values.len(), out_w).max(avg(height.taps.values.len(), out_h))
}

fn pil_retained_span(bounds: &[(usize, usize)], limit: usize) -> usize {
    let Some(&(first, _)) = bounds.first() else {
        return 0;
    };
    let Some(&(last_start, last_n)) = bounds.last() else {
        return 0;
    };
    last_start
        .saturating_add(last_n)
        .min(limit)
        .saturating_sub(first)
}

fn pil_retained_src_bytes(
    width: &FixedKernel,
    in_w: usize,
    height: &FixedKernel,
    in_h: usize,
    channels: usize,
    src_len: usize,
) -> usize {
    pil_retained_span(&height.bounds, in_h)
        .saturating_mul(pil_retained_span(&width.bounds, in_w))
        .saturating_mul(channels)
        .min(src_len)
}

pub(super) fn pil_both_work_bytes(src_len: usize, out_len: usize, avg_taps: usize) -> usize {
    let mean_bytes = src_len.saturating_add(out_len) / 2;
    mean_bytes.saturating_mul(avg_taps.min(PIL_RESAMPLE_REF_TAPS)) / PIL_RESAMPLE_REF_TAPS
}

/// The width pass runs first and rounds to bytes before the height pass, as Pillow and torch do.
fn pil_resample_both_into<const C: usize>(
    src: &[u8],
    ((in_w, in_h), (out_w, out_h)): ((usize, usize), (usize, usize)),
    (width, width_pass, height): (&FixedKernel, &WidthPass, &FixedKernel),
    (band_bytes, buffers, mid): (usize, Buffers, Option<&mut Vec<u8>>),
    refused: Option<&AtomicBool>,
    out: &mut [u8],
) {
    let row_len = out_w * C;
    let passes = &BandedPasses::<C> {
        src,
        in_w,
        in_h,
        out_w,
        width,
        height,
        width_pass,
        height_pass: HeightPass::new(),
        band_bytes,
        buffers,
        refused,
    };
    let src_bytes = pil_retained_src_bytes(width, in_w, height, in_h, C, src.len());
    let avg_taps = pil_avg_taps(width, out_w, height, out_h);
    let tasks = par_threads(pil_both_work_bytes(src_bytes, out.len(), avg_taps), out_h);
    if tasks <= 1 {
        passes.rows(0, out, mid);
        return;
    }
    let band_rows = out_h.div_ceil(tasks);
    parallel_scope(|scope| {
        let mut rest = out;
        let mut y0 = 0;
        while y0 < out_h {
            let n = band_rows.min(out_h - y0);
            let (band, tail) = rest.split_at_mut(n * row_len);
            rest = tail;
            let start = y0;
            scope.spawn(move |_| passes.rows(start, band, None));
            y0 += n;
        }
    });
}

/// Pillow-exact BICUBIC resize (RGB8), matching `PIL.Image.resize(.., BICUBIC)`.
pub fn resize_bicubic_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        Buffers::Fresh,
    )
}

fn resize_pil_image(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    filter: PilResizeFilter,
    buffers: Buffers,
) -> DynamicImage {
    let (in_w, in_h, rgb) = rgb_bytes(image);
    let output = resize_pil_bytes_in::<3>(
        &rgb,
        (in_w as u32, in_h as u32),
        (out_w, out_h),
        (filter, KernelQuantization::Pillow),
        buffers,
    );
    #[expect(
        clippy::expect_used,
        reason = "output is exactly out_w*out_h*3 bytes by construction"
    )]
    DynamicImage::ImageRgb8(
        RgbImage::from_raw(out_w, out_h, output).expect("pil resize buffer size"),
    )
}

fn resize_bicubic_pil_rgb_in(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
    buffers: Buffers,
) -> Result<Vec<u8>> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if data.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "PIL bicubic RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        )));
    }
    if width == 0 || height == 0 {
        return Err(TransformError::ShapeError(format!(
            "PIL bicubic RGB source {width}x{height} must be non-empty"
        )));
    }
    if out_w == 0 || out_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "PIL bicubic RGB target {out_w}x{out_h} must be non-empty"
        )));
    }
    Ok(resize_pil_bytes_in::<3>(
        data,
        (width, height),
        (out_w, out_h),
        (PilResizeFilter::Bicubic, KernelQuantization::Pillow),
        buffers,
    ))
}

pub(crate) fn resize_bicubic_pil_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<RgbImage> {
    let output = resize_bicubic_pil_rgb_in(data, width, height, out_w, out_h, Buffers::Fresh)?;
    RgbImage::from_raw(out_w, out_h, output).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build PIL bicubic RGB image for {out_w}x{out_h}"
        ))
    })
}

/// [`resize_bicubic_pil_rgb`] into a pooled buffer (`Buffers::Pooled`); wrap in
/// [`crate::buffer_pool::PooledFrame`] to recycle on drop.
pub(super) fn resize_bicubic_pil_rgb_pooled(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>> {
    resize_bicubic_pil_rgb_in(data, width, height, out_w, out_h, Buffers::Pooled)
}

pub(super) fn resize_bilinear_pil_rgb_pooled_into(
    data: &[u8],
    (width, height): (u32, u32),
    (out_w, out_h): (u32, u32),
    out: &mut [u8],
) -> Result<()> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    let out_expected = (out_w as usize)
        .saturating_mul(out_h as usize)
        .saturating_mul(3);
    if data.len() != expected
        || out.len() != out_expected
        || width == 0
        || height == 0
        || out_w == 0
        || out_h == 0
    {
        let (in_len, out_len) = (data.len(), out.len());
        return Err(TransformError::ShapeError(format!(
            "PIL bilinear RGB resize {width}x{height} ({in_len}B/{expected}B) -> \
             {out_w}x{out_h} ({out_len}B/{out_expected}B)"
        )));
    }
    resize_pil_bytes_into::<3>(
        data,
        (width, height),
        (out_w, out_h),
        (PilResizeFilter::Bilinear, KernelQuantization::Pillow),
        Buffers::Pooled,
        out,
    );
    Ok(())
}

#[cfg(test)]
pub(super) fn resize_bilinear_pil_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<RgbImage> {
    let (in_w, in_h) = (width as usize, height as usize);
    let expected = in_w.saturating_mul(in_h).saturating_mul(3);
    if data.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "PIL bilinear RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        )));
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "PIL bilinear RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        )));
    }
    let output = resize_pil_bytes::<3>(
        data,
        width,
        height,
        out_w,
        out_h,
        PilResizeFilter::Bilinear,
        KernelQuantization::Pillow,
    );
    RgbImage::from_raw(out_w, out_h, output).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build PIL bilinear RGB image for {out_w}x{out_h}"
        ))
    })
}

pub(crate) fn resize_bicubic_pil_rgba(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
) -> image::RgbaImage {
    let owned;
    let rgba = match image {
        DynamicImage::ImageRgba8(rgba) => rgba,
        _ => {
            owned = image.to_rgba8();
            &owned
        }
    };
    let (in_w, in_h) = rgba.dimensions();
    if (in_w, in_h) == (out_w, out_h) {
        return rgba.clone();
    }
    let mut premultiplied = Vec::with_capacity(rgba.as_raw().len());
    for &[r, g, b, a] in rgba.as_raw().as_chunks::<4>().0 {
        premultiplied.extend_from_slice(&[
            mul_div_255(r, a),
            mul_div_255(g, a),
            mul_div_255(b, a),
            a,
        ]);
    }
    let mut output = resize_pil_bytes::<4>(
        &premultiplied,
        in_w,
        in_h,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        KernelQuantization::Pillow,
    );
    for pixel in output.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        if alpha != 0 && alpha != 255 {
            for value in &mut pixel[..3] {
                *value = (255 * u32::from(*value) / alpha).min(255) as u8;
            }
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "output is exactly out_w*out_h*4 bytes by construction"
    )]
    image::RgbaImage::from_raw(out_w, out_h, output).expect("pil rgba resize buffer size")
}

#[inline]
fn mul_div_255(value: u8, alpha: u8) -> u8 {
    let product = u32::from(value) * u32::from(alpha) + 128;
    (((product >> 8) + product) >> 8) as u8
}

/// Pillow-exact LANCZOS resize (RGB8), matching `PIL.Image.resize(.., LANCZOS)`.
pub fn resize_lanczos_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Lanczos,
        Buffers::Fresh,
    )
}

/// Pillow-exact BILINEAR resize (RGB8), matching `PIL.Image.resize(.., BILINEAR)`.
pub fn resize_bilinear_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Bilinear,
        Buffers::Fresh,
    )
}

#[inline(never)]
fn resize_bilinear_pil_luma_into(grey: &image::GrayImage, out_w: u32, out_h: u32, out: &mut [u8]) {
    let (in_w, in_h) = (grey.width(), grey.height());
    let levels = &grey.as_raw()[..in_w as usize * in_h as usize];
    debug_assert_eq!(out.len(), out_w as usize * out_h as usize * 3);
    if (in_w, in_h) == (out_w, out_h) {
        spread_grey(levels, out);
        return;
    }
    if u64::from(in_w) * u64::from(in_h) <= u64::from(out_w) * u64::from(out_h) {
        let mut rgb = plain_buffer(3 * levels.len());
        spread_grey(levels, &mut rgb);
        resize_pil_bytes_into::<3>(
            &rgb,
            (in_w, in_h),
            (out_w, out_h),
            (PilResizeFilter::Bilinear, KernelQuantization::Pillow),
            Buffers::Pooled,
            out,
        );
        return;
    }
    let resized = resize_pil_bytes_in::<1>(
        levels,
        (in_w, in_h),
        (out_w, out_h),
        (PilResizeFilter::Bilinear, KernelQuantization::Pillow),
        Buffers::Pooled,
    );
    spread_grey(&resized, out);
    buffer_pool::recycle(resized);
}

pub(crate) fn resize_bilinear_pil_pooled_into(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    out: &mut [u8],
) {
    if let DynamicImage::ImageLuma8(grey) = image {
        resize_bilinear_pil_luma_into(grey, out_w, out_h, out);
        return;
    }
    let (in_w, in_h, rgb) = rgb_bytes(image);
    resize_pil_bytes_into::<3>(
        &rgb,
        (in_w as u32, in_h as u32),
        (out_w, out_h),
        (PilResizeFilter::Bilinear, KernelQuantization::Pillow),
        Buffers::Pooled,
        out,
    );
}

fn resize_pil_bytes<const C: usize>(
    data: &[u8],
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    filter: PilResizeFilter,
    quantization: KernelQuantization,
) -> Vec<u8> {
    let kernel = (filter, quantization);
    resize_pil_bytes_in::<C>(data, (in_w, in_h), (out_w, out_h), kernel, Buffers::Fresh)
}

fn resize_pil_bytes_in<const C: usize>(
    data: &[u8],
    (in_w, in_h): (u32, u32),
    (out_w, out_h): (u32, u32),
    kernel: (PilResizeFilter, KernelQuantization),
    buffers: Buffers,
) -> Vec<u8> {
    let len = out_w as usize * out_h as usize * C;
    if len == 0 {
        // A zero-sized target has no pixels; the band resamplers would panic on a zero chunk size.
        return Vec::new();
    }
    if (in_w, in_h) == (out_w, out_h) {
        return data.to_vec();
    }
    let mut out = buffers.output(len);
    resize_pil_bytes_into::<C>(
        data,
        (in_w, in_h),
        (out_w, out_h),
        kernel,
        buffers,
        &mut out,
    );
    out
}

fn resize_pil_bytes_into<const C: usize>(
    data: &[u8],
    (in_w, in_h): (u32, u32),
    (out_w, out_h): (u32, u32),
    (filter, quantization): (PilResizeFilter, KernelQuantization),
    buffers: Buffers,
    out: &mut [u8],
) {
    const {
        assert!(
            C == 1 || C == 3 || C == 4,
            "the Pillow-exact resample takes one, three or four channels"
        );
    }
    let key = KernelKey::of::<C>(((in_w, in_h), (out_w, out_h)), (filter, quantization));
    let (in_w, in_h, out_w, out_h) = (in_w as usize, in_h as usize, out_w as usize, out_h as usize);
    debug_assert_eq!(out.len(), out_w * out_h * C);
    if out.is_empty() {
    } else if in_w == out_w && in_h == out_h {
        out.copy_from_slice(data);
    } else {
        let sizes = ((in_w, in_h), (out_w, out_h));
        KEPT_KERNELS.resample_into::<C>(&key, data, sizes, buffers, out);
    }
}

const KEPT_SETS: usize = 4;

const KEPT_BYTES: usize = 4 << 20;

fn capacity_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

struct ResampleKernels {
    width: Option<(FixedKernel, WidthPass)>,
    height: Option<FixedKernel>,
}

impl ResampleKernels {
    fn new<const C: usize>(key: &KernelKey) -> Self {
        debug_assert_eq!(key.channels, C, "a width pass reads the key's channels");
        let ((in_w, in_h), (out_w, out_h)) = key.sides();
        let (filter, quantization) = (key.filter, key.quantization);
        let whole = key.window == (0, 0, key.target.0, key.target.1);
        let [x, y, w, h] = <[u32; 4]>::from(key.window).map(|side| side as usize);
        let axis = |from, to, outputs: Range<usize>| {
            let kernel = FixedKernel::new(from, to, filter, quantization);
            if whole {
                kernel
            } else {
                kernel.window(outputs)
            }
        };
        let width = (in_w != out_w).then(|| {
            let kernel = axis(in_w, out_w, x..x + w);
            let pass = WidthPass::new::<C>(&kernel);
            (kernel, pass)
        });
        let height = (in_h != out_h).then(|| axis(in_h, out_h, y..y + h));
        Self { width, height }
    }

    fn held_bytes(&self) -> usize {
        self.heap_bytes() + size_of::<(AtomicUsize, AtomicUsize, Self)>()
    }

    fn heap_bytes(&self) -> usize {
        let width = self.width.as_ref();
        let passes = width.map_or(0, |(_, pass)| pass.heap_bytes());
        let kernels = [width.map(|(kernel, _)| kernel), self.height.as_ref()];
        passes
            + kernels
                .into_iter()
                .flatten()
                .map(FixedKernel::heap_bytes)
                .sum::<usize>()
    }

    fn resample_into<const C: usize>(
        &self,
        data: &[u8],
        (in_w, in_h): (usize, usize),
        (out_w, out_h): (usize, usize),
        buffers: Buffers,
        out: &mut [u8],
    ) {
        let b = (buffers, None);
        self.resample_into_with_mid::<C>(data, (in_w, in_h), (out_w, out_h), b, None, out);
    }

    fn resample_into_with_mid<const C: usize>(
        &self,
        data: &[u8],
        (in_w, in_h): (usize, usize),
        (out_w, out_h): (usize, usize),
        (buffers, refused): (Buffers, Option<&AtomicBool>),
        mid: Option<&mut Vec<u8>>,
        out: &mut [u8],
    ) {
        match (&self.width, &self.height) {
            (None, None) => out.copy_from_slice(data),
            (None, Some(h)) => pil_resample_vertical_into::<C>(data, out_h, in_w, h, refused, out),
            (Some((w, p)), None) => {
                pil_resample_horizontal_into::<C>(data, in_h, in_w, out_w, (w, p), refused, out);
            }
            (Some((width, pass)), Some(height)) => pil_resample_both_into::<C>(
                data,
                ((in_w, in_h), (out_w, out_h)),
                (width, pass, height),
                (PIL_BAND_BYTES, buffers, mid),
                refused,
                out,
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct KernelKey {
    channels: usize,
    source: (u32, u32),
    target: (u32, u32),
    window: (u32, u32, u32, u32),
    filter: PilResizeFilter,
    quantization: KernelQuantization,
    arm: WidthArm,
}

impl KernelKey {
    fn of<const C: usize>(
        (source, target): ((u32, u32), (u32, u32)),
        kernel: (PilResizeFilter, KernelQuantization),
    ) -> Self {
        Self::of_window::<C>((source, target), (0, 0, target.0, target.1), kernel)
    }

    fn of_window<const C: usize>(
        (source, target): ((u32, u32), (u32, u32)),
        window: (u32, u32, u32, u32),
        (filter, quantization): (PilResizeFilter, KernelQuantization),
    ) -> Self {
        Self {
            channels: C,
            source,
            target,
            window,
            filter,
            quantization,
            arm: WidthArm::here(),
        }
    }

    fn sides(&self) -> ((usize, usize), (usize, usize)) {
        let [in_w, in_h, out_w, out_h] =
            [self.source.0, self.source.1, self.target.0, self.target.1].map(|side| side as usize);
        ((in_w, in_h), (out_w, out_h))
    }
}

struct KeptKernels {
    state: Mutex<KeptState>,
    most_bytes: usize,
}

struct KeptState {
    sets: [Option<KeptSet>; KEPT_SETS],
    seen: [Option<KernelKey>; KEPT_SETS],
}

struct KeptSet {
    key: KernelKey,
    kernels: Arc<ResampleKernels>,
    bytes: usize,
}

enum Found {
    Kept(Arc<ResampleKernels>),
    Again,
    Not,
}

static KEPT_KERNELS: KeptKernels = KeptKernels::new(KEPT_BYTES);

impl KeptKernels {
    const fn new(most_bytes: usize) -> Self {
        Self {
            state: Mutex::new(KeptState {
                sets: [const { None }; KEPT_SETS],
                seen: [None; KEPT_SETS],
            }),
            most_bytes,
        }
    }

    fn resample_into<const C: usize>(
        &self,
        key: &KernelKey,
        data: &[u8],
        (source, target): ((usize, usize), (usize, usize)),
        buffers: Buffers,
        out: &mut [u8],
    ) {
        self.with_kernels::<C, _>(key, |kernels| {
            kernels.resample_into::<C>(data, source, target, buffers, out);
        });
    }

    /// The lock is released before `run` starts, so no call waits on another's resample.
    fn with_kernels<const C: usize, R>(
        &self,
        key: &KernelKey,
        run: impl FnOnce(&ResampleKernels) -> R,
    ) -> R {
        match self.find(key) {
            Found::Kept(kernels) => run(&kernels),
            Found::Again => {
                let kernels = Arc::new(ResampleKernels::new::<C>(key));
                // The sets pushed out are freed here, the lock released.
                drop(self.keep(*key, &kernels));
                run(&kernels)
            }
            Found::Not => run(&ResampleKernels::new::<C>(key)),
        }
    }

    fn kept(&self, key: &KernelKey) -> Option<Arc<ResampleKernels>> {
        self.try_state().and_then(|mut state| state.kept(key))
    }

    fn shared<const C: usize>(&self, key: KernelKey) -> Arc<ResampleKernels> {
        let kept = self.try_state().and_then(|mut state| state.kept(&key));
        if let Some(kernels) = kept {
            return kernels;
        }
        let kernels = Arc::new(ResampleKernels::new::<C>(&key));
        drop(self.keep(key, &kernels));
        kernels
    }

    /// `try_lock`, never `lock`: a request that meets the lock held builds its own kernels; nothing
    /// that can panic runs under it, so a poisoned lock is read as it stands.
    fn try_state(&self) -> Option<MutexGuard<'_, KeptState>> {
        match self.state.try_lock() {
            Ok(state) => Some(state),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn find(&self, key: &KernelKey) -> Found {
        let Some(mut state) = self.try_state() else {
            return Found::Not;
        };
        if let Some(kernels) = state.kept(key) {
            return Found::Kept(kernels);
        }
        if take_seen(&mut state.seen, key) {
            Found::Again
        } else {
            state.seen.rotate_right(1);
            state.seen[0] = Some(*key);
            Found::Not
        }
    }

    /// Returns the sets pushed out, which the caller frees after the lock is released.
    fn keep(&self, key: KernelKey, kernels: &Arc<ResampleKernels>) -> [Option<KeptSet>; KEPT_SETS] {
        let mut dropped: [Option<KeptSet>; KEPT_SETS] = [const { None }; KEPT_SETS];
        let bytes = kernels.held_bytes();
        if bytes > self.most_bytes {
            return dropped;
        }
        if let Some(mut state) = self.try_state() {
            take_seen(&mut state.seen, &key);
            let sets = &mut state.sets;
            if !sets.iter().flatten().any(|kept| kept.key == key) {
                let mut held: usize = sets.iter().flatten().map(|kept| kept.bytes).sum();
                for index in (0..KEPT_SETS).rev() {
                    let full = index == KEPT_SETS - 1 || held + bytes > self.most_bytes;
                    if full && sets[index].is_some() {
                        dropped[index] = sets[index].take();
                        held -= dropped[index].as_ref().map_or(0, |kept| kept.bytes);
                    }
                }
                sets.rotate_right(1);
                sets[0] = Some(KeptSet {
                    key,
                    kernels: Arc::clone(kernels),
                    bytes,
                });
            }
        }
        dropped
    }
}

impl KeptState {
    #[inline(always)]
    fn kept(&mut self, key: &KernelKey) -> Option<Arc<ResampleKernels>> {
        for index in 0..KEPT_SETS {
            if let Some(kept) = &self.sets[index] {
                if kept.key == *key {
                    let kernels = Arc::clone(&kept.kernels);
                    self.sets[..=index].rotate_right(1);
                    return Some(kernels);
                }
            }
        }
        None
    }
}

fn take_seen(seen: &mut [Option<KernelKey>; KEPT_SETS], key: &KernelKey) -> bool {
    let Some(index) = seen.iter().position(|seen| *seen == Some(*key)) else {
        return false;
    };
    seen[index] = None;
    seen[index..].rotate_left(1);
    true
}

fn resize_pil_bytes_window<const C: usize>(
    data: &[u8],
    (in_w, in_h): (u32, u32),
    (out_w, out_h): (u32, u32),
    (x, y, w, h): (u32, u32, u32, u32),
    filter: PilResizeFilter,
    quantization: KernelQuantization,
) -> Vec<u8> {
    debug_assert!(x + w <= out_w && y + h <= out_h);
    let sizes = ((in_w, in_h), (out_w, out_h));
    let key = KernelKey::of_window::<C>(sizes, (x, y, w, h), (filter, quantization));
    let (in_w, in_h, out_w, out_h) = (in_w as usize, in_h as usize, out_w as usize, out_h as usize);
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let resample = |data: &[u8], source: (usize, usize)| {
        let mut out = Buffers::Fresh.output(w * h * C);
        let pass = (source, (w, h));
        KEPT_KERNELS.resample_into::<C>(&key, data, pass, Buffers::Fresh, &mut out);
        out
    };
    match (in_w != out_w, in_h != out_h) {
        (false, false) => crop_bytes::<C>(data, in_w, (x, y, w, h)),
        (true, false) => resample(&data[y * in_w * C..(y + h) * in_w * C], (in_w, h)),
        (false, true) => resample(&crop_bytes::<C>(data, in_w, (x, 0, w, in_h)), (w, in_h)),
        (true, true) => resample(data, (in_w, in_h)),
    }
}

fn crop_bytes<const C: usize>(
    data: &[u8],
    row_w: usize,
    (x, y, w, h): (usize, usize, usize, usize),
) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * C);
    for row in y..y + h {
        out.extend_from_slice(&data[(row * row_w + x) * C..(row * row_w + x + w) * C]);
    }
    out
}

fn resize_torch_uint8_rgb(
    data: &[u8],
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    filter: PilResizeFilter,
    buffers: Buffers,
) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    {
        let kernel = (filter, KernelQuantization::TorchUint8);
        resize_pil_bytes_in::<3>(data, (in_w, in_h), (out_w, out_h), kernel, buffers)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = buffers;
        super::torch_resample::resize_rgb(
            data,
            in_w as usize,
            in_h as usize,
            out_w as usize,
            out_h as usize,
            filter,
        )
    }
}

/// Resizes packed RGB bytes as `torch.nn.functional.interpolate(mode="bicubic", antialias=True)`
/// does on a CPU `uint8` tensor; errs when `data` is not `width * height * 3` bytes or a size is 0.
pub fn resize_bicubic_torch_aa_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<RgbImage> {
    let (in_w, in_h) = (width as usize, height as usize);
    let expected = in_w.saturating_mul(in_h).saturating_mul(3);
    if data.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "torch bicubic RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        )));
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "torch bicubic RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        )));
    }
    let output = resize_torch_uint8_rgb(
        data,
        width,
        height,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        Buffers::Fresh,
    );
    RgbImage::from_raw(out_w, out_h, output).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build torch bicubic RGB image for {out_w}x{out_h}"
        ))
    })
}

/// Clip-local scratch reused across frames of a [`ClipBicubic`] resize (nothing kept after drop).
/// Reuses `mid` only when `par_threads` gives the resize one task; a resize split across pool
/// threads takes a fresh band buffer per task.
#[derive(Default)]
pub(crate) struct ClipResizeScratch {
    mid: Vec<u8>,
    slots: Vec<Vec<u8>>,
}

impl ClipResizeScratch {
    /// Resizes `data` into caller-owned `out`, reusing `self.mid` when `par_threads <= 1`.
    /// Overwrites `out` whole on `Ok(true)`; on a size or length mismatch returns `Ok(false)`
    /// leaving `out` and `self.mid` untouched. On `pooled && x86_64`, band growth is fallible.
    pub(crate) fn resize_into(
        &mut self,
        kernels: &ClipBicubic,
        width: u32,
        height: u32,
        data: &[u8],
        out: &mut [u8],
        pooled: bool,
    ) -> Result<bool> {
        let Some(expected_out) = kernels.checked_lens(width, height, data.len()) else {
            return Ok(false);
        };
        if out.len() != expected_out {
            return Ok(false);
        }
        let refused = AtomicBool::new(false);
        let on = pooled && cfg!(target_arch = "x86_64");
        let buffers = if on { Buffers::Pooled } else { Buffers::Fresh };
        kernels.kernels.resample_into_with_mid::<3>(
            data,
            kernels.source,
            kernels.target,
            (buffers, on.then_some(&refused)),
            Some(&mut self.mid),
            out,
        );
        check_band_refused(&refused, kernels.source, kernels.target)?;
        Ok(true)
    }

    /// Resizes `data` into `self.slots[slot_idx]`, reusing prior slot storage (and `self.mid`
    /// when `par_threads <= 1`).
    pub(crate) fn resize_slot(
        &mut self,
        kernels: &ClipBicubic,
        width: u32,
        height: u32,
        data: &[u8],
        slot_idx: usize,
    ) -> std::result::Result<bool, std::collections::TryReserveError> {
        let Some(expected_out) = kernels.checked_lens(width, height, data.len()) else {
            return Ok(false);
        };
        if slot_idx >= self.slots.len() {
            self.slots.try_reserve(slot_idx + 1 - self.slots.len())?;
            self.slots.resize_with(slot_idx + 1, Vec::new);
        }
        let slot = &mut self.slots[slot_idx];
        if slot.len() < expected_out {
            slot.try_reserve_exact(expected_out - slot.len())?;
            slot.resize(expected_out, 0);
        } else {
            slot.truncate(expected_out);
        }
        kernels.kernels.resample_into_with_mid::<3>(
            data,
            kernels.source,
            kernels.target,
            (Buffers::Fresh, None),
            Some(&mut self.mid),
            slot,
        );
        Ok(true)
    }

    /// Borrow a previously filled output slot.
    pub(crate) fn slot(&self, slot_idx: usize) -> &[u8] {
        &self.slots[slot_idx]
    }

    /// Drops cached output slots at or past `keep` and releases `self.mid` before a fallback;
    /// callers holding `slot(i)` indices must keep `keep` above every live index.
    pub(crate) fn drop_slots_from(&mut self, keep: usize) {
        self.slots.truncate(keep);
        self.mid = Vec::new();
    }

    /// Resizes `data` into slot `0`, propagating reservation errors to callers.
    pub(crate) fn resize(
        &mut self,
        kernels: &ClipBicubic,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> std::result::Result<Option<&[u8]>, std::collections::TryReserveError> {
        if !self.resize_slot(kernels, width, height, data, 0)? {
            return Ok(None);
        }
        Ok(Some(self.slot(0)))
    }
}

pub(crate) struct ClipBicubic {
    source: (usize, usize),
    target: (usize, usize),
    kernels: Arc<ResampleKernels>,
}

impl ClipBicubic {
    pub(crate) fn pil(frames: usize, source: (u32, u32), target: (u32, u32)) -> Option<Self> {
        Self::new(
            frames,
            source,
            target,
            PilResizeFilter::Bicubic,
            KernelQuantization::Pillow,
        )
    }

    pub(crate) fn torch_aa(frames: usize, source: (u32, u32), target: (u32, u32)) -> Option<Self> {
        if cfg!(target_arch = "x86_64") {
            Self::new(
                frames,
                source,
                target,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            )
        } else {
            None
        }
    }

    pub(crate) fn torch_aa_lanczos(
        frames: usize,
        source: (u32, u32),
        target: (u32, u32),
    ) -> Option<Self> {
        if cfg!(target_arch = "x86_64") {
            Self::new(
                frames,
                source,
                target,
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
            )
        } else {
            None
        }
    }

    fn new(
        frames: usize,
        source: (u32, u32),
        target: (u32, u32),
        filter: PilResizeFilter,
        quantization: KernelQuantization,
    ) -> Option<Self> {
        let key = KernelKey::of::<3>((source, target), (filter, quantization));
        let (source, target) = key.sides();
        let empty = [source.0, source.1, target.0, target.1].contains(&0);
        (frames > 1 && !empty && source != target).then(|| Self {
            source,
            target,
            kernels: KEPT_KERNELS.shared::<3>(key),
        })
    }

    pub(crate) fn takes(&self, width: u32, height: u32) -> bool {
        (width as usize, height as usize) == self.source
    }

    pub(crate) fn takes_to(&self, source: (u32, u32), target: (u32, u32)) -> bool {
        (source.0 as usize, source.1 as usize) == self.source
            && (target.0 as usize, target.1 as usize) == self.target
    }

    fn checked_lens(&self, width: u32, height: u32, data_len: usize) -> Option<usize> {
        let ((in_w, in_h), (out_w, out_h)) = (self.source, self.target);
        let expected_in = in_w.checked_mul(in_h)?.checked_mul(3)?;
        let expected_out = out_w.checked_mul(out_h)?.checked_mul(3)?;
        (self.takes(width, height) && data_len == expected_in).then_some(expected_out)
    }

    pub(crate) fn resize(&self, width: u32, height: u32, data: &[u8]) -> Option<Vec<u8>> {
        let ((in_w, in_h), (out_w, out_h)) = (self.source, self.target);
        let expected = in_w.saturating_mul(in_h).saturating_mul(3);
        if !self.takes(width, height) || data.len() != expected {
            return None;
        }
        let mut out = Buffers::Fresh.output(out_w * out_h * 3);
        let (source, target) = (self.source, self.target);
        self.kernels
            .resample_into::<3>(data, source, target, Buffers::Fresh, &mut out);
        Some(out)
    }

    pub(crate) fn resize_image(&self, width: u32, height: u32, data: &[u8]) -> Option<RgbImage> {
        let (out_w, out_h) = (self.target.0 as u32, self.target.1 as u32);
        let bytes = self.resize(width, height, data)?;
        RgbImage::from_raw(out_w, out_h, bytes)
    }
}

fn check_lanczos_torch_aa_rgb_args(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<usize> {
    let (in_w, in_h) = (width as usize, height as usize);
    let expected = in_w.saturating_mul(in_h).saturating_mul(3);
    if data.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "torch lanczos RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        )));
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "torch lanczos RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        )));
    }
    (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| {
            TransformError::ShapeError(format!(
                "torch lanczos RGB output {out_w}x{out_h} overflows byte length"
            ))
        })
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn resize_lanczos_torch_aa_rgb_into(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
    out: &mut [u8],
) -> Result<()> {
    let expected_out = check_lanczos_torch_aa_rgb_args(data, width, height, out_w, out_h)?;
    if out.len() != expected_out {
        return Err(TransformError::ShapeError(format!(
            "torch lanczos RGB destination has {} bytes, expected {expected_out} for {out_w}x{out_h}",
            out.len()
        )));
    }
    resize_pil_bytes_into::<3>(
        data,
        (width, height),
        (out_w, out_h),
        (PilResizeFilter::Lanczos, KernelQuantization::TorchUint8),
        Buffers::Fresh,
        out,
    );
    Ok(())
}

fn check_band_refused(
    refused: &AtomicBool,
    src: (usize, usize),
    dst: (usize, usize),
) -> Result<()> {
    if refused.load(Ordering::Relaxed) {
        return Err(TransformError::ReserveRefused(format!(
            "cannot reserve torch lanczos RGB resize scratch for {}x{} -> {}x{}",
            src.0, src.1, dst.0, dst.1,
        )));
    }
    Ok(())
}

fn lanczos_rgb_key(source: (u32, u32), target: (u32, u32)) -> KernelKey {
    let kind = (PilResizeFilter::Lanczos, KernelQuantization::TorchUint8);
    KernelKey::of::<3>((source, target), kind)
}

pub(crate) fn has_kept_lanczos_rgb(source: (u32, u32), target: (u32, u32)) -> bool {
    cfg!(target_arch = "x86_64")
        && KEPT_KERNELS
            .kept(&lanczos_rgb_key(source, target))
            .is_some()
}

/// Pooled RGB8 Lanczos resize when kernels are already cached; returns `Ok(None)` on a cache miss
/// so the caller takes the unpooled path without building kernels ahead of the frame reservation.
#[cfg(target_arch = "x86_64")]
pub(crate) fn resize_lanczos_torch_aa_rgb_pooled(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Option<buffer_pool::PooledFrame>> {
    let expected_out = check_lanczos_torch_aa_rgb_args(data, width, height, out_w, out_h)?;
    let Some(kernels) = KEPT_KERNELS.kept(&lanczos_rgb_key((width, height), (out_w, out_h))) else {
        return Ok(None);
    };
    let src = (width as usize, height as usize);
    let dst = (out_w as usize, out_h as usize);
    let mut out = buffer_pool::PooledFrame(buffer_pool::try_take(expected_out).map_err(|err| {
        TransformError::ReserveRefused(format!("cannot reserve Muse Spark resized frame: {err}"))
    })?);
    let refused = AtomicBool::new(false);
    let mode = (Buffers::Pooled, Some(&refused));
    kernels.resample_into_with_mid::<3>(data, src, dst, mode, None, &mut out.0);
    check_band_refused(&refused, src, dst)?;
    Ok(Some(out))
}

#[cfg(any(not(target_arch = "x86_64"), test))]
pub(crate) fn resize_lanczos_torch_aa_rgb_bytes(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>> {
    let expected_out = check_lanczos_torch_aa_rgb_args(data, width, height, out_w, out_h)?;
    #[cfg(target_arch = "x86_64")]
    {
        let mut out = plain_buffer(expected_out);
        resize_lanczos_torch_aa_rgb_into(data, width, height, out_w, out_h, &mut out)?;
        Ok(out)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = expected_out;
        Ok(resize_torch_uint8_rgb(
            data,
            width,
            height,
            out_w,
            out_h,
            PilResizeFilter::Lanczos,
            Buffers::Fresh,
        ))
    }
}

/// On x86-64 the result and band buffers are the pool's: a caller done with the bytes hands them
/// back ([`buffer_pool::recycle`]).
pub(crate) fn resize_bilinear_torch_aa_rgb_bytes(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Vec<u8> {
    let filter = PilResizeFilter::Bilinear;
    resize_torch_uint8_rgb(data, width, height, out_w, out_h, filter, Buffers::Pooled)
}

fn spread_grey(levels: &[u8], rgb: &mut [u8]) {
    for (pixel, &level) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(levels) {
        *pixel = [level; 3];
    }
}

pub(crate) fn resize_bilinear_torch_aa_image<const N: usize>(
    image: &DynamicImage,
    targets: [(u32, u32); N],
) -> [Vec<u8>; N] {
    let (in_w, in_h) = image.dimensions();
    if let DynamicImage::ImageLuma8(grey) = image {
        let levels = &grey.as_raw()[..in_w as usize * in_h as usize];
        let kernel = (PilResizeFilter::Bilinear, KernelQuantization::TorchUint8);
        return targets.map(|target| {
            let resized =
                resize_pil_bytes_in::<1>(levels, (in_w, in_h), target, kernel, Buffers::Pooled);
            let mut rgb = buffer_pool::take(3 * resized.len());
            spread_grey(&resized, &mut rgb);
            buffer_pool::recycle(resized);
            rgb
        });
    }
    let (_, _, rgb) = rgb_bytes(image);
    targets.map(|(out_w, out_h)| resize_bilinear_torch_aa_rgb_bytes(&rgb, in_w, in_h, out_w, out_h))
}

const BILINEAR_TRAILS_ABOVE: u64 = 4_000_000;

pub(crate) fn bilinear_torch_aa_trails_generic(image: &DynamicImage) -> bool {
    let grey = matches!(image, DynamicImage::ImageLuma8(_));
    let pixels = u64::from(image.width()) * u64::from(image.height());
    trails_generic(WidthPass::runs_avx2_rows(), grey, pixels)
}

fn trails_generic(avx2_rows: bool, grey: bool, pixels: u64) -> bool {
    avx2_rows && !grey && pixels > BILINEAR_TRAILS_ABOVE
}

pub(crate) fn resize_bicubic_torch_aa(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
) -> DynamicImage {
    resize_bicubic_torch_aa_in(image, out_w, out_h, Buffers::Fresh)
}

pub(crate) fn resize_bicubic_torch_aa_pooled(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
) -> DynamicImage {
    resize_bicubic_torch_aa_in(image, out_w, out_h, Buffers::Pooled)
}

/// [`resize_bicubic_torch_aa`] with its buffers from `buffers`.
fn resize_bicubic_torch_aa_in(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    buffers: Buffers,
) -> DynamicImage {
    let (in_w, in_h, data) = rgb_bytes(image);
    let output = resize_torch_uint8_rgb(
        &data,
        in_w as u32,
        in_h as u32,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        buffers,
    );
    #[expect(
        clippy::expect_used,
        reason = "output is exactly out_w*out_h*3 bytes by construction"
    )]
    DynamicImage::ImageRgb8(
        RgbImage::from_raw(out_w, out_h, output).expect("torch resize buffer size"),
    )
}

pub(crate) fn resize_bicubic_torch_aa_cropped(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    origin: (u32, u32),
    crop: (u32, u32),
) -> DynamicImage {
    let (in_w, in_h, data) = rgb_bytes(image);
    let output = if cfg!(target_arch = "x86_64") {
        resize_pil_bytes_window::<3>(
            &data,
            (in_w as u32, in_h as u32),
            (out_w, out_h),
            (origin.0, origin.1, crop.0, crop.1),
            PilResizeFilter::Bicubic,
            KernelQuantization::TorchUint8,
        )
    } else {
        let whole = resize_torch_uint8_rgb(
            &data,
            in_w as u32,
            in_h as u32,
            out_w,
            out_h,
            PilResizeFilter::Bicubic,
            Buffers::Fresh,
        );
        crop_bytes::<3>(
            &whole,
            out_w as usize,
            (
                origin.0 as usize,
                origin.1 as usize,
                crop.0 as usize,
                crop.1 as usize,
            ),
        )
    };
    #[expect(
        clippy::expect_used,
        reason = "output is exactly crop.0*crop.1*3 bytes by construction"
    )]
    DynamicImage::ImageRgb8(
        RgbImage::from_raw(crop.0, crop.1, output).expect("torch resize window buffer size"),
    )
}

pub(crate) fn resize_bicubic_torch_aa_into(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    out: &mut [u8],
) {
    let want = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|pixels| pixels.checked_mul(3));
    assert_eq!(Some(out.len()), want, "destination length mismatch");
    let (in_w, in_h, data) = rgb_bytes(image);
    if in_w == out_w as usize && in_h == out_h as usize {
        out.copy_from_slice(&data);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    resize_pil_bytes_into::<3>(
        &data,
        (in_w as u32, in_h as u32),
        (out_w, out_h),
        (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
        Buffers::Pooled,
        out,
    );
    #[cfg(not(target_arch = "x86_64"))]
    out.copy_from_slice(&super::torch_resample::resize_rgb(
        &data,
        in_w,
        in_h,
        out_w as usize,
        out_h as usize,
        PilResizeFilter::Bicubic,
    ));
}

pub(crate) fn squared_resize_serves(w: u32, h: u32, out: u32) -> bool {
    cfg!(target_arch = "x86_64") && w != h && w.max(h) != out && out != 0 && w.min(h) != 0
}

pub(crate) fn resize_bicubic_torch_aa_squared(
    rgb: &RgbImage,
    background: Rgb<u8>,
    out: u32,
) -> Option<RgbImage> {
    if !squared_resize_serves(rgb.width(), rgb.height(), out) {
        return None;
    }
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let (side, size) = (w.max(h), out as usize);
    let kernel = &FixedKernel::new(
        side,
        size,
        PilResizeFilter::Bicubic,
        KernelQuantization::TorchUint8,
    );
    let pass = &WidthPass::new::<3>(kernel);
    let data = &rgb.as_raw()[..w * h * 3];
    let row = size * 3;
    let mut rows = plain_buffer(side * row);
    let (above, rest) = rows.split_at_mut((side - h) / 2 * row);
    let (image, below) = rest.split_at_mut(h * row);
    let width_rows = |start: usize, dst: &mut [u8], scratch: &mut BandScratch| {
        if w > h {
            return pass.rows::<3>(data, kernel, w, size, start, dst, scratch);
        }
        let band_rows = (PIL_BAND_BYTES / (side * 3)).clamp(1, dst.len() / row);
        let left = (side - w) / 2 * 3;
        let mut band = background.0.repeat(side * band_rows);
        for (src, dst) in data[start * w * 3..][..dst.len() / row * w * 3]
            .chunks(band_rows * w * 3)
            .zip(dst.chunks_mut(band_rows * row))
        {
            for (padded, line) in band.chunks_exact_mut(side * 3).zip(src.chunks_exact(w * 3)) {
                padded[left..left + w * 3].copy_from_slice(line);
            }
            pass.rows::<3>(&band, kernel, side, size, 0, dst, scratch);
        }
    };
    let tasks = par_threads(size * row, h.min(size));
    let scratch = &mut BandScratch::default();
    if tasks <= 1 {
        width_rows(0, image, scratch);
    } else {
        let task_rows = h.div_ceil(tasks);
        parallel_scope(|scope| {
            for (index, band) in image.chunks_mut(task_rows * row).enumerate() {
                let width_rows = &width_rows;
                scope.spawn(move |_| {
                    width_rows(index * task_rows, band, &mut BandScratch::default());
                });
            }
        });
    }
    if w > h {
        let mut pad = plain_buffer(row);
        let color = background.0.repeat(side);
        pass.rows::<3>(&color, kernel, side, size, 0, &mut pad, scratch);
        for line in above
            .chunks_exact_mut(row)
            .chain(below.chunks_exact_mut(row))
        {
            line.copy_from_slice(&pad);
        }
    }
    let resized = pil_resample_vertical::<3>(&rows, size, size, kernel, Buffers::Fresh);
    RgbImage::from_raw(out, out, resized)
}

/// Evaluated with the fused multiply-adds torch's compiler contracts; double, or `f32` without the
/// contractions, moves a weight by one ULP at non-dyadic ratios.
fn torch_aa_cubic_f32(x: f32) -> f32 {
    const A: f32 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0).mul_add(x, -(A + 3.0)) * x).mul_add(x, 1.0)
    } else if x < 2.0 {
        A.mul_add(x, -(5.0 * A))
            .mul_add(x, 8.0 * A)
            .mul_add(x, -(4.0 * A))
    } else {
        0.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TorchAaFilter {
    Bilinear,
    Bicubic,
}

impl TorchAaFilter {
    fn support(self) -> f32 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
        }
    }

    fn weight(self, x: f32) -> f32 {
        match self {
            Self::Bilinear => {
                let x = x.abs();
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Self::Bicubic => torch_aa_cubic_f32(x),
        }
    }
}

/// Weights in `f32` as torch computes them, tap count capped at `ceil(support) * 2 + 1`; Pillow's
/// `f64` weights shift sharp edges.
fn torch_aa_weights(
    in_size: usize,
    out_size: usize,
    filter: TorchAaFilter,
) -> (Vec<(usize, usize)>, TorchAaWeights) {
    let scale = in_size as f32 / out_size as f32;
    let (support, invscale) = if scale >= 1.0 {
        (filter.support() * scale, 1.0 / scale)
    } else {
        (filter.support(), 1.0)
    };
    let max_taps = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    // Plain, not `vec![0.0; n]`: zeroed allocations purge recycled pages and fault them in anew.
    let mut values = Vec::with_capacity(out_size * max_taps);
    for i in 0..out_size {
        let center = torch_aa_center(scale, i);
        let start = (f64::from(center - support) + 0.5).max(0.0) as usize;
        let end = ((f64::from(center + support) + 0.5) as usize).min(in_size);
        let count = end.saturating_sub(start).min(max_taps);
        let row_start = values.len();
        values.extend((start..start + count).map(|j| {
            let x = (f64::from(j as f32 - center) + 0.5) * f64::from(invscale);
            filter.weight(x as f32)
        }));
        let w = &mut values[row_start..];
        let total: f32 = w.iter().sum();
        if total != 0.0 {
            for wx in w {
                *wx /= total;
            }
        }
        // Short row tails: `resize` calls `memset`, and a range `for` loop adds instructions.
        let mut tail = max_taps - count;
        while tail > 0 {
            values.push(0.0);
            tail -= 1;
        }
        bounds.push((start, count));
    }
    let weights = TorchAaWeights {
        values,
        stride: max_taps,
    };
    (bounds, weights)
}

#[inline(always)]
fn torch_aa_center(scale: f32, i: usize) -> f32 {
    (f64::from(scale) * (i as f64 + 0.5)) as f32
}

struct TorchAaWeights {
    values: Vec<f32>,
    stride: usize,
}

impl std::ops::Index<usize> for TorchAaWeights {
    type Output = [f32];

    fn index(&self, sample: usize) -> &[f32] {
        &self.values[sample * self.stride..][..self.stride]
    }
}

impl<'a> IntoIterator for &'a TorchAaWeights {
    type Item = &'a [f32];
    type IntoIter = std::slice::ChunksExact<'a, f32>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.chunks_exact(self.stride)
    }
}

/// Torch's unrolled loop adds four taps at a time plainly after the first; the tail taps are fused;
/// every other order differs in the last bit.
#[inline]
fn torch_aa_plain_until(count: usize) -> usize {
    (count.saturating_sub(1) / 4) * 4
}

pub(crate) fn resize_bicubic_torch_aa_f32(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<f32>> {
    torch_bicubic_source(data, width as usize, height as usize)?;
    TorchAaBicubicWeights::new(width, height, out_w, out_h)?.resize(data)
}

#[derive(Default)]
struct TorchAaWork {
    rows: Vec<f32>,
    band: Vec<f32>,
    sums: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    horiz_ring: Option<Box<[[[f32; 4]; 8]; TORCH_AA_HORIZ_SLOTS]>>,
}

#[derive(Default)]
pub(crate) struct TorchAaScratch {
    work: TorchAaWork,
    out: Vec<f32>,
}

pub(crate) struct TorchAaBicubicWeights {
    source: (usize, usize),
    out_h: usize,
    x: (Vec<(usize, usize)>, TorchAaWeights),
    y: (Vec<(usize, usize)>, TorchAaWeights),
}

impl TorchAaBicubicWeights {
    pub(crate) fn new(width: u32, height: u32, out_w: u32, out_h: u32) -> Result<Self> {
        if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
            return Err(TransformError::ShapeError(format!(
                "torch bicubic RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
            )));
        }
        let (in_w, in_h, out_w, out_h) = (
            width as usize,
            height as usize,
            out_w as usize,
            out_h as usize,
        );
        Ok(Self {
            source: (in_w, in_h),
            out_h,
            x: torch_aa_weights(in_w, out_w, TorchAaFilter::Bicubic),
            y: torch_aa_weights(in_h, out_h, TorchAaFilter::Bicubic),
        })
    }

    pub(crate) fn resize(&self, data: &[u8]) -> Result<Vec<f32>> {
        self.resize_strips(data, self.out_h, |_| ())
    }

    pub(crate) fn resize_strips(
        &self,
        data: &[u8],
        strip: usize,
        full: impl FnMut(&[f32]),
    ) -> Result<Vec<f32>> {
        self.resize_strips_into(data, strip, full, Vec::new())
    }

    pub(crate) fn resize_into(&self, data: &[u8], out: Vec<f32>) -> Result<Vec<f32>> {
        self.resize_strips_into(data, self.out_h, |_| (), out)
    }

    /// Output reaches the caller solely through `full`, even when `strip` equals the output height;
    /// the strip buffer stays in `scratch`.
    pub(crate) fn resize_strips_with_scratch(
        &self,
        data: &[u8],
        strip: usize,
        scratch: &mut TorchAaScratch,
        full: impl FnMut(&[f32]),
    ) -> Result<()> {
        let ((in_w, in_h), out_h) = (self.source, self.out_h);
        torch_bicubic_source(data, in_w, in_h)?;
        if strip == 0 || out_h % strip != 0 {
            return Err(TransformError::ShapeError(format!(
                "torch bicubic strip of {strip} rows must divide the output height {out_h}"
            )));
        }
        let x = TorchAaAxis {
            bounds: &self.x.0,
            weights: &self.x.1,
        };
        let y = TorchAaAxis {
            bounds: &self.y.0,
            weights: &self.y.1,
        };
        let out = std::mem::take(&mut scratch.out);
        let y = TorchAaRows {
            axis: y,
            strip,
            full,
            out,
            scratch: Some(&mut scratch.work),
            identity_band: true,
        };
        scratch.out = torch_aa_resize(data, in_w, &x, y, |_, byte| f32::from(byte));
        Ok(())
    }

    fn resize_strips_into(
        &self,
        data: &[u8],
        strip: usize,
        full: impl FnMut(&[f32]),
        out: Vec<f32>,
    ) -> Result<Vec<f32>> {
        let mut scratch = TorchAaScratch {
            out,
            ..Default::default()
        };
        self.resize_strips_with_scratch(data, strip, &mut scratch, full)?;
        Ok(scratch.out)
    }
}

pub(crate) fn torch_bicubic_source(data: &[u8], width: usize, height: usize) -> Result<()> {
    let expected = width.checked_mul(height).and_then(|n| n.checked_mul(3));
    if expected != Some(data.len()) {
        return Err(TransformError::ShapeError(format!(
            "torch bicubic RGB source has {} bytes, expected {} for {width}x{height}",
            data.len(),
            expected.map_or_else(|| "more than usize::MAX".to_string(), |n| n.to_string())
        )));
    }
    Ok(())
}

pub(crate) fn resize_bilinear_torch_aa_normalized(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
    table: &[[f32; 256]; 3],
    planes: &mut Vec<f32>,
) -> Result<()> {
    let (in_w, in_h, out_w, out_h) = (
        width as usize,
        height as usize,
        out_w as usize,
        out_h as usize,
    );
    if data.len() != in_w.saturating_mul(in_h).saturating_mul(3) {
        return Err(TransformError::ShapeError(format!(
            "torch bilinear RGB source has {} bytes, expected {} for {width}x{height}",
            data.len(),
            in_w * in_h * 3
        )));
    }
    if in_w == 0 || in_h == 0 || out_w == 0 || out_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "torch bilinear RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        )));
    }
    let (x_bounds, x_weights) = torch_aa_weights(in_w, out_w, TorchAaFilter::Bilinear);
    let (y_bounds, y_weights) = torch_aa_weights(in_h, out_h, TorchAaFilter::Bilinear);
    let x = TorchAaAxis {
        bounds: &x_bounds,
        weights: &x_weights,
    };
    let y = TorchAaAxis {
        bounds: &y_bounds,
        weights: &y_weights,
    };
    let plane = out_w * out_h;
    let start = planes.len();
    planes.resize(start + 3 * plane, 0.0);
    let (red, rest) = planes[start..].split_at_mut(plane);
    let (green, blue) = rest.split_at_mut(plane);
    let mut rows = red
        .chunks_exact_mut(out_w)
        .zip(green.chunks_exact_mut(out_w))
        .zip(blue.chunks_exact_mut(out_w));
    let y = TorchAaRows {
        axis: y,
        strip: 1,
        full: |row: &[f32]| {
            let Some(((red, green), blue)) = rows.next() else {
                return;
            };
            let (pixels, _) = row.as_chunks::<3>();
            for (channel, plane) in [red, green, blue].into_iter().enumerate() {
                for (value, pixel) in plane.iter_mut().zip(pixels) {
                    *value = pixel[channel];
                }
            }
        },
        out: Vec::new(),
        scratch: None,
        identity_band: false,
    };
    torch_aa_resize(data, in_w, &x, y, |channel, byte| {
        table[channel][usize::from(byte)]
    });
    Ok(())
}

/// The width pass runs first, as torch's does; the other order can differ in the last bit.
fn torch_aa_resize<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    mut y: TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if let Some(out) = torch_aa_passes_with_fma(data, in_w, x, &mut y, sample) {
        return out;
    }
    torch_aa_passes_chosen(data, in_w, x, &mut y, sample)
}

/// Torch skips the pass of an unchanged axis; the width pass would also alter `-0.0`, infinities,
/// NaNs and widths past `2^23`.
fn torch_aa_width_is_kept(in_w: usize, x: &TorchAaAxis<'_>) -> bool {
    x.bounds.len() == in_w
}

#[inline(always)]
fn torch_aa_passes_chosen<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    if torch_aa_width_is_kept(in_w, x) {
        torch_aa_passes_of::<F, true>(data, in_w, x, y, sample)
    } else {
        torch_aa_passes(data, in_w, x, y, sample)
    }
}

struct TorchAaAxis<'a> {
    bounds: &'a [(usize, usize)],
    weights: &'a TorchAaWeights,
}

struct TorchAaRows<'a, F> {
    axis: TorchAaAxis<'a>,
    strip: usize,
    full: F,
    out: Vec<f32>,
    scratch: Option<&'a mut TorchAaWork>,
    /// Set only when `sample` is `|_, byte| f32::from(byte)`; the AVX2 width pass then skips `sample`.
    identity_band: bool,
}

/// Inlined into its callers so that the fused taps compile to the caller's instruction set.
#[inline(always)]
fn torch_aa_passes<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    torch_aa_passes_of::<F, false>(data, in_w, x, y, sample)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn band_fill_checked_rows(
    src_len: usize,
    in_w: usize,
    band_rows: usize,
    band_len: usize,
) -> Option<(usize, usize)> {
    const BAND: usize = 8;
    let rows = band_rows.min(BAND);
    if rows == 0 || band_len < in_w {
        return None;
    }
    let row_bytes = in_w.checked_mul(3)?;
    let needed = rows.checked_mul(row_bytes)?;
    (src_len >= needed).then_some((rows, row_bytes))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn band_fill_avx2_available() -> bool {
    #[cfg(test)]
    if torch_aa_test::band_avx2_hidden() {
        return false;
    }
    std::arch::is_x86_feature_detected!("avx2")
}

// Static-AVX2 and non-x86 builds use the inline loop in `torch_aa_passes_of`: safe `std::arch`
// intrinsics require `#[target_feature]` even when AVX2 is enabled statically.
#[cfg(any(not(target_arch = "x86_64"), target_feature = "avx2"))]
#[inline(always)]
fn band_fill_avx2_available() -> bool {
    false
}

#[cfg(any(not(target_arch = "x86_64"), target_feature = "avx2"))]
#[inline(always)]
fn fill_band_u8_f32(
    _src: &[u8],
    _in_w: usize,
    _band_rows: usize,
    _band: &mut [[[f32; 4]; 8]],
) -> bool {
    false
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn fill_band_u8_f32_avx2_kernel<const WHOLE: bool>(
    src: &[u8],
    col_lo: usize,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    band: &mut [[[f32; 4]; 8]],
) {
    use std::arch::x86_64::{
        __m128i, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm_alignr_epi8, _mm_shuffle_epi8,
        _mm_srli_si128, _mm_unpackhi_epi32, _mm_unpacklo_epi32,
    };
    const BAND: usize = 8;
    // Width pass keeps lanes apart; `copy_sums_row_rgb` and `torch_aa_sums_to_window_avx2`
    // discard lane 3.
    let shuf_lo: __m128i = bytemuck::must_cast([
        0_u8, 1, 2, 0x80, 3, 4, 5, 0x80, 6, 7, 8, 0x80, 9, 10, 11, 0x80,
    ]);
    let shuf_hi: __m128i = bytemuck::must_cast([
        4_u8, 5, 6, 0x80, 7, 8, 9, 0x80, 10, 11, 12, 0x80, 13, 14, 15, 0x80,
    ]);
    #[inline(always)]
    fn load16<const OFF: usize>(block: &[u8; 48]) -> __m128i {
        let mut raw = [0_u8; 16];
        raw.copy_from_slice(&block[OFF..OFF + 16]);
        bytemuck::must_cast(raw)
    }
    macro_rules! store_quad_pair {
        ($qa:expr, $qb:expr, $dst16:expr, $base:expr, $pair:expr) => {{
            let lo = _mm_unpacklo_epi32($qa, $qb);
            let hi = _mm_unpackhi_epi32($qa, $qb);
            bytemuck::must_cast_mut::<_, [[f32; 8]; 4]>(&mut $dst16[$base])[$pair] =
                bytemuck::must_cast(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)));
            bytemuck::must_cast_mut::<_, [[f32; 8]; 4]>(&mut $dst16[$base + 1])[$pair] =
                bytemuck::must_cast(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                    _mm_srli_si128::<8>(lo),
                )));
            bytemuck::must_cast_mut::<_, [[f32; 8]; 4]>(&mut $dst16[$base + 2])[$pair] =
                bytemuck::must_cast(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)));
            bytemuck::must_cast_mut::<_, [[f32; 8]; 4]>(&mut $dst16[$base + 3])[$pair] =
                bytemuck::must_cast(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                    _mm_srli_si128::<8>(hi),
                )));
        }};
    }
    macro_rules! store_quad_row {
        ($q:expr, $dst:expr, $base:expr, $row:expr) => {{
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32($q));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>($q)));
            let [a0, a1]: [[f32; 4]; 2] = bytemuck::must_cast(lo);
            let [a2, a3]: [[f32; 4]; 2] = bytemuck::must_cast(hi);
            $dst[$base][$row] = a0;
            $dst[$base + 1][$row] = a1;
            $dst[$base + 2][$row] = a2;
            $dst[$base + 3][$row] = a3;
        }};
    }
    macro_rules! store_quad_all8 {
        ($off:expr, $mask:expr, $dst16:expr, $base:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr, $s4:expr, $s5:expr, $s6:expr, $s7:expr) => {{
            store_quad_pair!(
                _mm_shuffle_epi8(load16::<$off>($s0), $mask),
                _mm_shuffle_epi8(load16::<$off>($s1), $mask),
                $dst16,
                $base,
                0
            );
            store_quad_pair!(
                _mm_shuffle_epi8(load16::<$off>($s2), $mask),
                _mm_shuffle_epi8(load16::<$off>($s3), $mask),
                $dst16,
                $base,
                1
            );
            store_quad_pair!(
                _mm_shuffle_epi8(load16::<$off>($s4), $mask),
                _mm_shuffle_epi8(load16::<$off>($s5), $mask),
                $dst16,
                $base,
                2
            );
            store_quad_pair!(
                _mm_shuffle_epi8(load16::<$off>($s6), $mask),
                _mm_shuffle_epi8(load16::<$off>($s7), $mask),
                $dst16,
                $base,
                3
            );
        }};
    }
    #[cfg(test)]
    let (mut full_quads, mut vec_quads, mut scalar_px) = (0_usize, 0_usize, 0_usize);
    macro_rules! fill_rem_row {
        ($row:expr, $rem_bytes:expr, $rem_dst:expr) => {{
            let mut rem_bytes = $rem_bytes;
            let mut dst_off = 0_usize;
            while let Some((raw16, _)) = rem_bytes.split_first_chunk::<16>() {
                let Some(dst4) = $rem_dst.get_mut(dst_off..dst_off + 4) else {
                    break;
                };
                let q = _mm_shuffle_epi8(bytemuck::must_cast(*raw16), shuf_lo);
                store_quad_row!(q, dst4, 0, $row);
                rem_bytes = &rem_bytes[12..];
                dst_off += 4;
                #[cfg(test)]
                {
                    vec_quads += 1;
                }
            }
            let (tail_px, _) = rem_bytes.as_chunks::<3>();
            for (dst, &[r, g, b]) in $rem_dst[dst_off..].iter_mut().zip(tail_px) {
                dst[$row] = [f32::from(r), f32::from(g), f32::from(b), 0.0];
                #[cfg(test)]
                {
                    scalar_px += 1;
                }
            }
        }};
    }

    let byte_lo = if WHOLE { 0 } else { col_lo * 3 };
    let byte_len = cols * 3;
    if rows == BAND {
        let [r0, r1, r2, r3, r4, r5, r6, r7]: [&[u8]; BAND] = std::array::from_fn(|r| {
            &src[r * row_bytes + byte_lo..r * row_bytes + byte_lo + byte_len]
        });
        let blocks = cols / 16;
        let (b0, b1, b2, b3, b4, b5, b6, b7) = (
            &r0.as_chunks::<48>().0[..blocks],
            &r1.as_chunks::<48>().0[..blocks],
            &r2.as_chunks::<48>().0[..blocks],
            &r3.as_chunks::<48>().0[..blocks],
            &r4.as_chunks::<48>().0[..blocks],
            &r5.as_chunks::<48>().0[..blocks],
            &r6.as_chunks::<48>().0[..blocks],
            &r7.as_chunks::<48>().0[..blocks],
        );
        let (dst16s, rem_dst) = band[..cols].as_chunks_mut::<16>();
        for ((((((((dst16, s0), s1), s2), s3), s4), s5), s6), s7) in dst16s[..blocks]
            .iter_mut()
            .zip(b0)
            .zip(b1)
            .zip(b2)
            .zip(b3)
            .zip(b4)
            .zip(b5)
            .zip(b6)
            .zip(b7)
        {
            store_quad_all8!(0, shuf_lo, dst16, 0, s0, s1, s2, s3, s4, s5, s6, s7);
            store_quad_all8!(12, shuf_lo, dst16, 4, s0, s1, s2, s3, s4, s5, s6, s7);
            store_quad_all8!(24, shuf_lo, dst16, 8, s0, s1, s2, s3, s4, s5, s6, s7);
            store_quad_all8!(32, shuf_hi, dst16, 12, s0, s1, s2, s3, s4, s5, s6, s7);
        }
        #[cfg(test)]
        {
            full_quads += blocks * 4 * BAND;
            vec_quads += blocks * 4 * BAND;
        }
        let rem_start = blocks * 48;
        if !rem_dst.is_empty() {
            for (row, &src_row) in [r0, r1, r2, r3, r4, r5, r6, r7].iter().enumerate() {
                fill_rem_row!(row, &src_row[rem_start..], rem_dst);
            }
        }
    } else {
        let (dst16s, rem_dst) = band[..cols].as_chunks_mut::<16>();
        for row in 0..rows {
            let src_row = &src[row * row_bytes + byte_lo..row * row_bytes + byte_lo + byte_len];
            let (blocks48, rem_bytes) = src_row.as_chunks::<48>();
            for (dst16, block48) in dst16s.iter_mut().zip(blocks48) {
                let [w0, w1, w2]: [__m128i; 3] = bytemuck::must_cast(*block48);
                for (q_idx, q) in [
                    _mm_shuffle_epi8(w0, shuf_lo),
                    _mm_shuffle_epi8(_mm_alignr_epi8::<12>(w1, w0), shuf_lo),
                    _mm_shuffle_epi8(_mm_alignr_epi8::<8>(w2, w1), shuf_lo),
                    _mm_shuffle_epi8(w2, shuf_hi),
                ]
                .into_iter()
                .enumerate()
                {
                    store_quad_row!(q, dst16, q_idx * 4, row);
                }
            }
            #[cfg(test)]
            {
                vec_quads += blocks48.len() * 4;
            }
            fill_rem_row!(row, rem_bytes, rem_dst);
        }
    }
    #[cfg(test)]
    torch_aa_test::record_band_fill(full_quads, vec_quads, scalar_px, 0);
}

/// Fills `band[..in_w]` for rows `0..band_rows.min(8)` on the runtime-AVX2 road.
/// Returns `true` only when the AVX2 kernel wrote every row; `false` delegates to the inline loop.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn fill_band_u8_f32_checked(
    src: &[u8],
    in_w: usize,
    band_rows: usize,
    band: &mut [[[f32; 4]; 8]],
) -> bool {
    #[cfg(test)]
    if torch_aa_test::band_avx2_hidden() {
        return false;
    }
    let Some((rows, row_bytes)) = band_fill_checked_rows(src.len(), in_w, band_rows, band.len())
    else {
        return false;
    };
    multiversion::target::match_target! {
        "x86_64+avx2" => {
            fill_band_u8_f32_avx2_kernel::<true>(src, 0, in_w, rows, row_bytes, band);
            true
        }
        _ => {
            let _ = (src, in_w, rows, row_bytes, band);
            false
        }
    }
}

/// Number of source columns in the L1D-resident horizontal ring buffer (128 * 128 B = 16 KiB)
/// plus a 16-column mirror tail so every <= 16-tap horizontal window is one contiguous slice.
#[cfg(target_arch = "x86_64")]
const TORCH_AA_HORIZ_RING: usize = 128;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
const TORCH_AA_HORIZ_RING_MASK: usize = TORCH_AA_HORIZ_RING - 1;
#[cfg(target_arch = "x86_64")]
const TORCH_AA_HORIZ_MIRROR: usize = 16;
#[cfg(target_arch = "x86_64")]
const TORCH_AA_HORIZ_SLOTS: usize = TORCH_AA_HORIZ_RING + TORCH_AA_HORIZ_MIRROR;
/// Minimum source width to column-tile the horizontal pass (inclusive: 1,025 columns, above a
/// 128 KiB float band = 4x a 32 KiB L1D), where band and sums thrash L1D enough to repay tiling.
#[cfg(target_arch = "x86_64")]
const TORCH_AA_HORIZ_TILE_MIN_WIDTH: usize = (4 * 32 * 1024) / (8 * 4 * size_of::<f32>()) + 1;
/// Minimum horizontal tap count to tile: 9 taps gives two 4-tap unrolled plain quads (8 plain taps
/// via `torch_aa_plain_until`), the break-even where unrolling repays tile-boundary and ring work.
#[cfg(target_arch = "x86_64")]
const TORCH_AA_HORIZ_TILE_MIN_TAPS: usize = 1 + 2 * 4;

#[cfg(target_arch = "x86_64")]
fn torch_aa_horiz_tile_width(bounds: &[(usize, usize)], in_w: usize) -> Option<(usize, usize)> {
    if in_w < TORCH_AA_HORIZ_TILE_MIN_WIDTH || bounds.len() < SUMS_PACK_MIN_WIDTH {
        return None;
    }
    let mut prev_s = 0_usize;
    let mut prev_e = 0_usize;
    let mut max_taps = 0_usize;
    for &(s, c) in bounds {
        if c == 0 || c > TORCH_AA_HORIZ_MIRROR || s < prev_s || s + c < prev_e || s + c > in_w {
            return None;
        }
        prev_s = s;
        prev_e = s + c;
        max_taps = max_taps.max(c);
    }
    if max_taps < TORCH_AA_HORIZ_TILE_MIN_TAPS {
        return None;
    }
    for tile_out in [56_usize, 40, 28, 16, 8, 4] {
        let fits = bounds.chunks(tile_out).all(|chunk| {
            let lo = chunk[0].0;
            let last = chunk[chunk.len() - 1];
            let hi = last.0 + last.1;
            hi.next_multiple_of(16).min(in_w) - (lo & !15) <= TORCH_AA_HORIZ_RING
        });
        if fits {
            return Some((tile_out, max_taps));
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal scalar fallback matching torch_aa_horiz_band_tiled"
)]
fn torch_aa_horiz_band_scalar(
    src: &[u8],
    row_bytes: usize,
    rows: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    stride: usize,
    dst: &mut [f32],
    row: usize,
) {
    for (r, dst_row) in dst.chunks_exact_mut(row).take(rows).enumerate() {
        let src_row = &src[r * row_bytes..(r + 1) * row_bytes];
        for (out_px, (&(start, count), w_row)) in dst_row
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(bounds.iter().zip(weights.chunks_exact(stride)))
        {
            let plain = torch_aa_plain_until(count);
            *out_px = std::array::from_fn(|c| {
                w_row[..count]
                    .iter()
                    .enumerate()
                    .fold(0.0_f32, |a, (t, &w)| {
                        let v = f32::from(src_row[(start + t) * 3 + c]);
                        if t == 0 {
                            w * v
                        } else if t <= plain {
                            a + w * v
                        } else {
                            w.mul_add(v, a)
                        }
                    })
            });
        }
    }
}

/// Runs one horizontal band in L1D-resident output-column tiles: fills 16-aligned source chunks
/// into a 128-column mirrored ring, accumulates horizontal taps into `sums[..tile_out]`, and packs
/// RGB rows into `dst`. Total over `0..rows`: every destination row is written on every target.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal horizontal band tiling kernel carrying source geometry, axis weights, and scratch slices"
)]
fn torch_aa_horiz_band_tiled(
    src: &[u8],
    in_w: usize,
    row_bytes: usize,
    tile_out: usize,
    mirror: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    stride: usize,
    band_ring: &mut [[[f32; 4]; 8]; TORCH_AA_HORIZ_SLOTS],
    sums: &mut [[[f32; 4]; 8]],
    dst: &mut [f32],
    row: usize,
) {
    let rows = (src.len() / row_bytes).min(8);
    if rows == 0 {
        return;
    }
    multiversion::target::match_target! {
        "x86_64+avx2+fma" => {
            let out_w = bounds.len();
            let mirror = mirror.min(TORCH_AA_HORIZ_MIRROR);
            let mut filled = 0_usize;
            for ox0 in (0..out_w).step_by(tile_out) {
                let ox1 = (ox0 + tile_out).min(out_w);
                let in_lo = bounds[ox0].0;
                let last = bounds[ox1 - 1];
                let in_hi = last.0 + last.1;
                if in_hi > filled {
                    let fill_from = filled.max(in_lo & !15);
                    let target_hi = in_hi.next_multiple_of(16).min(in_w);
                    let r0 = fill_from & TORCH_AA_HORIZ_RING_MASK;
                    let n = target_hi - fill_from;
                    let first_n = n.min(TORCH_AA_HORIZ_RING - r0);
                    for (col_lo, slot, cols) in
                        [(fill_from, r0, first_n), (fill_from + first_n, 0, n - first_n)]
                    {
                        if cols == 0 {
                            continue;
                        }
                        fill_band_u8_f32_avx2_kernel::<false>(
                            src,
                            col_lo,
                            cols,
                            rows,
                            row_bytes,
                            &mut band_ring[slot..slot + cols],
                        );
                        if slot < mirror {
                            let m_end = (slot + cols).min(mirror);
                            for k in slot..m_end {
                                band_ring[TORCH_AA_HORIZ_RING + k] = band_ring[k];
                            }
                        }
                    }
                    filled = target_hi;
                }
                let st = &mut sums[..ox1 - ox0];
                for (sum, (&(start, count), w_row)) in st.iter_mut().zip(
                    bounds[ox0..ox1]
                        .iter()
                        .zip(weights[ox0 * stride..ox1 * stride].chunks_exact(stride)),
                ) {
                    let off = start & TORCH_AA_HORIZ_RING_MASK;
                    let n = count.min(TORCH_AA_HORIZ_MIRROR);
                    let ws = &w_row[..n];
                    let bs = &band_ring[off..off + n];
                    let plain_end = (1 + torch_aa_plain_until(n)).min(n);
                    let mut acc = [[0.0_f32; 4]; 8];
                    if let (Some(&w0), Some(v0)) = (ws.first(), bs.first()) {
                        for (a, &v) in acc.as_flattened_mut().iter_mut().zip(v0.as_flattened()) {
                            *a = w0 * v;
                        }
                    }
                    let (w_plain4, w_plain_rem) = ws[1..plain_end].as_chunks::<4>();
                    let (b_plain4, b_plain_rem) = bs[1..plain_end].as_chunks::<4>();
                    debug_assert!(w_plain_rem.is_empty() && b_plain_rem.is_empty());
                    for (&[w0, w1, w2, w3], [v0, v1, v2, v3]) in w_plain4.iter().zip(b_plain4) {
                        for ((((a, &x0), &x1), &x2), &x3) in acc
                            .as_flattened_mut()
                            .iter_mut()
                            .zip(v0.as_flattened())
                            .zip(v1.as_flattened())
                            .zip(v2.as_flattened())
                            .zip(v3.as_flattened())
                        {
                            let t = *a + w0 * x0;
                            let t = t + w1 * x1;
                            let t = t + w2 * x2;
                            *a = t + w3 * x3;
                        }
                    }
                    for (&w, values) in ws[plain_end..].iter().zip(&bs[plain_end..]) {
                        for (a, &v) in acc.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
                            *a = w.mul_add(v, *a);
                        }
                    }
                    *sum = acc;
                }
                if st.len() >= 4 && dst.len() >= SUMS_PACK_MIN_ROWS * row {
                    torch_aa_sums_to_window_slice_avx2::<false>(st, dst, row, ox0 * 3);
                } else {
                    for (dst_row, r) in dst.chunks_exact_mut(row).zip(0..8) {
                        copy_sums_row_rgb(st, r, &mut dst_row[ox0 * 3..ox1 * 3]);
                    }
                }
                #[cfg(test)]
                torch_aa_test::record_horiz_tile();
            }
        }
        _ => {
            let _ = (in_w, tile_out, mirror, band_ring, sums);
            torch_aa_horiz_band_scalar(src, row_bytes, rows, bounds, weights, stride, dst, row);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "signature matches the runtime-AVX2 horizontal band tiling kernel"
)]
fn torch_aa_horiz_band_tiled(
    src: &[u8],
    _in_w: usize,
    row_bytes: usize,
    _tile_out: usize,
    _mirror: usize,
    bounds: &[(usize, usize)],
    weights: &[f32],
    stride: usize,
    _band_ring: &mut [[[f32; 4]; 8]; TORCH_AA_HORIZ_SLOTS],
    _sums: &mut [[[f32; 4]; 8]],
    dst: &mut [f32],
    row: usize,
) {
    let rows = (src.len() / row_bytes).min(8);
    torch_aa_horiz_band_scalar(src, row_bytes, rows, bounds, weights, stride, dst, row);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn fill_band_u8_f32(src: &[u8], in_w: usize, band_rows: usize, band: &mut [[[f32; 4]; 8]]) -> bool {
    debug_assert!(
        band_rows == 0 || band_fill_checked_rows(src.len(), in_w, band_rows, band.len()).is_some(),
        "a band is whole source rows with one slot per column"
    );
    fill_band_u8_f32_checked(src, in_w, band_rows, band)
}

fn ensure_f32_scratch(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        if buf.is_empty() {
            *buf = plain_f32(len);
        } else {
            buf.resize(len, 0.0);
        }
    }
}

const SUMS_PACK_MIN_WIDTH: usize = 8;
const SUMS_PACK_MIN_ROWS: usize = 2;

#[inline(always)]
fn copy_sums_row_rgb(sums: &[[[f32; 4]; 8]], r: usize, dst_row: &mut [f32]) {
    let (outs, _) = dst_row.as_chunks_mut::<3>();
    for (out, sum) in outs.iter_mut().zip(sums.iter()) {
        let [c0, c1, c2, _] = sum[r];
        *out = [c0, c1, c2];
    }
}

#[inline(always)]
fn torch_aa_sums_to_window_scalar(sums: &[[[f32; 4]; 8]], dst: &mut [f32]) {
    let row = sums.len() * 3;
    for (dst_row, r) in dst.chunks_exact_mut(row).zip(0..8) {
        copy_sums_row_rgb(sums, r, dst_row);
    }
}

/// Packs `sums` (`out_w` pixels x up to 8 rows of `[r, g, b, _]`) into RGB rows of width
/// `sums.len() * 3`, matching `torch_aa_sums_to_window_scalar` on every slice length.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn torch_aa_sums_to_window_avx2(sums: &[[[f32; 4]; 8]], dst: &mut [f32]) {
    torch_aa_sums_to_window_slice_avx2::<true>(sums, dst, sums.len() * 3, 0);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn torch_aa_sums_to_window_slice_avx2<const WHOLE: bool>(
    sums: &[[[f32; 4]; 8]],
    dst: &mut [f32],
    row: usize,
    col_off: usize,
) {
    use std::arch::x86_64::{
        __m256, _mm256_blend_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_shuffle_ps,
    };
    let tile_floats = sums.len() * 3;
    let col_off = if WHOLE { 0 } else { col_off };
    let (sum_quads, sum_rem) = sums.as_chunks::<4>();
    let mut dst_rows = dst.chunks_exact_mut(row);
    #[cfg(test)]
    let (mut quad_pairs, mut odd_rows) = (0_usize, 0_usize);
    for pair in 0..4_usize {
        let Some(ra_full) = dst_rows.next() else {
            break;
        };
        let ra = &mut ra_full[col_off..col_off + tile_floats];
        let base_r = pair * 2;
        if let Some(rb_full) = dst_rows.next() {
            let rb = &mut rb_full[col_off..col_off + tile_floats];
            let (qa, ta) = ra.as_chunks_mut::<12>();
            let (qb, tb) = rb.as_chunks_mut::<12>();
            for ((da, db), sq) in qa.iter_mut().zip(qb.iter_mut()).zip(sum_quads) {
                let v0: __m256 = bytemuck::must_cast([sq[0][base_r], sq[0][base_r + 1]]);
                let v1: __m256 = bytemuck::must_cast([sq[1][base_r], sq[1][base_r + 1]]);
                let v2: __m256 = bytemuck::must_cast([sq[2][base_r], sq[2][base_r + 1]]);
                let v3: __m256 = bytemuck::must_cast([sq[3][base_r], sq[3][base_r + 1]]);
                let w0 = _mm256_blend_ps::<0b1000_1000>(v0, _mm256_shuffle_ps::<0x00>(v1, v1));
                let w1 = _mm256_shuffle_ps::<0x49>(v1, v2);
                let w2 = _mm256_blend_ps::<0b0001_0001>(
                    _mm256_shuffle_ps::<0x90>(v3, v3),
                    _mm256_shuffle_ps::<0xAA>(v2, v2),
                );
                *da = bytemuck::must_cast([
                    _mm256_castps256_ps128(w0),
                    _mm256_castps256_ps128(w1),
                    _mm256_castps256_ps128(w2),
                ]);
                *db = bytemuck::must_cast([
                    _mm256_extractf128_ps::<1>(w0),
                    _mm256_extractf128_ps::<1>(w1),
                    _mm256_extractf128_ps::<1>(w2),
                ]);
            }
            #[cfg(test)]
            {
                quad_pairs += sum_quads.len();
            }
            if !sum_rem.is_empty() {
                copy_sums_row_rgb(sum_rem, base_r, ta);
                copy_sums_row_rgb(sum_rem, base_r + 1, tb);
            }
        } else {
            copy_sums_row_rgb(sums, base_r, ra);
            #[cfg(test)]
            {
                odd_rows += 1;
            }
        }
    }
    #[cfg(test)]
    torch_aa_test::record_sums_pack(quad_pairs, odd_rows);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn torch_aa_sums_to_window_try_avx2(sums: &[[[f32; 4]; 8]], dst: &mut [f32]) -> bool {
    #[cfg(test)]
    if torch_aa_test::sums_avx2_hidden() {
        return false;
    }
    multiversion::target::match_target! {
        "x86_64+avx2" => {
            torch_aa_sums_to_window_avx2(sums, dst);
            true
        }
        _ => {
            let _ = (sums, dst);
            false
        }
    }
}

// Static-AVX2 and non-x86 builds stay on the scalar loop: safe `std::arch` intrinsics
// require `#[target_feature]` on the caller even when AVX2 is enabled statically.
#[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
#[inline(always)]
fn torch_aa_sums_to_window_try_avx2(_sums: &[[[f32; 4]; 8]], _dst: &mut [f32]) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
const TORCH_AA_VERT_TILE: usize = 32;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn eval_vert_4([r0, r1, r2, r3]: [f32; 4], [w0, w1, w2, w3]: [f32; 4]) -> f32 {
    let v = w0 * r0;
    w3.mul_add(r3, w2.mul_add(r2, w1.mul_add(r1, v)))
}

/// Register-tiled 4-tap vertical accumulation for `torch_aa`: accumulates 32-float tiles with
/// `w0 * r0` followed by three fused `mul_add` taps (`torch_aa_plain_until(4) == 0`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn torch_aa_vert_4_body(
    dst: &mut [f32],
    rows: &[f32],
    row: usize,
    first: usize,
    kept: usize,
    weights: &[f32],
) {
    let srows: [&[f32]; 4] = std::array::from_fn(|k| &rows[((first + k) % kept) * row..][..row]);
    let ws: [f32; 4] = std::array::from_fn(|k| weights[k]);
    let (dst_tiles, dst_rem) = dst.as_chunks_mut::<TORCH_AA_VERT_TILE>();
    let n_tiles = dst_tiles.len();
    let tile_rows: [&[[f32; TORCH_AA_VERT_TILE]]; 4] =
        std::array::from_fn(|k| &srows[k].as_chunks::<TORCH_AA_VERT_TILE>().0[..n_tiles]);
    for ti in 0..n_tiles {
        let [r0, r1, r2, r3] = [
            &tile_rows[0][ti],
            &tile_rows[1][ti],
            &tile_rows[2][ti],
            &tile_rows[3][ti],
        ];
        dst_tiles[ti] = std::array::from_fn(|k| eval_vert_4([r0[k], r1[k], r2[k], r3[k]], ws));
    }
    if !dst_rem.is_empty() {
        let off = n_tiles * TORCH_AA_VERT_TILE;
        let rem = dst_rem.len();
        let [r0, r1, r2, r3]: [&[f32]; 4] = std::array::from_fn(|k| &srows[k][off..off + rem]);
        for i in 0..rem {
            dst_rem[i] = eval_vert_4([r0[i], r1[i], r2[i], r3[i]], ws);
        }
    }
}

/// Dispatches the 4-tap register-tiled vertical pass on `x86_64+fma`; returns `false` on non-FMA
/// and non-`x86_64` targets so no scalar FMA clone is emitted.
#[cfg(target_arch = "x86_64")]
#[multiversion::multiversion(targets("x86_64+fma"))]
#[inline(never)]
fn torch_aa_vert_4(
    dst: &mut [f32],
    rows: &[f32],
    row: usize,
    first: usize,
    kept: usize,
    weights: &[f32],
) -> bool {
    multiversion::target::match_target! {
        "x86_64+fma" => {
            torch_aa_vert_4_body(dst, rows, row, first, kept, weights);
            true
        }
        _ => {
            let _ = (dst, rows, row, first, kept, weights);
            false
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn torch_aa_vert_4(
    _dst: &mut [f32],
    _rows: &[f32],
    _row: usize,
    _first: usize,
    _kept: usize,
    _weights: &[f32],
) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn eval_vert_6_init(r: [f32; 6], w: [f32; 6]) -> f32 {
    let v = w[0] * r[0];
    let v = v + w[1] * r[1];
    let v = v + w[2] * r[2];
    let v = v + w[3] * r[3];
    let v = v + w[4] * r[4];
    v + w[5] * r[5]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn eval_vert_tail<const TAIL: usize>(acc: f32, r: [f32; TAIL], w: [f32; TAIL]) -> f32 {
    const { assert!(TAIL == 5 || TAIL == 6) };
    let v = acc + w[0] * r[0];
    let v = v + w[1] * r[1];
    let v = v + w[2] * r[2];
    let v = w[3].mul_add(r[3], v);
    let v = w[4].mul_add(r[4], v);
    if TAIL == 6 {
        w[5].mul_add(r[5], v)
    } else {
        v
    }
}

/// Column-blocked 11- and 12-tap vertical accumulation for `torch_aa` (`TAIL = 5` for 11, `6` for
/// 12): folds taps `0..6` then `6..6+TAIL` per 32-float block so the working set stays
/// L1D-resident while preserving `torch_aa_plain_until` order (8 plain, 2/3 fused taps).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn torch_aa_vert_wide_body<const TAIL: usize>(
    dst: &mut [f32],
    rows: &[f32],
    row: usize,
    first: usize,
    kept: usize,
    weights: &[f32],
) {
    const { assert!(TAIL == 5 || TAIL == 6) };
    let (dst_tiles, dst_rem) = dst.as_chunks_mut::<TORCH_AA_VERT_TILE>();
    let n_tiles = dst_tiles.len();
    let w0: [f32; 6] = std::array::from_fn(|k| weights[k]);
    let w1: [f32; TAIL] = std::array::from_fn(|k| weights[6 + k]);
    let t0: [&[[f32; TORCH_AA_VERT_TILE]]; 6] = std::array::from_fn(|k| {
        &rows[((first + k) % kept) * row..][..row]
            .as_chunks::<TORCH_AA_VERT_TILE>()
            .0[..n_tiles]
    });
    let t1: [&[[f32; TORCH_AA_VERT_TILE]]; TAIL] = std::array::from_fn(|k| {
        &rows[((first + 6 + k) % kept) * row..][..row]
            .as_chunks::<TORCH_AA_VERT_TILE>()
            .0[..n_tiles]
    });
    for ti in 0..n_tiles {
        let mut acc: [f32; TORCH_AA_VERT_TILE] =
            std::array::from_fn(|j| eval_vert_6_init(std::array::from_fn(|k| t0[k][ti][j]), w0));
        for j in 0..TORCH_AA_VERT_TILE {
            acc[j] = eval_vert_tail(acc[j], std::array::from_fn(|k| t1[k][ti][j]), w1);
        }
        dst_tiles[ti] = acc;
    }
    if !dst_rem.is_empty() {
        let off = n_tiles * TORCH_AA_VERT_TILE;
        let rem = dst_rem.len();
        let r0: [&[f32]; 6] =
            std::array::from_fn(|k| &rows[((first + k) % kept) * row + off..][..rem]);
        let r1: [&[f32]; TAIL] =
            std::array::from_fn(|k| &rows[((first + 6 + k) % kept) * row + off..][..rem]);
        for i in 0..rem {
            let a = eval_vert_6_init(std::array::from_fn(|k| r0[k][i]), w0);
            dst_rem[i] = eval_vert_tail(a, std::array::from_fn(|k| r1[k][i]), w1);
        }
    }
}

/// Dispatches the column-blocked 11- or 12-tap vertical pass on `x86_64+fma`; returns `false` on
/// non-FMA and non-`x86_64` targets so no scalar FMA clone is emitted.
#[cfg(target_arch = "x86_64")]
#[multiversion::multiversion(targets("x86_64+fma"))]
#[inline(never)]
fn torch_aa_vert_wide<const TAIL: usize>(
    dst: &mut [f32],
    rows: &[f32],
    row: usize,
    first: usize,
    kept: usize,
    weights: &[f32],
) -> bool {
    multiversion::target::match_target! {
        "x86_64+fma" => {
            torch_aa_vert_wide_body::<TAIL>(dst, rows, row, first, kept, weights);
            true
        }
        _ => {
            let _ = (dst, rows, row, first, kept, weights);
            false
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn torch_aa_vert_wide<const TAIL: usize>(
    _dst: &mut [f32],
    _rows: &[f32],
    _row: usize,
    _first: usize,
    _kept: usize,
    _weights: &[f32],
) -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn torch_aa_horiz_sums_avx2_enabled() -> bool {
    #[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        !torch_aa_test::sums_avx2_hidden()
    }
    #[cfg(not(all(test, target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        true
    }
}

#[inline(always)]
fn torch_aa_passes_of<F: FnMut(&[f32]), const WIDTH_KEPT: bool>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    torch_aa_passes_impl::<F, WIDTH_KEPT, false, false>(data, in_w, x, y, sample, (0, 0, 0))
}

#[inline(always)]
fn torch_aa_passes_impl<
    F: FnMut(&[f32]),
    const WIDTH_KEPT: bool,
    const USE_VERT_SPEC: bool,
    const HORIZ_TILED: bool,
>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
    horiz_tile: (usize, usize, usize),
) -> Vec<f32> {
    #[cfg(test)]
    torch_aa_test::ran(WIDTH_KEPT);
    let &mut TorchAaRows {
        axis: ref y,
        strip,
        ref mut full,
        ref mut out,
        ref mut scratch,
        identity_band,
    } = y;
    debug_assert!(
        !identity_band
            || (0..=u8::MAX)
                .all(|b| (0..3).all(|c| sample(c, b).to_bits() == f32::from(b).to_bits())),
        "identity_band requires the identity sample"
    );
    let mut local = TorchAaWork::default();
    let scratch = scratch.as_deref_mut().unwrap_or(&mut local);
    let (out_w, out_h) = (x.bounds.len(), y.bounds.len());
    debug_assert_eq!(out_h % strip, 0, "the output is whole strips");

    const BAND: usize = 8;
    const BAND_TILE: usize = 64;
    // An output row's taps never start or end before those of the row above, so a source row stands
    // in the window at its index modulo `kept`.
    let kept = y
        .bounds
        .iter()
        .map(|&(start, count)| (start + count).next_multiple_of(BAND) - start / BAND * BAND)
        .fold(BAND, usize::max);
    debug_assert!(
        y.bounds
            .windows(2)
            .all(|w| w[0].0 + w[0].1 <= w[1].0 + w[1].1),
        "an output row's taps end no earlier than those of the row above"
    );
    let row = out_w * 3;
    let rows_len = kept * row;
    ensure_f32_scratch(&mut scratch.rows, rows_len);
    let rows = &mut scratch.rows[..rows_len];
    let band_pixels = if WIDTH_KEPT { 0 } else { BAND * 4 };
    let band_len = if HORIZ_TILED { 0 } else { in_w * band_pixels };
    ensure_f32_scratch(&mut scratch.band, band_len);
    let (band, _) = scratch.band[..band_len].as_chunks_mut::<4>();
    let (band, _) = band.as_chunks_mut::<BAND>();
    let sums_cols = if HORIZ_TILED { horiz_tile.1 } else { out_w };
    let sums_len = sums_cols * band_pixels;
    ensure_f32_scratch(&mut scratch.sums, sums_len);
    let (sums, _) = scratch.sums[..sums_len].as_chunks_mut::<4>();
    let (sums, _) = sums.as_chunks_mut::<BAND>();
    let mut out = std::mem::take(out);
    out.clear();
    let strip_len = strip * row;
    if out.capacity() < strip_len {
        out.reserve_exact(strip_len);
    }
    let (mut written, mut in_strip) = (0, 0);
    let use_avx2_band = identity_band && band_fill_avx2_available();
    for (index, src) in data.chunks(BAND * in_w * 3).enumerate() {
        let band_rows = src.len() / (in_w * 3);
        let (at, len) = ((index * BAND % kept) * row, band_rows * row);
        #[cfg(test)]
        let window = WIDTH_KEPT.then(|| torch_aa_test::poison(rows, at..at + len));
        let dst = &mut rows[at..][..len];
        if WIDTH_KEPT {
            let (quads, rest) = src.as_chunks::<12>();
            let (outs, outs_rest) = dst.as_chunks_mut::<12>();
            for (out, quad) in outs.iter_mut().zip(quads) {
                *out = std::array::from_fn(|k| sample(k % 3, quad[k]));
            }
            for (out, (k, &byte)) in outs_rest.iter_mut().zip(rest.iter().enumerate()) {
                *out = sample(k % 3, byte);
            }
        } else if HORIZ_TILED {
            #[cfg(target_arch = "x86_64")]
            {
                let ring = scratch
                    .horiz_ring
                    .get_or_insert_with(|| Box::new([[[0.0_f32; 4]; 8]; TORCH_AA_HORIZ_SLOTS]));
                torch_aa_horiz_band_tiled(
                    src,
                    in_w,
                    horiz_tile.0,
                    horiz_tile.1,
                    horiz_tile.2,
                    x.bounds,
                    &x.weights.values,
                    x.weights.stride,
                    ring,
                    sums,
                    dst,
                    row,
                );
            }
        } else {
            let ran_avx2_band = use_avx2_band && fill_band_u8_f32(src, in_w, band_rows, band);
            if !ran_avx2_band {
                #[cfg(test)]
                if identity_band {
                    torch_aa_test::record_band_fill(0, 0, 0, band_rows.min(BAND) * in_w);
                }
                let (all, _) = src.as_chunks::<3>();
                if all.len() == BAND * in_w {
                    let lines: [&[[u8; 3]]; BAND] =
                        std::array::from_fn(|row| &all[row * in_w..][..in_w]);
                    for (at, values) in band[..in_w - 1].iter_mut().enumerate() {
                        for (values, pixels) in values.iter_mut().zip(&lines) {
                            let ([r, g, b], [next, _, _]) = (pixels[at], pixels[at + 1]);
                            *values = [sample(0, r), sample(1, g), sample(2, b), sample(0, next)];
                        }
                    }
                } else {
                    for first in (0..in_w).step_by(BAND_TILE) {
                        let tile = first..(first + BAND_TILE).min(in_w);
                        for (src, row) in src.chunks_exact(in_w * 3).zip(0..BAND) {
                            let (pixels, _) = src.as_chunks::<3>();
                            let nexts = pixels.get(first + 1..).unwrap_or_default();
                            for ((values, &[r, g, b]), &[next, _, _]) in band[tile.clone()]
                                .iter_mut()
                                .zip(&pixels[tile.clone()])
                                .zip(nexts)
                            {
                                values[row] =
                                    [sample(0, r), sample(1, g), sample(2, b), sample(0, next)];
                            }
                        }
                    }
                }
                for (src, row) in src.chunks_exact(in_w * 3).zip(0..BAND) {
                    let (pixels, _) = src.as_chunks::<3>();
                    if let (Some(values), Some(&[r, g, b])) =
                        (band.get_mut(in_w - 1), pixels.last())
                    {
                        values[row] = [sample(0, r), sample(1, g), sample(2, b), 0.0];
                    }
                }
            }
            for (sum, (&(start, count), weights)) in
                sums.iter_mut().zip(x.bounds.iter().zip(x.weights))
            {
                let mut taps = weights[..count].iter().zip(&band[start..start + count]);
                let mut acc = [[0.0_f32; 4]; BAND];
                if let Some((&weight, values)) = taps.next() {
                    for (a, &v) in acc.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
                        *a = weight * v;
                    }
                }
                for (&weight, values) in taps.by_ref().take(torch_aa_plain_until(count)) {
                    for (a, &v) in acc.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
                        *a += weight * v;
                    }
                }
                for (&weight, values) in taps {
                    for (a, &v) in acc.as_flattened_mut().iter_mut().zip(values.as_flattened()) {
                        *a = weight.mul_add(v, *a);
                    }
                }
                *sum = acc;
            }
            if sums.len() < SUMS_PACK_MIN_WIDTH
                || dst.len() < SUMS_PACK_MIN_ROWS * row
                || !torch_aa_sums_to_window_try_avx2(sums, dst)
            {
                torch_aa_sums_to_window_scalar(sums, dst);
            }
        }

        #[cfg(test)]
        if let Some(window) = window {
            torch_aa_test::check_fill(rows, window);
        }
        let held = index * BAND + band_rows;
        while let Some(&(start, count)) = y.bounds.get(written) {
            if count != 0 && start + count > held {
                break;
            }
            let first = start % kept;
            let base = in_strip * row;
            let ran_spec = if USE_VERT_SPEC && matches!(count, 4 | 11 | 12) {
                if out.len() == base {
                    // Keep `out` non-escaping here: passing `&mut out` to an out-of-line appending
                    // kernel slows the surrounding generic vertical loop on 1080p and 4K rows.
                    out.resize(base + row, 0.0);
                }
                let dst = &mut out[base..][..row];
                match count {
                    4 => torch_aa_vert_4(dst, rows, row, first, kept, &y.weights[written]),
                    11 => torch_aa_vert_wide::<5>(dst, rows, row, first, kept, &y.weights[written]),
                    12 => torch_aa_vert_wide::<6>(dst, rows, row, first, kept, &y.weights[written]),
                    _ => false,
                }
            } else {
                false
            };
            #[cfg(test)]
            if ran_spec {
                torch_aa_test::record_vert_specialized(count);
            }
            if !ran_spec {
                #[cfg(test)]
                torch_aa_test::record_vert_generic();
                let wrapped = (first + count).saturating_sub(kept);
                let mut taps = y.weights[written][..count].iter().zip(
                    rows[first * row..(first + count - wrapped) * row]
                        .chunks_exact(row)
                        .chain(rows[..wrapped * row].chunks_exact(row)),
                );
                let first = taps.next();
                if out.len() == base {
                    match first {
                        Some((&weight, src)) => out.extend(src.iter().map(|&v| weight * v)),
                        None => out.resize(base + row, 0.0),
                    }
                } else {
                    let dst = &mut out[base..][..row];
                    match first {
                        Some((&weight, src)) => {
                            for (d, &v) in dst.iter_mut().zip(src) {
                                *d = weight * v;
                            }
                        }
                        // A strip holds the rows of the strip before.
                        None => dst.fill(0.0),
                    }
                }
                let dst = &mut out[base..][..row];
                for (&weight, src) in taps.by_ref().take(torch_aa_plain_until(count)) {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d += weight * v;
                    }
                }
                for (&weight, src) in taps {
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = weight.mul_add(v, *d);
                    }
                }
            }
            written += 1;
            in_strip += 1;
            if in_strip == strip {
                full(&out);
                in_strip = 0;
            }
        }
    }
    debug_assert_eq!(
        written, out_h,
        "every output row's taps lie inside the source"
    );
    out
}

/// At the baseline x86-64 target the fused taps call the C library's software `fmaf`, the same bits
/// several times slower.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn torch_aa_passes_fma<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    if torch_aa_width_is_kept(in_w, x) {
        return torch_aa_passes_fma_kept_width(data, in_w, x, y, sample);
    }
    if y.identity_band && band_fill_avx2_available() && torch_aa_horiz_sums_avx2_enabled() {
        if let (Some(row_bytes), Some((tile_out, mirror))) = (
            in_w.checked_mul(3)
                .filter(|&rb| rb > 0 && data.len().is_multiple_of(rb)),
            torch_aa_horiz_tile_width(x.bounds, in_w),
        ) {
            debug_assert!(
                (0..=u8::MAX)
                    .all(|b| (0..3).all(|c| sample(c, b).to_bits() == f32::from(b).to_bits())),
                "identity_band requires the identity sample"
            );
            let dyn_full: TorchAaStripSink<'_> = &mut y.full;
            let mut tiled_rows = TorchAaRows {
                axis: TorchAaAxis {
                    bounds: y.axis.bounds,
                    weights: y.axis.weights,
                },
                strip: y.strip,
                full: dyn_full,
                out: std::mem::take(&mut y.out),
                scratch: y.scratch.as_deref_mut(),
                identity_band: y.identity_band,
            };
            return torch_aa_passes_fma_tiled(
                data,
                in_w,
                x,
                &mut tiled_rows,
                (row_bytes, tile_out, mirror),
            );
        }
    }
    torch_aa_passes_fma_width(data, in_w, x, y, sample)
}

/// Borrowed strip callback passed through `torch_aa_passes_fma_tiled` so one tiled body serves
/// every caller closure without per-closure monomorphization.
#[cfg(target_arch = "x86_64")]
type TorchAaStripSink<'a> = &'a mut dyn FnMut(&[f32]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline(never)]
fn torch_aa_passes_fma_tiled(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, TorchAaStripSink<'_>>,
    horiz_tile: (usize, usize, usize),
) -> Vec<f32> {
    torch_aa_passes_impl::<TorchAaStripSink<'_>, false, true, true>(
        data,
        in_w,
        x,
        y,
        |_, b| f32::from(b),
        horiz_tile,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline(never)]
fn torch_aa_passes_fma_width<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    torch_aa_passes_impl::<F, false, true, false>(data, in_w, x, y, sample, (0, 0, 0))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline(never)]
fn torch_aa_passes_fma_kept_width<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    torch_aa_passes_impl::<F, true, true, false>(data, in_w, x, y, sample, (0, 0, 0))
}

#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "the target-feature function runs only after this function detected its feature"
)]
fn torch_aa_passes_with_fma<F: FnMut(&[f32])>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Option<Vec<f32>> {
    if !std::arch::is_x86_feature_detected!("fma") {
        return None;
    }
    #[cfg(test)]
    if torch_aa_test::fma_hidden() {
        return None;
    }
    #[cfg(test)]
    torch_aa_test::took_fma();
    // SAFETY: `is_x86_feature_detected!("fma")` answered true just above, the
    // only requirement of a `target_feature(enable = "fma")` function.
    Some(unsafe { torch_aa_passes_fma(data, in_w, x, y, sample) })
}

pub(crate) fn center_crop(image: &DynamicImage, crop_w: u32, crop_h: u32) -> DynamicImage {
    let (w, h) = image.dimensions();
    if crop_w >= w && crop_h >= h {
        return image.clone();
    }
    let left = (w.saturating_sub(crop_w)) / 2;
    let top = (h.saturating_sub(crop_h)) / 2;
    let actual_w = crop_w.min(w);
    let actual_h = crop_h.min(h);
    match image {
        DynamicImage::ImageRgb8(rgb) => {
            DynamicImage::ImageRgb8(crop_rgb(rgb, left, top, actual_w, actual_h))
        }
        other => other.crop_imm(left, top, actual_w, actual_h),
    }
}

pub(crate) fn rgb_pixels(image: &RgbImage) -> &[u8] {
    let (width, height) = (image.width() as usize, image.height() as usize);
    &image.as_raw()[..3 * width * height]
}

pub(crate) fn crop_rgb(image: &RgbImage, x: u32, y: u32, width: u32, height: u32) -> RgbImage {
    let (image_w, image_h) = image.dimensions();
    crop_rgb_bytes(image.as_raw(), image_w, image_h, x, y, width, height)
}

/// Caller invariant: `src.len() >= image_w * image_h * 3` packed RGB bytes.
pub(super) fn crop_rgb_bytes(
    src: &[u8],
    image_w: u32,
    image_h: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> RgbImage {
    debug_assert!(
        (image_w as usize)
            .checked_mul(3)
            .and_then(|row| row.checked_mul(image_h as usize))
            .is_some_and(|needed| src.len() >= needed),
        "crop_rgb_bytes source shorter than {image_w}x{image_h}x3 RGB"
    );
    let (x, y) = (x.min(image_w), y.min(image_h));
    let (width, height) = (width.min(image_w - x), height.min(image_h - y));
    // A zero-width image has no rows; a chunk size of 0 would panic.
    let stride = (image_w as usize * 3).max(1);
    let (start, len) = (x as usize * 3, width as usize * 3);
    let mut data = Vec::with_capacity(len * height as usize);
    for row in src
        .chunks_exact(stride)
        .skip(y as usize)
        .take(height as usize)
    {
        data.extend_from_slice(&row[start..start + len]);
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds exactly width * height * 3 bytes by construction"
    )]
    RgbImage::from_raw(width, height, data).expect("crop buffer size")
}

const TRANSPOSE_BLOCK: usize = 32;

/// Writes every byte of a `buffer_pool::take_kept_plain` (`>= SMALLEST` capacity, meant to be
/// recycled) buffer; keep plain rather than `take_kept`/`take_zeroed` to avoid cold zeroed faults.
fn transpose_pixels<const C: usize>(src: &[u8], width: usize, height: usize) -> Option<Vec<u8>> {
    let len = width.checked_mul(height).and_then(|n| n.checked_mul(C))?;
    if len == 0 {
        return Some(Vec::new());
    }
    let (stride, out_stride) = (width * C, height * C);
    let mut data = buffer_pool::take_kept_plain(len);
    for (first, band) in (0..width)
        .step_by(TRANSPOSE_BLOCK)
        .zip(data.chunks_mut(TRANSPOSE_BLOCK * out_stride))
    {
        let columns = TRANSPOSE_BLOCK.min(width - first);
        for (y, row) in src[..len].chunks_exact(stride).enumerate() {
            let (pixels, _) = row[first * C..(first + columns) * C].as_chunks::<C>();
            for (out_row, pixel) in band.chunks_exact_mut(out_stride).zip(pixels) {
                out_row[y * C..y * C + C].copy_from_slice(pixel);
            }
        }
    }
    Some(data)
}

pub(crate) fn transpose_rgb(image: &RgbImage) -> RgbImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let data = transpose_pixels::<3>(rgb_pixels(image), width, height).unwrap_or_default();
    #[expect(
        clippy::expect_used,
        reason = "data holds exactly height * width * 3 bytes by construction"
    )]
    RgbImage::from_raw(image.height(), image.width(), data).expect("transpose buffer size")
}

pub(crate) fn transpose_luma(image: &image::GrayImage) -> image::GrayImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let data = transpose_pixels::<1>(image.as_raw(), width, height).unwrap_or_default();
    #[expect(
        clippy::expect_used,
        reason = "data holds exactly height * width bytes by construction"
    )]
    image::GrayImage::from_raw(image.height(), image.width(), data)
        .expect("luma transpose buffer size")
}

pub(crate) fn paste_rgb(
    image: &RgbImage,
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    background: [u8; 3],
) -> RgbImage {
    let (visible_w, visible_h) = (
        image.width().min(width.saturating_sub(x)) as usize,
        image.height().min(height.saturating_sub(y)) as usize,
    );
    let row = width as usize * 3;
    let left = x.min(width) as usize * 3;
    let right = row - left - visible_w * 3;
    let background_row: Vec<u8> = background.repeat(width as usize);
    let mut canvas = Vec::with_capacity(row * height as usize);
    for _ in 0..y.min(height) {
        canvas.extend_from_slice(&background_row);
    }
    // A zero-width image has no rows to paste; a chunk size of 0 would panic.
    for source_row in image
        .as_raw()
        .chunks_exact((image.width() as usize * 3).max(1))
        .take(visible_h)
    {
        canvas.extend_from_slice(&background_row[..left]);
        canvas.extend_from_slice(&source_row[..visible_w * 3]);
        canvas.extend_from_slice(&background_row[..right]);
    }
    while canvas.len() < row * height as usize {
        canvas.extend_from_slice(&background_row);
    }
    #[expect(
        clippy::expect_used,
        reason = "the canvas holds exactly width * height * 3 bytes by construction"
    )]
    RgbImage::from_raw(width, height, canvas).expect("canvas buffer size")
}

pub(crate) fn expand_to_square(image: &DynamicImage, background: Rgb<u8>) -> DynamicImage {
    let (w, h) = image.dimensions();
    if w == h {
        return image.clone();
    }
    let side = w.max(h);
    let (x, y) = ((side - w) / 2, (side - h) / 2);
    match image {
        DynamicImage::ImageRgb8(rgb) => {
            DynamicImage::ImageRgb8(paste_rgb(rgb, side, side, x, y, background.0))
        }
        other => {
            let mut new_image = DynamicImage::from(RgbImage::from_pixel(side, side, background));
            image::imageops::overlay(&mut new_image, other, i64::from(x), i64::from(y));
            new_image
        }
    }
}

#[cfg(test)]
fn pad_to_size_pil(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
    color: Rgb<u8>,
) -> Result<DynamicImage> {
    let (w, h, data) = rgb_bytes(image);
    pad_to_size_pil_rgb(&data, w as u32, h as u32, out_w, out_h, color).map(DynamicImage::ImageRgb8)
}

/// `contain` uses exact round-half-to-even, so `471.49999999999994` rounds to 471 like Python, not
/// up like an epsilon tie test would.
/// Pillow-exact `ImageOps.pad` geometry `(target_w, target_h, pad_x, pad_y)` with `(0.5, 0.5)`
/// centering.
pub(super) fn contain_pad_plan(
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<(u32, u32, u32, u32)> {
    let (mut target_w, mut target_h) = (out_w, out_h);
    let im_ratio = f64::from(width) / f64::from(height);
    let dest_ratio = f64::from(out_w) / f64::from(out_h);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h =
                (f64::from(height) / f64::from(width) * f64::from(out_w)).round_ties_even() as u32;
            if new_h != out_h {
                target_h = new_h;
            }
        } else {
            let new_w =
                (f64::from(width) / f64::from(height) * f64::from(out_h)).round_ties_even() as u32;
            if new_w != out_w {
                target_w = new_w;
            }
        }
    }
    if target_w == 0 || target_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "contain fit of {width}x{height} into {out_w}x{out_h} has a zero dimension ({target_w}x{target_h})"
        )));
    }
    let (pad_x, pad_y) = if target_w == out_w && target_h == out_h {
        (0, 0)
    } else if target_w == out_w {
        (
            0,
            (f64::from(out_h - target_h) * 0.5).round_ties_even() as u32,
        )
    } else {
        (
            (f64::from(out_w - target_w) * 0.5).round_ties_even() as u32,
            0,
        )
    };
    Ok((target_w, target_h, pad_x, pad_y))
}

pub(crate) fn pad_to_size_pil_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
    color: Rgb<u8>,
) -> Result<RgbImage> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(3);
    if data.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "pad source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        )));
    }
    let (target_w, target_h, x, y) = contain_pad_plan(width, height, out_w, out_h)?;

    let resized = resize_pil_bytes::<3>(
        data,
        width,
        height,
        target_w,
        target_h,
        PilResizeFilter::Bicubic,
        KernelQuantization::Pillow,
    );
    let resized = RgbImage::from_raw(target_w, target_h, resized).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build the resized {target_w}x{target_h} image"
        ))
    })?;
    if target_w == out_w && target_h == out_h {
        return Ok(resized);
    }
    Ok(paste_rgb(&resized, out_w, out_h, x, y, color.0))
}

pub(crate) fn stack_batch(mut tensors: Vec<Array3<f32>>) -> Result<Array4<f32>> {
    TransformError::if_empty(&tensors)?;
    if tensors.len() == 1 && tensors[0].is_standard_layout() {
        if let Some(tensor) = tensors.pop() {
            return Ok(tensor.insert_axis(Axis(0)));
        }
    }

    let shape = tensors[0].shape();
    let (c, h, w) = (shape[0], shape[1], shape[2]);

    for tensor in tensors.iter().skip(1) {
        if tensor.shape() != shape {
            return Err(TransformError::InvalidShape {
                expected: format!("[{c}, {h}, {w}]"),
                actual: tensor.shape().to_vec(),
            });
        }
    }

    let mut data = Vec::with_capacity(tensors.len() * c * h * w);
    for tensor in &tensors {
        match tensor.as_slice() {
            Some(values) => data.extend_from_slice(values),
            None => data.extend(tensor.iter()),
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds tensors.len() * c * h * w elements by construction"
    )]
    Ok(Array4::from_shape_vec((tensors.len(), c, h, w), data).expect("batch matches its shape"))
}

pub(crate) fn pil_to_filter(resampling: Option<usize>) -> FilterType {
    match resampling {
        Some(0) => FilterType::Nearest,
        Some(1) => FilterType::Lanczos3,
        Some(2) | None => FilterType::Triangle, // Bilinear (default)
        Some(3) => FilterType::CatmullRom,      // Bicubic
        Some(4) | Some(5) => FilterType::Triangle,
        _ => FilterType::Triangle,
    }
}

/// Truncated like the reference's `int(x * 255)`.
pub(crate) fn mean_to_rgb(mean: &[f64; 3]) -> Rgb<u8> {
    Rgb([
        (mean[0] * 255.0) as u8,
        (mean[1] * 255.0) as u8,
        (mean[2] * 255.0) as u8,
    ])
}

/// Torch's `upsample_bicubic2d` uses `a = -0.75`; every other mix of fused and plain steps moves
/// some coefficient by one ULP.
#[inline]
fn torch_cubic_coefficients(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| A.mul_add(x, -(5.0 * A)).mul_add(x, 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

fn torch_cubic_axis(in_size: usize, out_size: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = in_size as f32 / out_size as f32;
    let last = in_size as i64 - 1;
    (0..out_size)
        .map(|i| {
            // One fused multiply-add, as in torch's kernel: two roundings can move it one ULP.
            let position = scale.mul_add(i as f32 + 0.5, -0.5);
            let index = (position.floor() as i64).min(last);
            let fraction = (position - index as f32).clamp(0.0, 1.0);
            let taps = std::array::from_fn(|j| (index - 1 + j as i64).clamp(0, last) as usize);
            (taps, torch_cubic_coefficients(fraction))
        })
        .collect()
}

/// The second tap's rounded product first, then the others as fused multiply-adds; every other
/// order differs in the last bit.
#[inline(always)]
fn torch_cubic_dot(taps: [f32; 4], weights: [f32; 4]) -> f32 {
    let sum = taps[1] * weights[1];
    let sum = taps[0].mul_add(weights[0], sum);
    let sum = taps[2].mul_add(weights[2], sum);
    taps[3].mul_add(weights[3], sum)
}

const CUBIC_COLUMNS: usize = 512;

#[derive(Debug, Clone, PartialEq)]
struct StridedTaps {
    entries: Range<usize>,
    first_tap: usize,
    /// A run of one entry has no stride and reads 1 here.
    stride: usize,
    weights: [f32; 4],
}

impl StridedTaps {
    #[cfg(test)]
    fn of(axis: &[([usize; 4], [f32; 4])]) -> Option<Self> {
        Self::longest_from(axis, axis.len())
    }

    fn leading(axis: &[([usize; 4], [f32; 4])]) -> Option<Self> {
        if axis.len() < 2 {
            return None;
        }
        Self::longest_from(axis, 5)
    }

    fn longest_from(axis: &[([usize; 4], [f32; 4])], starts: usize) -> Option<Self> {
        let neighbors = |taps: &[usize; 4]| taps.windows(2).all(|pair| pair[1] == pair[0] + 1);
        let mut longest: Option<Self> = None;
        let mut start = 0;
        while start < axis.len().min(starts) {
            let (taps, weights) = &axis[start];
            if !neighbors(taps) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            let mut stride = None;
            while let Some((next, next_weights)) = axis.get(end) {
                let step = next[0].checked_sub(axis[end - 1].0[0]);
                let same_weights = next_weights.map(f32::to_bits) == weights.map(f32::to_bits);
                if !neighbors(next)
                    || !same_weights
                    || matches!(step, None | Some(0))
                    || stride.is_some_and(|stride| step != Some(stride))
                {
                    break;
                }
                stride = step;
                end += 1;
            }
            if longest
                .as_ref()
                .is_none_or(|longest| end - start > longest.entries.len())
            {
                longest = Some(Self {
                    entries: start..end,
                    first_tap: taps[0],
                    stride: stride.unwrap_or(1),
                    weights: *weights,
                });
            }
            start = if end - start > 1 { end - 1 } else { end };
        }
        longest
    }
}

struct CubicColumns {
    columns: Range<usize>,
    fast: Range<usize>,
    span: Range<usize>,
    weights: [f32; 4],
}

impl CubicColumns {
    fn of(columns: Range<usize>, strided: Option<&StridedTaps>) -> Self {
        let Some(strided) = strided else {
            return Self {
                fast: columns.start..columns.start,
                span: 0..0,
                weights: [0.0; 4],
                columns,
            };
        };
        let fast = strided.entries.start.clamp(columns.start, columns.end)
            ..strided.entries.end.clamp(columns.start, columns.end);
        let span = if fast.is_empty() {
            0..0
        } else {
            let first = strided.first_tap + (fast.start - strided.entries.start) * strided.stride;
            first..first + (fast.len() - 1) * strided.stride + 4
        };
        Self {
            columns,
            fast,
            span,
            weights: strided.weights,
        }
    }
}

#[inline(always)]
fn torch_cubic_width_dots(
    row: &[f32],
    x_axis: &[([usize; 4], [f32; 4])],
    run: &CubicColumns,
    form: impl Fn(&[f32], [f32; 4], &mut [f32]),
    dots: &mut [f32],
) {
    let (columns, fast) = (&run.columns, &run.fast);
    let dots = &mut dots[..columns.len()];
    let by_entry = |entries: Range<usize>, dots: &mut [f32]| {
        for ((taps, weights), dot) in x_axis[entries].iter().zip(dots) {
            *dot = torch_cubic_dot(taps.map(|x| row[x]), *weights);
        }
    };
    let (head, rest) = dots.split_at_mut(fast.start - columns.start);
    let (middle, tail) = rest.split_at_mut(fast.len());
    by_entry(columns.start..fast.start, head);
    if !middle.is_empty() {
        form(&row[run.span.clone()], run.weights, middle);
    }
    by_entry(fast.end..columns.end, tail);
}

#[inline(always)]
fn debug_assert_strided_span(span: &[f32], stride: usize, dots: &[f32]) {
    debug_assert!(
        !dots.is_empty() && span.len() == (dots.len() - 1) * stride + 4,
        "a span of {} values for {} entries at stride {stride}: an entry would read another \
         entry's taps or be left with the dots of an earlier row",
        span.len(),
        dots.len()
    );
}

#[inline(always)]
fn torch_cubic_dots_at_one(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, 1, dots);
    for (window, dot) in span.windows(4).zip(dots) {
        if let &[a, b, c, d] = window {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

#[inline(always)]
fn torch_cubic_dots_at_two(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, 2, dots);
    for (pairs, dot) in span.as_chunks::<2>().0.windows(2).zip(dots) {
        if let &[[a, b], [c, d]] = pairs {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

#[inline(always)]
fn torch_cubic_dots_at_three(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, 3, dots);
    let Some((last, others)) = dots.split_last_mut() else {
        return;
    };
    for (triples, dot) in span.as_chunks::<3>().0.windows(2).zip(others) {
        if let &[[a, b, c], [d, ..]] = triples {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
    if let Some(&[a, b, c, d]) = span.last_chunk::<4>() {
        *last = torch_cubic_dot([a, b, c, d], weights);
    }
}

const CUBIC_FIXED_STRIDE: usize = 9;

#[inline(always)]
fn torch_cubic_strided_dots<const STRIDE: usize>(
    span: &[f32],
    weights: [f32; 4],
    dots: &mut [f32],
) {
    debug_assert_strided_span(span, STRIDE, dots);
    let Some((last, others)) = dots.split_last_mut() else {
        return;
    };
    for (chunk, dot) in span.as_chunks::<STRIDE>().0.iter().zip(others) {
        if let Some(&[a, b, c, d]) = chunk.first_chunk::<4>() {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
    if let Some(&[a, b, c, d]) = span.last_chunk::<4>() {
        *last = torch_cubic_dot([a, b, c, d], weights);
    }
}

#[inline(always)]
fn torch_cubic_dots_at(stride: usize, span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, stride, dots);
    for (chunk, dot) in span.chunks(stride).zip(dots) {
        if let &[a, b, c, d, ..] = chunk {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

const CUBIC_KEPT_MIN_COLUMNS: usize = 24;

const CUBIC_KEPT_MIN_VALUES: usize = 4096;

const CUBIC_UNSHARED_MAX_STRIDE: usize = 5;

const CUBIC_THIRD_MAX_STRIDE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CubicPath {
    Nested,
    Kept { stride: usize },
}

fn cubic_whole_stride(axis: &[([usize; 4], [f32; 4])], run: Option<&StridedTaps>) -> Option<usize> {
    run.filter(|run| run.entries.len() > 1 && run.entries.len() + 4 >= axis.len())
        .map(|run| run.stride)
}

fn torch_cubic_path(
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
    x_run: Option<&StridedTaps>,
    y_run: Option<&StridedTaps>,
) -> CubicPath {
    if x_axis.len() < CUBIC_KEPT_MIN_COLUMNS
        || x_axis.len().saturating_mul(y_axis.len()) < CUBIC_KEPT_MIN_VALUES
    {
        return CubicPath::Nested;
    }
    match (
        cubic_whole_stride(x_axis, x_run),
        cubic_whole_stride(y_axis, y_run),
    ) {
        (Some(stride @ 1..=CUBIC_FIXED_STRIDE), Some(1 | 2))
        | (Some(stride @ 1..=CUBIC_THIRD_MAX_STRIDE), Some(3))
        | (Some(stride @ 1..=CUBIC_UNSHARED_MAX_STRIDE), Some(_))
        | (Some(stride), Some(1)) => CubicPath::Kept { stride },
        _ => CubicPath::Nested,
    }
}

fn cubic_column_runs(out_w: usize) -> impl Iterator<Item = Range<usize>> {
    (0..out_w)
        .step_by(CUBIC_COLUMNS)
        .map(move |first| first..out_w.min(first + CUBIC_COLUMNS))
}

/// A macro, not a function: as a function it compiled the kept passes to more instructions an
/// output row.
macro_rules! torch_cubic_runs {
    ($x_axis:expr, $y_axis:expr => $x_run:ident, $y_run:ident) => {
        let enough = $x_axis.len() >= CUBIC_KEPT_MIN_COLUMNS
            && $x_axis.len().saturating_mul($y_axis.len()) >= CUBIC_KEPT_MIN_VALUES;
        let height_first = $y_axis.len() <= $x_axis.len();
        let (short, long) = if height_first {
            ($y_axis, $x_axis)
        } else {
            ($x_axis, $y_axis)
        };
        let short_run = enough.then(|| StridedTaps::leading(short)).flatten();
        let long_run =
            cubic_whole_stride(short, short_run.as_ref()).and_then(|_| StridedTaps::leading(long));
        let ($x_run, $y_run) = if height_first {
            (long_run, short_run)
        } else {
            (short_run, long_run)
        };
    };
}

#[inline(always)]
fn torch_cubic_passes(
    tensor: &Array3<f32>,
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
) -> Array3<f32> {
    // The nesting stays the one early return: reached any other way it
    // compiled to more instructions.
    torch_cubic_runs!(x_axis, y_axis => x_run, y_run);
    let path = torch_cubic_path(x_axis, y_axis, x_run.as_ref(), y_run.as_ref());
    let (Some(source), CubicPath::Kept { stride }) = (tensor.as_slice(), path) else {
        return torch_cubic_passes_nested(tensor, x_axis, y_axis);
    };
    debug_assert_eq!(
        x_run.as_ref().map(|run| run.stride),
        Some(stride),
        "the kept path's stride is its strided run's"
    );
    torch_cubic_kept(source, tensor.dim(), x_axis, y_axis, x_run.as_ref())
}

#[inline(always)]
fn torch_cubic_kept(
    source: &[f32],
    dim: (usize, usize, usize),
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
    strided: Option<&StridedTaps>,
) -> Array3<f32> {
    match strided.map_or(0, |strided| strided.stride) {
        1 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_dots_at_one,
        ),
        2 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_dots_at_two,
        ),
        3 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_dots_at_three,
        ),
        4 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<4>,
        ),
        5 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<5>,
        ),
        6 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<6>,
        ),
        7 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<7>,
        ),
        8 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<8>,
        ),
        9 => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            torch_cubic_strided_dots::<9>,
        ),
        stride => torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            |span, weights, dots| {
                torch_cubic_dots_at(stride, span, weights, dots);
            },
        ),
    }
}

/// Rows of an entry differ modulo 4, so the width dots of row `y` are kept in slot `y % 4`.
#[inline(always)]
fn torch_cubic_kept_passes(
    source: &[f32],
    (channels, h, w): (usize, usize, usize),
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
    strided: Option<&StridedTaps>,
    form: impl Fn(&[f32], [f32; 4], &mut [f32]) + Copy,
) -> Array3<f32> {
    let (out_h, out_w) = (y_axis.len(), x_axis.len());
    debug_assert!(
        h > 0 && w > 0 && out_h > 0 && out_w > 0,
        "a {w}x{h} tensor resized to {out_w}x{out_h}: a zero side has no planes or rows to \
         chunk by (the caller returns zeros for it)"
    );
    // Every value is written below: the planes and their rows are exact
    // chunks, and the runs of columns cover each row.
    let mut out = scratch::take_f32_for_whole_write(channels * out_h * out_w);
    // A slot is read only after the row it holds was written into it in the
    // same run of columns (`held`), so the slots are zeroed once a resize.
    let mut dots = [[0.0_f32; CUBIC_COLUMNS]; 4];
    for (plane, source) in out
        .chunks_exact_mut(out_h * out_w)
        .zip(source.chunks_exact(h * w))
    {
        for columns in cubic_column_runs(out_w) {
            let run = CubicColumns::of(columns.clone(), strided);
            let mut held = [usize::MAX; 4];
            for ((rows, row_weights), out_row) in y_axis.iter().zip(plane.chunks_exact_mut(out_w)) {
                debug_assert!(
                    rows.windows(2)
                        .all(|pair| pair[1] == pair[0] || pair[1] == pair[0] + 1),
                    "the taps {rows:?} are not consecutive rows: two could share a slot of kept \
                     width dots and one would be read in place of the other"
                );
                for &y in rows {
                    let slot = y % 4;
                    if held[slot] != y {
                        torch_cubic_width_dots(
                            &source[y * w..][..w],
                            x_axis,
                            &run,
                            form,
                            &mut dots[slot],
                        );
                        held[slot] = y;
                    }
                }
                let [a, b, c, d] = rows.map(|y| &dots[y % 4]);
                for ((((value, &a), &b), &c), &d) in out_row[columns.clone()]
                    .iter_mut()
                    .zip(a)
                    .zip(b)
                    .zip(c)
                    .zip(d)
                {
                    *value = torch_cubic_dot([a, b, c, d], *row_weights);
                }
            }
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "out has exactly channels*out_h*out_w elements by construction"
    )]
    Array3::from_shape_vec((channels, out_h, out_w), out).expect("shape matches the buffer")
}

#[inline(always)]
fn torch_cubic_passes_nested(
    tensor: &Array3<f32>,
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
) -> Array3<f32> {
    let channels = tensor.shape()[0];
    let (out_h, out_w) = (y_axis.len(), x_axis.len());
    // Every value is written below: the planes, their rows and the values of
    // a row are exact chunks, each zipped with an axis of its own length.
    let mut out = scratch::take_f32_for_whole_write(channels * out_h * out_w);
    for (channel, plane) in out.chunks_exact_mut(out_h * out_w).enumerate() {
        let source = tensor.index_axis(Axis(0), channel);
        for ((rows, row_weights), out_row) in y_axis.iter().zip(plane.chunks_exact_mut(out_w)) {
            for ((columns, column_weights), value) in x_axis.iter().zip(out_row.iter_mut()) {
                let along_rows =
                    rows.map(|y| torch_cubic_dot(columns.map(|x| source[[y, x]]), *column_weights));
                *value = torch_cubic_dot(along_rows, *row_weights);
            }
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "out has exactly channels*out_h*out_w elements by construction"
    )]
    Array3::from_shape_vec((channels, out_h, out_w), out).expect("shape matches the buffer")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn torch_cubic_passes_fma(
    tensor: &Array3<f32>,
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
) -> Array3<f32> {
    torch_cubic_passes(tensor, x_axis, y_axis)
}

/// Every multiply-add follows the rounding order of [`torch_cubic_dot`], so every output bit
/// matches [`torch_cubic_passes`].
#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    all(target_feature = "avx2", target_feature = "fma"),
    expect(
        dead_code,
        reason = "a build with AVX2 and FMA on for all of its code calls no kernel"
    )
)]
mod cubic_avx2 {
    use std::arch::x86_64::{
        __m256, _mm256_castpd_ps, _mm256_castps_pd, _mm256_fmadd_ps, _mm256_mul_ps,
        _mm256_permute4x64_pd, _mm256_set1_ps, _mm256_shuffle_ps,
    };

    use multiversion::multiversion;
    use ndarray::Array3;

    use super::{
        cubic_whole_stride, debug_assert_strided_span, torch_cubic_dots_at_two,
        torch_cubic_kept_passes, torch_cubic_path, CubicPath, StridedTaps, CUBIC_KEPT_MIN_COLUMNS,
        CUBIC_KEPT_MIN_VALUES,
    };

    #[cfg(test)]
    thread_local! {
        static AVX2_HIDDEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static TOOK_AVX2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[cfg(test)]
    pub(super) fn with_hidden<T>(body: impl FnOnce() -> T) -> T {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                AVX2_HIDDEN.set(self.0);
            }
        }
        let _reset = Reset(AVX2_HIDDEN.replace(true));
        body()
    }

    #[cfg(test)]
    pub(super) fn take_took() -> bool {
        TOOK_AVX2.replace(false)
    }

    #[inline(always)]
    fn load8_18(s: &[f32; 18], off: usize) -> __m256 {
        bytemuck::must_cast([
            s[off],
            s[off + 1],
            s[off + 2],
            s[off + 3],
            s[off + 4],
            s[off + 5],
            s[off + 6],
            s[off + 7],
        ])
    }

    #[inline(always)]
    fn load8_64(s: &[f32; 64], off: usize) -> __m256 {
        bytemuck::must_cast([
            s[off],
            s[off + 1],
            s[off + 2],
            s[off + 3],
            s[off + 4],
            s[off + 5],
            s[off + 6],
            s[off + 7],
        ])
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot_8_vecs(v0: __m256, v1: __m256, v2: __m256, v3: __m256, w: [__m256; 4]) -> [f32; 8] {
        let t0 = _mm256_shuffle_ps::<0x88>(v0, v1);
        let t1 = _mm256_shuffle_ps::<0xDD>(v0, v1);
        let t2 = _mm256_shuffle_ps::<0x88>(v2, v3);
        let t3 = _mm256_shuffle_ps::<0xDD>(v2, v3);

        let sum = _mm256_mul_ps(t1, w[1]);
        let sum = _mm256_fmadd_ps(t0, w[0], sum);
        let sum = _mm256_fmadd_ps(t2, w[2], sum);
        let sum = _mm256_fmadd_ps(t3, w[3], sum);

        let ordered = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(sum)));
        bytemuck::must_cast(ordered)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot_8_stride2(window: &[f32; 18], w: [__m256; 4]) -> [f32; 8] {
        dot_8_vecs(
            load8_18(window, 0),
            load8_18(window, 8),
            load8_18(window, 2),
            load8_18(window, 10),
            w,
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dot_16_stride2(pair: &[[f32; 32]; 2], w: [__m256; 4]) -> [f32; 16] {
        let flat: &[f32; 64] = bytemuck::must_cast_ref(pair);
        let r0 = dot_8_vecs(
            load8_64(flat, 0),
            load8_64(flat, 8),
            load8_64(flat, 2),
            load8_64(flat, 10),
            w,
        );
        let r1 = dot_8_vecs(
            load8_64(flat, 16),
            load8_64(flat, 24),
            load8_64(flat, 18),
            load8_64(flat, 26),
            w,
        );
        bytemuck::must_cast([r0, r1])
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dots_at_two(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
        debug_assert_strided_span(span, 2, dots);
        if dots.len() < 8 {
            torch_cubic_dots_at_two(span, weights, dots);
            return;
        }
        let w = [
            _mm256_set1_ps(weights[0]),
            _mm256_set1_ps(weights[1]),
            _mm256_set1_ps(weights[2]),
            _mm256_set1_ps(weights[3]),
        ];
        let (chunks16, rem16) = dots.as_chunks_mut::<16>();
        let s32 = span.as_chunks::<32>().0;
        let fast_iters = chunks16.len().min(s32.len().saturating_sub(1));
        for (pair, out16) in s32.windows(2).zip(&mut chunks16[..fast_iters]) {
            if let Some(pair) = pair.first_chunk::<2>() {
                *out16 = dot_16_stride2(pair, w);
            }
        }
        for (idx, out16) in chunks16[fast_iters..].iter_mut().enumerate() {
            let off = (fast_iters + idx) * 32;
            if let Some(pair) = span.get(off..).and_then(|s| s.first_chunk::<34>()) {
                if let (Some(w0), Some(w1)) =
                    (pair.first_chunk::<18>(), pair[16..].first_chunk::<18>())
                {
                    *out16 = bytemuck::must_cast([dot_8_stride2(w0, w), dot_8_stride2(w1, w)]);
                }
            }
        }
        let rem_len = rem16.len();
        if rem_len >= 8 {
            let off = chunks16.len() * 32;
            if let (Some(w0), Some(out8)) = (
                span.get(off..).and_then(|s| s.first_chunk::<18>()),
                rem16.first_chunk_mut::<8>(),
            ) {
                *out8 = dot_8_stride2(w0, w);
            }
        }
        if !rem_len.is_multiple_of(8) {
            if let (Some(last_src), Some(last_out)) =
                (span.last_chunk::<18>(), dots.last_chunk_mut::<8>())
            {
                *last_out = dot_8_stride2(last_src, w);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    fn kept_stride2_body(
        source: &[f32],
        dim: (usize, usize, usize),
        x_axis: &[([usize; 4], [f32; 4])],
        y_axis: &[([usize; 4], [f32; 4])],
        strided: Option<&StridedTaps>,
    ) -> Array3<f32> {
        torch_cubic_kept_passes(
            source,
            dim,
            x_axis,
            y_axis,
            strided,
            |span, weights, dots| dots_at_two(span, weights, dots),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn kept_stride2(
        tensor: &Array3<f32>,
        x_axis: &[([usize; 4], [f32; 4])],
        y_axis: &[([usize; 4], [f32; 4])],
    ) -> Option<Array3<f32>> {
        torch_cubic_runs!(x_axis, y_axis => x_run, y_run);
        let path = torch_cubic_path(x_axis, y_axis, x_run.as_ref(), y_run.as_ref());
        let (Some(source), CubicPath::Kept { stride: 2 }) = (tensor.as_slice(), path) else {
            return None;
        };
        #[cfg(test)]
        TOOK_AVX2.set(true);
        Some(kept_stride2_body(
            source,
            tensor.dim(),
            x_axis,
            y_axis,
            x_run.as_ref(),
        ))
    }

    #[multiversion(targets("x86_64+avx2+fma"))]
    pub(super) fn try_kept_stride2(
        tensor: &Array3<f32>,
        x_axis: &[([usize; 4], [f32; 4])],
        y_axis: &[([usize; 4], [f32; 4])],
    ) -> Option<Array3<f32>> {
        #[cfg(test)]
        if AVX2_HIDDEN.get() {
            return None;
        }
        #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
        {
            // A build with AVX2 and FMA on for all of its code runs the unannotated default clone,
            // so the base path takes the resize.
            let _ = (tensor, x_axis, y_axis);
            None
        }
        #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
        {
            multiversion::target::match_target! {
                "x86_64+avx2+fma" => kept_stride2(tensor, x_axis, y_axis),
                _ => {
                    let _ = (tensor, x_axis, y_axis);
                    None
                }
            }
        }
    }
}

pub(crate) fn resize_bicubic_torch_f32(
    tensor: &Array3<f32>,
    out_h: usize,
    out_w: usize,
) -> Array3<f32> {
    let (h, w) = (tensor.shape()[1], tensor.shape()[2]);
    if out_h == 0 || out_w == 0 || h == 0 || w == 0 {
        return Array3::zeros((tensor.shape()[0], out_h, out_w));
    }
    let x_axis = torch_cubic_axis(w, out_w);
    let y_axis = torch_cubic_axis(h, out_h);
    #[cfg(target_arch = "x86_64")]
    if out_w.checked_mul(2) == Some(w)
        && out_w >= CUBIC_KEPT_MIN_COLUMNS
        && out_w.saturating_mul(out_h) >= CUBIC_KEPT_MIN_VALUES
    {
        if let Some(out) = cubic_avx2::try_kept_stride2(tensor, &x_axis, &y_axis) {
            return out;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        #[expect(
            unsafe_code,
            reason = "the target-feature function runs only after this function detected its feature"
        )]
        // SAFETY: `is_x86_feature_detected!("fma")` answered true just above,
        // the only requirement of a `target_feature(enable = "fma")` function.
        return unsafe { torch_cubic_passes_fma(tensor, &x_axis, &y_axis) };
    }
    torch_cubic_passes(tensor, &x_axis, &y_axis)
}

/// One axis's packed OpenCV `INTER_AREA` filter taps: `taps[offsets[d]..offsets[d + 1]]`
/// holds `(source_index, f32_weight)` pairs for destination coordinate `d`.
struct AreaAxisTaps {
    taps: Vec<(usize, f32)>,
    offsets: Vec<usize>,
}

impl AreaAxisTaps {
    #[inline]
    fn taps_for(&self, dst: usize) -> &[(usize, f32)] {
        &self.taps[self.offsets[dst]..self.offsets[dst + 1]]
    }

    /// OpenCV `computeResizeAreaTab` (`imgproc/src/resize.cpp`) for downscaling
    /// (`inv_scale <= 1.0`, `scale = 1.0 / inv_scale`).
    fn downscale(ssize: usize, dsize: usize, scale: f64) -> Self {
        let mut taps = Vec::with_capacity(dsize.saturating_mul((scale.ceil() as usize) + 2));
        let mut offsets = Vec::with_capacity(dsize + 1);
        offsets.push(0);
        for dx in 0..dsize {
            let fsx1 = dx as f64 * scale;
            let fsx2 = fsx1 + scale;
            let cell_width = scale.min(ssize as f64 - fsx1);
            let sx2 = (fsx2.floor() as usize).min(ssize - 1);
            let sx1 = (fsx1.ceil() as usize).min(sx2);
            if sx1 as f64 - fsx1 > 1e-3 {
                taps.push((sx1 - 1, ((sx1 as f64 - fsx1) / cell_width) as f32));
            }
            for sx in sx1..sx2 {
                taps.push((sx, (1.0 / cell_width) as f32));
            }
            if fsx2 - sx2 as f64 > 1e-3 {
                let weight = ((fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width) as f32;
                taps.push((sx2, weight));
            }
            offsets.push(taps.len());
        }
        Self { taps, offsets }
    }

    /// OpenCV `INTER_AREA` zoom taps (`imgproc/src/resize.cpp`) used on both
    /// axes whenever either axis upscales (`inv_scale_x > 1.0 || inv_scale_y > 1.0`).
    fn zoom(ssize: usize, dsize: usize, inv_scale: f64) -> Self {
        let scale = 1.0 / inv_scale;
        let mut taps = Vec::with_capacity(dsize * 2);
        let mut offsets = Vec::with_capacity(dsize + 1);
        offsets.push(0);
        for dx in 0..dsize {
            let sx = (dx as f64 * scale).floor() as usize;
            let raw_fx = ((dx + 1) as f64 - (sx + 1) as f64 * inv_scale) as f32;
            let mut fx = if raw_fx <= 0.0 {
                0.0
            } else {
                raw_fx - raw_fx.floor()
            };
            let sx = if sx >= ssize - 1 {
                fx = 0.0;
                ssize - 1
            } else {
                sx
            };
            if sx + 1 < ssize {
                taps.push((sx, 1.0_f32 - fx));
                taps.push((sx + 1, fx));
            } else {
                taps.push((sx, 1.0_f32));
            }
            offsets.push(taps.len());
        }
        Self { taps, offsets }
    }
}

/// Post-resize rescaling for [`resize_inter_area_f32_rgb_into_chw`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InterAreaRescale {
    None,
    /// Default `1.0 / 255.0`: exact `px / 255.0_f32`, bit-identical to `mistral_common`.
    Div255,
    Mul(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InterAreaPixelNorm {
    pub(crate) rescale: InterAreaRescale,
    pub(crate) normalize: Option<([f32; 3], [f32; 3])>,
}

impl InterAreaPixelNorm {
    #[inline]
    pub(crate) fn apply(self, px: f32, channel: usize) -> f32 {
        let scaled = match self.rescale {
            InterAreaRescale::None => px,
            InterAreaRescale::Div255 => px / 255.0_f32,
            InterAreaRescale::Mul(factor) => px * factor,
        };
        match self.normalize {
            Some((mean, std)) => (scaled - mean[channel]) / std[channel],
            None => scaled,
        }
    }

    /// Finite across `[0, 256]` (headroom above `255.0` for `f32` `INTER_AREA` tap rounding).
    pub(crate) fn is_finite_over_area_range(self) -> bool {
        if let InterAreaRescale::Mul(factor) = self.rescale {
            if !factor.is_finite() || !(256.0_f32 * factor).is_finite() {
                return false;
            }
        }
        (0..3)
            .all(|ch| self.apply(0.0_f32, ch).is_finite() && self.apply(256.0_f32, ch).is_finite())
    }
}

/// Refuses a `src` -> `dst` `INTER_AREA` resize whose integer-area cell holds more than 2^24 / 255
/// samples: its `f32` sum rounds there, and OpenCV's scalar loop adds groups of four
/// (`CV_ENABLE_UNROLLED`) where [`resize_inter_area_f32_rgb_into_chw`] adds one at a time. The
/// token count calls it too, so the size is refused before any image is decoded.
pub(crate) fn check_inter_area_cell(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<()> {
    let inv_scale_x = f64::from(dst_w) / f64::from(src_w);
    let inv_scale_y = f64::from(dst_h) / f64::from(src_h);
    if inv_scale_x > 1.0 || inv_scale_y > 1.0 {
        return Ok(());
    }
    let (scale_x, scale_y) = (1.0 / inv_scale_x, 1.0 / inv_scale_y);
    let (iscale_x, iscale_y) = (scale_x.round_ties_even(), scale_y.round_ties_even());
    let is_area_fast =
        (scale_x - iscale_x).abs() < f64::EPSILON && (scale_y - iscale_y).abs() < f64::EPSILON;
    if is_area_fast && iscale_x * iscale_y > 65_793.0 {
        return Err(TransformError::ShapeError(format!(
            "INTER_AREA integer downscale cell {iscale_x}x{iscale_y} is too large to sum exactly"
        )));
    }
    Ok(())
}

/// Resizes 8-bit RGB with OpenCV `cv2.INTER_AREA` on `float32` and writes rescaled/normalized
/// `f32` values into three contiguous CHW planes (`plane_len` floats each, stride `dst_stride`).
/// Under [`InterAreaRescale::Div255`] + `Some((mean, std))`, matches `mistral_common` bit-for-bit
/// across identity, `resizeAreaFast`, general area downscale, and zoom.
#[expect(
    clippy::too_many_arguments,
    reason = "internal CHW resize-and-normalize kernel carrying source geometry, target geometry, and strided plane output"
)]
pub(crate) fn resize_inter_area_f32_rgb_into_chw(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_norm: InterAreaPixelNorm,
    dst_planes: &mut [f32],
    plane_len: usize,
    dst_stride: usize,
) -> Result<()> {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    let expected = sw.saturating_mul(sh).saturating_mul(3);
    if rgb.len() != expected {
        return Err(TransformError::ShapeError(format!(
            "INTER_AREA RGB source has {} bytes, expected {expected} for {src_w}x{src_h}",
            rgb.len()
        )));
    }
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return Err(TransformError::ShapeError(format!(
            "INTER_AREA RGB resize {src_w}x{src_h} -> {dst_w}x{dst_h} must be non-empty"
        )));
    }
    if dst_stride < dw
        || dh.checked_mul(dst_stride).is_none_or(|n| n > plane_len)
        || plane_len
            .checked_mul(3)
            .is_none_or(|n| n > dst_planes.len())
    {
        return Err(TransformError::ShapeError(format!(
            "INTER_AREA destination plane_len={plane_len} stride={dst_stride} cannot hold {dst_w}x{dst_h}"
        )));
    }

    let (r_plane, rest) = dst_planes.split_at_mut(plane_len);
    let (g_plane, rest) = rest.split_at_mut(plane_len);
    let b_plane = &mut rest[..plane_len];
    // Verify finiteness on non-default overrides; default `Div255` skips the pass.
    let check_finite = !matches!(pixel_norm.rescale, InterAreaRescale::Div255)
        || !pixel_norm.is_finite_over_area_range();
    let check_written_finite = |r: &[f32], g: &[f32], b: &[f32]| -> Result<()> {
        if !check_finite {
            return Ok(());
        }
        for y in 0..dh {
            let row = y * dst_stride..y * dst_stride + dw;
            if r[row.clone()].iter().any(|v| !v.is_finite())
                || g[row.clone()].iter().any(|v| !v.is_finite())
                || b[row].iter().any(|v| !v.is_finite())
            {
                return Err(TransformError::ShapeError(
                    "INTER_AREA rescaling/normalization produced non-finite f32 pixel value"
                        .to_string(),
                ));
            }
        }
        Ok(())
    };

    if sw == dw && sh == dh {
        for y in 0..dh {
            let src_row = &rgb[y * sw * 3..(y + 1) * sw * 3];
            let dst_off = y * dst_stride;
            for x in 0..dw {
                let s = x * 3;
                r_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s]), 0);
                g_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s + 1]), 1);
                b_plane[dst_off + x] = pixel_norm.apply(f32::from(src_row[s + 2]), 2);
            }
        }
        return check_written_finite(r_plane, g_plane, b_plane);
    }

    let inv_scale_x = dw as f64 / sw as f64;
    let inv_scale_y = dh as f64 / sh as f64;
    let scale_x = 1.0 / inv_scale_x;
    let scale_y = 1.0 / inv_scale_y;

    // OpenCV `resizeAreaFast`: exact integer downscale sums the `iscale_x * iscale_y`
    // block in row-major order and multiplies once by `1.0 / (iscale_x * iscale_y)`.
    if inv_scale_x <= 1.0 && inv_scale_y <= 1.0 {
        let iscale_x = scale_x.round_ties_even() as usize;
        let iscale_y = scale_y.round_ties_even() as usize;
        let is_area_fast = (scale_x - iscale_x as f64).abs() < f64::EPSILON
            && (scale_y - iscale_y as f64).abs() < f64::EPSILON;
        if is_area_fast {
            check_inter_area_cell(src_w, src_h, dst_w, dst_h)?;
            let area_scale = (1.0_f64 / (iscale_x * iscale_y) as f64) as f32;
            for dy in 0..dh {
                let dst_off = dy * dst_stride;
                let sy0 = dy * iscale_y;
                for dx in 0..dw {
                    let sx0 = dx * iscale_x;
                    let (mut sr, mut sg, mut sb) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for ky in 0..iscale_y {
                        let row_base = (sy0 + ky) * sw * 3;
                        for kx in 0..iscale_x {
                            let s = row_base + (sx0 + kx) * 3;
                            sr += f32::from(rgb[s]);
                            sg += f32::from(rgb[s + 1]);
                            sb += f32::from(rgb[s + 2]);
                        }
                    }
                    r_plane[dst_off + dx] = pixel_norm.apply(sr * area_scale, 0);
                    g_plane[dst_off + dx] = pixel_norm.apply(sg * area_scale, 1);
                    b_plane[dst_off + dx] = pixel_norm.apply(sb * area_scale, 2);
                }
            }
            return check_written_finite(r_plane, g_plane, b_plane);
        }
    }

    let (x_axis, y_axis) = if inv_scale_x <= 1.0 && inv_scale_y <= 1.0 {
        (
            AreaAxisTaps::downscale(sw, dw, scale_x),
            AreaAxisTaps::downscale(sh, dh, scale_y),
        )
    } else {
        (
            AreaAxisTaps::zoom(sw, dw, inv_scale_x),
            AreaAxisTaps::zoom(sh, dh, inv_scale_y),
        )
    };

    // Stream horizontal rows on demand: `y_axis` references non-decreasing
    // source rows, so only the active window of a few rows stays resident.
    let mut row_cache: std::collections::VecDeque<(usize, Vec<f32>)> =
        std::collections::VecDeque::new();
    let mut free_rows: Vec<Vec<f32>> = Vec::new();
    let row_len = dw * 3;

    for dy in 0..dh {
        let y_taps = y_axis.taps_for(dy);
        let min_sy = y_taps[0].0;
        while row_cache
            .front()
            .is_some_and(|(cached_sy, _)| *cached_sy < min_sy)
        {
            if let Some((_, recycled)) = row_cache.pop_front() {
                free_rows.push(recycled);
            }
        }
        for &(sy, _) in y_taps {
            // `row_cache` stays sorted by source row, so lookups are binary searches.
            if let Err(at) = row_cache.binary_search_by_key(&sy, |(cached_sy, _)| *cached_sy) {
                let mut h_row = free_rows.pop().unwrap_or_else(|| vec![0.0_f32; row_len]);
                let src_row = &rgb[sy * sw * 3..(sy + 1) * sw * 3];
                for dx in 0..dw {
                    let (mut ar, mut ag, mut ab) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for &(sx, alpha) in x_axis.taps_for(dx) {
                        let s = sx * 3;
                        ar += f32::from(src_row[s]) * alpha;
                        ag += f32::from(src_row[s + 1]) * alpha;
                        ab += f32::from(src_row[s + 2]) * alpha;
                    }
                    let d = dx * 3;
                    h_row[d] = ar;
                    h_row[d + 1] = ag;
                    h_row[d + 2] = ab;
                }
                row_cache.insert(at, (sy, h_row));
            }
        }

        let mut active_rows: Vec<(&[f32], f32)> = Vec::with_capacity(y_taps.len());
        for &(sy, beta) in y_taps {
            let (_, h_row) = row_cache
                .binary_search_by_key(&sy, |(cached_sy, _)| *cached_sy)
                .ok()
                .and_then(|at| row_cache.get(at))
                .ok_or_else(|| {
                    TransformError::ShapeError(format!("missing cached source row {sy}"))
                })?;
            active_rows.push((h_row.as_slice(), beta));
        }

        let dst_off = dy * dst_stride;
        for dx in 0..dw {
            let d = dx * 3;
            let (mut vr, mut vg, mut vb) = (0.0_f32, 0.0_f32, 0.0_f32);
            for &(h_row, beta) in &active_rows {
                vr += h_row[d] * beta;
                vg += h_row[d + 1] * beta;
                vb += h_row[d + 2] * beta;
            }
            r_plane[dst_off + dx] = pixel_norm.apply(vr, 0);
            g_plane[dst_off + dx] = pixel_norm.apply(vg, 1);
            b_plane[dst_off + dx] = pixel_norm.apply(vb, 2);
        }
    }

    check_written_finite(r_plane, g_plane, b_plane)
}

/// What the tests of the torch-style passes see of them: which body ran, a
/// processor without fused multiply-add on one that has it, and the window
/// around each band's fill of a kept width.
#[cfg(test)]
mod torch_aa_test {
    use std::{
        cell::{Cell, RefCell},
        ops::Range,
        thread::LocalKey,
    };

    fn with_cell_true<T>(cell: &'static LocalKey<Cell<bool>>, run: impl FnOnce() -> T) -> T {
        struct Reset(&'static LocalKey<Cell<bool>>, bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _reset = Reset(cell, cell.replace(true));
        run()
    }

    thread_local! {
        static RAN: Cell<Option<bool>> = const { Cell::new(None) };
        static FMA_HIDDEN: Cell<bool> = const { Cell::new(false) };
        static TOOK_FMA: Cell<bool> = const { Cell::new(false) };
        static BAND_AVX2_HIDDEN: Cell<bool> = const { Cell::new(false) };
        static BAND_AVX2_FULL_QUADS: Cell<usize> = const { Cell::new(0) };
        static BAND_AVX2_QUADS: Cell<usize> = const { Cell::new(0) };
        static BAND_SCALAR_PX: Cell<usize> = const { Cell::new(0) };
        static BAND_MAIN_LOOP_PX: Cell<usize> = const { Cell::new(0) };
        static SUMS_AVX2_HIDDEN: Cell<bool> = const { Cell::new(false) };
        static SUMS_AVX2_QUAD_PAIRS: Cell<usize> = const { Cell::new(0) };
        static SUMS_AVX2_ODD_ROWS: Cell<usize> = const { Cell::new(0) };
        static VERT_CONST_4: Cell<usize> = const { Cell::new(0) };
        static VERT_CONST_11: Cell<usize> = const { Cell::new(0) };
        static VERT_CONST_12: Cell<usize> = const { Cell::new(0) };
        static VERT_GENERIC: Cell<usize> = const { Cell::new(0) };
        static HORIZ_TILES: Cell<usize> = const { Cell::new(0) };
        static SLOTS: RefCell<Vec<(Range<usize>, usize)>> = const { RefCell::new(Vec::new()) };
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn record_horiz_tile() {
        HORIZ_TILES.set(HORIZ_TILES.get() + 1);
    }

    pub(super) fn take_horiz_tiles() -> usize {
        HORIZ_TILES.replace(0)
    }

    pub(super) fn horiz_tiled_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            vert_4_available()
                && super::band_fill_avx2_available()
                && super::torch_aa_horiz_sums_avx2_enabled()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    pub(super) fn record_vert_specialized(count: usize) {
        match count {
            4 => VERT_CONST_4.set(VERT_CONST_4.get() + 1),
            11 => VERT_CONST_11.set(VERT_CONST_11.get() + 1),
            12 => VERT_CONST_12.set(VERT_CONST_12.get() + 1),
            _ => panic!("unexpected specialized vertical tap count {count}"),
        }
    }

    pub(super) fn record_vert_generic() {
        VERT_GENERIC.set(VERT_GENERIC.get() + 1);
    }

    pub(super) fn take_vert_taps() -> (usize, usize, usize, usize) {
        (
            VERT_CONST_4.replace(0),
            VERT_CONST_11.replace(0),
            VERT_CONST_12.replace(0),
            VERT_GENERIC.replace(0),
        )
    }

    /// True when `torch_aa_passes_with_fma` enters the FMA road and runs `torch_aa_vert_4` (no
    /// AVX-512 float `torch_aa` arm exists, so AVX-512 hosts also run it; non-x86 runs generic).
    pub(super) fn vert_4_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            !FMA_HIDDEN.get() && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn sums_avx2_hidden() -> bool {
        SUMS_AVX2_HIDDEN.get()
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn record_sums_pack(quad_pairs: usize, odd_rows: usize) {
        SUMS_AVX2_QUAD_PAIRS.set(SUMS_AVX2_QUAD_PAIRS.get() + quad_pairs);
        SUMS_AVX2_ODD_ROWS.set(SUMS_AVX2_ODD_ROWS.get() + odd_rows);
    }

    pub(super) fn sums_avx2_available() -> bool {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            !SUMS_AVX2_HIDDEN.get() && std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
        {
            false
        }
    }

    pub(super) fn take_sums_pack() -> (usize, usize) {
        (
            SUMS_AVX2_QUAD_PAIRS.replace(0),
            SUMS_AVX2_ODD_ROWS.replace(0),
        )
    }

    pub(super) fn without_sums_avx2<T>(run: impl FnOnce() -> T) -> T {
        with_cell_true(&SUMS_AVX2_HIDDEN, run)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    pub(super) fn band_avx2_hidden() -> bool {
        BAND_AVX2_HIDDEN.get()
    }

    pub(super) fn record_band_fill(
        full_quads: usize,
        quads: usize,
        scalar_px: usize,
        main_loop_px: usize,
    ) {
        BAND_AVX2_FULL_QUADS.set(BAND_AVX2_FULL_QUADS.get() + full_quads);
        BAND_AVX2_QUADS.set(BAND_AVX2_QUADS.get() + quads);
        BAND_SCALAR_PX.set(BAND_SCALAR_PX.get() + scalar_px);
        BAND_MAIN_LOOP_PX.set(BAND_MAIN_LOOP_PX.get() + main_loop_px);
    }

    pub(super) fn take_band_fill() -> (usize, usize, usize, usize) {
        (
            BAND_AVX2_FULL_QUADS.replace(0),
            BAND_AVX2_QUADS.replace(0),
            BAND_SCALAR_PX.replace(0),
            BAND_MAIN_LOOP_PX.replace(0),
        )
    }

    pub(super) fn without_band_avx2<T>(run: impl FnOnce() -> T) -> T {
        with_cell_true(&BAND_AVX2_HIDDEN, run)
    }

    pub(super) fn ran(width_kept: bool) {
        RAN.set(Some(width_kept));
    }

    pub(super) fn take() -> Option<bool> {
        RAN.take()
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn fma_hidden() -> bool {
        FMA_HIDDEN.get()
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn took_fma() {
        TOOK_FMA.set(true);
    }

    pub(super) fn take_fma() -> bool {
        TOOK_FMA.take()
    }

    pub(super) fn without_fma<T>(run: impl FnOnce() -> T) -> T {
        FMA_HIDDEN.set(true);
        let out = run();
        FMA_HIDDEN.set(false);
        out
    }

    pub(super) struct Window {
        before: Vec<f32>,
        slot: Range<usize>,
    }

    const UNWRITTEN: u32 = 0x7fc0_dead;

    pub(super) fn poison(rows: &mut [f32], slot: Range<usize>) -> Window {
        rows[slot.clone()].fill(f32::from_bits(UNWRITTEN));
        SLOTS.with_borrow_mut(|slots| slots.push((slot.clone(), rows.len())));
        Window {
            before: rows.to_vec(),
            slot,
        }
    }

    pub(super) fn slots() -> Vec<(Range<usize>, usize)> {
        SLOTS.take()
    }

    pub(super) fn check_fill(rows: &[f32], Window { before, slot }: Window) {
        if let Some(i) = rows[slot.clone()]
            .iter()
            .position(|v| v.to_bits() == UNWRITTEN)
        {
            panic!(
                "the fill left value {} of its rows unwritten",
                slot.start + i
            );
        }
        let outside = |i: &usize| !slot.contains(i);
        if let Some(i) = (0..rows.len())
            .filter(outside)
            .find(|&i| rows[i].to_bits() != before[i].to_bits())
        {
            panic!("the fill of {slot:?} wrote value {i} of the window");
        }
    }
}

#[cfg(test)]
mod tests {

    use image::Rgba;

    use super::*;
    use crate::test_support::{
        assert_same_bytes, create_test_image, gradient_rgb, hex, lcg_bytes, lcg_rgb_image,
    };

    #[test]
    fn a_grey_image_gives_its_rgb_conversion() {
        let levels = image::GrayImage::from_raw(16, 16, (0..=255).collect()).expect("image size");
        let levels = DynamicImage::ImageLuma8(levels);
        let (width, height, rgb) = rgb_bytes(&levels);
        assert_eq!((width, height), (16, 16));
        assert_same_bytes(&rgb, levels.to_rgb8().as_raw(), "every grey level");
        let long = image::GrayImage::from_raw(2, 2, vec![1, 2, 3, 4, 5, 6]).expect("image size");
        let long = DynamicImage::ImageLuma8(long);
        let (_, _, rgb) = rgb_bytes(&long);
        assert_same_bytes(
            &rgb,
            &[1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "a longer container",
        );
    }

    #[test]
    fn a_grey_image_resizes_to_its_rgb_conversions_bytes() {
        fn check(kind: &str, image: &DynamicImage, targets: [(u32, u32); 4]) {
            let (w, h) = image.dimensions();
            let (_, _, rgb) = rgb_bytes(image);
            let whole = targets
                .map(|(out_w, out_h)| resize_bilinear_torch_aa_rgb_bytes(&rgb, w, h, out_w, out_h));
            let entry = resize_bilinear_torch_aa_image(image, targets);
            for ((entry, whole), (out_w, out_h)) in entry.iter().zip(&whole).zip(targets) {
                assert_same_bytes(entry, whole, &format!("{kind} to {out_w}x{out_h}"));
            }
        }
        let (w, h) = (11, 7);
        let pixels = (w * h) as usize;
        let wide: Vec<u16> = lcg_bytes(3 * pixels, 11)
            .into_iter()
            .map(|byte| u16::from(byte) * 251 + 13)
            .collect();
        let images = [
            (
                "grey",
                DynamicImage::ImageLuma8(
                    image::GrayImage::from_raw(w, h, lcg_bytes(pixels, 3)).expect("image size"),
                ),
            ),
            (
                "grey with alpha",
                DynamicImage::ImageLumaA8(
                    image::GrayAlphaImage::from_raw(w, h, lcg_bytes(2 * pixels, 5))
                        .expect("image size"),
                ),
            ),
            (
                "rgba",
                DynamicImage::ImageRgba8(
                    image::RgbaImage::from_raw(w, h, lcg_bytes(4 * pixels, 7)).expect("image size"),
                ),
            ),
            (
                "16-bit rgb",
                DynamicImage::ImageRgb16(
                    image::ImageBuffer::from_raw(w, h, wide).expect("image size"),
                ),
            ),
        ];
        for (kind, image) in &images {
            check(kind, image, [(5, 3), (16, 10), (4, 9), (11, 3)]);
        }
        let (w, h) = (301, 43);
        let wide = image::GrayImage::from_raw(w, h, lcg_bytes((w * h) as usize, 9));
        check(
            "a wide grey",
            &DynamicImage::ImageLuma8(wide.expect("image size")),
            [(97, 13), (40, 43), (301, 9), (640, 90)],
        );
    }

    #[test]
    fn resize_bilinear_pil_matches_pillow() {
        let expected: [&[u8]; 3] = [
            &[
                147, 178, 85, 89, 108, 108, 140, 116, 110, 145, 127, 168, 73, 90, 118, 112, 156,
                106, 99, 155, 110, 146, 108, 147, 152, 124, 154, 152, 109, 72, 119, 186, 168, 126,
                176, 137, 184, 120, 135, 191, 113, 112, 138, 60, 92,
            ],
            &[
                114, 97, 140, 83, 45, 52, 145, 77, 149, 139, 153, 123, 193, 105, 130, 159, 194,
                120, 108, 90, 131, 87, 141, 209, 120, 203, 71, 60, 160, 173, 92, 161, 173, 53, 151,
                97, 210, 101, 115, 145, 128, 80, 177, 214, 88, 152, 210, 91,
            ],
            &[
                18, 29, 102, 102, 124, 91, 170, 199, 68, 113, 118, 24, 87, 160, 42, 63, 185, 100,
                13, 43, 219, 128, 108, 131, 254, 209, 13, 67, 71, 135, 133, 128, 115, 190, 183, 95,
                153, 167, 98, 118, 144, 102, 99, 115, 120, 125, 83, 181, 175, 126, 140, 219, 177,
                82, 101, 97, 165, 156, 123, 152, 199, 157, 144, 155, 189, 163, 117, 126, 139, 113,
                62, 117, 203, 97, 149, 189, 139, 150, 152, 172, 141, 85, 76, 174, 147, 97, 201,
                180, 121, 216, 69, 140, 175, 45, 115, 103, 72, 77, 62, 165, 45, 147, 118, 135, 157,
                47, 234, 147, 118, 30, 221, 119, 72, 199, 123, 122, 172, 140, 163, 153, 99, 121,
                153, 61, 59, 145, 84, 21, 98, 77, 119, 90, 63, 225, 95, 146, 50, 199, 103, 94, 180,
                80, 147, 162, 165, 190, 169, 131, 134, 187, 75, 69, 175, 71, 74, 64, 82, 140, 81,
                94, 203, 126, 168, 133, 111, 104, 157, 148, 58, 187, 191, 131, 214, 215, 128, 153,
                191, 110, 104, 140, 124, 188, 59, 127, 194, 134, 128, 178, 229, 194, 160, 83, 134,
                136, 149, 78, 133, 195, 90, 219, 116, 93, 148, 98, 98, 69, 115, 119, 125, 181, 134,
                176, 156, 143, 212, 114, 121, 165, 80, 135, 146, 126, 140, 130, 152, 109, 145, 70,
                107, 141, 78, 110, 126, 129, 98, 100, 214, 141, 136, 154, 186, 178, 73, 21, 158,
                88, 122, 166, 99, 208, 149, 99, 151, 53, 57, 141, 134, 96, 131, 211, 156, 74, 97,
                200, 147, 96, 142, 233, 122, 73,
            ],
        ];
        let sizes = [(12, 5, 5, 3, 11), (9, 4, 4, 4, 12), (6, 7, 9, 10, 13)];
        for ((w, h, out_w, out_h, seed), expected) in sizes.into_iter().zip(expected) {
            let out = resize_bilinear_pil(&lcg_rgb_image(w, h, seed), out_w, out_h);
            assert_same_bytes(
                out.as_rgb8().unwrap().as_raw(),
                expected,
                &format!("{w}x{h} -> {out_w}x{out_h}"),
            );
        }
    }

    /// Byte 127 with mean = std = 0.5 sits next to a bf16 rounding tie.
    #[test]
    fn to_tensor_and_normalize_is_bit_exact_with_hf() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(3, 2, Rgb([127, 128, 1])));
        let clip_mean = [0.48145466, 0.4578275, 0.40821073];
        let clip_std = [0.26862954, 0.26130258, 0.27577711];
        for (mean, std, golden) in [
            (
                [0.5; 3],
                [0.5; 3],
                [0xbb80_8081_u32, 0x3b80_8081, 0xbf7d_fdfe],
            ),
            (clip_mean, clip_std, [0x3d7c_e08c, 0x3e2c_f360, 0xbfbb_a5e2]),
        ] {
            let tensor = to_tensor_and_normalize(&image, &mean, &std);
            for (c, bits) in golden.into_iter().enumerate() {
                assert_eq!(
                    tensor[[c, 1, 2]].to_bits(),
                    bits,
                    "mean {mean:?}, channel {c}"
                );
            }
        }
    }

    #[test]
    fn to_tensor_then_normalize_takes_torchvisions_roundings() {
        let mean = [0.48145466, 0.4578275, 0.40821073];
        let std = [0.26862954, 0.26130258, 0.27577711];
        let bytes: Vec<u8> = (0..=255u8).flat_map(|byte| [byte; 3]).collect();
        let image = DynamicImage::ImageRgb8(RgbImage::from_raw(16, 16, bytes).unwrap());
        let stepwise = to_tensor_by_table(&image, &to_tensor_then_normalize_table(&mean, &std));
        let fused = to_tensor_and_normalize(&image, &mean, &std);
        let pinned: [(usize, [u32; 3]); 6] = [
            (0, [0xbfe5_68dc, 0xbfe0_44b8, 0xbfbd_77d8]),
            (1, [0xbfe3_8a7f, 0xbfde_58f1, 0xbfbb_a5e1]),
            (127, [0x3d7c_e092, 0x3e1d_9531, 0x3ea6_c5e6]),
            (128, [0x3d9c_5620, 0x3e2c_f36b, 0x3eae_0dc4]),
            (254, [0x3ff5_36e5, 0x4003_d502, 0x4008_6d66]),
            (255, [0x3ff7_1541, 0x4004_cae5, 0x4009_5660]),
        ];
        let mut fused_differs = 0;
        for channel in 0..3 {
            let (mean, std) = (mean[channel] as f32, std[channel] as f32);
            for byte in 0..256usize {
                let value = stepwise[[channel, byte / 16, byte % 16]];
                let expected = (byte as f32 / 255.0 - mean) / std;
                assert_eq!(
                    value.to_bits(),
                    expected.to_bits(),
                    "channel {channel} byte {byte}"
                );
                fused_differs += usize::from(fused[[channel, byte / 16, byte % 16]] != value);
            }
            for (byte, bits) in pinned {
                assert_eq!(
                    stepwise[[channel, byte / 16, byte % 16]].to_bits(),
                    bits[channel],
                    "channel {channel} byte {byte}"
                );
            }
        }
        assert!(fused_differs > 0);
    }

    #[test]
    fn resize_bicubic_torch_f32_matches_torch() {
        let cases: [(usize, usize, u32, [u32; 16]); 4] = [
            (
                8,
                8,
                1,
                [
                    0x3f2f_0300,
                    0x3f32_9000,
                    0xbed9_d600,
                    0x3fd1_8400,
                    0xbf0e_8700,
                    0xbe10_9800,
                    0x3df8_e800,
                    0xbfd1_0000,
                    0xbda5_3000,
                    0xbf9e_2a00,
                    0x3e37_4800,
                    0x3ed8_f000,
                    0xbeb4_2c00,
                    0x3f45_5a00,
                    0x3f30_7c00,
                    0xbf94_1800,
                ],
            ),
            (
                12,
                4,
                2,
                [
                    0xbfbe_0000,
                    0x3fda_0000,
                    0x3fb2_0000,
                    0x3ea8_0000,
                    0xbfca_0000,
                    0x3e98_0000,
                    0x3f7c_0000,
                    0xbff4_0000,
                    0x3f40_0000,
                    0x3ef8_0000,
                    0x3de0_0000,
                    0x3f4c_0000,
                    0xbfaa_0000,
                    0x3f80_0000,
                    0x3e40_0000,
                    0x3f64_0000,
                ],
            ),
            (
                16,
                8,
                3,
                [
                    0x3f11_5e00,
                    0x3ead_a800,
                    0x3e90_8c00,
                    0x3e0a_e400,
                    0xbf80_c600,
                    0xbf3b_6300,
                    0x3f2e_4400,
                    0x3ef5_fe00,
                    0xbf9d_2180,
                    0xbec5_0600,
                    0xbf07_ba00,
                    0xbf0f_8c00,
                    0xbde1_f800,
                    0xbe65_7800,
                    0x3ea5_8000,
                    0xbe0b_b000,
                ],
            ),
            (
                6,
                6,
                4,
                [
                    0xbf87_5316,
                    0x3f90_0138,
                    0xbf36_b784,
                    0xbe4a_5da0,
                    0x3ccb_5e00,
                    0xbf6f_bc5c,
                    0x3f86_a3d4,
                    0x3ebc_7cf8,
                    0xbd94_1360,
                    0xbfc7_2008,
                    0x3f95_db42,
                    0xbf19_857c,
                    0x3f96_e3d4,
                    0x3f21_5c64,
                    0x3faa_ebaa,
                    0xbc98_9e00,
                ],
            ),
        ];
        for (w, h, seed, expected) in cases {
            let values: Vec<f32> = lcg_bytes(w * h, seed)
                .into_iter()
                .map(|byte| f32::from(byte) / 64.0 - 2.0)
                .collect();
            let tensor = Array3::from_shape_vec((1, h, w), values).unwrap();
            let out = resize_bicubic_torch_f32(&tensor, 4, 4);
            assert_eq!(out.shape(), &[1, 4, 4]);
            let bits: Vec<u32> = out.iter().map(|value| value.to_bits()).collect();
            assert_eq!(bits, expected, "{w}x{h} seed {seed}");
        }
        let constant = Array3::from_elem((3, 8, 8), f32::from_bits(0xbfe5_68dc));
        assert!(resize_bicubic_torch_f32(&constant, 4, 4)
            .iter()
            .all(|value| value.to_bits() == 0xbfe5_68dc));
    }

    #[test]
    fn resize_bicubic_torch_f32_matches_torch_at_non_dyadic_ratios() {
        use sha2::{Digest, Sha256};
        let tensor = |w: usize, h: usize, seed: u32| {
            let values: Vec<f32> = lcg_bytes(w * h, seed)
                .into_iter()
                .map(|byte| f32::from(byte) / 64.0 - 2.0)
                .collect();
            Array3::from_shape_vec((1, h, w), values).unwrap()
        };
        let pinned = [
            (5, 5, 3, 3, 5),
            (10, 10, 3, 3, 14),
            (3, 5, 5, 3, 11),
            (7, 3, 3, 5, 9),
        ];
        let expected: [&[u32]; 4] = [
            &[
                0x3ea6_a17f,
                0xbe89_ecfc,
                0x3eb8_5391,
                0xbf69_ed02,
                0x3ffa_0000,
                0x3eca_f65c,
                0xbf35_d142,
                0x3fc5_4bd5,
                0xbe4b_6f7a,
            ],
            &[
                0xbee9_f3d0,
                0x3e05_b6d3,
                0xbfa5_e18c,
                0xbe09_2a82,
                0x3f3f_2900,
                0x3edf_651e,
                0x3fad_6848,
                0xbfa1_263f,
                0xbfc6_29ee,
            ],
            &[
                0x3dfd_c848,
                0x3f1b_a965,
                0x3f86_25ee,
                0x3eec_bde2,
                0xbde0_3cd8,
                0x3ffd_8d52,
                0x3fc3_72a8,
                0x3f18_0000,
                0xbf58_7ef9,
                0xbfe9_1270,
                0xbfb2_3815,
                0xbfe9_0b84,
                0xbfe2_097b,
                0x3ee5_6773,
                0x400f_8c08,
            ],
            &[
                0x3f81_8494,
                0x3f09_0e56,
                0x3fbe_2b7b,
                0x3e56_75f9,
                0x3e14_fe04,
                0x3ee2_b421,
                0xbf43_ed0f,
                0xbd40_0000,
                0xbf0f_a128,
                0xbf3b_81dc,
                0x3f85_893a,
                0x3ef9_193c,
                0xbefe_a62b,
                0x3ffc_a7f2,
                0x3fc7_240d,
            ],
        ];
        for ((w, h, out_w, out_h, seed), expected) in pinned.into_iter().zip(expected) {
            let out = resize_bicubic_torch_f32(&tensor(w, h, seed), out_h, out_w);
            let bits: Vec<u32> = out.iter().map(|value| value.to_bits()).collect();
            assert_eq!(bits, expected, "{w}x{h} -> {out_w}x{out_h} seed {seed}");
        }
        let digested = [
            (13, 13, 7, 7, 6),
            (9, 7, 7, 5, 10),
            (4, 4, 7, 7, 12),
            (448, 448, 336, 336, 8),
            (640, 640, 336, 336, 7),
            (1008, 1008, 336, 336, 13),
        ];
        let digests = [
            "36a2bd819c84946a5b479acba6af42ad0387c20a817599ae25c1588a6e7e18dd",
            "fef907498d1618ff67edfbaad3eb6838de577fab47f31e20940a901ac30a6cf5",
            "a1d36322c57c03b75c5089da73755c6ba237811cf6392ee9fbc5498bffff1f3c",
            "8a3eba7b7189cadb42453f76787cd7f77c9b310a4313239f78c3896dd54baf19",
            "7eafa75bda050c73f8cd85ef6cfb1e2eceef901b94b98de065ff5cace220e2c8",
            "a18747fb9c63193e811aa291531f8b9a408d3f461cc8bd72e73c9849b8f8a04c",
        ];
        for ((w, h, out_w, out_h, seed), digest) in digested.into_iter().zip(digests) {
            let out = resize_bicubic_torch_f32(&tensor(w, h, seed), out_h, out_w);
            let bytes: Vec<u8> = out
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes())
                .collect();
            let actual = hex(&Sha256::digest(&bytes));
            assert_eq!(actual, digest, "{w}x{h} -> {out_w}x{out_h} seed {seed}");
        }
    }

    fn cubic_value_by_value(tensor: &Array3<f32>, out_h: usize, out_w: usize) -> Array3<f32> {
        let (channels, h, w) = tensor.dim();
        let (x_axis, y_axis) = (torch_cubic_axis(w, out_w), torch_cubic_axis(h, out_h));
        Array3::from_shape_fn((channels, out_h, out_w), |(channel, oy, ox)| {
            let ((rows, row_weights), (columns, column_weights)) = (&y_axis[oy], &x_axis[ox]);
            let along_rows = rows.map(|y| {
                torch_cubic_dot(columns.map(|x| tensor[[channel, y, x]]), *column_weights)
            });
            torch_cubic_dot(along_rows, *row_weights)
        })
    }

    #[test]
    fn the_cubic_resize_writes_the_bits_of_the_value_by_value_nesting() {
        let mut cases: Vec<(usize, usize, usize, usize)> = (1..=11)
            .flat_map(|x_ratio| (1..=6).map(move |y_ratio| (x_ratio * 70, y_ratio * 64, 70, 64)))
            .collect();
        cases.extend([
            (16 * 70, 64, 70, 64),
            (16 * 20, 7 * 5, 20, 5),
            (2 * 1100, 2 * 8, 1100, 8),
            (4 * 1030, 4 * 4, 1030, 4),
            (5 * 1030, 3 * 5, 1030, 5),
            (1030, 8, 1030, 8),
            (2 * 1400, 6, 1400, 3),
            (672, 672, 336, 336),
            (1344, 1344, 336, 336),
            (1344, 672, 336, 336),
            (1008, 336, 336, 336),
            (336, 1344, 336, 336),
            (2016, 1680, 336, 336),
            (130, 390, 130, 130),
            (2 * 129, 4 * 3, 129, 3),
            (3 * 65, 3, 65, 1),
            (448, 448, 336, 336),
            (640, 336, 336, 336),
            (1000, 1344, 336, 336),
            (13, 7, 5, 3),
            (7, 5, 20, 13),
            (1, 1, 1, 1),
            (1, 1, 5, 4),
            (4, 4, 1, 1),
            (8, 2, 4, 1),
            (300, 2, 77, 9),
        ]);
        for (w, h, out_w, out_h) in cases {
            let values: Vec<f32> = lcg_bytes(3 * w * h, (w * 31 + h) as u32)
                .into_iter()
                .map(|byte| match byte {
                    0..=7 => -0.0,
                    8..=15 => 0.0,
                    byte => f32::from(byte) / 37.0 - 3.5,
                })
                .collect();
            let tensor = Array3::from_shape_vec((3, h, w), values).unwrap();
            let expected = cubic_value_by_value(&tensor, out_h, out_w);
            let (x_axis, y_axis) = (torch_cubic_axis(w, out_w), torch_cubic_axis(h, out_h));
            for (path, out) in [
                (
                    "dispatched",
                    resize_bicubic_torch_f32(&tensor, out_h, out_w),
                ),
                ("plain", torch_cubic_passes(&tensor, &x_axis, &y_axis)),
                (
                    "kept",
                    torch_cubic_kept(
                        tensor.as_slice().unwrap(),
                        tensor.dim(),
                        &x_axis,
                        &y_axis,
                        StridedTaps::of(&x_axis).as_ref(),
                    ),
                ),
            ] {
                assert_eq!(
                    out.dim(),
                    expected.dim(),
                    "{w}x{h} -> {out_w}x{out_h} {path}"
                );
                let differing = out
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    differing, None,
                    "{w}x{h} -> {out_w}x{out_h} {path}: the first value that differs"
                );
            }
        }
    }

    fn cubic_path_of(w: usize, h: usize, out_w: usize, out_h: usize) -> CubicPath {
        let (x_axis, y_axis) = (torch_cubic_axis(w, out_w), torch_cubic_axis(h, out_h));
        torch_cubic_runs!(&x_axis, &y_axis => x_run, y_run);
        torch_cubic_path(&x_axis, &y_axis, x_run.as_ref(), y_run.as_ref())
    }

    #[test]
    fn the_cubic_path_is_chosen_by_both_strides() {
        let canvas =
            |columns: usize, rows: usize| cubic_path_of(columns * 336, rows * 336, 336, 336);
        let kept = |stride| CubicPath::Kept { stride };
        for (columns, rows, path) in [
            (1, 1, kept(1)),
            (2, 2, kept(2)),
            (9, 1, kept(9)),
            (9, 2, kept(9)),
            (9, 3, CubicPath::Nested),
            (8, 3, kept(8)),
            (10, 1, kept(10)),
            (36, 1, kept(36)),
            (100, 1, kept(100)),
            (10, 2, CubicPath::Nested),
            (11, 3, CubicPath::Nested),
            (33, 3, CubicPath::Nested),
            (1, 100, kept(1)),
            (5, 4, kept(5)),
            (5, 7, kept(5)),
            (6, 4, CubicPath::Nested),
            (6, 3, kept(6)),
            (9, 4, CubicPath::Nested),
            (10, 4, CubicPath::Nested),
        ] {
            assert_eq!(canvas(columns, rows), path, "canvas {columns}x{rows}");
        }
        assert_eq!(cubic_path_of(1000, 1344, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(1344, 1000, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(448, 448, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(2 * 64, 2 * 64, 64, 64), kept(2));
        assert_eq!(cubic_path_of(2 * 64, 2 * 63, 64, 63), CubicPath::Nested);
        assert_eq!(cubic_path_of(2 * 4096, 2, 4096, 1), CubicPath::Nested);
        for (w, h, out_w, out_h) in [
            (4096, 1001, 2048, 4),
            (204_800, 1001, 2048, 4),
            (4096, 1002, 2048, 4),
            (4096, 999, 2048, 4),
            (2 * 1400, 6, 1400, 3),
            (2 * 4096, 4, 4096, 4),
            (2 * 4096, 4, 4096, 5),
            (2 * 4096, 3000, 4096, 1),
            (4, 2 * 4096, 1, 4096),
            (7, 2 * 4096, 2, 4096),
            (3, 65_536, 1, 65_536),
            (11, 2 * 8192, 5, 8192),
            (2 * 8192, 7, 8192, 2),
            (65_536, 3, 65_536, 1),
        ] {
            assert_eq!(
                cubic_path_of(w, h, out_w, out_h),
                CubicPath::Nested,
                "{w}x{h} -> {out_w}x{out_h}"
            );
        }
        assert_eq!(cubic_path_of(4096, 1000, 2048, 4), kept(2));
        assert_eq!(cubic_path_of(2 * 2048, 8, 2048, 2), kept(2));
        assert_eq!(cubic_path_of(3 * 1400, 9, 1400, 3), kept(3));
        assert_eq!(cubic_path_of(4 * 1024, 16, 1024, 4), kept(4));
        assert_eq!(cubic_path_of(6 * 1024, 16, 1024, 4), CubicPath::Nested);
        assert_eq!(cubic_path_of(8, 2 * 2048, 2, 2048), CubicPath::Nested);
        for (ws, hs) in [(1, 1), (2, 2), (3, 3), (5, 4), (16, 1)] {
            assert_eq!(
                cubic_path_of(23 * ws, 1024 * hs, 23, 1024),
                CubicPath::Nested,
                "23 columns at {ws}x{hs}"
            );
            assert_eq!(
                cubic_path_of(24 * ws, 1024 * hs, 24, 1024),
                kept(ws),
                "24 columns at {ws}x{hs}"
            );
        }
    }

    #[test]
    fn a_row_of_the_global_view_is_one_run_of_columns() {
        let whole: Vec<Range<usize>> = cubic_column_runs(336).collect();
        assert_eq!((whole.len(), whole.first()), (1, Some(&(0..336))));
        assert_eq!(
            cubic_column_runs(1100).collect::<Vec<_>>(),
            [0..512, 512..1024, 1024..1100]
        );
        assert_eq!(cubic_column_runs(0).count(), 0);
    }

    #[test]
    fn the_cubic_resize_of_a_tensor_not_in_standard_layout_holds_the_nesting() {
        for (w, h, out_w, out_h) in [(2 * 70, 2 * 64, 70, 64), (4 * 70, 4 * 64, 70, 64)] {
            assert_eq!(
                cubic_path_of(w, h, out_w, out_h),
                CubicPath::Kept { stride: w / out_w },
                "{w}x{h} -> {out_w}x{out_h} keeps in standard layout"
            );
            let values: Vec<f32> = lcg_bytes(3 * w * h, (w * 7 + h) as u32)
                .into_iter()
                .map(|byte| f32::from(byte) / 37.0 - 3.5)
                .collect();
            let tensor = Array3::from_shape_vec((3, w, h), values)
                .unwrap()
                .permuted_axes([0, 2, 1]);
            assert!(
                tensor.as_slice().is_none(),
                "the tensor is not in standard layout"
            );
            let expected = cubic_value_by_value(&tensor, out_h, out_w);
            let out = resize_bicubic_torch_f32(&tensor, out_h, out_w);
            let differing = out
                .iter()
                .zip(expected.iter())
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                differing, None,
                "{w}x{h} -> {out_w}x{out_h}: the first value that differs"
            );
        }
    }

    #[test]
    fn the_bounded_strided_scan_agrees_with_the_whole_scan() {
        type Axis = Vec<([usize; 4], [f32; 4])>;
        let off = |first: usize| {
            (
                [first, first, first + 1, first + 2],
                [0.5, 0.25, 0.125, 0.125],
            )
        };
        let mut axes: Vec<Axis> = Vec::new();
        for stride in 1..=12 {
            for head in 0..=4 {
                for tail in 0..=4 {
                    for len in 0..=12 {
                        let mut axis: Axis = (0..head).map(off).collect();
                        let base = head;
                        axis.extend((0..len).map(|k| {
                            let first = base + k * stride;
                            ([first, first + 1, first + 2, first + 3], [0.25; 4])
                        }));
                        axis.extend((0..tail).map(|k| off(base + len * stride + k)));
                        axes.push(axis.clone());
                        if len > 3 {
                            for (k, entry) in axis[head + 3..head + len].iter_mut().enumerate() {
                                entry.0 = entry.0.map(|tap| tap + k + 1);
                            }
                            axes.push(axis);
                        }
                    }
                }
            }
        }
        for out in 0..=6 {
            for input in 1..=40 {
                axes.push(torch_cubic_axis(input, out));
            }
        }
        for (input, out) in [
            (4096, 1001),
            (8192, 3000),
            (1001, 4),
            (7, 2),
            (999, 333),
            (5000, 4096),
        ] {
            axes.push(torch_cubic_axis(input, out));
        }
        for axis in &axes {
            let (whole, leading) = (StridedTaps::of(axis), StridedTaps::leading(axis));
            let accepted = cubic_whole_stride(axis, whole.as_ref());
            assert_eq!(
                cubic_whole_stride(axis, leading.as_ref()),
                accepted,
                "{axis:?}"
            );
            if accepted.is_some() {
                assert_eq!(leading, whole, "{axis:?}");
            }
        }
    }

    #[test]
    fn the_strided_run_of_a_whole_ratio_is_its_interior() {
        let at_two = torch_cubic_axis(672, 336);
        let run = StridedTaps::of(&at_two).expect("a run");
        assert_eq!(
            (run.entries.clone(), run.first_tap, run.stride),
            (1..335, 1, 2)
        );
        assert_eq!(run.weights.map(f32::to_bits), at_two[1].1.map(f32::to_bits));
        let run = StridedTaps::of(&torch_cubic_axis(1344, 336)).expect("a run");
        assert_eq!(
            (run.entries.clone(), run.first_tap, run.stride),
            (0..336, 0, 4)
        );
        assert_eq!(StridedTaps::of(&torch_cubic_axis(1, 5)), None);
        let weights = [0.25; 4];
        let axis: Vec<([usize; 4], [f32; 4])> = [0, 2, 4, 7, 10, 13, 16]
            .into_iter()
            .map(|first| ([first, first + 1, first + 2, first + 3], weights))
            .collect();
        let run = StridedTaps::of(&axis).expect("a run");
        assert_eq!(
            (run.entries.clone(), run.first_tap, run.stride),
            (2..7, 4, 3)
        );
    }

    #[test]
    fn torch_cubic_stride2_avx2_pins_dispatch_tails_and_degenerate_inputs() {
        let make_tensor = |channels: usize, h: usize, w: usize, seed: u32| {
            let values: Vec<f32> = lcg_bytes(channels * h * w, seed)
                .into_iter()
                .enumerate()
                .map(|(i, byte)| match byte {
                    0..=5 => -0.0,
                    6..=11 => 0.0,
                    12..=15 => f32::from_bits(1 + (i as u32 & 7)),
                    byte => f32::from(byte) / 37.0 - 3.5,
                })
                .collect();
            Array3::from_shape_vec((channels, h, w), values).unwrap()
        };

        let mut stride2_cases: Vec<(usize, usize, usize, usize)> = (24..=40)
            .map(|out_w| {
                let out_h = CUBIC_KEPT_MIN_VALUES.div_ceil(out_w);
                (2 * out_w, 2 * out_h, out_w, out_h)
            })
            .collect();
        stride2_cases.extend([
            (670, 670, 335, 335),
            (672, 672, 336, 336),
            (674, 674, 337, 337),
            (1022, 18, 511, 9),
            (1024, 16, 512, 8),
            (1026, 16, 513, 8),
            (2050, 8, 1025, 4),
            (672, 336, 336, 336),
            (672, 1008, 336, 336),
            (672, 1344, 336, 336),
            (672, 1680, 336, 336),
        ]);
        for (idx, (w, h, out_w, out_h)) in stride2_cases.into_iter().enumerate() {
            let tensor = make_tensor(3, h, w, 100 + idx as u32);
            let expected = cubic_value_by_value(&tensor, out_h, out_w);
            #[cfg(target_arch = "x86_64")]
            let _ = cubic_avx2::take_took();
            let actual = resize_bicubic_torch_f32(&tensor, out_h, out_w);
            #[cfg(target_arch = "x86_64")]
            {
                let expect_avx2 = !cfg!(all(target_feature = "avx2", target_feature = "fma"))
                    && std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma");
                assert_eq!(
                    cubic_avx2::take_took(),
                    expect_avx2,
                    "{w}x{h} -> {out_w}x{out_h}: expected avx2_fma={expect_avx2}"
                );
                let fallback =
                    cubic_avx2::with_hidden(|| resize_bicubic_torch_f32(&tensor, out_h, out_w));
                assert!(!cubic_avx2::take_took(), "hidden road must not take avx2");
                let (x_axis, y_axis) = (torch_cubic_axis(w, out_w), torch_cubic_axis(h, out_h));
                let plain = torch_cubic_passes(&tensor, &x_axis, &y_axis);
                assert_eq!(
                    actual
                        .iter()
                        .zip(fallback.iter())
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "{w}x{h} -> {out_w}x{out_h}: avx2 differs from fallback"
                );
                assert_eq!(
                    actual
                        .iter()
                        .zip(plain.iter())
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "{w}x{h} -> {out_w}x{out_h}: avx2 differs from plain"
                );
            }
            assert_eq!(
                actual
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a.to_bits() != b.to_bits()),
                None,
                "{w}x{h} -> {out_w}x{out_h}: differs from value-by-value"
            );
        }

        for (w, h, out_w, out_h) in [
            (46, 360, 23, 180),    // out_w < CUBIC_KEPT_MIN_COLUMNS (24)
            (130, 126, 65, 63),    // 65 * 63 = 4095 < CUBIC_KEPT_MIN_VALUES (4096)
            (671, 672, 336, 336),  // w != 2 * out_w
            (673, 672, 336, 336),  // w != 2 * out_w
            (336, 336, 336, 336),  // stride 1
            (1008, 672, 336, 336), // stride 3
            (1344, 672, 336, 336), // stride 4
            (672, 500, 336, 336),  // non-whole height ratio
        ] {
            let tensor = make_tensor(3, h, w, (w + h) as u32);
            #[cfg(target_arch = "x86_64")]
            let _ = cubic_avx2::take_took();
            let actual = resize_bicubic_torch_f32(&tensor, out_h, out_w);
            #[cfg(target_arch = "x86_64")]
            assert!(
                !cubic_avx2::take_took(),
                "{w}x{h} -> {out_w}x{out_h} must stay on base path"
            );
            let expected = cubic_value_by_value(&tensor, out_h, out_w);
            assert_eq!(
                actual
                    .iter()
                    .zip(expected.iter())
                    .position(|(a, b)| a.to_bits() != b.to_bits()),
                None,
                "{w}x{h} -> {out_w}x{out_h}"
            );
        }

        let mut owned_nc = make_tensor(3, 672, 672, 777);
        owned_nc.swap_axes(1, 2);
        assert!(owned_nc.as_slice().is_none());
        #[cfg(target_arch = "x86_64")]
        let _ = cubic_avx2::take_took();
        let nc_out = resize_bicubic_torch_f32(&owned_nc, 336, 336);
        #[cfg(target_arch = "x86_64")]
        assert!(!cubic_avx2::take_took());
        let nc_contig = owned_nc.as_standard_layout().into_owned();
        let nc_exp = resize_bicubic_torch_f32(&nc_contig, 336, 336);
        assert_eq!(
            nc_out
                .iter()
                .zip(nc_exp.iter())
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None
        );

        for (c, h, w, out_h, out_w) in [
            (3, 0, 672, 336, 336),
            (3, 672, 0, 336, 336),
            (3, 0, 0, 336, 336),
            (3, 672, 672, 0, 336),
            (3, 672, 672, 336, 0),
            (0, 672, 672, 336, 336),
        ] {
            let zero = Array3::<f32>::zeros((c, h, w));
            let out = resize_bicubic_torch_f32(&zero, out_h, out_w);
            assert_eq!(out.dim(), (c, out_h, out_w));
            assert!(out.iter().all(|&v| v.to_bits() == 0));
        }

        let src = make_tensor(3, 672, 672, 999);
        let expected = cubic_value_by_value(&src, 336, 336);
        let out_floats = 3 * 336 * 336;
        let mut dirty = scratch::take_f32(out_floats);
        dirty.fill(f32::from_bits(0xA5A5_A5A5));
        let planted_ptr = dirty.as_ptr();
        scratch::give_f32(dirty);
        let actual = resize_bicubic_torch_f32(&src, 336, 336);
        assert_eq!(
            actual.as_ptr(),
            planted_ptr,
            "must reuse planted dirty scratch"
        );
        assert_eq!(
            actual
                .iter()
                .zip(expected.iter())
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None,
            "dirty scratch reuse left stale values"
        );
    }

    #[test]
    fn catmull_rom_rgb_matches_image_resize() {
        for (width, height, out_w, out_h) in [
            (1, 17, 1, 7),
            (17, 1, 7, 1),
            (19, 13, 7, 5),
            (97, 53, 28, 14),
            (101, 77, 100, 76),
            (64, 64, 64, 64),
            (2240, 280, 2016, 252),
            (3840, 2160, 2016, 1134),
        ] {
            let mut seed = 17u32;
            let input = RgbImage::from_fn(width, height, |_, _| {
                Rgb(std::array::from_fn(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                }))
            });
            let expected = image::imageops::resize(&input, out_w, out_h, FilterType::CatmullRom);
            let actual = resize_catmull_rom_rgb(&input, out_w, out_h);
            assert_eq!(
                actual.as_raw(),
                expected.as_raw(),
                "{width}x{height} -> {out_w}x{out_h}"
            );
            assert_eq!(actual.color_space(), expected.color_space());
        }
    }

    #[test]
    fn pad_to_size_pil_centres_on_one_axis_only() {
        // 472.5 rounds half to even, so the contain fit is 630x472 with a 2-row band on top.
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 48, Rgb([10, 200, 30])));
        let out = pad_to_size_pil(&img, 630, 476, Rgb([127, 127, 127]))
            .unwrap()
            .to_rgb8();
        assert_eq!(out.dimensions(), (630, 476));
        assert_eq!(out.get_pixel(0, 0).0, [127, 127, 127]);
        assert_eq!(out.get_pixel(0, 475).0, [127, 127, 127]);
        assert_eq!(out.get_pixel(315, 238).0, [10, 200, 30]);
        let same = pad_to_size_pil(&img, 128, 96, Rgb([0, 0, 0]))
            .unwrap()
            .to_rgb8();
        assert_eq!(same.dimensions(), (128, 96));
        assert_eq!(same.get_pixel(0, 0).0, [10, 200, 30]);
    }

    #[test]
    fn pad_to_size_pil_rounds_the_contained_edge_like_python() {
        // 41/56*644 = 471.49999999999994, which Python's round() takes to 471 (an epsilon tie test
        // would say 472).
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(41, 56, Rgb([200, 10, 30])));
        let out = pad_to_size_pil(&img, 476, 644, Rgb([127, 127, 127]))
            .unwrap()
            .to_rgb8();
        assert_eq!(out.dimensions(), (476, 644));
        assert_eq!(out.get_pixel(1, 300).0, [127, 127, 127]);
        assert_eq!(out.get_pixel(2, 300).0, [200, 10, 30]);
        assert_eq!(out.get_pixel(472, 300).0, [200, 10, 30]);
        assert_eq!(out.get_pixel(473, 300).0, [127, 127, 127]);
    }

    #[test]
    fn pad_to_size_pil_rejects_a_zero_contained_dimension() {
        let tall = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 50_000, Rgb([0, 0, 0])));
        assert!(matches!(
            pad_to_size_pil(&tall, 42, 21_462, Rgb([127, 127, 127])),
            Err(TransformError::ShapeError(_))
        ));
        let wide = DynamicImage::ImageRgb8(RgbImage::from_pixel(100_000, 1, Rgb([0, 0, 0])));
        assert!(matches!(
            pad_to_size_pil(&wide, 42_882, 42, Rgb([127, 127, 127])),
            Err(TransformError::ShapeError(_))
        ));
    }

    #[test]
    fn resize_bicubic_torch_aa_rgb_matches_dynamic_path() {
        let (src_w, src_h) = (37u32, 23u32);
        let (out_w, out_h) = (16u32, 28u32);
        let mut img = RgbImage::new(src_w, src_h);
        for y in 0..src_h {
            for x in 0..src_w {
                img.put_pixel(
                    x,
                    y,
                    Rgb([
                        ((x * 7) ^ (y * 13)) as u8,
                        (x * 3 + y * 5) as u8,
                        (x + y * y) as u8,
                    ]),
                );
            }
        }
        let via_dynamic =
            resize_bicubic_torch_aa(&DynamicImage::ImageRgb8(img.clone()), out_w, out_h);
        let via_bytes =
            resize_bicubic_torch_aa_rgb(img.as_raw(), src_w, src_h, out_w, out_h).unwrap();
        assert_eq!(
            via_dynamic.to_rgb8().into_raw(),
            via_bytes.into_raw(),
            "raw-RGB torch bicubic must equal DynamicImage torch bicubic byte-for-byte"
        );
    }

    const QUANTIZATIONS: [KernelQuantization; 2] =
        [KernelQuantization::Pillow, KernelQuantization::TorchUint8];

    const BOUND_SWEEP_KERNELS: [(PilResizeFilter, KernelQuantization); 3] = [
        (PilResizeFilter::Bicubic, KernelQuantization::Pillow),
        (PilResizeFilter::Lanczos, KernelQuantization::Pillow),
        (PilResizeFilter::Bilinear, KernelQuantization::TorchUint8),
    ];

    const PIL_PASS_CASES: [(usize, usize, usize, usize); 19] = [
        (37, 23, 64, 32),
        (259, 194, 256, 192),
        (640, 480, 320, 224),
        (100, 20, 32, 32),
        (20, 100, 32, 32),
        (113, 97, 112, 96),
        (7, 5, 33, 17),
        (33, 17, 7, 5),
        (31, 23, 31, 17),
        (31, 23, 19, 23),
        (1, 1, 5, 3),
        (5, 3, 1, 1),
        (1296, 972, 1036, 777),
        (64, 5, 8, 5),
        (64, 5, 9, 5),
        (64, 5, 7, 5),
        (5, 3, 40, 3),
        (300, 4, 97, 4),
        (2000, 3, 13, 3),
    ];

    fn gradient_rgba(w: usize, h: usize, seed: usize) -> Vec<u8> {
        gradient_rgb(w, h, seed)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, &[r, g, b])| [r, g, b, ((seed + i * 37) % 256) as u8])
            .collect()
    }

    fn gradient_grey(w: usize, h: usize, seed: usize) -> Vec<u8> {
        gradient_rgb(w, h, seed)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[level, _, _]| level)
            .collect()
    }

    #[test]
    fn pil_passes_equal_the_per_sample_i64_reference() {
        fn check<const C: usize>(
            data: &[u8],
            (in_w, in_h, out_w, out_h): (usize, usize, usize, usize),
            filter: PilResizeFilter,
            quantization: KernelQuantization,
            what: &str,
        ) {
            let actual = resize_pil_bytes::<C>(
                data,
                in_w as u32,
                in_h as u32,
                out_w as u32,
                out_h as u32,
                filter,
                quantization,
            );
            let expected = per_sample_reference_channels::<C>(
                data,
                in_w,
                in_h,
                out_w,
                out_h,
                filter,
                quantization,
            );
            assert_same_bytes(&actual, &expected, &format!("{C} channels, {what}"));
        }
        for quantization in QUANTIZATIONS {
            for (f, filter) in [
                PilResizeFilter::Bicubic,
                PilResizeFilter::Lanczos,
                PilResizeFilter::Bilinear,
            ]
            .into_iter()
            .enumerate()
            {
                for (seed, &case) in PIL_PASS_CASES.iter().enumerate() {
                    let (in_w, in_h, out_w, out_h) = case;
                    let seed = seed * 13 + f * 101;
                    let what = format!(
                        "{quantization:?} taps, filter {f}: {in_w}x{in_h} -> {out_w}x{out_h}"
                    );
                    check::<3>(
                        &gradient_rgb(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<4>(
                        &gradient_rgba(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<1>(
                        &gradient_grey(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                }
            }
        }
    }

    #[test]
    fn pillow_split_tap_width_pass_equals_the_i64_reference_across_every_road() {
        fn check_all<const C: usize>(
            (in_w, in_h, out_w, out_h): (usize, usize, usize, usize),
            filter: PilResizeFilter,
            seed: usize,
        ) {
            let data = gradient_of::<C>(in_w, in_h, seed);
            let actual = resize_pil_bytes::<C>(
                &data,
                in_w as u32,
                in_h as u32,
                out_w as u32,
                out_h as u32,
                filter,
                KernelQuantization::Pillow,
            );
            let expected = per_sample_reference_channels::<C>(
                &data,
                in_w,
                in_h,
                out_w,
                out_h,
                filter,
                KernelQuantization::Pillow,
            );
            assert_same_bytes(
                &actual,
                &expected,
                &format!("C={C} {filter:?} {in_w}x{in_h}->{out_w}x{out_h}"),
            );
        }

        for out_w in [1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 29, 30, 31, 32, 33] {
            for (in_h, out_h) in [(1, 1), (2, 2), (3, 3), (5, 3)] {
                for filter in [
                    PilResizeFilter::Bilinear,
                    PilResizeFilter::Bicubic,
                    PilResizeFilter::Lanczos,
                ] {
                    check_all::<3>((100, in_h, out_w, out_h), filter, out_w * 7 + in_h);
                }
                check_all::<4>((100, in_h, out_w, out_h), PilResizeFilter::Bicubic, out_w);
                check_all::<1>((100, in_h, out_w, out_h), PilResizeFilter::Bicubic, out_w);
            }
        }

        let group_cases = [
            (1, 3, 7, 3),
            (37, 3, 61, 3),
            (160, 3, 101, 3),
            (250, 3, 101, 3),
            (350, 3, 101, 3),
            (450, 3, 101, 3),
            (550, 3, 101, 3),
            (650, 3, 101, 3),
            (750, 3, 103, 3),
            (1150, 3, 101, 3),
            (1750, 3, 101, 3),
            (2350, 3, 101, 3),
            (3950, 3, 101, 3),
            (4000, 3, 336, 3),
            (300, 3, 9, 3),
            (300, 1, 9, 1),
            (257, 7, 131, 5),
        ];
        for (i, case) in group_cases.into_iter().enumerate() {
            for filter in [
                PilResizeFilter::Bilinear,
                PilResizeFilter::Bicubic,
                PilResizeFilter::Lanczos,
            ] {
                check_all::<3>(case, filter, i * 19 + 5);
            }
            check_all::<4>(case, PilResizeFilter::Bicubic, i * 23 + 7);
            check_all::<1>(case, PilResizeFilter::Bicubic, i * 29 + 11);
        }

        #[cfg(target_arch = "x86_64")]
        {
            fn check_avx2_rows<const C: usize>(
                in_w: usize,
                rows: usize,
                out_w: usize,
                filter: PilResizeFilter,
                seed: usize,
            ) -> usize {
                let kernel = FixedKernel::new(in_w, out_w, filter, KernelQuantization::Pillow);
                let split = SplitTaps::of_width::<C>(&kernel);
                assert!(
                    !split.whole,
                    "C={C} {filter:?} {in_w}->{out_w} uses split taps"
                );
                let groups = split.pairs / 2;
                if C == 1 {
                    assert!(split.fours.is_empty(), "C=1 split taps leave fours empty");
                } else {
                    assert!(split.hi.is_empty(), "C={C} split taps interleave in lo");
                    if groups > SPLIT_FOURS_MAX_GROUPS {
                        assert!(
                            split.fours.is_empty() && split.fours.capacity() == 0,
                            "C={C} {filter:?} {in_w}->{out_w} ({groups} groups) skips fours"
                        );
                    } else if !four_starts::<C>(&kernel.bounds).is_empty() {
                        assert_eq!(
                            split.fours.len(),
                            out_w / 4,
                            "C={C} {filter:?} {in_w}->{out_w} ({groups} groups) builds fours"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let data = gradient_of::<C>(in_w, rows, seed);
                    let mut portable = vec![0_u8; rows * out_w * C];
                    WidthPass::Portable.rows::<C>(
                        &data,
                        &kernel,
                        in_w,
                        out_w,
                        0,
                        &mut portable,
                        &mut BandScratch::default(),
                    );
                    let mut vector = vec![0_u8; rows * out_w * C];
                    let pass = WidthPass::Avx2(split);
                    if C != 1 && groups > SPLIT_FOURS_MAX_GROUPS {
                        let expected_bytes = match &pass {
                            WidthPass::Avx2(s) => capacity_bytes(&s.lo),
                            _ => 0,
                        };
                        assert_eq!(
                            pass.heap_bytes(),
                            expected_bytes,
                            "C={C} {filter:?} {in_w}->{out_w}: no FourStarts bytes kept"
                        );
                    }
                    pass.rows::<C>(
                        &data,
                        &kernel,
                        in_w,
                        out_w,
                        0,
                        &mut vector,
                        &mut BandScratch::default(),
                    );
                    assert_same_bytes(
                        &vector,
                        &portable,
                        &format!("forced AVX2 C={C} {filter:?} {in_w}x{rows}->{out_w} ({groups}g)"),
                    );
                }
                groups
            }

            let mut seen_groups = Vec::new();
            for (i, (in_w, rows, out_w, _)) in group_cases.into_iter().enumerate() {
                for filter in [
                    PilResizeFilter::Bilinear,
                    PilResizeFilter::Bicubic,
                    PilResizeFilter::Lanczos,
                ] {
                    let g = check_avx2_rows::<3>(in_w, rows, out_w, filter, i * 31 + 3);
                    if filter == PilResizeFilter::Bicubic {
                        seen_groups.push(g);
                    }
                    check_avx2_rows::<4>(in_w, rows, out_w, filter, i * 37 + 5);
                    check_avx2_rows::<1>(in_w, rows, out_w, filter, i * 41 + 7);
                }
            }
            for out_w in [1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 29, 30, 31, 32, 33] {
                for rows in [1, 2, 3] {
                    check_avx2_rows::<3>(100, rows, out_w, PilResizeFilter::Bicubic, out_w + rows);
                    check_avx2_rows::<4>(100, rows, out_w, PilResizeFilter::Bicubic, out_w + rows);
                }
            }
            for g in [1, 2, 3, 4, 5, 6, 7, 8, 12, 18, 24, 40] {
                assert!(
                    seen_groups.contains(&g),
                    "group count {g} missing from {seen_groups:?}"
                );
            }
        }
    }

    #[test]
    fn whole_tap_width_pass_equals_the_i64_reference_across_every_road() {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            fn reference_width_i64<const C: usize>(
                src: &[u8],
                in_w: usize,
                rows: usize,
                out_w: usize,
                kernel: &FixedKernel,
            ) -> Vec<u8> {
                let half = i64::from(kernel.half());
                let shift = kernel.precision;
                let mut out = vec![0_u8; rows * out_w * C];
                for y in 0..rows {
                    let srow = &src[y * in_w * C..(y + 1) * in_w * C];
                    let drow = &mut out[y * out_w * C..(y + 1) * out_w * C];
                    for x in 0..out_w {
                        let (x0, n) = kernel.bounds[x];
                        let taps = &kernel.taps[x];
                        for ch in 0..C {
                            let mut sum = half;
                            for (k, &tap) in taps.iter().take(n).enumerate() {
                                sum += i64::from(srow[(x0 + k) * C + ch]) * i64::from(tap);
                            }
                            drow[x * C + ch] = (sum >> shift).clamp(0, 255) as u8;
                        }
                    }
                }
                out
            }

            let check_whole = |in_w: usize,
                               rows: usize,
                               out_w: usize,
                               filter: PilResizeFilter,
                               quant: KernelQuantization,
                               seed: usize|
             -> usize {
                let kernel = FixedKernel::new(in_w, out_w, filter, quant);
                let split3 = SplitTaps::of_width::<3>(&kernel);
                assert!(
                    split3.whole,
                    "{filter:?} {quant:?} {in_w}->{out_w} not whole"
                );
                let groups = split3.pairs / 2;

                let run = |c: usize| {
                    let src: Vec<u8> = (0..rows * in_w * c)
                        .map(|i| {
                            ((i.wrapping_mul(37).wrapping_add(seed * 13 + c)) ^ (i >> 3)) as u8
                        })
                        .collect();
                    let mut got = vec![0xA5_u8; rows * out_w * c];
                    let mut scratch = BandScratch::default();
                    let expected = match c {
                        1 => {
                            let s1 = SplitTaps::of_width::<1>(&kernel);
                            if s1.pairs / 8 > 4 {
                                assert!(
                                    s1.fours.is_empty() && s1.fours.capacity() == 0,
                                    "C=1 {filter:?} {in_w}->{out_w} ({} sixteens) skips fours",
                                    s1.pairs / 8
                                );
                            } else if !four_starts::<1>(&kernel.bounds).is_empty() {
                                assert_eq!(
                                    s1.fours.len(),
                                    out_w / 4,
                                    "C=1 {filter:?} {in_w}->{out_w} ({} sixteens) builds fours",
                                    s1.pairs / 8
                                );
                            }
                            let expected_bytes = capacity_bytes(&s1.lo);
                            let skip_fours = s1.pairs / 8 > 4;
                            let pass = WidthPass::Avx2(s1);
                            if skip_fours {
                                assert_eq!(
                                    pass.heap_bytes(),
                                    expected_bytes,
                                    "C=1 {filter:?} {in_w}->{out_w}: no FourStarts bytes kept"
                                );
                            }
                            pass.rows::<1>(&src, &kernel, in_w, out_w, 0, &mut got, &mut scratch);
                            reference_width_i64::<1>(&src, in_w, rows, out_w, &kernel)
                        }
                        3 => {
                            let s3 = SplitTaps::of_width::<3>(&kernel);
                            if groups > SPLIT_FOURS_MAX_GROUPS {
                                assert!(
                                    s3.fours.is_empty() && s3.fours.capacity() == 0,
                                    "C=3 {filter:?} {in_w}->{out_w} ({groups} groups) skips fours"
                                );
                            } else if !four_starts::<3>(&kernel.bounds).is_empty() {
                                assert_eq!(
                                    s3.fours.len(),
                                    out_w / 4,
                                    "C=3 {filter:?} {in_w}->{out_w} ({groups} groups) builds fours"
                                );
                            }
                            let expected_bytes = capacity_bytes(&s3.lo) + capacity_bytes(&s3.wide);
                            let pass = WidthPass::Avx2(s3);
                            if groups > SPLIT_FOURS_MAX_GROUPS {
                                assert_eq!(
                                    pass.heap_bytes(),
                                    expected_bytes,
                                    "C=3 {filter:?} {in_w}->{out_w}: no FourStarts bytes kept"
                                );
                            }
                            pass.rows::<3>(&src, &kernel, in_w, out_w, 0, &mut got, &mut scratch);
                            reference_width_i64::<3>(&src, in_w, rows, out_w, &kernel)
                        }
                        _ => {
                            let s4 = SplitTaps::of_width::<4>(&kernel);
                            if groups > SPLIT_FOURS_MAX_GROUPS {
                                assert!(
                                    s4.fours.is_empty() && s4.fours.capacity() == 0,
                                    "C=4 {filter:?} {in_w}->{out_w} ({groups} groups) skips fours"
                                );
                            } else if !four_starts::<4>(&kernel.bounds).is_empty() {
                                assert_eq!(
                                    s4.fours.len(),
                                    out_w / 4,
                                    "C=4 {filter:?} {in_w}->{out_w} ({groups} groups) builds fours"
                                );
                            }
                            let expected_bytes = capacity_bytes(&s4.lo) + capacity_bytes(&s4.wide);
                            let pass = WidthPass::Avx2(s4);
                            if groups > SPLIT_FOURS_MAX_GROUPS {
                                assert_eq!(
                                    pass.heap_bytes(),
                                    expected_bytes,
                                    "C=4 {filter:?} {in_w}->{out_w}: no FourStarts bytes kept"
                                );
                            }
                            pass.rows::<4>(&src, &kernel, in_w, out_w, 0, &mut got, &mut scratch);
                            reference_width_i64::<4>(&src, in_w, rows, out_w, &kernel)
                        }
                    };
                    assert_eq!(
                        got, expected,
                        "whole-tap mismatch C={c} {filter:?} {quant:?} {in_w}x{rows}->{out_w}x{rows} (groups={groups})"
                    );
                };
                run(3);
                run(4);
                run(1);
                groups
            };

            let mut seen_groups = Vec::new();
            let group_cases: &[(usize, usize, usize)] = &[
                (37, 3, 61),
                (150, 3, 101),
                (250, 3, 101),
                (350, 3, 101),
                (450, 3, 101),
                (550, 3, 101),
                (650, 3, 101),  // G=7 (rem 3)
                (750, 3, 103),  // G=8 (rem 0)
                (850, 3, 101),  // G=9 (rem 1)
                (950, 3, 101),  // G=10 (rem 2)
                (1150, 3, 101), // G=12 (rem 0)
                (1250, 3, 101), // G=13 (rem 1)
                (1750, 3, 101), // G=18 (rem 2)
                (2350, 3, 101), // G=24 (rem 0)
                (2450, 3, 101), // G=25 (rem 1)
                (3950, 3, 101), // G=40 (rem 0)
                (650, 1, 101),  // 1-row odd path (pair_sums_one_long)
                (650, 2, 101),  // 2-row path (pair_sums_two_long)
                (850, 11, 101), // many rows
                (1200, 1, 1),   // out_w=1, 1 row (h_whole_outputs_long)
                (1200, 2, 1),   // out_w=1, 2 rows (h_whole_outputs_long)
                (1200, 3, 2),   // out_w=2, 3 rows
                (1200, 3, 3),   // out_w=3, 3 rows
                (1200, 3, 5),   // narrow out_w=5 across safe/tail splits
            ];
            for filter in [
                PilResizeFilter::Bicubic,
                PilResizeFilter::Bilinear,
                PilResizeFilter::Lanczos,
            ] {
                for (i, &(in_w, rows, out_w)) in group_cases.iter().enumerate() {
                    let g = check_whole(
                        in_w,
                        rows,
                        out_w,
                        filter,
                        KernelQuantization::TorchUint8,
                        i * 17 + 1,
                    );
                    if filter == PilResizeFilter::Bicubic {
                        seen_groups.push(g);
                    }
                }
            }
            let narrow_long_bicubic: &[(usize, usize, usize, usize)] = &[
                (28, 1, 1, 7),
                (28, 2, 1, 7),
                (32, 1, 1, 8),
                (32, 2, 1, 8),
                (36, 1, 1, 9),
                (36, 2, 1, 9),
                (28, 1, 2, 7),
                (28, 2, 2, 7),
                (32, 1, 2, 8),
                (32, 2, 2, 8),
                (36, 1, 2, 9),
                (36, 2, 2, 9),
                (28, 1, 3, 7),
                (28, 2, 3, 7),
                (32, 1, 3, 8),
                (32, 2, 3, 8),
                (36, 1, 3, 9),
                (36, 2, 3, 9),
                (32, 1, 4, 7),
                (32, 2, 4, 7),
                (36, 1, 4, 8),
                (36, 2, 4, 8),
                (40, 1, 4, 9),
                (40, 2, 4, 9),
            ];
            for (i, &(in_w, rows, out_w, expected_g)) in narrow_long_bicubic.iter().enumerate() {
                let g_bic = check_whole(
                    in_w,
                    rows,
                    out_w,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                    i * 23 + 5,
                );
                assert!(
                    g_bic > SPLIT_FOURS_MAX_GROUPS,
                    "narrow bicubic {in_w}x{rows}->{out_w} stayed on short path (G={g_bic})"
                );
                assert_eq!(
                    g_bic, expected_g,
                    "unexpected bicubic group count for {in_w}->{out_w}"
                );
                let g_lan = check_whole(
                    in_w,
                    rows,
                    out_w,
                    PilResizeFilter::Lanczos,
                    KernelQuantization::TorchUint8,
                    i * 29 + 7,
                );
                assert!(
                    g_lan > SPLIT_FOURS_MAX_GROUPS,
                    "narrow lanczos {in_w}x{rows}->{out_w} stayed on short path (G={g_lan})"
                );
            }
            check_whole(
                1000,
                3,
                5,
                PilResizeFilter::Bilinear,
                KernelQuantization::Pillow,
                99,
            );
            let g_4k = check_whole(
                3840,
                2,
                336,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                131,
            );
            assert_eq!(g_4k, 12);
            let k_4k = FixedKernel::new(
                3840,
                336,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            assert_eq!(four_starts::<3>(&k_4k.bounds).len(), 84);
            let s_4k = SplitTaps::of_width::<3>(&k_4k);
            assert!(s_4k.fours.is_empty() && s_4k.fours.capacity() == 0);
            let k_c1_short = FixedKernel::new(
                1550,
                101,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            let s_c1_short = SplitTaps::of_width::<1>(&k_c1_short);
            assert_eq!(s_c1_short.pairs / 8, 4);
            assert_eq!(s_c1_short.fours.len(), 101 / 4);
            let k_c1_long = FixedKernel::new(
                1650,
                101,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            let s_c1_long = SplitTaps::of_width::<1>(&k_c1_long);
            assert_eq!(s_c1_long.pairs / 8, 5);
            assert!(!four_starts::<1>(&k_c1_long.bounds).is_empty());
            assert!(s_c1_long.fours.is_empty() && s_c1_long.fours.capacity() == 0);
            check_whole(
                1550,
                2,
                101,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                137,
            );
            check_whole(
                1650,
                2,
                101,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
                139,
            );
            for g in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 18, 24, 25, 40] {
                assert!(
                    seen_groups.contains(&g),
                    "whole-tap group count {g} missing from {seen_groups:?}"
                );
            }
        }
    }

    #[test]
    fn whole_tap_width_pass_degenerate_inputs_match_reference() {
        // The AVX-512 height pass overflows on an empty window in a debug build, so a source of no
        // rows is left out on a host that takes it.
        #[cfg(target_arch = "x86_64")]
        let native_height_takes_empty_windows = !avx512::detected();
        #[cfg(not(target_arch = "x86_64"))]
        let native_height_takes_empty_windows = true;

        for &(in_w, in_h, out_w, out_h) in &[
            (0_u32, 4, 1, 4),
            (0, 4, 4, 4),
            (0, 4, 0, 4),
            (28, 0, 1, 0),
            (1000, 0, 10, 0),
            (1000, 0, 10, 1),
            (1, 4, 1, 4),
            (1, 4, 5, 4),
            (1, 1, 1, 1),
            (28, 1, 1, 1),
            (1000, 1, 1, 1),
            (1000, 1, 4, 1),
            (1600, 1, 2, 1),
            (1600, 2, 3, 2),
        ] {
            let raw: Vec<u8> = (0..(in_w as usize) * (in_h as usize) * 3)
                .map(|i| ((i * 37 + 11) & 0xff) as u8)
                .collect();
            let nonempty = in_w > 0 && in_h > 0 && out_w > 0 && out_h > 0;
            if !nonempty {
                assert!(resize_bicubic_torch_aa_rgb(&raw, in_w, in_h, out_w, out_h).is_err());
                assert!(resize_bicubic_pil_rgb(&raw, in_w, in_h, out_w, out_h).is_err());
                assert!(resize_bilinear_pil_rgb(&raw, in_w, in_h, out_w, out_h).is_err());
            }
            if in_h == 0 && out_h > 0 && !native_height_takes_empty_windows {
                continue;
            }
            let img = DynamicImage::ImageRgb8(RgbImage::from_raw(in_w, in_h, raw.clone()).unwrap());
            let mut dirty = vec![0xA5_u8; (out_w as usize) * (out_h as usize) * 3];
            resize_bilinear_pil_pooled_into(&img, out_w, out_h, &mut dirty);
            let bil = resize_bilinear_pil(&img, out_w, out_h).into_bytes();
            assert_eq!(
                dirty, bil,
                "pooled_into vs bilinear {in_w}x{in_h}->{out_w}x{out_h}"
            );
            let bic = resize_bicubic_pil(&img, out_w, out_h).into_bytes();
            let lan = resize_lanczos_pil(&img, out_w, out_h).into_bytes();
            assert_eq!(bic.len(), (out_w as usize) * (out_h as usize) * 3);
            assert_eq!(lan.len(), (out_w as usize) * (out_h as usize) * 3);
            if in_w == 0 || in_h == 0 {
                assert!(bil.iter().all(|&b| b == 0), "bil nonzero on empty src");
                assert!(bic.iter().all(|&b| b == 0), "bic nonzero on empty src");
                assert!(lan.iter().all(|&b| b == 0), "lan nonzero on empty src");
            }
            if nonempty {
                let (iw, ih, ow, oh) =
                    (in_w as usize, in_h as usize, out_w as usize, out_h as usize);
                let ref_bil = per_sample_reference_channels::<3>(
                    &raw,
                    iw,
                    ih,
                    ow,
                    oh,
                    PilResizeFilter::Bilinear,
                    KernelQuantization::Pillow,
                );
                let ref_bic = per_sample_reference_channels::<3>(
                    &raw,
                    iw,
                    ih,
                    ow,
                    oh,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::Pillow,
                );
                let ref_lan = per_sample_reference_channels::<3>(
                    &raw,
                    iw,
                    ih,
                    ow,
                    oh,
                    PilResizeFilter::Lanczos,
                    KernelQuantization::Pillow,
                );
                let ref_torch_bic = per_sample_reference_channels::<3>(
                    &raw,
                    iw,
                    ih,
                    ow,
                    oh,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let ref_torch_bil = per_sample_reference_channels::<3>(
                    &raw,
                    iw,
                    ih,
                    ow,
                    oh,
                    PilResizeFilter::Bilinear,
                    KernelQuantization::TorchUint8,
                );
                assert_eq!(bil, ref_bil, "pil bilinear {in_w}x{in_h}->{out_w}x{out_h}");
                assert_eq!(bic, ref_bic, "pil bicubic {in_w}x{in_h}->{out_w}x{out_h}");
                assert_eq!(lan, ref_lan, "pil lanczos {in_w}x{in_h}->{out_w}x{out_h}");
                assert_eq!(
                    resize_bicubic_pil_rgb(&raw, in_w, in_h, out_w, out_h)
                        .unwrap()
                        .into_raw(),
                    ref_bic
                );
                assert_eq!(
                    resize_bilinear_pil_rgb(&raw, in_w, in_h, out_w, out_h)
                        .unwrap()
                        .into_raw(),
                    ref_bil
                );
                let torch_fresh = resize_bicubic_torch_aa_rgb(&raw, in_w, in_h, out_w, out_h)
                    .unwrap()
                    .into_raw();
                assert_eq!(
                    torch_fresh, ref_torch_bic,
                    "torch bicubic {in_w}x{in_h}->{out_w}x{out_h}"
                );
                let torch_pooled = resize_bicubic_torch_aa_pooled(&img, out_w, out_h).into_bytes();
                assert_eq!(torch_pooled, ref_torch_bic);
                let bil_bytes = resize_bilinear_torch_aa_rgb_bytes(&raw, in_w, in_h, out_w, out_h);
                assert_eq!(
                    bil_bytes, ref_torch_bil,
                    "torch bilinear {in_w}x{in_h}->{out_w}x{out_h}"
                );
                let raw4: Vec<u8> = (0..iw * ih * 4)
                    .map(|i| ((i * 29 + 3) & 0xff) as u8)
                    .collect();
                let ref_rgba = if (in_w, in_h) == (out_w, out_h) {
                    raw4.clone()
                } else {
                    let premul: Vec<u8> = raw4
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|&[r, g, b, a]| {
                            [mul_div_255(r, a), mul_div_255(g, a), mul_div_255(b, a), a]
                        })
                        .collect();
                    let mut out = per_sample_reference_channels::<4>(
                        &premul,
                        iw,
                        ih,
                        ow,
                        oh,
                        PilResizeFilter::Bicubic,
                        KernelQuantization::Pillow,
                    );
                    for px in out.as_chunks_mut::<4>().0 {
                        let a = u32::from(px[3]);
                        if a != 0 && a != 255 {
                            for v in &mut px[..3] {
                                *v = (255 * u32::from(*v) / a).min(255) as u8;
                            }
                        }
                    }
                    out
                };
                let rgba =
                    DynamicImage::ImageRgba8(image::RgbaImage::from_raw(in_w, in_h, raw4).unwrap());
                let rgba_out = resize_bicubic_pil_rgba(&rgba, out_w, out_h).into_raw();
                assert_eq!(
                    rgba_out, ref_rgba,
                    "pil rgba bicubic {in_w}x{in_h}->{out_w}x{out_h}"
                );
            }
        }

        // No real `FixedKernel` of a non-empty source produces a zero-count output, so a synthetic
        // kernel exercises the `g == 0` guards.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut k_zero_tap = FixedKernel::new(
                650,
                101,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            let mut tap_rows: Vec<Vec<i32>> = k_zero_tap.taps.iter().map(<[i32]>::to_vec).collect();
            for empty in [0_usize, 1, 2] {
                k_zero_tap.bounds[empty] = (0, 0);
                tap_rows[empty].clear();
            }
            k_zero_tap.bounds[100] = (650, 0);
            tap_rows[100].clear();
            k_zero_tap.taps = KernelTaps::from(tap_rows);
            let s3 = SplitTaps::of_width::<3>(&k_zero_tap);
            assert!(s3.whole && s3.pairs / 2 > SPLIT_FOURS_MAX_GROUPS);
            let groups = s3.pairs / 2;
            let reach = 4 * 3 * (groups - 1) + 16;
            let safe = k_zero_tap
                .bounds
                .iter()
                .position(|&(x0, _)| x0 * 3 + reach > 650 * 3)
                .unwrap_or(101);
            assert_eq!(
                safe, 98,
                "empty outputs 0..=2 must be packed and output 100 must land in the tail (safe={safe})"
            );
            for rows in [0_usize, 1, 2, 3] {
                let src: Vec<u8> = (0..rows * 650 * 3)
                    .map(|i| ((i * 19 + 5) & 0xff) as u8)
                    .collect();
                let mut got = vec![0xA5_u8; rows * 101 * 3];
                let mut want = vec![0xA5_u8; rows * 101 * 3];
                let mut sc1 = BandScratch::default();
                let mut sc2 = BandScratch::default();
                WidthPass::Avx2(SplitTaps::of_width::<3>(&k_zero_tap)).rows::<3>(
                    &src,
                    &k_zero_tap,
                    650,
                    101,
                    0,
                    &mut got,
                    &mut sc1,
                );
                WidthPass::Portable.rows::<3>(&src, &k_zero_tap, 650, 101, 0, &mut want, &mut sc2);
                assert_eq!(got, want, "synthetic zero-tap mismatch rows={rows}");
                for r in 0..rows {
                    assert_eq!(
                        &got[r * 101 * 3..r * 101 * 3 + 9],
                        &[0_u8; 9],
                        "packed empty outputs 0..=2 must be zero-filled (rows={rows}, r={r})"
                    );
                    assert_eq!(
                        &got[r * 101 * 3 + 100 * 3..r * 101 * 3 + 101 * 3],
                        &[0_u8; 3],
                        "tail empty output 100 must be zero-filled (rows={rows}, r={r})"
                    );
                }
            }
        }
    }

    #[test]
    fn whole_tap_long_window_reuses_4k_pool_and_matches_under_8_and_32_threads() {
        let make_rgb = |w: usize, h: usize, seed: usize| -> Vec<u8> {
            (0..w * h * 3)
                .map(|i| ((i.wrapping_mul(31) ^ (i >> 4)).wrapping_add(seed)) as u8)
                .collect()
        };
        let ref_width = |src: &[u8], in_w: usize, rows: usize, out_w: usize, k: &FixedKernel| {
            let mut out = vec![0_u8; rows * out_w * 3];
            let mut sc = BandScratch::default();
            WidthPass::Portable.rows::<3>(src, k, in_w, out_w, 0, &mut out, &mut sc);
            out
        };

        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let cases: &[(usize, usize, usize)] = &[
            (650, 3, 101),  // G=7
            (850, 2, 101),  // G=9
            (1150, 4, 101), // G=12
            (2350, 3, 101), // G=24
            (3950, 2, 101), // G=40
            (28, 1, 2),     // narrow G=7, 1 row
            (32, 2, 3),     // narrow G=8, 2 rows
            (1200, 3, 1),   // out_w=1
        ];
        buffer_pool::with_pool(&MINE, || {
            for (idx, &(iw, ih, ow)) in cases.iter().enumerate() {
                let len = ow * ih * 3;
                let mut dirty = Buffers::Pooled.output(len);
                dirty.fill(0xA5);
                let addr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                let raw = make_rgb(iw, ih, idx + 3);
                let kernel = FixedKernel::new(
                    iw,
                    ow,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let expected = ref_width(&raw, iw, ih, ow, &kernel);
                let got = resize_pil_bytes_in::<3>(
                    &raw,
                    (iw as u32, ih as u32),
                    (ow as u32, ih as u32),
                    (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
                    Buffers::Pooled,
                );
                assert_eq!(
                    got.as_ptr(),
                    addr,
                    "pooled output did not reuse dirty buffer for {iw}x{ih}->{ow}x{ih}"
                );
                assert_eq!(
                    got, expected,
                    "pooled bytes mismatch for {iw}x{ih}->{ow}x{ih}"
                );
                buffer_pool::recycle(got);
            }
        });

        let expected: Vec<(FixedKernel, Vec<u8>, Vec<u8>)> = cases
            .iter()
            .enumerate()
            .map(|(idx, &(iw, ih, ow))| {
                let raw = make_rgb(iw, ih, idx + 3);
                let k = FixedKernel::new(
                    iw,
                    ow,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                );
                let exp = ref_width(&raw, iw, ih, ow, &k);
                (k, raw, exp)
            })
            .collect();
        for threads in [8_usize, 32] {
            std::thread::scope(|s| {
                for t in 0..threads {
                    let expected = &expected;
                    s.spawn(move || {
                        let idx = t % cases.len();
                        let (iw, ih, ow) = cases[idx];
                        #[cfg_attr(
                            not(target_arch = "x86_64"),
                            expect(
                                unused_variables,
                                reason = "only the x86-64 arm reads the kernel"
                            )
                        )]
                        let (ref k, ref raw, ref exp) = expected[idx];
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2") {
                            let mut got = vec![0xA5_u8; ih * ow * 3];
                            let mut sc = BandScratch::default();
                            WidthPass::Avx2(SplitTaps::of_width::<3>(k))
                                .rows::<3>(raw, k, iw, ow, 0, &mut got, &mut sc);
                            assert_eq!(got, *exp, "AVX2 thread {t} mismatch on case {idx}");
                        }
                        let native = resize_bicubic_torch_aa_rgb(
                            raw, iw as u32, ih as u32, ow as u32, ih as u32,
                        )
                        .expect("threaded")
                        .into_raw();
                        assert_eq!(native, *exp, "native thread {t} mismatch on case {idx}");
                    });
                }
            });
        }
    }

    #[test]
    fn a_window_of_the_resample_equals_the_crop_of_the_whole() {
        let cases = [
            (1920, 1080, 597, 336, (130, 0, 336, 336)),
            (1080, 1920, 336, 597, (0, 130, 336, 336)),
            (33, 17, 7, 5, (0, 0, 3, 2)),
            (33, 17, 7, 5, (4, 3, 3, 2)),
            (7, 5, 33, 17, (30, 15, 3, 2)),
            (31, 23, 31, 17, (5, 4, 20, 9)),
            (31, 23, 19, 23, (2, 20, 10, 3)),
            (31, 23, 31, 23, (3, 2, 10, 5)),
        ];
        for quantization in QUANTIZATIONS {
            for (seed, &(in_w, in_h, out_w, out_h, (x, y, w, h))) in cases.iter().enumerate() {
                let data = gradient_rgb(in_w, in_h, seed * 7 + 3);
                let whole = resize_pil_bytes::<3>(
                    &data,
                    in_w as u32,
                    in_h as u32,
                    out_w as u32,
                    out_h as u32,
                    PilResizeFilter::Bicubic,
                    quantization,
                );
                for call in 0..3 {
                    let actual = resize_pil_bytes_window::<3>(
                        &data,
                        (in_w as u32, in_h as u32),
                        (out_w as u32, out_h as u32),
                        (x as u32, y as u32, w as u32, h as u32),
                        PilResizeFilter::Bicubic,
                        quantization,
                    );
                    assert_same_bytes(
                        &actual,
                        &crop_bytes::<3>(&whole, out_w, (x, y, w, h)),
                        &format!(
                            "{quantization:?} taps, {in_w}x{in_h} -> {out_w}x{out_h}, window {x},{y} {w}x{h}, call {call}"
                        ),
                    );
                }
            }
        }
    }

    /// The cropped entry point equals the resize followed by the crop on
    /// whichever route this target takes (the window form on x86-64, the
    /// torch rows and a crop elsewhere): the LLaVA 1.5 pair.
    #[test]
    fn the_cropped_torch_resize_equals_the_resize_and_the_crop() {
        let cases = [
            (1920, 1080, 597, 336, (130, 0, 336, 336)),
            (1080, 1920, 336, 597, (0, 130, 336, 336)),
        ];
        for (seed, &(in_w, in_h, out_w, out_h, (x, y, w, h))) in cases.iter().enumerate() {
            let data = gradient_rgb(in_w as usize, in_h as usize, seed * 11 + 5);
            let image = DynamicImage::ImageRgb8(RgbImage::from_raw(in_w, in_h, data).unwrap());
            let whole = resize_bicubic_torch_aa(&image, out_w, out_h).into_rgb8();
            assert_same_bytes(
                resize_bicubic_torch_aa_cropped(&image, out_w, out_h, (x, y), (w, h))
                    .into_rgb8()
                    .as_raw(),
                crop_rgb(&whole, x, y, w, h).as_raw(),
                &format!("{in_w}x{in_h} -> {out_w}x{out_h}, crop {w}x{h} at {x},{y}"),
            );
        }
    }

    #[test]
    fn the_squared_torch_resize_equals_the_square_and_the_resize() {
        let background = Rgb([122, 116, 104]);
        for (seed, &(w, h)) in [(1920, 1079), (1079, 1920), (22, 47)].iter().enumerate() {
            let data = gradient_rgb(w as usize, h as usize, seed * 11 + 5);
            let rgb = RgbImage::from_raw(w, h, data).unwrap();
            let squared = resize_bicubic_torch_aa_squared(&rgb, background, 672);
            if cfg!(target_arch = "x86_64") {
                let square = expand_to_square(&DynamicImage::ImageRgb8(rgb), background);
                assert_same_bytes(
                    squared.unwrap().as_raw(),
                    resize_bicubic_torch_aa(&square, 672, 672)
                        .into_rgb8()
                        .as_raw(),
                    &format!("{w}x{h} -> 672x672"),
                );
            } else {
                assert!(squared.is_none(), "{w}x{h}");
            }
        }
    }

    #[test]
    fn squared_resize_serves_matches_squared_resize_outcome() {
        assert!(
            !squared_resize_serves(4, 4, 8),
            "square image is not served"
        );
        assert!(
            !squared_resize_serves(8, 4, 8),
            "wide image whose longer side equals out is not served"
        );
        assert!(
            !squared_resize_serves(4, 8, 8),
            "tall image whose longer side equals out is not served"
        );
        assert!(!squared_resize_serves(0, 4, 8), "zero width is not served");
        assert!(!squared_resize_serves(4, 0, 8), "zero height is not served");
        assert!(!squared_resize_serves(4, 8, 0), "zero out is not served");
        assert_eq!(
            squared_resize_serves(4, 6, 8),
            cfg!(target_arch = "x86_64"),
            "tall non-square positive image is served on x86-64 only"
        );
        assert_eq!(
            squared_resize_serves(6, 4, 8),
            cfg!(target_arch = "x86_64"),
            "wide non-square positive image is served on x86-64 only"
        );

        let background = Rgb([122, 116, 104]);
        let dims = [0u32, 1, 2, 3, 4, 7, 8];
        for &w in &dims {
            for &h in &dims {
                let rgb = RgbImage::new(w, h);
                for &out in &dims {
                    let served = squared_resize_serves(w, h, out);
                    let actual = resize_bicubic_torch_aa_squared(&rgb, background, out).is_some();
                    assert_eq!(actual, served, "{w}x{h} -> {out}x{out}");
                }
            }
        }
    }

    #[test]
    fn torch_uint8_entry_points_carry_the_per_sample_bytes() {
        for (seed, &(in_w, in_h, out_w, out_h)) in PIL_PASS_CASES.iter().enumerate() {
            let data = gradient_rgb(in_w, in_h, seed * 19 + 7);
            let (w, h, ow, oh) = (in_w as u32, in_h as u32, out_w as u32, out_h as u32);
            let what = format!("{in_w}x{in_h} -> {out_w}x{out_h}");
            let bicubic = resize_bicubic_torch_aa_rgb(&data, w, h, ow, oh).unwrap();
            assert_same_bytes(
                bicubic.as_raw(),
                &per_sample_reference_channels::<3>(
                    &data,
                    in_w,
                    in_h,
                    out_w,
                    out_h,
                    PilResizeFilter::Bicubic,
                    KernelQuantization::TorchUint8,
                ),
                &format!("torch bicubic, {what}"),
            );
            let image = DynamicImage::ImageRgb8(RgbImage::from_raw(w, h, data.clone()).unwrap());
            assert_same_bytes(
                resize_bicubic_torch_aa(&image, ow, oh).to_rgb8().as_raw(),
                bicubic.as_raw(),
                &format!("torch bicubic of the decoded image, {what}"),
            );
            assert_same_bytes(
                &resize_bilinear_torch_aa_rgb_bytes(&data, w, h, ow, oh),
                &per_sample_reference_channels::<3>(
                    &data,
                    in_w,
                    in_h,
                    out_w,
                    out_h,
                    PilResizeFilter::Bilinear,
                    KernelQuantization::TorchUint8,
                ),
                &format!("torch bilinear, {what}"),
            );
            assert_same_bytes(
                &resize_lanczos_torch_aa_rgb_bytes(&data, w, h, ow, oh).unwrap(),
                &per_sample_reference_channels::<3>(
                    &data,
                    in_w,
                    in_h,
                    out_w,
                    out_h,
                    PilResizeFilter::Lanczos,
                    KernelQuantization::TorchUint8,
                ),
                &format!("torch lanczos, {what}"),
            );
        }
    }

    #[test]
    fn resize_lanczos_torch_aa_rgb_into_matches_bytes_and_rejects_bad_dest() {
        let valid_src = vec![0x33_u8; 4 * 4 * 3];
        let short_src = vec![0x33_u8; 4 * 4 * 3 - 1];
        let long_src = vec![0x33_u8; 4 * 4 * 3 + 1];
        let invalid_cases: [(&str, &[u8], [u32; 4]); 7] = [
            ("short source", &short_src, [4, 4, 2, 2]),
            ("long source", &long_src, [4, 4, 2, 2]),
            ("zero width", &[], [0, 4, 2, 2]),
            ("zero height", &[], [4, 0, 2, 2]),
            ("zero out_w", &valid_src, [4, 4, 0, 2]),
            ("zero out_h", &valid_src, [4, 4, 2, 0]),
            ("overflowing output", &valid_src, [4, 4, u32::MAX, u32::MAX]),
        ];
        for (label, src, [in_w, in_h, out_w, out_h]) in invalid_cases {
            let bytes_err =
                resize_lanczos_torch_aa_rgb_bytes(src, in_w, in_h, out_w, out_h).expect_err(label);
            assert!(
                matches!(bytes_err, TransformError::ShapeError(_)),
                "{label}: expected ShapeError, got {bytes_err:?}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let mut dest = vec![0xa5_u8; 2 * 2 * 3];
                let into_err =
                    resize_lanczos_torch_aa_rgb_into(src, in_w, in_h, out_w, out_h, &mut dest)
                        .expect_err(label);
                assert_eq!(
                    std::mem::discriminant(&into_err),
                    std::mem::discriminant(&bytes_err),
                    "{label}: _into error variant must match _bytes (into={into_err:?}, bytes={bytes_err:?})"
                );
                assert!(
                    dest.iter().all(|&b| b == 0xa5),
                    "{label}: destination must remain untouched on error"
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        for (in_w, in_h, out_w, out_h) in [(64_u32, 48, 28, 28), (28, 28, 56, 42), (28, 28, 28, 28)]
        {
            let src: Vec<u8> = (0..(in_w * in_h * 3) as usize)
                .map(|i| ((i * 29 + 7) & 0xff) as u8)
                .collect();
            let expected = per_sample_reference_channels::<3>(
                &src,
                in_w as usize,
                in_h as usize,
                out_w as usize,
                out_h as usize,
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
            );
            let mut out = vec![0x5a_u8; expected.len()];
            resize_lanczos_torch_aa_rgb_into(&src, in_w, in_h, out_w, out_h, &mut out).unwrap();
            assert_eq!(out, expected, "{in_w}x{in_h}->{out_w}x{out_h} vs reference");
            if in_w == out_w && in_h == out_h {
                assert_eq!(out, src, "identity resize must match source bytes");
            }
            assert_eq!(
                out,
                resize_lanczos_torch_aa_rgb_bytes(&src, in_w, in_h, out_w, out_h).unwrap(),
                "{in_w}x{in_h}->{out_w}x{out_h} vs _bytes"
            );

            for bad_len in [expected.len() - 1, expected.len() + 1] {
                let mut bad = vec![0xa5_u8; bad_len];
                let err =
                    resize_lanczos_torch_aa_rgb_into(&src, in_w, in_h, out_w, out_h, &mut bad)
                        .expect_err("wrong destination length must fail");
                assert!(matches!(err, TransformError::ShapeError(_)), "got {err:?}");
                assert!(bad.iter().all(|&b| b == 0xa5));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn resize_lanczos_torch_aa_rgb_pooled_admitted(
        data: &[u8],
        width: u32,
        height: u32,
        out_w: u32,
        out_h: u32,
    ) -> buffer_pool::PooledFrame {
        const MAX_RETRIES: usize = 64;
        for attempt in 0..=MAX_RETRIES {
            if let Some(frame) =
                resize_lanczos_torch_aa_rgb_pooled(data, width, height, out_w, out_h)
                    .unwrap_or_else(|err| {
                        panic!("{width}x{height}->{out_w}x{out_h}: pooled resize failed: {err:?}")
                    })
            {
                return frame;
            }
            if attempt == MAX_RETRIES {
                break;
            }
            // Re-admit into process-wide KEPT_KERNELS after a parallel test evicted the slot or
            // held the try_lock during lookup.
            let _ = ClipBicubic::torch_aa_lanczos(2, (width, height), (out_w, out_h));
        }
        panic!(
            "{width}x{height}->{out_w}x{out_h}: missed KEPT_KERNELS after {MAX_RETRIES} retries"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn resize_lanczos_torch_aa_rgb_into_pooled_reuses_band_and_matches_sweep() {
        static TEST_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let make_rgb = |w: u32, h: u32, seed: u64| -> Vec<u8> {
            (0..(w as usize) * (h as usize) * 3)
                .map(|i| {
                    let v = (i as u64)
                        .wrapping_mul(37)
                        .wrapping_add(seed.wrapping_mul(131));
                    ((v ^ (v >> 8)) & 0xff) as u8
                })
                .collect()
        };

        buffer_pool::with_pool(&TEST_POOL, || {
            let src_a = make_rgb(315, 300, 1);
            let src_b = make_rgb(315, 300, 2);
            let expected_b = {
                let mut ref_out = vec![0x11_u8; 336 * 308 * 3];
                resize_lanczos_torch_aa_rgb_into(&src_b, 315, 300, 336, 308, &mut ref_out).unwrap();
                // Promote 315x300->336x308 into KEPT_KERNELS (2-hit admission).
                resize_lanczos_torch_aa_rgb_into(&src_b, 315, 300, 336, 308, &mut ref_out).unwrap();
                ref_out
            };

            // Cold cache miss must return Ok(None) without taking from the pool.
            let src_miss = make_rgb(317, 301, 9);
            assert!(
                resize_lanczos_torch_aa_rgb_pooled(&src_miss, 317, 301, 336, 308)
                    .unwrap()
                    .is_none(),
                "uncached shape must return Ok(None)"
            );
            assert_eq!(TEST_POOL.held(), 0, "cache miss must leave pool untouched");

            let band_cap = buffer_pool::allocation_capacity(300 * 336 * 3);
            let frame_cap = buffer_pool::allocation_capacity(336 * 308 * 3);
            assert_eq!((band_cap, frame_cap), (512 << 10, 512 << 10));
            let mut pooled_hits = 0_usize;
            // Empty-pool call populates 1 band while frame is live, then 2 buffers after drop.
            let cold = resize_lanczos_torch_aa_rgb_pooled_admitted(&src_a, 315, 300, 336, 308);
            pooled_hits += 1;
            assert_eq!(TEST_POOL.held(), band_cap, "empty-pool call must pool band");
            drop(cold);
            assert_eq!(TEST_POOL.held(), band_cap + frame_cap);
            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0);

            let mut seed_a = buffer_pool::take_kept(300 * 336 * 3);
            let mut seed_b = buffer_pool::take_kept(336 * 308 * 3);
            seed_a.fill(0x5A);
            seed_b.fill(0xA5);
            let seed_ptrs = [seed_a.as_ptr(), seed_b.as_ptr()];
            buffer_pool::recycle(seed_a);
            buffer_pool::recycle(seed_b);
            assert_eq!(TEST_POOL.trim_if_quiet(), 0);
            assert_eq!(TEST_POOL.held(), band_cap + frame_cap);

            // Warm with a distinct image first so release builds cannot pass on matching pixels.
            let warm = resize_lanczos_torch_aa_rgb_pooled_admitted(&src_a, 315, 300, 336, 308);
            pooled_hits += 1;
            drop(warm);
            assert_eq!(TEST_POOL.trim_if_quiet(), 0, "warm call must reuse aside");
            let got_b = resize_lanczos_torch_aa_rgb_pooled_admitted(&src_b, 315, 300, 336, 308);
            pooled_hits += 1;
            assert_eq!(got_b.0, expected_b, "315x300->336x308 pooled vs unpooled");
            drop(got_b);
            assert_eq!(TEST_POOL.trim_if_quiet(), 0, "315x300 must reuse aside");

            // Shorter image (280x280 -> 320x279, both axes resize, 512 KiB frame & band)
            // on the same pooled buffers after 315x300 (302,400 B band, 310,464 B frame).
            let src_short = make_rgb(280, 280, 3);
            let mut ref_short = vec![0x11_u8; 320 * 279 * 3];
            resize_lanczos_torch_aa_rgb_into(&src_short, 280, 280, 320, 279, &mut ref_short)
                .unwrap();
            resize_lanczos_torch_aa_rgb_into(&src_short, 280, 280, 320, 279, &mut ref_short)
                .unwrap();
            let got_short =
                resize_lanczos_torch_aa_rgb_pooled_admitted(&src_short, 280, 280, 320, 279);
            pooled_hits += 1;
            assert_eq!(got_short.0, ref_short, "280x280->320x279 after 315x300");
            drop(got_short);
            assert_eq!(TEST_POOL.trim_if_quiet(), 0, "280x280 must reuse aside");
            assert_eq!(TEST_POOL.held(), band_cap + frame_cap);
            let p1 = buffer_pool::take_kept(300 * 336 * 3);
            let p2 = buffer_pool::take_kept(336 * 308 * 3);
            let got_ptrs = [p1.as_ptr(), p2.as_ptr()];
            assert!(
                got_ptrs == seed_ptrs || got_ptrs == [seed_ptrs[1], seed_ptrs[0]],
                "pooled resize must reuse seeded frame and band"
            );
            buffer_pool::recycle(p1);
            buffer_pool::recycle(p2);
            assert!(
                pooled_hits >= 1,
                "cached pooled resize calls must exercise the pooled path (got {pooled_hits})"
            );

            let held_before_err = TEST_POOL.held();
            let err = resize_lanczos_torch_aa_rgb_pooled(&src_b[..3], 315, 300, 336, 308)
                .err()
                .expect("short source must fail");
            assert!(matches!(err, TransformError::ShapeError(_)), "got {err:?}");
            assert_eq!(
                TEST_POOL.held(),
                held_before_err,
                "error must leave pool untouched"
            );

            // Seeded sweep >= 2,048 shapes: aspect 1:1..40:1, sides 1..=4096, scales 1.1x..20x,
            // plus edge sizes around band/block/tile/256 KiB boundaries.
            const SEED: u64 = 0x5EED_CAFE_1484_0001;
            let mut rng = SEED;
            let mut next = || -> u64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let edges: [(u32, u32, u32, u32); 16] = [
                (1, 1, 1, 1),
                (1, 4096, 1, 102),
                (4096, 1, 102, 1),
                (4096, 2, 103, 2),
                (2, 4096, 2, 103),
                (255, 255, 256, 256),
                (256, 256, 257, 257),
                (280, 308, 280, 308),
                (307, 307, 308, 308),
                (309, 309, 308, 308),
                (600, 350, 616, 364),
                (350, 600, 364, 616),
                (19, 760, 7, 280),
                (760, 19, 280, 7),
                (17, 17, 340, 340),
                (340, 340, 17, 17),
            ];
            let ratios: [(u32, u32); 7] =
                [(1, 1), (16, 9), (9, 16), (1, 8), (8, 1), (1, 40), (40, 1)];
            let mut sweep_pooled = 0_usize;
            for case_idx in 0..2048_usize {
                let (in_w, in_h, out_w, out_h) = if case_idx < edges.len() {
                    edges[case_idx]
                } else {
                    let (rw, rh) = ratios[case_idx % ratios.len()];
                    let max_base = ((8_192 / (rw * rh)).isqrt()).clamp(1, 64);
                    let base = 1 + (next() as u32 % max_base);
                    let in_w = (base * rw).clamp(1, 4096);
                    let in_h = (base * rh).clamp(1, 4096);
                    let upscale = (next() & 1) == 0;
                    let scale_x10 = 11 + (next() as u32 % 190);
                    let (mut ow, mut oh) = if upscale {
                        (
                            (in_w.saturating_mul(scale_x10) / 10).clamp(1, 4096),
                            (in_h.saturating_mul(scale_x10) / 10).clamp(1, 4096),
                        )
                    } else {
                        (
                            (in_w * 10 / scale_x10).clamp(1, 4096),
                            (in_h * 10 / scale_x10).clamp(1, 4096),
                        )
                    };
                    let budget = 16_384_u32;
                    while ow.saturating_mul(oh) > budget && (ow > 1 || oh > 1) {
                        if ow >= oh && ow > 1 {
                            ow = (ow / 2).max(1);
                        } else {
                            oh = (oh / 2).max(1);
                        }
                    }
                    (in_w, in_h, ow, oh)
                };
                let src = make_rgb(in_w, in_h, SEED.wrapping_add(case_idx as u64));
                let out_len = out_w as usize * out_h as usize * 3;
                let mut ref_out = vec![0x11_u8; out_len];
                resize_lanczos_torch_aa_rgb_into(&src, in_w, in_h, out_w, out_h, &mut ref_out)
                    .unwrap();
                resize_lanczos_torch_aa_rgb_into(&src, in_w, in_h, out_w, out_h, &mut ref_out)
                    .unwrap();
                if (in_w, in_h) == (out_w, out_h) {
                    assert!(
                        resize_lanczos_torch_aa_rgb_pooled(&src, in_w, in_h, out_w, out_h)
                            .unwrap()
                            .is_none(),
                        "identity shape {in_w}x{in_h} has no cached kernel"
                    );
                } else {
                    let got_out =
                        resize_lanczos_torch_aa_rgb_pooled_admitted(&src, in_w, in_h, out_w, out_h);
                    sweep_pooled += 1;
                    assert_eq!(
                        got_out.0, ref_out,
                        "seed={SEED:#x} case={case_idx} {in_w}x{in_h}->{out_w}x{out_h}"
                    );
                }
            }
            assert!(
                sweep_pooled >= 2_000,
                "seeded sweep must exercise pooled path on >= 2,000 shapes (got {sweep_pooled})"
            );

            let _ = TEST_POOL.trim_if_quiet();
            let _ = TEST_POOL.trim_if_quiet();
            assert_eq!(TEST_POOL.held(), 0, "private pool must drain to 0");
        });
    }

    #[test]
    fn fallible_height_pass_helpers_and_portable_arm_refuse_and_match() {
        // Shared helper refusal on impossible capacities runs on every host architecture.
        let refused = AtomicBool::new(false);
        assert!(!try_reserve_or_refuse(
            &mut Vec::<u8>::new(),
            usize::MAX,
            Some(&refused)
        ));
        assert!(refused.load(Ordering::Relaxed));

        let refused = AtomicBool::new(false);
        assert!(zeroed_i32(usize::MAX / 8, Some(&refused)).is_none());
        assert!(refused.load(Ordering::Relaxed));

        let refused = AtomicBool::new(false);
        assert_eq!(zeroed_i32(64, Some(&refused)), Some(vec![0_i32; 64]));
        assert!(!refused.load(Ordering::Relaxed));

        // Direct HeightPass::Portable (pil_v_band) exercise at row_len >= 32: parity + refusal.
        let kernel = FixedKernel::new(
            40,
            28,
            PilResizeFilter::Lanczos,
            KernelQuantization::TorchUint8,
        );
        let row_len = 96;
        let src: Vec<u8> = (0..40 * row_len)
            .map(|i| ((i * 37 + 11) % 251) as u8)
            .collect();
        let mut want = vec![0x5A_u8; 28 * row_len];
        HeightPass::Portable.rows(&src, 0, &kernel, row_len, 0, &mut want);
        let mut got = vec![0xA5_u8; 28 * row_len];
        let refused = AtomicBool::new(false);
        HeightPass::Portable.rows_in(&src, 0, &kernel, row_len, 0, &mut got, Some(&refused));
        assert!(!refused.load(Ordering::Relaxed));
        assert_eq!(
            got, want,
            "portable height pass must match with refused: Some"
        );

        let refused = AtomicBool::new(false);
        HeightPass::Portable.rows_in(&[], 0, &kernel, usize::MAX / 8, 0, &mut [], Some(&refused));
        assert!(
            refused.load(Ordering::Relaxed),
            "pil_v_band must refuse impossible row_len without aborting"
        );

        #[cfg(target_arch = "x86_64")]
        {
            let tall_k = FixedKernel::new(
                21_845,
                21_840,
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
            );
            let refused = AtomicBool::new(false);
            let chunks = ChunkTaps::new(&tall_k, 0, 21_840, Some(&refused));
            assert!(!refused.load(Ordering::Relaxed));
            assert_eq!(chunks.steps, 2);
            assert_eq!(chunks.words.len(), 21_840 * 2 * 3);
            let fresh = ChunkTaps::new(&tall_k, 0, 21_840, None);
            assert_eq!(chunks.words, fresh.words);

            // Layout-limit refusal (> isize::MAX bytes) refuses on every host without allocating.
            let refused = AtomicBool::new(false);
            assert!(zeroed_i32(isize::MAX as usize / 4 + 1, Some(&refused)).is_none());
            assert!(refused.load(Ordering::Relaxed));

            // BandScratch::bytes refuses above layout limit without aborting when fallible.
            let refused = AtomicBool::new(false);
            let mut sc = BandScratch::default();
            assert!(sc.try_prepare(Some(&refused), 64));
            assert!(sc.bytes(isize::MAX as usize + 1).is_none());
            assert!(sc.flush_refused(Some(&refused)));
            assert!(refused.load(Ordering::Relaxed));

            // GroupTaps::scratch_len agrees with WidthPass::scratch_need for narrow inputs.
            for (in_w, out_w) in [(30_usize, 28_usize), (17, 28)] {
                let k = FixedKernel::new(
                    in_w,
                    out_w,
                    PilResizeFilter::Lanczos,
                    KernelQuantization::TorchUint8,
                );
                let g = GroupTaps::new::<3>(&k).expect("narrow Groups kernel");
                let need = g.scratch_len(in_w * 3);
                assert_eq!(
                    WidthPass::Avx512(Avx512Taps::Groups(g)).scratch_need::<3>(in_w),
                    need
                );
                assert!(need > 4 * (in_w * 3 + 64));
            }
            // LongTaps::scratch_len agrees with WidthPass::scratch_need for >20x downscale,
            // and 1484 -> 308 crosses SPLIT_FOURS_MAX_GROUPS (AVX2 h_whole_band_long).
            let avx2_long_k = FixedKernel::new(
                1484,
                308,
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
            );
            let avx2_split = SplitTaps::of_width::<3>(&avx2_long_k);
            assert!(
                avx2_split.whole && avx2_split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS,
                "1484 -> 308 must hit AVX2 h_whole_band_long (groups={})",
                avx2_split.pairs / 2
            );
            let long_k = FixedKernel::new(
                600,
                28,
                PilResizeFilter::Lanczos,
                KernelQuantization::TorchUint8,
            );
            assert!(matches!(Avx512Taps::new::<3>(&long_k), Avx512Taps::Long(_)));
            let long = LongTaps::new::<3>(&long_k);
            let long_need = long.scratch_len(600 * 3);
            assert_eq!(
                WidthPass::Avx512(Avx512Taps::Long(long)).scratch_need::<3>(600),
                long_need
            );
            // Direct pooled resize on 600x600 -> 28x28 exercises Avx512Taps::Long /
            // h_whole_band_long without the processor's 256 KiB frame gate.
            let src_long: Vec<u8> = (0..600 * 600 * 3)
                .map(|i| ((i * 31 + 7) % 251) as u8)
                .collect();
            let want_long = resize_lanczos_torch_aa_rgb_bytes(&src_long, 600, 600, 28, 28)
                .expect("unpooled 600x600 -> 28x28");
            for _ in 0..2 {
                let _ = resize_lanczos_torch_aa_rgb_bytes(&src_long, 600, 600, 28, 28)
                    .expect("promote 600x600 -> 28x28");
            }
            let got_long = resize_lanczos_torch_aa_rgb_pooled_admitted(&src_long, 600, 600, 28, 28);
            assert_eq!(&got_long.0[..], &want_long[..]);
            drop(got_long);
            let _ = buffer_pool::trim_if_quiet() + buffer_pool::trim_if_quiet();
        }
    }

    #[test]
    fn pil_pass_arms_agree() {
        fn check<const C: usize>(
            data: &[u8],
            (in_w, in_h, out_w, out_h): (usize, usize, usize, usize),
            filter: PilResizeFilter,
            quantization: KernelQuantization,
            what: &str,
        ) {
            let kernel = FixedKernel::new(in_w, out_w, filter, quantization);
            let mut portable = vec![0_u8; in_h * out_w * C];
            WidthPass::Portable.rows::<C>(
                data,
                &kernel,
                in_w,
                out_w,
                0,
                &mut portable,
                &mut BandScratch::default(),
            );
            #[cfg_attr(
                not(target_arch = "x86_64"),
                expect(unused_mut, reason = "only the x86-64 arms are pushed")
            )]
            let mut arms = vec![("detected", WidthPass::new::<C>(&kernel))];
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let split = SplitTaps::of_width::<C>(&kernel);
                    arms.push(("avx2", WidthPass::Avx2(split)));
                }
                if avx512::detected() {
                    if let Some(groups) = GroupTaps::new::<C>(&kernel) {
                        arms.push(("avx512", WidthPass::Avx512(Avx512Taps::Groups(groups))));
                    }
                    let long = LongTaps::new::<C>(&kernel);
                    arms.push(("avx512 long", WidthPass::Avx512(Avx512Taps::Long(long))));
                }
            }
            for (name, arm) in &arms {
                let mut detected = vec![0_u8; in_h * out_w * C];
                arm.rows::<C>(
                    data,
                    &kernel,
                    in_w,
                    out_w,
                    0,
                    &mut detected,
                    &mut BandScratch::default(),
                );
                assert_same_bytes(
                    &detected,
                    &portable,
                    &format!("width pass {name}, {C} channels, {what}"),
                );
            }
            let kernel = FixedKernel::new(in_h, out_h, filter, quantization);
            let mut portable_rows = vec![0_u8; out_h * out_w * C];
            HeightPass::Portable.rows(&portable, 0, &kernel, out_w * C, 0, &mut portable_rows);
            #[cfg_attr(
                not(target_arch = "x86_64"),
                expect(unused_mut, reason = "only the x86-64 arms are pushed")
            )]
            let mut arms = vec![("detected", HeightPass::new())];
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    arms.push(("avx2", HeightPass::Avx2));
                }
                if avx512::detected() {
                    arms.push(("avx512", HeightPass::Avx512));
                }
            }
            for (name, arm) in &arms {
                let mut detected_rows = vec![0_u8; out_h * out_w * C];
                arm.rows(&portable, 0, &kernel, out_w * C, 0, &mut detected_rows);
                assert_same_bytes(
                    &detected_rows,
                    &portable_rows,
                    &format!("height pass {name}, {C} channels, {what}"),
                );
            }
        }
        for quantization in QUANTIZATIONS {
            for (f, filter) in [
                PilResizeFilter::Bicubic,
                PilResizeFilter::Lanczos,
                PilResizeFilter::Bilinear,
            ]
            .into_iter()
            .enumerate()
            {
                for (seed, &case) in PIL_PASS_CASES.iter().enumerate() {
                    let (in_w, in_h, out_w, out_h) = case;
                    let what = format!(
                        "{quantization:?} taps, filter {f}: {in_w}x{in_h} -> {out_w}x{out_h}"
                    );
                    check::<3>(
                        &gradient_rgb(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<4>(
                        &gradient_rgba(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<1>(
                        &gradient_grey(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                }
            }
        }
    }

    #[test]
    fn a_large_colour_image_on_the_avx2_rows_trails_the_generic_resizer() {
        let above = BILINEAR_TRAILS_ABOVE + 1;
        assert!(trails_generic(true, false, above));
        assert!(!trails_generic(true, false, BILINEAR_TRAILS_ABOVE));
        assert!(!trails_generic(true, true, above));
        assert!(!trails_generic(false, false, above));
        #[cfg(target_arch = "x86_64")]
        {
            let kernel = FixedKernel::new(
                8,
                4,
                PilResizeFilter::Bilinear,
                KernelQuantization::TorchUint8,
            );
            let picked = matches!(WidthPass::new::<3>(&kernel), WidthPass::Avx2(_));
            assert_eq!(WidthPass::runs_avx2_rows(), picked);
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert!(!WidthPass::runs_avx2_rows());
    }

    fn pil_resample_horizontal<const C: usize>(
        src: &[u8],
        rows: usize,
        in_w: usize,
        out_w: usize,
        kernel: &FixedKernel,
        buffers: Buffers,
    ) -> Vec<u8> {
        let mut out = buffers.output(rows * out_w * C);
        let pass = &WidthPass::new::<C>(kernel);
        pil_resample_horizontal_into::<C>(src, rows, in_w, out_w, (kernel, pass), None, &mut out);
        out
    }

    fn pil_resample_both<const C: usize>(
        src: &[u8],
        (in_w, in_h): (usize, usize),
        (out_w, out_h): (usize, usize),
        (width, height): (&FixedKernel, &FixedKernel),
        band_bytes: usize,
        buffers: Buffers,
    ) -> Vec<u8> {
        let mut out = buffers.output(out_h * out_w * C);
        let width = (width, &WidthPass::new::<C>(width), height);
        pil_resample_both_into::<C>(
            src,
            ((in_w, in_h), (out_w, out_h)),
            width,
            (band_bytes, buffers, None),
            None,
            &mut out,
        );
        out
    }

    fn kept_set(kept: &KeptKernels, key: &KernelKey) -> Option<Arc<ResampleKernels>> {
        let state = kept
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let set = state.sets.iter().flatten().find(|set| set.key == *key);
        set.map(|set| Arc::clone(&set.kernels))
    }

    fn kept_keys(kept: &KeptKernels) -> Vec<KernelKey> {
        let state = kept
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let sets: Vec<&KeptSet> = state.sets.iter().flatten().collect();
        let filled = state.sets.iter().take_while(|set| set.is_some()).count();
        assert_eq!(
            filled,
            sets.len(),
            "the kept sets fill the slots from the front"
        );
        assert!(sets.iter().map(|set| set.bytes).sum::<usize>() <= kept.most_bytes);
        for set in &sets {
            assert_eq!(set.bytes, set.kernels.held_bytes());
        }
        sets.iter().map(|set| set.key).collect()
    }

    fn key_of<const C: usize>(
        ((in_w, in_h), (out_w, out_h)): ((usize, usize), (usize, usize)),
        kernel: (PilResizeFilter, KernelQuantization),
    ) -> KernelKey {
        let [in_w, in_h, out_w, out_h] = [in_w, in_h, out_w, out_h].map(|side| side as u32);
        KernelKey::of::<C>(((in_w, in_h), (out_w, out_h)), kernel)
    }

    fn fresh_resample<const C: usize>(data: &[u8], key: &KernelKey) -> Vec<u8> {
        let (source, target) = key.sides();
        let mut out = vec![0_u8; target.0 * target.1 * C];
        let kernels = ResampleKernels::new::<C>(key);
        kernels.resample_into::<C>(data, source, target, Buffers::Fresh, &mut out);
        out
    }

    #[test]
    fn a_kept_set_of_kernels_resamples_the_bytes_of_a_fresh_one() {
        fn check<const C: usize>(
            data: &[u8],
            (in_w, in_h, out_w, out_h): (usize, usize, usize, usize),
            kernel: (PilResizeFilter, KernelQuantization),
            what: &str,
        ) {
            let (filter, quantization) = kernel;
            let expected = per_sample_reference_channels::<C>(
                data,
                in_w,
                in_h,
                out_w,
                out_h,
                filter,
                quantization,
            );
            let kept = KeptKernels::new(KEPT_BYTES);
            let sizes = ((in_w, in_h), (out_w, out_h));
            let key = key_of::<C>(sizes, kernel);
            for (call, buffers) in [
                Buffers::Fresh,
                Buffers::Pooled,
                Buffers::Fresh,
                Buffers::Pooled,
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(
                    kept_set(&kept, &key).is_some(),
                    call >= 2,
                    "{C} channels, {what}: kept before call {call}"
                );
                let mut out = vec![0_u8; out_w * out_h * C];
                kept.resample_into::<C>(
                    &key_of::<C>(sizes, kernel),
                    data,
                    sizes,
                    buffers,
                    &mut out,
                );
                assert_same_bytes(
                    &out,
                    &expected,
                    &format!("call {call}, {C} channels, {what}"),
                );
            }
            for _ in 0..3 {
                let (in_w, in_h, out_w, out_h) =
                    (in_w as u32, in_h as u32, out_w as u32, out_h as u32);
                let out =
                    resize_pil_bytes::<C>(data, in_w, in_h, out_w, out_h, filter, quantization);
                assert_same_bytes(&out, &expected, &format!("process, {C} channels, {what}"));
            }
        }
        use crate::vision::execution::POOL_TESTS;
        let _serial = POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        const CASES: [(usize, usize, usize, usize); 8] = [
            (37, 23, 64, 32),
            (33, 17, 7, 5),
            (31, 23, 31, 17),
            (31, 17, 31, 23),
            (31, 23, 19, 23),
            (19, 23, 31, 23),
            (64, 5, 9, 5),
            (300, 4, 97, 4),
        ];
        for quantization in [KernelQuantization::Pillow, KernelQuantization::TorchUint8] {
            for filter in [
                PilResizeFilter::Bicubic,
                PilResizeFilter::Lanczos,
                PilResizeFilter::Bilinear,
            ] {
                for (seed, &case) in CASES.iter().enumerate() {
                    let (in_w, in_h, out_w, out_h) = case;
                    let what =
                        format!("{quantization:?} {filter:?}: {in_w}x{in_h} -> {out_w}x{out_h}");
                    let kernel = (filter, quantization);
                    check::<3>(&gradient_rgb(in_w, in_h, seed), case, kernel, &what);
                    check::<4>(&gradient_rgba(in_w, in_h, seed), case, kernel, &what);
                    check::<1>(&gradient_grey(in_w, in_h, seed), case, kernel, &what);
                }
            }
            use crate::vision::execution::PARALLEL_MIN_BYTES;

            let pooled = (1024, 768, 960, 720);
            assert!(
                pil_both_work_bytes(
                    pooled.0 * pooled.1 * 3,
                    pooled.2 * pooled.3 * 3,
                    PIL_RESAMPLE_REF_TAPS,
                ) >= PARALLEL_MIN_BYTES
            );
            let pooled_data = gradient_rgb(pooled.0, pooled.1, 11);
            check::<3>(
                &pooled_data,
                pooled,
                (PilResizeFilter::Bicubic, quantization),
                &format!("{quantization:?} Bicubic pooled: 1024x768 -> 960x720"),
            );
        }
    }

    #[test]
    fn a_key_that_differs_in_one_field_gets_the_bytes_of_its_own_kernels() {
        fn run<const C: usize>(kept: &KeptKernels, key: &KernelKey, seed: usize) {
            let (source, target) = key.sides();
            let data = match C {
                1 => gradient_grey(source.0, source.1, seed),
                3 => gradient_rgb(source.0, source.1, seed),
                _ => gradient_rgba(source.0, source.1, seed),
            };
            let expected = fresh_resample::<C>(&data, key);
            for call in 0..3 {
                let mut out = vec![0_u8; target.0 * target.1 * C];
                kept.resample_into::<C>(key, &data, (source, target), Buffers::Fresh, &mut out);
                assert_same_bytes(&out, &expected, &format!("{key:?}, call {call}"));
            }
        }
        let base = KernelKey::of::<3>(
            ((41, 29), (23, 17)),
            (PilResizeFilter::Bicubic, KernelQuantization::Pillow),
        );
        let mut variants = vec![
            (
                KernelKey {
                    channels: 1,
                    ..base
                },
                1,
            ),
            (
                KernelKey {
                    channels: 4,
                    ..base
                },
                4,
            ),
        ];
        for key in [
            KernelKey {
                source: (42, 29),
                ..base
            },
            KernelKey {
                source: (41, 30),
                ..base
            },
            KernelKey {
                target: (24, 17),
                window: (0, 0, 24, 17),
                ..base
            },
            KernelKey {
                target: (23, 18),
                window: (0, 0, 23, 18),
                ..base
            },
            KernelKey {
                filter: PilResizeFilter::Lanczos,
                ..base
            },
            KernelKey {
                filter: PilResizeFilter::Bilinear,
                ..base
            },
            KernelKey {
                quantization: KernelQuantization::TorchUint8,
                ..base
            },
        ] {
            variants.push((key, 3));
        }
        for (seed, (variant, channels)) in variants.into_iter().enumerate() {
            assert_ne!(variant, base);
            let kept = KeptKernels::new(KEPT_BYTES);
            run::<3>(&kept, &base, seed);
            let first = kept_set(&kept, &base).expect("the base set is kept");
            match channels {
                1 => run::<1>(&kept, &variant, seed),
                4 => run::<4>(&kept, &variant, seed),
                _ => run::<3>(&kept, &variant, seed),
            }
            let other = kept_set(&kept, &variant).expect("the variant's set is kept");
            assert!(
                !Arc::ptr_eq(&first, &other),
                "{variant:?} shares the base's set"
            );
            assert_eq!(kept_keys(&kept), [variant, base]);
            for key in [base, variant] {
                let set = kept_set(&kept, &key).expect("kept");
                let arm = match &set.width {
                    None => key.arm,
                    Some((_, WidthPass::Portable)) => WidthArm::Portable,
                    #[cfg(target_arch = "x86_64")]
                    Some((_, WidthPass::Avx2(_))) => WidthArm::Avx2,
                    #[cfg(target_arch = "x86_64")]
                    Some((_, WidthPass::Avx512(_))) => WidthArm::Avx512,
                };
                assert_eq!(arm, key.arm, "{key:?}");
                assert_eq!(key.arm, WidthArm::here());
            }
        }
    }

    #[test]
    fn a_window_that_differs_in_one_field_gets_the_bytes_of_its_own_kernels() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8);
        let sizes = ((41, 29), (23, 17));
        let data = gradient_rgb(41, 29, 11);
        let whole = fresh_resample::<3>(&data, &KernelKey::of::<3>(sizes, kernel));
        let kept = KeptKernels::new(KEPT_BYTES);
        let windows = [
            (3, 2, 9, 7),
            (4, 2, 9, 7),
            (3, 3, 9, 7),
            (3, 2, 10, 7),
            (3, 2, 9, 8),
        ];
        for window in windows {
            let key = KernelKey::of_window::<3>(sizes, window, kernel);
            let (x, y, w, h) = <[u32; 4]>::from(window).map(|side| side as usize).into();
            for call in 0..3 {
                let mut out = vec![0_u8; w * h * 3];
                kept.resample_into::<3>(&key, &data, ((41, 29), (w, h)), Buffers::Fresh, &mut out);
                let expected = crop_bytes::<3>(&whole, 23, (x, y, w, h));
                assert_same_bytes(&out, &expected, &format!("{window:?}, call {call}"));
            }
            assert_eq!(kept_keys(&kept)[0], key);
        }
        assert_eq!(kept_keys(&kept).len(), KEPT_SETS);
    }

    #[test]
    fn the_kept_kernels_hold_the_sets_met_again_within_their_bounds() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = |width| key_of::<3>(((width, 40), (32, 32)), kernel);
        let meet = |kept: &KeptKernels, width: usize| match kept.find(&key(width)) {
            Found::Kept(_) => "kept",
            Found::Again => {
                kept.keep(
                    key(width),
                    &Arc::new(ResampleKernels::new::<3>(&key(width))),
                );
                "again"
            }
            Found::Not => "not",
        };
        let kept = KeptKernels::new(1 << 30);
        for width in 100..106 {
            assert_eq!(meet(&kept, width), "not");
            assert_eq!(meet(&kept, width), "again");
            assert_eq!(meet(&kept, width), "kept");
        }
        let last: Vec<_> = (102..106).rev().map(key).collect();
        assert_eq!(kept_keys(&kept), last);
        assert_eq!(meet(&kept, 102), "kept");
        assert_eq!(kept_keys(&kept)[0], key(102));
        for width in 200..210 {
            assert_eq!(meet(&kept, width), "not");
        }
        assert_eq!(kept_keys(&kept).len(), KEPT_SETS);
        assert_eq!(kept_keys(&kept)[0], key(102));
        assert_eq!(meet(&kept, 209), "again");
        assert_eq!(kept_keys(&kept)[0], key(209));
        assert_eq!(meet(&kept, 200), "not");

        let one_set = ResampleKernels::new::<3>(&key(100)).held_bytes();
        let kept = KeptKernels::new(2 * one_set + one_set / 2);
        for width in [100, 101, 102] {
            meet(&kept, width);
            meet(&kept, width);
        }
        assert_eq!(kept_keys(&kept), [key(102), key(101)]);
        let large = KernelKey::of::<3>(((2000, 40), (32, 32)), kernel);
        assert!(ResampleKernels::new::<3>(&large).held_bytes() > kept.most_bytes);
        for _ in 0..3 {
            let data = gradient_rgb(2000, 40, 1);
            let mut out = vec![0_u8; 32 * 32 * 3];
            kept.resample_into::<3>(&large, &data, large.sides(), Buffers::Fresh, &mut out);
            assert_same_bytes(&out, &fresh_resample::<3>(&data, &large), "large");
        }
        assert_eq!(kept_keys(&kept), [key(102), key(101)]);

        assert_eq!(KEPT_KERNELS.most_bytes, KEPT_BYTES);
    }

    #[test]
    fn the_largest_sets_are_kept_or_refused_by_their_bytes() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let bytes = |key: &KernelKey| ResampleKernels::new::<3>(key).held_bytes();
        let release = KernelKey::of::<3>(((7680, 4320), (3584, 2016)), kernel);
        for filter in [
            PilResizeFilter::Bicubic,
            PilResizeFilter::Lanczos,
            PilResizeFilter::Bilinear,
        ] {
            let release = KernelKey { filter, ..release };
            for arm in arms() {
                let set = set_on_arm(&release, arm).held_bytes();
                assert!(4 * set <= KEPT_BYTES, "{filter:?} on {arm:?}: {set} bytes");
            }
        }
        let widest = KernelKey::of::<3>(((1_000_000, 16), (1_000, 16)), kernel);
        assert!(bytes(&widest) > KEPT_BYTES);
        let kept = KeptKernels::new(KEPT_BYTES);
        for key in [
            release,
            KernelKey::of::<3>(((100_000, 16), (1_000, 16)), kernel),
            KernelKey::of::<3>(((100_000, 16), (1_100, 16)), kernel),
            release,
            widest,
            KernelKey::of::<3>(((200_000, 16), (1_000, 16)), kernel),
        ] {
            let before = kept_keys(&kept);
            kept.shared::<3>(key);
            let after = kept_keys(&kept);
            if bytes(&key) <= KEPT_BYTES {
                assert_eq!(after[0], key);
                assert!(before
                    .iter()
                    .filter(|kept| **kept != key)
                    .take(after.len() - 1)
                    .eq(&after[1..]));
            } else {
                assert_eq!(after, before, "a set past the bound is not kept");
            }
        }
    }

    #[test]
    fn a_poisoned_lock_keeps_its_sets() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = KernelKey::of::<3>(((41, 29), (23, 17)), kernel);
        let kept = Arc::new(KeptKernels::new(KEPT_BYTES));
        let first = kept.shared::<3>(key);
        let holder = Arc::clone(&kept);
        let panicked = std::thread::spawn(move || {
            let _state = holder.state.lock().unwrap();
            panic!("a holder panics");
        })
        .join();
        assert!(panicked.is_err());
        assert!(kept.state.is_poisoned());
        let Found::Kept(again) = kept.find(&key) else {
            panic!("the kept set is lost to the poisoned lock");
        };
        assert!(Arc::ptr_eq(&first, &again));
        let data = gradient_rgb(41, 29, 3);
        let mut out = vec![0_u8; 23 * 17 * 3];
        kept.resample_into::<3>(&key, &data, key.sides(), Buffers::Fresh, &mut out);
        assert_same_bytes(&out, &fresh_resample::<3>(&data, &key), "poisoned");
    }

    #[test]
    fn a_held_lock_builds_a_set_for_the_call_alone() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = KernelKey::of::<3>(((41, 29), (23, 17)), kernel);
        let kept = Arc::new(KeptKernels::new(KEPT_BYTES));
        let data = gradient_rgb(41, 29, 5);
        let expected = fresh_resample::<3>(&data, &key);
        use std::{sync::mpsc, time::Duration};

        let held = kept.state.lock().unwrap();
        let (done, ended) = mpsc::channel();
        let caller = {
            let kept = Arc::clone(&kept);
            std::thread::spawn(move || {
                let mut found = Vec::new();
                for _ in 0..3 {
                    found.push(matches!(kept.find(&key), Found::Not));
                    let mut out = vec![0_u8; 23 * 17 * 3];
                    kept.resample_into::<3>(&key, &data, key.sides(), Buffers::Fresh, &mut out);
                    assert_same_bytes(&out, &expected, "held");
                }
                done.send(found).unwrap();
            })
        };
        let found = ended.recv_timeout(Duration::from_secs(60));
        drop(held);
        caller.join().unwrap();
        let found = found.expect("a call waited for the held lock");
        assert_eq!(found, [true; 3], "a call found the held lock free");
        assert_eq!(kept_keys(&kept), []);
    }

    #[test]
    fn the_lock_is_free_when_the_kernels_are_handed_over() {
        fn check<const C: usize>(seed: usize) {
            let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
            let key_of_width = |width| KernelKey::of::<C>(((width, 29), (23, 17)), kernel);
            let kept = KeptKernels::new(KEPT_BYTES);
            let image = gradient_of::<C>(43, 29, seed);
            let kept_key = key_of_width(41);
            for _ in 0..2 {
                kept.with_kernels::<C, _>(&kept_key, |_| ());
            }
            let kept_kernels = kept_set(&kept, &kept_key).expect("kept");
            assert!(matches!(kept.find(&key_of_width(43)), Found::Not));
            for (width, what) in [(41, "kept"), (43, "met again"), (42, "met once")] {
                let key = key_of_width(width);
                let data = crop_bytes::<C>(&image, 43, (0, 0, width as usize, 29));
                let expected = fresh_resample::<C>(&data, &key);
                let (source, target) = key.sides();
                let mut out = vec![0_u8; target.0 * target.1 * C];
                let other = kept.with_kernels::<C, _>(&key, |kernels| {
                    let other = std::thread::scope(|scope| {
                        scope
                            .spawn(|| {
                                let free = kept.state.try_lock().is_ok();
                                let found = match kept.find(&kept_key) {
                                    Found::Kept(set) => Arc::ptr_eq(&set, &kept_kernels),
                                    Found::Again | Found::Not => false,
                                };
                                (free, found)
                            })
                            .join()
                            .unwrap()
                    });
                    kernels.resample_into::<C>(&data, source, target, Buffers::Fresh, &mut out);
                    other
                });
                assert_eq!(
                    other,
                    (true, true),
                    "{C} channels, {what}: the lock is free, the kept set found"
                );
                assert_same_bytes(&out, &expected, &format!("{C} channels, {what}"));
            }
        }
        check::<1>(9);
        check::<3>(10);
        check::<4>(11);
    }

    fn gradient_of<const C: usize>(w: usize, h: usize, seed: usize) -> Vec<u8> {
        match C {
            1 => gradient_grey(w, h, seed),
            3 => gradient_rgb(w, h, seed),
            _ => gradient_rgba(w, h, seed),
        }
    }

    fn arms() -> Vec<WidthArm> {
        #[cfg(target_arch = "x86_64")]
        {
            vec![WidthArm::Portable, WidthArm::Avx2, WidthArm::Avx512]
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            vec![WidthArm::Portable]
        }
    }

    fn set_on_arm(key: &KernelKey, arm: WidthArm) -> ResampleKernels {
        fn layout(
            #[cfg_attr(not(target_arch = "x86_64"), expect(unused_variables))] kernel: &FixedKernel,
            arm: WidthArm,
        ) -> WidthPass {
            match arm {
                WidthArm::Portable => WidthPass::Portable,
                #[cfg(target_arch = "x86_64")]
                WidthArm::Avx2 => WidthPass::Avx2(SplitTaps::of_width::<3>(kernel)),
                #[cfg(target_arch = "x86_64")]
                WidthArm::Avx512 => WidthPass::Avx512(Avx512Taps::new::<3>(kernel)),
            }
        }
        let mut set = ResampleKernels::new::<3>(key);
        if let Some((kernel, pass)) = &mut set.width {
            *pass = layout(kernel, arm);
        }
        set
    }

    #[test]
    fn a_set_s_bytes_are_its_buffers_capacity() {
        fn grow<T>(set: &mut ResampleKernels, values: fn(&mut ResampleKernels) -> &mut Vec<T>) {
            let before = set.heap_bytes();
            let room = values(set).capacity();
            values(set).reserve_exact(room + 64);
            let added = (values(set).capacity() - room) * size_of::<T>();
            assert!(added > 0);
            assert_eq!(
                set.heap_bytes(),
                before + added,
                "{}",
                std::any::type_name::<T>()
            );
        }
        fn width(set: &mut ResampleKernels) -> &mut FixedKernel {
            &mut set.width.as_mut().expect("the width changes").0
        }
        fn height(set: &mut ResampleKernels) -> &mut FixedKernel {
            set.height.as_mut().expect("the height changes")
        }
        fn pass(set: &mut ResampleKernels) -> &mut WidthPass {
            &mut set.width.as_mut().expect("the width changes").1
        }
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let keys = [((41, 29), (23, 17)), ((300, 29), (7, 17))];
        let mut layouts = Vec::new();
        for sizes in keys {
            for arm in arms() {
                let mut set = set_on_arm(&KernelKey::of::<3>(sizes, kernel), arm);
                grow(&mut set, |set| &mut width(set).bounds);
                grow(&mut set, |set| &mut width(set).taps.values);
                grow(&mut set, |set| &mut width(set).taps.starts);
                grow(&mut set, |set| &mut height(set).bounds);
                grow(&mut set, |set| &mut height(set).taps.values);
                grow(&mut set, |set| &mut height(set).taps.starts);
                match pass(&mut set) {
                    WidthPass::Portable => layouts.push("portable"),
                    #[cfg(target_arch = "x86_64")]
                    WidthPass::Avx2(_) => {
                        fn split(set: &mut ResampleKernels) -> &mut SplitTaps {
                            let WidthPass::Avx2(split) = pass(set) else {
                                panic!("the AVX2 layout");
                            };
                            split
                        }
                        grow(&mut set, |set| &mut split(set).hi);
                        grow(&mut set, |set| &mut split(set).lo);
                        grow(&mut set, |set| &mut split(set).wide);
                        grow(&mut set, |set| &mut split(set).fours);
                        layouts.push("avx2");
                    }
                    #[cfg(target_arch = "x86_64")]
                    WidthPass::Avx512(Avx512Taps::Groups(_)) => {
                        fn groups(set: &mut ResampleKernels) -> &mut GroupTaps {
                            let WidthPass::Avx512(Avx512Taps::Groups(groups)) = pass(set) else {
                                panic!("the grouped AVX-512 layout");
                            };
                            groups
                        }
                        grow(&mut set, |set| &mut groups(set).table);
                        grow(&mut set, |set| &mut groups(set).steps);
                        layouts.push("avx512 groups");
                    }
                    #[cfg(target_arch = "x86_64")]
                    WidthPass::Avx512(Avx512Taps::Long(_)) => {
                        fn long(set: &mut ResampleKernels) -> &mut LongTaps {
                            let WidthPass::Avx512(Avx512Taps::Long(long)) = pass(set) else {
                                panic!("the long AVX-512 layout");
                            };
                            long
                        }
                        grow(&mut set, |set| &mut long(set).table);
                        layouts.push("avx512 long");
                    }
                }
            }
        }
        layouts.sort_unstable();
        layouts.dedup();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(
            layouts,
            ["avx2", "avx512 groups", "avx512 long", "portable"]
        );
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(layouts, ["portable"]);
    }

    #[test]
    fn a_set_pushed_out_is_returned_to_the_caller_and_found_no_more() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = |width| key_of::<3>(((width, 40), (32, 32)), kernel);
        let set = |width| Arc::new(ResampleKernels::new::<3>(&key(width)));
        for (most_bytes, pushing) in [(1 << 30, 104), (0, 102)] {
            let one_set = set(100).held_bytes();
            let most_bytes = if most_bytes == 0 {
                2 * one_set + one_set / 2
            } else {
                most_bytes
            };
            let kept = KeptKernels::new(most_bytes);
            let first = set(100);
            assert!(kept.keep(key(100), &first).iter().all(Option::is_none));
            for width in 101..pushing {
                assert!(kept
                    .keep(key(width), &set(width))
                    .iter()
                    .all(Option::is_none));
            }
            assert_eq!(Arc::strong_count(&first), 2);
            let pushed = kept.keep(key(pushing), &set(pushing));
            let out: Vec<&KeptSet> = pushed.iter().flatten().collect();
            assert_eq!(out.len(), 1, "one set pushed out by {pushing}");
            assert_eq!(out[0].key, key(100));
            assert!(Arc::ptr_eq(&out[0].kernels, &first));
            assert!(
                !matches!(kept.find(&key(100)), Found::Kept(_)),
                "a pushed-out set is found"
            );
            drop(pushed);
            assert_eq!(Arc::strong_count(&first), 1, "a pushed-out set lives on");
            assert!(!kept_keys(&kept).contains(&key(100)));
        }
    }

    #[test]
    fn a_set_pushed_out_through_the_entry_is_dropped_by_it() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = |width| key_of::<3>(((width, 40), (32, 32)), kernel);
        let kept = KeptKernels::new(KEPT_BYTES);
        let meet = |width| kept.with_kernels::<3, _>(&key(width), |_| ());
        for width in 100..104 {
            meet(width);
            meet(width);
        }
        let first = kept_set(&kept, &key(100)).expect("kept");
        meet(104);
        meet(104);
        let held = kept_keys(&kept);
        assert_eq!(held, [104, 103, 102, 101].map(key));
        let state = kept.state.lock().unwrap();
        let bytes: usize = state.sets.iter().flatten().map(|kept| kept.bytes).sum();
        drop(state);
        assert!(bytes <= KEPT_BYTES);
        assert!(
            !matches!(kept.find(&key(100)), Found::Kept(_)),
            "a pushed-out set is found"
        );
        assert_eq!(Arc::strong_count(&first), 1, "a pushed-out set lives on");
    }

    #[test]
    fn keeping_a_key_takes_only_that_key_off_the_keys_met_once() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = |width| key_of::<3>(((width, 40), (32, 32)), kernel);
        for kept_one in [100, 101, 102] {
            let kept = KeptKernels::new(KEPT_BYTES);
            for width in [100, 101, 102] {
                assert!(matches!(kept.find(&key(width)), Found::Not));
            }
            drop(kept.keep(
                key(kept_one),
                &Arc::new(ResampleKernels::new::<3>(&key(kept_one))),
            ));
            let seen = kept.state.lock().unwrap().seen;
            assert!(
                !seen.contains(&Some(key(kept_one))),
                "{kept_one} still met once"
            );
            for width in [100, 101, 102]
                .into_iter()
                .filter(|width| *width != kept_one)
            {
                assert!(seen.contains(&Some(key(width))), "{width} left the list");
                assert!(
                    matches!(kept.find(&key(width)), Found::Again),
                    "{width} treated as new"
                );
            }
        }
    }

    #[test]
    fn a_clip_takes_no_slot_of_the_keys_met_once() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let key = |width| key_of::<3>(((width, 40), (32, 32)), kernel);
        for clips in [&[200][..], &[200, 201], &[201, 200]] {
            let kept = KeptKernels::new(KEPT_BYTES);
            for width in [100, 101, 102, 103] {
                assert!(matches!(kept.find(&key(width)), Found::Not));
            }
            for &clip in clips {
                let set = kept.shared::<3>(key(clip));
                assert!(Arc::ptr_eq(
                    &set,
                    &kept_set(&kept, &key(clip)).expect("kept")
                ));
            }
            for width in [100, 101, 102, 103] {
                assert!(
                    matches!(kept.find(&key(width)), Found::Again),
                    "clips {clips:?}: {width} pushed off the keys met once"
                );
            }
        }
        let kept = KeptKernels::new(KEPT_BYTES);
        for width in [100, 101, 102] {
            assert!(matches!(kept.find(&key(width)), Found::Not));
        }
        drop(kept.shared::<3>(key(101)));
        let seen = kept.state.lock().unwrap().seen;
        assert_eq!(seen, [Some(key(102)), Some(key(100)), None, None]);
    }

    #[test]
    fn a_set_is_charged_its_buffers_and_its_own_allocation() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let block = size_of::<(AtomicUsize, AtomicUsize, ResampleKernels)>();
        assert!(block > size_of::<ResampleKernels>());
        let tall = key_of::<3>(((1, 1_048_568), (1, 1)), kernel);
        let set = Arc::new(ResampleKernels::new::<3>(&tall));
        if cfg!(target_pointer_width = "64") {
            assert_eq!(set.heap_bytes(), KEPT_BYTES);
        }
        assert_eq!(set.held_bytes(), set.heap_bytes() + block);
        let kept = KeptKernels::new(KEPT_BYTES);
        assert!(kept.keep(tall, &set).iter().all(Option::is_none));
        assert_eq!(
            kept_keys(&kept),
            [],
            "a set past the bound with its block is kept"
        );
        let small = key_of::<3>(((100, 40), (32, 32)), kernel);
        let set = Arc::new(ResampleKernels::new::<3>(&small));
        let exact = KeptKernels::new(set.held_bytes());
        drop(exact.keep(small, &set));
        assert_eq!(
            kept_keys(&exact),
            [small],
            "a set of exactly the bound is refused"
        );
    }

    #[test]
    fn pil_banded_passes_carry_rows_between_bands() {
        fn check<const C: usize>(
            data: &[u8],
            (in_w, in_h, out_w, out_h): (usize, usize, usize, usize),
            filter: PilResizeFilter,
            quantization: KernelQuantization,
            what: &str,
        ) {
            let width = FixedKernel::new(in_w, out_w, filter, quantization);
            let height = FixedKernel::new(in_h, out_h, filter, quantization);
            let expected = per_sample_reference_channels::<C>(
                data,
                in_w,
                in_h,
                out_w,
                out_h,
                filter,
                quantization,
            );
            let row_len = out_w * C;
            for band_bytes in [
                0,
                row_len,
                3 * row_len,
                17 * row_len,
                PIL_BAND_BYTES,
                usize::MAX,
            ] {
                let actual = pil_resample_both::<C>(
                    data,
                    (in_w, in_h),
                    (out_w, out_h),
                    (&width, &height),
                    band_bytes,
                    Buffers::Fresh,
                );
                assert_same_bytes(
                    &actual,
                    &expected,
                    &format!("{C} channels, {what}, bands of {band_bytes} bytes"),
                );
                let pooled = pil_resample_both::<C>(
                    data,
                    (in_w, in_h),
                    (out_w, out_h),
                    (&width, &height),
                    band_bytes,
                    Buffers::Pooled,
                );
                assert_same_bytes(
                    &pooled,
                    &expected,
                    &format!("{C} channels, {what}, pooled bands of {band_bytes} bytes"),
                );
            }
        }
        for quantization in QUANTIZATIONS {
            for (f, filter) in [
                PilResizeFilter::Bicubic,
                PilResizeFilter::Lanczos,
                PilResizeFilter::Bilinear,
            ]
            .into_iter()
            .enumerate()
            {
                for (seed, &case) in PIL_PASS_CASES.iter().enumerate() {
                    let (in_w, in_h, out_w, out_h) = case;
                    if in_w == out_w || in_h == out_h {
                        continue;
                    }
                    let seed = seed * 17 + f * 103;
                    let what = format!(
                        "{quantization:?} taps, filter {f}: {in_w}x{in_h} -> {out_w}x{out_h}"
                    );
                    check::<3>(
                        &gradient_rgb(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<4>(
                        &gradient_rgba(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                    check::<1>(
                        &gradient_grey(in_w, in_h, seed),
                        case,
                        filter,
                        quantization,
                        &what,
                    );
                }
            }
        }
    }

    #[test]
    fn pooled_banded_passes_overwrite_poisoned_bands_across_all_roads() {
        use crate::{
            buffer_pool::{self, BufferPool},
            vision::execution,
        };

        static BAND_POOL: BufferPool = BufferPool::new();
        let shapes: [(usize, usize, usize, usize, usize, usize); 26] = [
            // 1-row bands, tight budgets, oversized bands, upscales, downscales, >7x long kernel, C = 1, 3, 4.
            (1, 31, 29, 17, 13, 17),
            (1, 31, 29, 17, 13, 0),
            (1, 13, 11, 29, 25, usize::MAX),
            (1, 64, 48, 32, 24, 32),
            (1, 37, 41, 23, 19, 3 * 23),
            (1, 19, 23, 37, 41, PIL_BAND_BYTES),
            (1, 53, 39, 53, 21, PIL_BAND_BYTES),
            (1, 53, 39, 21, 39, PIL_BAND_BYTES),
            (3, 31, 29, 17, 13, 17 * 3),
            (3, 31, 29, 17, 13, 0),
            (3, 13, 11, 29, 25, usize::MAX),
            (3, 64, 48, 32, 24, 32 * 3),
            (3, 80, 60, 48, 36, 3 * 48 * 3),
            (3, 19, 23, 37, 41, PIL_BAND_BYTES),
            (3, 256, 256, 252, 252, PIL_BAND_BYTES),
            (3, 53, 39, 53, 21, PIL_BAND_BYTES),
            (3, 53, 39, 21, 39, PIL_BAND_BYTES),
            (3, 600, 171, 512, 100, usize::MAX),
            (3, 200, 37, 24, 19, PIL_BAND_BYTES),
            (4, 31, 29, 17, 13, 17 * 4),
            (4, 31, 29, 17, 13, 0),
            (4, 13, 11, 29, 25, usize::MAX),
            (4, 64, 48, 32, 24, 32 * 4),
            (4, 19, 23, 37, 41, PIL_BAND_BYTES),
            (4, 53, 39, 53, 21, PIL_BAND_BYTES),
            (4, 53, 39, 21, 39, PIL_BAND_BYTES),
        ];
        let roads = [
            (PilResizeFilter::Bicubic, KernelQuantization::TorchUint8),
            (PilResizeFilter::Bilinear, KernelQuantization::Pillow),
            (PilResizeFilter::Lanczos, KernelQuantization::TorchUint8),
        ];

        fn run_shape<const C: usize>(
            pool: &'static BufferPool,
            (in_w, in_h, out_w, out_h, band_bytes, idx): (usize, usize, usize, usize, usize, usize),
            (filter, quant): (PilResizeFilter, KernelQuantization),
        ) {
            let label = format!(
                "case #{idx} {filter:?}/{quant:?} C={C} {in_w}x{in_h}->{out_w}x{out_h} band_bytes={band_bytes}"
            );
            let src: Vec<u8> = (0..in_w * in_h * C)
                .map(|i| ((i.wrapping_mul(37) + idx * 13 + 7) % 251) as u8)
                .collect();
            let prev: Vec<u8> = (0..in_w * in_h * C)
                .map(|i| ((i.wrapping_mul(53) + idx * 29 + 19) % 251) as u8)
                .collect();
            let expected =
                per_sample_reference_channels::<C>(&src, in_w, in_h, out_w, out_h, filter, quant);
            let expected_prev =
                per_sample_reference_channels::<C>(&prev, in_w, in_h, out_w, out_h, filter, quant);

            buffer_pool::with_pool(pool, || {
                execution::on_caller(|| {
                    let _ = pool.trim_if_quiet();
                    let _ = pool.trim_if_quiet();
                    if in_w == out_w || in_h == out_h {
                        let mut out = vec![0xA5u8; out_w * out_h * C];
                        resize_pil_bytes_into::<C>(
                            &src,
                            (in_w as u32, in_h as u32),
                            (out_w as u32, out_h as u32),
                            (filter, quant),
                            Buffers::Pooled,
                            &mut out,
                        );
                        assert_same_bytes(&out, &expected, &format!("kept axis {label}"));
                        assert_eq!(pool.held(), 0, "{label}: kept-axis must not take a band");
                        return;
                    }

                    let width = FixedKernel::new(in_w, out_w, filter, quant);
                    let height = FixedKernel::new(in_h, out_h, filter, quant);
                    let row_len = out_w * C;
                    let window = height.bounds.iter().map(|&(_, t)| t).max().unwrap_or(0);
                    let band_rows = window
                        .max(band_bytes / row_len)
                        .saturating_add(PIL_WIDTH_ROWS - 1)
                        .min(in_h);
                    let expected_cap = buffer_pool::allocation_capacity(
                        (band_rows * row_len).max(buffer_pool::SMALLEST),
                    );

                    // Stage sentinel-poisoned buffer in `aside` so trim_if_quiet() == 0 after a
                    // call proves that the passes actually popped and returned it.
                    let poisoned = vec![0xA5u8; expected_cap];
                    let ptr = poisoned.as_ptr();
                    pool.recycle(poisoned);
                    assert_eq!(pool.held(), expected_cap, "{label}: seeded held");
                    assert_eq!(pool.trim_if_quiet(), 0, "{label}: stage poisoned in aside");

                    let mut out_a = vec![0x5Au8; out_w * out_h * C];
                    pil_resample_both_into::<C>(
                        &prev,
                        ((in_w, in_h), (out_w, out_h)),
                        (&width, &WidthPass::new::<C>(&width), &height),
                        (band_bytes, Buffers::Pooled, None),
                        None,
                        &mut out_a,
                    );
                    assert_same_bytes(&out_a, &expected_prev, &format!("out_a {label}"));
                    assert_eq!(pool.held(), expected_cap, "{label}: out_a band must return");
                    assert_eq!(
                        pool.trim_if_quiet(),
                        0,
                        "{label}: out_a must have taken the poisoned buffer from aside"
                    );

                    let mut out_b = vec![0xA5u8; out_w * out_h * C];
                    pil_resample_both_into::<C>(
                        &src,
                        ((in_w, in_h), (out_w, out_h)),
                        (&width, &WidthPass::new::<C>(&width), &height),
                        (band_bytes, Buffers::Pooled, None),
                        None,
                        &mut out_b,
                    );
                    assert_same_bytes(&out_b, &expected, &format!("out_b {label}"));
                    assert_eq!(pool.held(), expected_cap, "{label}: out_b band must return");
                    assert_eq!(
                        pool.trim_if_quiet(),
                        0,
                        "{label}: out_b must have taken the buffer from aside"
                    );
                    let reused = pool.try_take_kept_at_least(band_rows * row_len).unwrap();
                    assert_eq!(
                        reused.as_ptr(),
                        ptr,
                        "{label}: band must reuse poisoned buffer without growing"
                    );
                    assert_eq!(
                        reused.len(),
                        expected_cap,
                        "{label}: warm band must keep its seeded high-water length without clearing"
                    );
                    drop(reused);
                    let _ = pool.trim_if_quiet();
                    let _ = pool.trim_if_quiet();
                    assert_eq!(pool.held(), 0, "{label}: drained pool");

                    // Third pass over real prior-picture band bytes without debug sentinel refill.
                    let mut prior_band = Vec::new();
                    let mut out_prev_band = vec![0x5Au8; out_w * out_h * C];
                    pil_resample_both_into::<C>(
                        &prev,
                        ((in_w, in_h), (out_w, out_h)),
                        (&width, &WidthPass::new::<C>(&width), &height),
                        (band_bytes, Buffers::Fresh, Some(&mut prior_band)),
                        None,
                        &mut out_prev_band,
                    );
                    let mut out_c = vec![0xA5u8; out_w * out_h * C];
                    pil_resample_both_into::<C>(
                        &src,
                        ((in_w, in_h), (out_w, out_h)),
                        (&width, &WidthPass::new::<C>(&width), &height),
                        (band_bytes, Buffers::Fresh, Some(&mut prior_band)),
                        None,
                        &mut out_c,
                    );
                    assert_same_bytes(&out_c, &expected, &format!("out_c prior-picture {label}"));
                });
            });
        }

        for road in roads {
            for (idx, &(c, in_w, in_h, out_w, out_h, band_bytes)) in shapes.iter().enumerate() {
                match c {
                    1 => run_shape::<1>(
                        &BAND_POOL,
                        (in_w, in_h, out_w, out_h, band_bytes, idx),
                        road,
                    ),
                    3 => run_shape::<3>(
                        &BAND_POOL,
                        (in_w, in_h, out_w, out_h, band_bytes, idx),
                        road,
                    ),
                    4 => run_shape::<4>(
                        &BAND_POOL,
                        (in_w, in_h, out_w, out_h, band_bytes, idx),
                        road,
                    ),
                    _ => panic!("unexpected channel count {c}"),
                }
            }
        }
    }

    #[test]
    fn pil_avg_taps_pins_filter_scaling_on_real_kernels() {
        use crate::vision::execution::PARALLEL_MIN_BYTES;

        let cases = [
            (640, 480, 1344, 1008, PilResizeFilter::Bilinear, 2, false),
            (512, 512, 896, 896, PilResizeFilter::Bicubic, 4, false),
            (768, 768, 1024, 1024, PilResizeFilter::Bicubic, 4, true),
            (960, 720, 1440, 1080, PilResizeFilter::Bicubic, 4, true),
            (1024, 768, 1008, 756, PilResizeFilter::Bilinear, 2, false),
            (1920, 1080, 1344, 756, PilResizeFilter::Bilinear, 3, true),
            (1024, 768, 896, 896, PilResizeFilter::Bicubic, 5, true),
            (1024, 768, 672, 672, PilResizeFilter::Bicubic, 6, false),
        ];
        for (in_w, in_h, out_w, out_h, filter, want_taps, splits) in cases {
            let wk = FixedKernel::new(in_w, out_w, filter, KernelQuantization::Pillow);
            let hk = FixedKernel::new(in_h, out_h, filter, KernelQuantization::Pillow);
            let taps = pil_avg_taps(&wk, out_w, &hk, out_h);
            assert_eq!(taps, want_taps);
            let src_bytes = pil_retained_src_bytes(&wk, in_w, &hk, in_h, 3, in_w * in_h * 3);
            assert_eq!(src_bytes, in_w * in_h * 3);
            let work = pil_both_work_bytes(src_bytes, out_w * out_h * 3, taps);
            assert_eq!(work >= PARALLEL_MIN_BYTES, splits);
        }

        let wk = FixedKernel::new(
            400,
            336,
            PilResizeFilter::Bicubic,
            KernelQuantization::TorchUint8,
        );
        let hk = FixedKernel::new(
            4000,
            3360,
            PilResizeFilter::Bicubic,
            KernelQuantization::TorchUint8,
        )
        .window(1512..1848);
        let retained = pil_retained_src_bytes(&wk, 400, &hk, 4000, 3, 400 * 4000 * 3);
        assert_eq!(retained, 404 * 400 * 3);
        assert_eq!(
            pil_retained_src_bytes(&hk, 4000, &wk, 400, 3, 4000 * 400 * 3),
            400 * 404 * 3
        );
        let taps = pil_avg_taps(&wk, 336, &hk, 336);
        assert!(pil_both_work_bytes(retained, 336 * 336 * 3, taps) < PARALLEL_MIN_BYTES);
        assert!(pil_both_work_bytes(400 * 4000 * 3, 336 * 336 * 3, taps) >= PARALLEL_MIN_BYTES);
    }

    #[test]
    fn pil_kernel_sums_fit_32_bits() {
        let sizes = [1usize, 2, 3, 5, 7, 16, 100, 1000, 4096];
        for (filter, quantization) in BOUND_SWEEP_KERNELS {
            for &in_size in &sizes {
                for &out_size in &sizes {
                    let k = FixedKernel::new(in_size, out_size, filter, quantization);
                    let half = 1_i64 << (k.precision - 1);
                    let worst = k
                        .taps
                        .iter()
                        .map(|taps| taps.iter().map(|&tap| i64::from(tap).abs()).sum::<i64>())
                        .max()
                        .unwrap_or(0);
                    assert!(
                        half + 255 * worst <= i64::from(i32::MAX),
                        "{in_size} -> {out_size}: Σ|tap| {worst} overflows the 32-bit sum"
                    );
                }
            }
        }
    }

    #[test]
    fn pil_split_taps_fit_the_16_bit_lanes_and_32_bit_sums() {
        let sizes = [1usize, 2, 3, 5, 7, 16, 100, 1000, 4096];
        let (max, min) = (i64::from(i32::MAX), i64::from(i32::MIN));
        for (filter, quantization) in BOUND_SWEEP_KERNELS {
            for &in_size in &sizes {
                for &out_size in &sizes {
                    let k = FixedKernel::new(in_size, out_size, filter, quantization);
                    let half = 1_i64 << (k.precision - 1);
                    for taps in &k.taps {
                        let (mut hi_up, mut hi_down, mut lo_up, mut lo_down) =
                            (0_i64, 0_i64, 0_i64, 0_i64);
                        for &tap in taps {
                            let (hi, lo) = split_tap(tap);
                            assert_eq!(
                                (i32::from(hi) << SPLIT_LOW_BITS) + i32::from(lo),
                                tap,
                                "{in_size} -> {out_size}: tap {tap} is not its halves recombined"
                            );
                            assert!(
                                (-(1 << (SPLIT_LOW_BITS - 1))..1 << (SPLIT_LOW_BITS - 1)).contains(&lo),
                                "{in_size} -> {out_size}: low half {lo} of tap {tap} outside its bits"
                            );
                            let (hi, lo) = (i64::from(hi), i64::from(lo));
                            hi_up += hi.max(0);
                            hi_down += hi.min(0);
                            lo_up += lo.max(0);
                            lo_down += lo.min(0);
                        }
                        let what = format!("{in_size} -> {out_size}: Σ hi {hi_up} / {hi_down}, Σ lo {lo_up} / {lo_down}");
                        assert!(
                            (255 * hi_up) << SPLIT_LOW_BITS <= max
                                && (255 * hi_down) << SPLIT_LOW_BITS >= min,
                            "{what}: the shifted high partial sum leaves i32"
                        );
                        assert!(
                            half + 255 * lo_up <= max && half + 255 * lo_down >= min,
                            "{what}: the low partial sum leaves i32"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pil_tap_chunks_fit_the_bytes_and_32_bit_sums() {
        let sizes = [1usize, 2, 3, 5, 7, 16, 100, 1000, 4096];
        let (max, min) = (i64::from(i32::MAX), i64::from(i32::MIN));
        for (filter, quantization) in BOUND_SWEEP_KERNELS {
            for &in_size in &sizes {
                for &out_size in &sizes {
                    let k = FixedKernel::new(in_size, out_size, filter, quantization);
                    let half = 1_i64 << (k.precision - 1);
                    for taps in &k.taps {
                        let (mut up, mut down) = ([0_i64; 6], [0_i64; 6]);
                        for &tap in taps {
                            let [c0, c1, c2] = tap_chunks(tap);
                            assert_eq!(
                                (i32::from(c2) << 16) + (i32::from(c1) << 8) + i32::from(c0),
                                tap,
                                "{in_size} -> {out_size}: tap {tap} is not its chunks recombined"
                            );
                            let (c0, c1, c2) = (i64::from(c0), i64::from(c1), i64::from(c2));
                            let high = (c2 << CHUNK_BITS) + c1;
                            let stages = [c0, c1, c2, high, high << CHUNK_BITS, i64::from(tap)];
                            for ((up, down), coefficient) in
                                up.iter_mut().zip(&mut down).zip(stages)
                            {
                                *up += coefficient.max(0);
                                *down += coefficient.min(0);
                            }
                        }
                        for (stage, (&up, &down)) in up.iter().zip(&down).enumerate() {
                            let rounding = if stage == 0 || stage == 5 { half } else { 0 };
                            assert!(
                                rounding + 255 * up <= max && rounding + 255 * down >= min,
                                "{in_size} -> {out_size}: stage {stage} of the chunk sums leaves i32 (Σ {up} / {down})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pil_chunk_levels_follow_the_taps() {
        let levels = |tap: i32| {
            chunk_levels(&FixedKernel {
                bounds: vec![(0, 2)],
                taps: vec![vec![1, tap]].into(),
                precision: 15,
            })
        };
        assert_eq!(
            [-32_897, -32_896, 0, 32_639, 32_640].map(levels),
            [3, 2, 2, 2, 3]
        );
        for (in_size, out_size) in [(8000, 1344), (8000, 336), (4032, 336), (1024, 336)] {
            let filter = PilResizeFilter::Bilinear;
            let torch = FixedKernel::new(in_size, out_size, filter, KernelQuantization::TorchUint8);
            let pillow = FixedKernel::new(in_size, out_size, filter, KernelQuantization::Pillow);
            assert_eq!(
                (chunk_levels(&torch), chunk_levels(&pillow)),
                (2, 3),
                "{in_size} to {out_size}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_long_windows_leave_the_gather() {
        if !avx512::detected() {
            return;
        }
        let arm = |in_size, out_size| {
            let kernel = FixedKernel::new(
                in_size,
                out_size,
                PilResizeFilter::Bilinear,
                KernelQuantization::TorchUint8,
            );
            match WidthPass::new::<3>(&kernel) {
                WidthPass::Avx512(Avx512Taps::Groups(groups)) => groups.outputs,
                WidthPass::Avx512(Avx512Taps::Long(_)) => 1,
                _ => 0,
            }
        };
        assert_eq!(
            [(8000, 1344), (4032, 336), (8000, 336), (20_000, 336)].map(|(i, o)| arm(i, o)),
            [5, 4, 1, 1]
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_whole_taps_take_one_multiply_add() {
        let torch = FixedKernel::new(
            1024,
            336,
            PilResizeFilter::Bilinear,
            KernelQuantization::TorchUint8,
        );
        let rgb = SplitTaps::of_width::<3>(&torch);
        assert!(rgb.whole && rgb.hi.is_empty() && rgb.pairs.is_multiple_of(2));
        for (pairs, taps) in rgb.lo.chunks_exact(rgb.pairs).zip(&torch.taps) {
            for (k, pair) in pairs.iter().enumerate() {
                let [a, b, c, d] = pair.to_le_bytes();
                let tap = |at: usize| taps.get(at).copied().unwrap_or(0);
                assert_eq!(i32::from(i16::from_le_bytes([a, b])), tap(2 * k));
                assert_eq!(i32::from(i16::from_le_bytes([c, d])), tap(2 * k + 1));
            }
        }
        let grey = SplitTaps::of_width::<1>(&torch);
        assert!(grey.whole && grey.pairs.is_multiple_of(8));
        let pillow = FixedKernel::new(
            1024,
            336,
            PilResizeFilter::Bilinear,
            KernelQuantization::Pillow,
        );
        let split_grey = SplitTaps::of_width::<1>(&pillow);
        assert!(!split_grey.whole && split_grey.hi.len() == split_grey.lo.len());
        let split_rgb = SplitTaps::of_width::<3>(&pillow);
        assert!(
            !split_rgb.whole
                && split_rgb.hi.is_empty()
                && split_rgb.lo.len() == 2 * 336 * split_rgb.pairs
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_whole_taps_lie_wide_for_two_outputs() {
        let torch = FixedKernel::new(
            1024,
            337,
            PilResizeFilter::Bilinear,
            KernelQuantization::TorchUint8,
        );
        let rgb = SplitTaps::of_width::<3>(&torch);
        let per_two = 8 * rgb.pairs;
        assert_eq!(rgb.wide.len(), 337_usize.div_ceil(2) * per_two);
        for (two, wide) in rgb.wide.chunks_exact(per_two).enumerate() {
            for (pair, lanes) in wide.as_chunks::<8>().0.iter().enumerate() {
                let even = rgb.lo[2 * two * rgb.pairs + pair];
                let odd = rgb
                    .lo
                    .get((2 * two + 1) * rgb.pairs + pair)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(*lanes, [even, even, even, even, odd, odd, odd, odd]);
            }
        }
        assert!(SplitTaps::of_width::<1>(&torch).wide.is_empty());
        let pillow = FixedKernel::new(
            1024,
            337,
            PilResizeFilter::Bilinear,
            KernelQuantization::Pillow,
        );
        assert!(SplitTaps::of_width::<3>(&pillow).wide.is_empty());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_fours_start_within_a_byte_of_their_first() {
        let torch = |in_w, out_w| {
            FixedKernel::new(
                in_w,
                out_w,
                PilResizeFilter::Bilinear,
                KernelQuantization::TorchUint8,
            )
        };
        let kernel = torch(671, 61);
        let split = SplitTaps::of_width::<3>(&kernel);
        assert_eq!(split.fours.len(), 61 / 4);
        for (four, bounds) in split.fours.iter().zip(kernel.bounds.as_chunks::<4>().0) {
            assert_eq!(four.base as usize, bounds[0].0 * 3);
            for (step, (x0, _)) in four.steps.iter().zip(&bounds[1..]) {
                assert_eq!(four.base as usize + usize::from(*step), x0 * 3);
            }
        }
        let grey = SplitTaps::of_width::<1>(&kernel);
        assert_eq!(grey.fours.len(), 61 / 4);
        for (four, bounds) in grey.fours.iter().zip(kernel.bounds.as_chunks::<4>().0) {
            assert_eq!(four.base as usize, bounds[0].0);
            assert_eq!(four.base as usize + usize::from(four.steps[2]), bounds[3].0);
        }
        let far_kernel = torch(2440, 61);
        assert!(four_starts::<3>(&far_kernel.bounds).is_empty());
        let far = SplitTaps::of_width::<3>(&far_kernel);
        assert!(far.whole && !far.wide.is_empty());
        assert!(far.fours.is_empty());
        assert_eq!(
            four_starts::<3>(&[(1, 4), (29, 4), (57, 4), (86, 4)]),
            [FourStarts {
                base: 3,
                steps: [84, 168, 255],
            }]
        );
        assert!(four_starts::<3>(&[(1, 4), (29, 4), (57, 4), (87, 4)]).is_empty());
        assert!(four_starts::<3>(&[(5, 4), (4, 4), (6, 4), (7, 4)]).is_empty());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_whole_fours_agree_at_every_window_length() {
        fn check<const C: usize>(in_w: usize, out_w: usize) -> usize {
            let kernel = FixedKernel::new(
                in_w,
                out_w,
                PilResizeFilter::Bilinear,
                KernelQuantization::TorchUint8,
            );
            let split = SplitTaps::of_width::<C>(&kernel);
            assert!(split.whole, "{in_w} -> {out_w}");
            let groups = split.pairs / 2;
            let rows = 3;
            let data: Vec<u8> = (0..in_w * rows * C)
                .map(|i| (i * 131 + i / 7) as u8)
                .collect();
            let mut portable = vec![0_u8; rows * out_w * C];
            WidthPass::Portable.rows::<C>(
                &data,
                &kernel,
                in_w,
                out_w,
                0,
                &mut portable,
                &mut BandScratch::default(),
            );
            let mut vector = vec![0_u8; rows * out_w * C];
            WidthPass::Avx2(split).rows::<C>(
                &data,
                &kernel,
                in_w,
                out_w,
                0,
                &mut vector,
                &mut BandScratch::default(),
            );
            assert_same_bytes(
                &vector,
                &portable,
                &format!("{C} channels, {in_w} -> {out_w}, {groups} groups"),
            );
            groups
        }
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let seen: std::collections::BTreeSet<usize> = [
            73, 122, 183, 244, 305, 366, 427, 488, 549, 610, 671, 732, 793,
        ]
        .into_iter()
        .map(|in_w| {
            let groups = check::<3>(in_w, 61);
            assert_eq!(check::<4>(in_w, 61), groups);
            groups
        })
        .collect();
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [1, 2, 3, 4, 5, 6, 7]);
        let levels = [4, 12, 20, 28, 36].map(|scale| check::<1>(183 * scale, 183));
        assert_eq!(levels, [4, 8, 12, 16, 20]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_short_spans_take_one_load() {
        let narrow = |in_size, out_size| {
            let kernel = FixedKernel::new(
                in_size,
                out_size,
                PilResizeFilter::Bilinear,
                KernelQuantization::TorchUint8,
            );
            GroupTaps::new::<3>(&kernel).map(|groups| groups.narrow)
        };
        assert_eq!(
            [(1920, 1680), (4032, 1344), (4032, 336), (8000, 1344)].map(|(i, o)| narrow(i, o)),
            [Some(true), Some(true), Some(false), Some(false)]
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_group_taps_take_only_windows_that_fit_the_gather() {
        let groups = |in_size, out_size| {
            let kernel = FixedKernel::new(
                in_size,
                out_size,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            );
            (
                GroupTaps::new::<3>(&kernel).map(|groups| groups.outputs),
                GroupTaps::new::<4>(&kernel).map(|groups| groups.outputs),
            )
        };
        assert_eq!(groups(8192, 3584), (Some(5), Some(4)), "a 2.3x downscale");
        assert_eq!(groups(8192, 1344), (Some(5), Some(4)), "a 6.1x downscale");
        assert_eq!(groups(1000, 100), (Some(4), Some(3)), "a 10x downscale");
        assert_eq!(groups(64, 2000), (Some(5), Some(4)), "an upscale");
        assert_eq!(groups(2000, 13), (None, None), "a 154x downscale");
    }

    #[test]
    fn pad_to_size_pil_rgb_pastes_like_overlay() {
        for (w, h, out_w, out_h) in [
            (64u32, 48u32, 630u32, 476u32),
            (48, 64, 476, 630),
            (100, 100, 546, 546),
        ] {
            let data = gradient_rgb(w as usize, h as usize, 5);
            let color = Rgb([127, 127, 127]);
            let actual = pad_to_size_pil_rgb(&data, w, h, out_w, out_h, color).unwrap();

            let (mut target_w, mut target_h) = (out_w, out_h);
            let im_ratio = f64::from(w) / f64::from(h);
            let dest_ratio = f64::from(out_w) / f64::from(out_h);
            if im_ratio > dest_ratio {
                target_h =
                    (f64::from(h) / f64::from(w) * f64::from(out_w)).round_ties_even() as u32;
            } else if im_ratio < dest_ratio {
                target_w =
                    (f64::from(w) / f64::from(h) * f64::from(out_h)).round_ties_even() as u32;
            }
            let resized = resize_bicubic_pil_rgb(&data, w, h, target_w, target_h).unwrap();
            let mut expected = RgbImage::from_pixel(out_w, out_h, color);
            let x = (f64::from(out_w - target_w) * 0.5).round_ties_even() as i64;
            let y = (f64::from(out_h - target_h) * 0.5).round_ties_even() as i64;
            image::imageops::overlay(&mut expected, &resized, x, y);
            assert_eq!(
                (target_w, target_h) == (out_w, out_h),
                w == h,
                "{w}x{h}: the exact fit is the square case"
            );
            assert_eq!(
                actual.as_raw(),
                expected.as_raw(),
                "{w}x{h} -> {out_w}x{out_h}"
            );
        }
    }

    #[test]
    fn resize_bicubic_pil_rgb_matches_dynamic_path() {
        let (src_w, src_h) = (37u32, 23u32); // non-aligned source, non-trivial ratios
        let (out_w, out_h) = (16u32, 28u32); // downscale width, upscale height
        let mut img = RgbImage::new(src_w, src_h);
        for y in 0..src_h {
            for x in 0..src_w {
                img.put_pixel(
                    x,
                    y,
                    Rgb([
                        ((x * 7) ^ (y * 13)) as u8,
                        (x * 3 + y * 5) as u8,
                        (x + y * y) as u8,
                    ]),
                );
            }
        }
        let via_dynamic = resize_bicubic_pil(&DynamicImage::ImageRgb8(img.clone()), out_w, out_h);
        let via_bytes = resize_bicubic_pil_rgb(img.as_raw(), src_w, src_h, out_w, out_h).unwrap();
        assert_eq!(
            via_dynamic.to_rgb8().into_raw(),
            via_bytes.into_raw(),
            "raw-RGB PIL bicubic must equal DynamicImage PIL bicubic byte-for-byte"
        );
    }

    #[test]
    fn resize_bicubic_pil_rgb_skips_identity_axes_bit_exactly() {
        let (src_w, src_h) = (31u32, 23u32);
        let mut data = vec![0u8; src_w as usize * src_h as usize * 3];
        for (index, value) in data.iter_mut().enumerate() {
            *value = (index as u8).wrapping_mul(37).wrapping_add(11);
        }

        for (out_w, out_h) in [(src_w, 17), (19, src_h), (src_w, src_h)] {
            let horizontal_kernel = FixedKernel::new(
                src_w as usize,
                out_w as usize,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            );
            let horizontal = pil_resample_horizontal::<3>(
                &data,
                src_h as usize,
                src_w as usize,
                out_w as usize,
                &horizontal_kernel,
                Buffers::Fresh,
            );
            let vertical_kernel = FixedKernel::new(
                src_h as usize,
                out_h as usize,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            );
            let expected = pil_resample_vertical::<3>(
                &horizontal,
                out_h as usize,
                out_w as usize,
                &vertical_kernel,
                Buffers::Fresh,
            );
            let actual = resize_bicubic_pil_rgb(&data, src_w, src_h, out_w, out_h)
                .unwrap()
                .into_raw();

            assert_eq!(actual, expected, "identity-axis fast path changed pixels");
        }
    }

    #[test]
    fn resize_bicubic_pil_rgb_rejects_an_empty_target() {
        let data = vec![0u8; 2 * 2 * 3];
        for (out_w, out_h) in [(0, 480), (480, 0)] {
            assert!(matches!(
                resize_bicubic_pil_rgb(&data, 2, 2, out_w, out_h),
                Err(TransformError::ShapeError(_))
            ));
        }
    }

    #[test]
    fn resize_bicubic_pil_rgb_rejects_an_empty_source() {
        for (width, height) in [(0, 4), (4, 0), (0, 0)] {
            assert!(matches!(
                resize_bicubic_pil_rgb(&[], width, height, 2, 2),
                Err(TransformError::ShapeError(_))
            ));
        }
    }

    #[test]
    fn resize_bicubic_pil_rgb_rejects_wrong_length() {
        assert!(
            resize_bicubic_pil_rgb(&[0u8; 10], 4, 4, 2, 2).is_err(),
            "wrong-length RGB buffer must error, not panic"
        );
    }

    #[test]
    fn torch_uint8_quantization_scales_taps_to_int16() {
        for (in_size, out_size) in [(512, 768), (3000, 960), (64, 768), (7, 5)] {
            let pillow = FixedKernel::new(
                in_size,
                out_size,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            );
            let torch = FixedKernel::new(
                in_size,
                out_size,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            assert_eq!(pillow.precision, PIL_PRECISION_BITS);
            assert_eq!(pillow.bounds, torch.bounds, "{in_size}->{out_size}");
            assert!(
                (1..PIL_PRECISION_BITS).contains(&torch.precision),
                "{in_size}->{out_size}: precision {}",
                torch.precision
            );
            let max_tap = torch.taps.iter().flatten().copied().max().unwrap_or(0);
            assert!(
                ((1 << 14)..(1 << 15)).contains(&max_tap),
                "{in_size}->{out_size}: max tap {max_tap} at {} bits",
                torch.precision
            );
            assert!(torch
                .taps
                .iter()
                .flatten()
                .all(|&tap| i16::try_from(tap).is_ok()));
            for taps in &torch.taps {
                let sum: i64 = taps.iter().map(|&tap| i64::from(tap)).sum();
                let one = 1_i64 << torch.precision;
                assert!((sum - one).abs() <= taps.len() as i64, "{sum} vs {one}");
            }
        }
    }

    #[test]
    fn resize_bicubic_torch_aa_rgb_identity_and_errors() {
        let image = create_test_image(6, 4, Rgb([10, 20, 30]));
        let raw = image.to_rgb8().into_raw();
        let same = resize_bicubic_torch_aa_rgb(&raw, 6, 4, 6, 4).unwrap();
        assert_eq!(same.as_raw(), &raw);
        let resized = resize_bicubic_torch_aa_rgb(&raw, 6, 4, 9, 7).unwrap();
        assert_eq!(resized.dimensions(), (9, 7));
        assert!(resized.pixels().all(|pixel| *pixel == Rgb([10, 20, 30])));
        assert!(resize_bicubic_torch_aa_rgb(&raw, 6, 4, 0, 4).is_err());
        assert!(resize_bicubic_torch_aa_rgb(&raw[..10], 6, 4, 3, 2).is_err());
    }

    #[test]
    fn test_to_tensor_shape() {
        let img = create_test_image(10, 20, Rgb([255, 128, 0]));
        let tensor = to_tensor(&img);
        assert_eq!(tensor.shape(), &[3, 20, 10]); // [C, H, W]
    }

    #[test]
    fn test_to_tensor_values() {
        let img = create_test_image(2, 2, Rgb([255, 128, 0]));
        let tensor = to_tensor(&img);

        assert!((tensor[[0, 0, 0]] - 1.0).abs() < 1e-6); // R=255 -> 1.0
        assert!((tensor[[1, 0, 0]] - 0.502).abs() < 0.01); // G=128 -> ~0.5
        assert!((tensor[[2, 0, 0]] - 0.0).abs() < 1e-6); // B=0 -> 0.0
    }

    #[test]
    fn test_to_tensor_no_norm() {
        let img = create_test_image(2, 2, Rgb([255, 128, 64]));
        let tensor = to_tensor_no_norm(&img);

        assert!((tensor[[0, 0, 0]] - 255.0).abs() < 1e-6);
        assert!((tensor[[1, 0, 0]] - 128.0).abs() < 1e-6);
        assert!((tensor[[2, 0, 0]] - 64.0).abs() < 1e-6);
    }

    #[test]
    fn test_normalize() {
        let mut tensor = Array3::<f32>::from_elem((3, 2, 2), 0.5);
        let mean = [0.5, 0.5, 0.5];
        let std = [0.5, 0.5, 0.5];

        normalize(&mut tensor, &mean, &std);

        for val in &tensor {
            assert!(val.abs() < 1e-6);
        }
    }

    #[test]
    fn test_resize() {
        let img = create_test_image(100, 50, Rgb([128, 128, 128]));
        let resized = resize(&img, 50, 25, FilterType::Triangle);

        assert_eq!(resized.width(), 50);
        assert_eq!(resized.height(), 25);
    }

    #[test]
    fn test_resize_rgb_bytes_matches_resize() {
        let mut rgb = RgbImage::new(3, 2);
        for y in 0..2 {
            for x in 0..3 {
                rgb.put_pixel(x, y, Rgb([(x * 40) as u8, (y * 90) as u8, 128]));
            }
        }
        let img = DynamicImage::ImageRgb8(rgb.clone());
        let expected = resize(&img, 2, 2, FilterType::Triangle).to_rgb8();
        let actual = resize_rgb_bytes(rgb.as_raw(), 3, 2, 2, 2, FilterType::Triangle)
            .expect("resize_rgb_bytes should resize valid RGB input");

        assert_eq!(actual.as_raw(), expected.as_raw());
    }

    #[test]
    fn test_resize_rgb_bytes_rejects_invalid_length() {
        let result = resize_rgb_bytes(&[1, 2, 3, 4, 5], 2, 1, 1, 1, FilterType::Triangle);
        assert!(matches!(result, Err(TransformError::ShapeError(_))));
    }

    #[test]
    fn the_resizer_keeps_its_scratch_up_to_its_bound() {
        std::thread::spawn(|| {
            let held = || RESIZER.with(|r| r.borrow().size_of_internal_buffers());
            let photo = lcg_bytes(640 * 480 * 3, 5);
            let resize_photo =
                || resize_rgb_bytes(&photo, 640, 480, 320, 200, FilterType::Triangle).unwrap();
            let before = resize_photo();
            let kept = held();
            assert!(kept > 0 && kept <= RESIZER_KEEPS, "{kept}");
            let wide = lcg_bytes(12000 * 8 * 3, 6);
            resize_rgb_bytes(&wide, 12000, 8, 6000, 1000, FilterType::Triangle).unwrap();
            assert_eq!(held(), 0);
            let after = resize_photo();
            assert_eq!(held(), kept);
            assert_eq!(after.as_raw(), before.as_raw());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_scratch_that_doubles_as_it_grows_is_kept() {
        std::thread::spawn(|| {
            let held = || RESIZER.with(|r| r.borrow().size_of_internal_buffers());
            let first = lcg_bytes(4000 * 8 * 3, 7);
            resize_rgb_bytes(&first, 4000, 8, 2000, 1000, FilterType::Triangle).unwrap();
            let second = lcg_bytes(4100 * 8 * 3, 8);
            resize_rgb_bytes(&second, 4100, 8, 2050, 1000, FilterType::Triangle).unwrap();
            assert!(held() >= 12_300_003, "{}", held());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_center_crop() {
        let img = create_test_image(100, 100, Rgb([128, 128, 128]));
        let cropped = center_crop(&img, 50, 50);

        assert_eq!(cropped.width(), 50);
        assert_eq!(cropped.height(), 50);
    }

    #[test]
    fn center_crop_is_the_generic_crop() {
        let (w, h) = (97u32, 61u32);
        let image = DynamicImage::ImageRgb8(
            RgbImage::from_raw(w, h, gradient_rgb(w as usize, h as usize, 13))
                .expect("gradient size"),
        );
        for (crop_w, crop_h) in [(50, 50), (97, 20), (20, 61), (200, 10)] {
            let expected = image.crop_imm(
                w.saturating_sub(crop_w) / 2,
                h.saturating_sub(crop_h) / 2,
                crop_w.min(w),
                crop_h.min(h),
            );
            let cropped = center_crop(&image, crop_w, crop_h);
            assert_eq!(
                cropped.dimensions(),
                expected.dimensions(),
                "{crop_w}x{crop_h}"
            );
            assert_eq!(cropped.as_bytes(), expected.as_bytes(), "{crop_w}x{crop_h}");
        }
    }

    #[test]
    fn paste_rgb_is_the_generic_paste() {
        for (image_w, image_h, canvas_w, canvas_h, x, y) in [
            (20u32, 10u32, 24u32, 24u32, 2u32, 7u32),
            (10, 20, 24, 24, 7, 2),
            (24, 7, 24, 24, 0, 8),
            (24, 24, 24, 24, 0, 0),
            (30, 10, 24, 24, 3, 20),
            (5, 5, 24, 24, 30, 1),
        ] {
            for background in [[0, 0, 0], [127, 10, 250]] {
                let image = RgbImage::from_raw(
                    image_w,
                    image_h,
                    gradient_rgb(image_w as usize, image_h as usize, 3),
                )
                .expect("gradient size");
                let mut expected = RgbImage::from_pixel(canvas_w, canvas_h, Rgb(background));
                image::imageops::overlay(&mut expected, &image, i64::from(x), i64::from(y));
                let pasted = paste_rgb(&image, canvas_w, canvas_h, x, y, background);
                assert_eq!(
                    pasted.as_raw(),
                    expected.as_raw(),
                    "{image_w}x{image_h} at ({x}, {y}) on {canvas_w}x{canvas_h} {background:?}"
                );
            }
        }
    }

    #[test]
    fn center_crop_and_paste_rgb_stay_total_on_a_zero_width_image() {
        let empty = RgbImage::new(0, 61);
        let image = DynamicImage::ImageRgb8(empty.clone());
        for (crop_w, crop_h) in [(50, 20), (0, 61), (200, 10)] {
            let expected = image.crop_imm(0, 61u32.saturating_sub(crop_h) / 2, 0, crop_h.min(61));
            let cropped = center_crop(&image, crop_w, crop_h);
            assert_eq!(
                cropped.dimensions(),
                expected.dimensions(),
                "{crop_w}x{crop_h}"
            );
            assert!(cropped.as_bytes().is_empty(), "{crop_w}x{crop_h}");
        }
        let expected = RgbImage::from_pixel(24, 24, Rgb([127, 10, 250]));
        assert_eq!(
            paste_rgb(&empty, 24, 24, 3, 2, [127, 10, 250]).as_raw(),
            expected.as_raw()
        );
    }

    #[test]
    fn transpose_rgb_is_the_flip_and_the_quarter_turn() {
        let sizes = [
            (1, 1),
            (1, 7),
            (7, 1),
            (31, 5),
            (32, 33),
            (33, 32),
            (65, 97),
            (200, 130),
        ];
        for (width, height) in sizes {
            let image = lcg_rgb_image(width, height, 11);
            let rgb = image.to_rgb8();
            let generic = image.fliph().rotate270().to_rgb8();
            let fast = transpose_rgb(&rgb);
            assert_eq!(fast.dimensions(), (height, width), "{width}x{height}");
            assert_eq!(fast.as_raw(), generic.as_raw(), "{width}x{height}");

            let mut container = rgb.into_raw();
            container.extend_from_slice(&[0xAB; 7]);
            let longer = RgbImage::from_raw(width, height, container).expect("longer container");
            let fast_of_longer = transpose_rgb(&longer);
            assert_eq!(fast_of_longer.as_raw(), fast.as_raw(), "{width}x{height}");
        }
    }

    #[test]
    fn transpose_rgb_stays_total_on_an_empty_image() {
        for (width, height) in [(0, 7), (7, 0), (0, 0)] {
            let transposed = transpose_rgb(&RgbImage::new(width, height));
            assert_eq!(transposed.dimensions(), (height, width), "{width}x{height}");
            assert!(transposed.as_raw().is_empty(), "{width}x{height}");
            assert_eq!(transposed.into_raw().capacity(), 0, "{width}x{height}");
            let grey = transpose_luma(&image::GrayImage::new(width, height));
            assert_eq!(grey.dimensions(), (height, width), "luma {width}x{height}");
            assert!(grey.as_raw().is_empty(), "luma {width}x{height}");
            assert_eq!(grey.into_raw().capacity(), 0, "luma {width}x{height}");
        }
    }

    #[test]
    fn transpose_pixels_refuses_overflowing_dimensions_without_touching_pool() {
        static OVERFLOW_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&OVERFLOW_POOL, || {
            let _ = OVERFLOW_POOL.trim_if_quiet() + OVERFLOW_POOL.trim_if_quiet();
            buffer_pool::recycle(vec![0xA5_u8; buffer_pool::SMALLEST]);
            let held_before = OVERFLOW_POOL.held();
            assert_eq!(held_before, buffer_pool::SMALLEST);

            for (w, h) in [(usize::MAX, 2), (usize::MAX / 3 + 1, 1)] {
                assert!(
                    transpose_pixels::<3>(&[], w, h).is_none(),
                    "rgb {w}x{h} must return None on size overflow"
                );
                assert_eq!(OVERFLOW_POOL.held(), held_before, "rgb {w}x{h} pool held");
            }
            for (w, h) in [
                (usize::MAX, 2),
                (1_usize << (usize::BITS / 2), 1_usize << (usize::BITS / 2)),
            ] {
                assert!(
                    transpose_pixels::<1>(&[], w, h).is_none(),
                    "luma {w}x{h} must return None on size overflow"
                );
                assert_eq!(OVERFLOW_POOL.held(), held_before, "luma {w}x{h} pool held");
            }
            let _ = OVERFLOW_POOL.trim_if_quiet() + OVERFLOW_POOL.trim_if_quiet();
            assert_eq!(OVERFLOW_POOL.held(), 0);
        });
    }

    #[test]
    fn transpose_rgb_and_luma_overwrite_dirty_pool_across_block_boundaries() {
        static TRANSPOSE_POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let ref_rgb = |img: &RgbImage| -> Vec<u8> {
            let (w, h) = (img.width() as usize, img.height() as usize);
            let src = img.as_raw();
            let mut out = vec![0_u8; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    let s = (y * w + x) * 3;
                    let d = (x * h + y) * 3;
                    out[d..d + 3].copy_from_slice(&src[s..s + 3]);
                }
            }
            out
        };
        let ref_luma = |img: &image::GrayImage| -> Vec<u8> {
            let (w, h) = (img.width() as usize, img.height() as usize);
            let src = img.as_raw();
            let mut out = vec![0_u8; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[x * h + y] = src[y * w + x];
                }
            }
            out
        };
        let avoid_poison = |byte: u8| if byte == 0xA5 { 0xA6 } else { byte };

        buffer_pool::with_pool(&TRANSPOSE_POOL, || {
            let _ = TRANSPOSE_POOL.trim_if_quiet() + TRANSPOSE_POOL.trim_if_quiet();
            for (w, h) in [
                (1_u32, 1),
                (1, 35),
                (35, 1),
                (31, 33),
                (32, 32),
                (33, 31),
                (63, 65),
                (64, 64),
                (65, 63),
                (336, 337),
                (513, 515),
            ] {
                let mut rgb_bytes = lcg_rgb_image(w, h, 29).to_rgb8().into_raw();
                for byte in &mut rgb_bytes {
                    *byte = avoid_poison(*byte);
                }
                let rgb = RgbImage::from_raw(w, h, rgb_bytes).expect("rgb");
                let expected_rgb = ref_rgb(&rgb);
                assert!(!expected_rgb.contains(&0xA5), "rgb {w}x{h} input sentinel");
                let cls =
                    buffer_pool::SMALLEST.max((w as usize * h as usize * 3).next_power_of_two());
                let poison = vec![0xA5_u8; cls];
                let poison_ptr = poison.as_ptr() as usize;
                buffer_pool::recycle(poison);
                let got_rgb = transpose_rgb(&rgb);
                assert_eq!(got_rgb.dimensions(), (h, w), "rgb {w}x{h} dims");
                assert_eq!(
                    got_rgb.as_raw().as_ptr() as usize,
                    poison_ptr,
                    "rgb {w}x{h} must reuse pooled buffer"
                );
                assert_eq!(got_rgb.as_raw(), &expected_rgb, "rgb {w}x{h} bytes");
                buffer_pool::recycle(got_rgb.into_raw());
                let _ = TRANSPOSE_POOL.trim_if_quiet() + TRANSPOSE_POOL.trim_if_quiet();

                let grey = image::GrayImage::from_raw(
                    w,
                    h,
                    (0..w as usize * h as usize)
                        .map(|i| avoid_poison(((i * 53 + 7) % 251) as u8))
                        .collect(),
                )
                .expect("grey");
                let expected_luma = ref_luma(&grey);
                assert!(
                    !expected_luma.contains(&0xA5),
                    "luma {w}x{h} input sentinel"
                );
                let lcls = buffer_pool::SMALLEST.max((w as usize * h as usize).next_power_of_two());
                let lpoison = vec![0xA5_u8; lcls];
                let lpoison_ptr = lpoison.as_ptr() as usize;
                buffer_pool::recycle(lpoison);
                let got_luma = transpose_luma(&grey);
                assert_eq!(got_luma.dimensions(), (h, w), "luma {w}x{h} dims");
                assert_eq!(
                    got_luma.as_raw().as_ptr() as usize,
                    lpoison_ptr,
                    "luma {w}x{h} must reuse pooled buffer"
                );
                assert_eq!(got_luma.as_raw(), &expected_luma, "luma {w}x{h} bytes");
                buffer_pool::recycle(got_luma.into_raw());
                let _ = TRANSPOSE_POOL.trim_if_quiet() + TRANSPOSE_POOL.trim_if_quiet();
            }
            assert_eq!(TRANSPOSE_POOL.held(), 0);
        });
    }

    #[test]
    fn test_expand_to_square_horizontal() {
        let img = create_test_image(100, 50, Rgb([255, 0, 0]));
        let background = Rgb([0, 0, 0]);
        let squared = expand_to_square(&img, background);

        assert_eq!(squared.width(), 100);
        assert_eq!(squared.height(), 100);
    }

    #[test]
    fn test_expand_to_square_vertical() {
        let img = create_test_image(50, 100, Rgb([255, 0, 0]));
        let background = Rgb([0, 0, 0]);
        let squared = expand_to_square(&img, background);

        assert_eq!(squared.width(), 100);
        assert_eq!(squared.height(), 100);
    }

    #[test]
    fn test_expand_to_square_already_square() {
        let img = create_test_image(100, 100, Rgb([255, 0, 0]));
        let background = Rgb([0, 0, 0]);
        let squared = expand_to_square(&img, background);

        assert_eq!(squared.width(), 100);
        assert_eq!(squared.height(), 100);
    }

    #[test]
    fn expand_to_square_is_the_generic_paste() {
        for (w, h) in [(100u32, 50u32), (50, 100), (31, 17), (17, 31)] {
            let image = DynamicImage::ImageRgb8(
                RgbImage::from_raw(w, h, gradient_rgb(w as usize, h as usize, 9))
                    .expect("gradient size"),
            );
            let background = Rgb([200, 30, 90]);
            let side = w.max(h);
            let mut expected = DynamicImage::from(RgbImage::from_pixel(side, side, background));
            image::imageops::overlay(
                &mut expected,
                &image,
                i64::from((side - w) / 2),
                i64::from((side - h) / 2),
            );
            let squared = expand_to_square(&image, background);
            assert_eq!(squared.dimensions(), (side, side), "{w}x{h}");
            assert_eq!(squared.as_bytes(), expected.as_bytes(), "{w}x{h}");
        }
    }

    #[test]
    fn test_stack_batch() {
        let t1 = Array3::<f32>::zeros((3, 10, 10));
        let t2 = Array3::<f32>::ones((3, 10, 10));

        let batch = stack_batch(vec![t1, t2]).unwrap();

        assert_eq!(batch.shape(), &[2, 3, 10, 10]);
    }

    #[test]
    fn stack_batch_holds_the_tensors_in_order() {
        let first =
            Array3::<f32>::from_shape_fn((3, 4, 5), |(c, y, x)| (c * 100 + y * 10 + x) as f32);
        let second = first.mapv(|v| -v - 1.0);
        let third =
            Array3::<f32>::from_shape_fn((5, 4, 3), |(x, y, c)| (c * 1000 + y * 10 + x) as f32)
                .reversed_axes();
        assert!(third.as_slice().is_none());
        let tensors = [first, second, third];

        let batch = stack_batch(tensors.to_vec()).unwrap();

        let mut expected = Array4::<f32>::zeros((3, 3, 4, 5));
        for (i, tensor) in tensors.iter().enumerate() {
            expected.slice_mut(s![i, .., .., ..]).assign(tensor);
        }
        assert_eq!(batch, expected);
    }

    #[test]
    fn test_stack_batch_empty() {
        let result = stack_batch(Vec::new());
        assert!(matches!(result, Err(TransformError::EmptyBatch)));
    }

    #[test]
    fn one_tensor_in_standard_layout_is_its_own_batch() {
        let tensor =
            Array3::<f32>::from_shape_fn((3, 4, 5), |(c, y, x)| (c * 100 + y * 10 + x) as f32);
        let (storage, expected) = (tensor.as_ptr(), tensor.clone().insert_axis(Axis(0)));

        let batch = stack_batch(vec![tensor]).unwrap();

        assert_eq!(batch, expected);
        assert_eq!(batch.as_ptr(), storage, "the tensor is moved, not copied");

        let reversed =
            Array3::<f32>::from_shape_fn((5, 4, 3), |(x, y, c)| (c * 1000 + y * 10 + x) as f32)
                .reversed_axes();
        let batch = stack_batch(vec![reversed.clone()]).unwrap();
        assert!(batch.is_standard_layout());
        assert_eq!(batch, reversed.insert_axis(Axis(0)));
    }

    #[test]
    fn test_pil_to_filter() {
        assert!(matches!(pil_to_filter(Some(0)), FilterType::Nearest));
        assert!(matches!(pil_to_filter(Some(1)), FilterType::Lanczos3));
        assert!(matches!(pil_to_filter(Some(2)), FilterType::Triangle));
        assert!(matches!(pil_to_filter(Some(3)), FilterType::CatmullRom));
        assert!(matches!(pil_to_filter(None), FilterType::Triangle));
    }

    #[test]
    fn test_mean_to_rgb() {
        assert_eq!(mean_to_rgb(&[0.5, 0.25, 1.0]), Rgb([127, 63, 255]));
        assert_eq!(
            mean_to_rgb(&[0.48145466, 0.4578275, 0.40821073]),
            Rgb([122, 116, 104])
        );
    }

    fn chessboard(square_size: u32, on_top_left: bool) -> TransparentBgConfig {
        TransparentBgConfig {
            pattern: TransparentBgPattern::Chessboard,
            chessboard_square_size: square_size,
            chessboard_square_on_top_left: on_top_left,
            chessboard_white_value: 255,
            chessboard_gray_value: 180,
        }
    }

    fn reference_board(config: TransparentBgConfig, x: u32, y: u32) -> u8 {
        let s = config.chessboard_square_size;
        let gray_cell = u32::from(config.chessboard_square_on_top_left);
        if (y / s + x / s) % 2 == gray_cell {
            config.chessboard_gray_value
        } else {
            config.chessboard_white_value
        }
    }

    #[test]
    fn chessboard_background_matches_reference() {
        for on_top_left in [true, false] {
            let config = chessboard(8, on_top_left);
            let transparent =
                DynamicImage::from(image::RgbaImage::from_pixel(24, 24, Rgba([0, 0, 0, 0])));
            let out = fill_transparent_bg(&transparent, config);
            for y in 0..24 {
                for x in 0..24 {
                    let expected = reference_board(config, x, y);
                    assert_eq!(
                        out.get_pixel(x, y),
                        &Rgb([expected, expected, expected]),
                        "({x},{y}) with on_top_left={on_top_left}"
                    );
                }
            }
        }
    }

    #[test]
    fn fill_transparent_bg_blends_partial_alpha() {
        let mut img = image::RgbaImage::new(2, 1);
        img.put_pixel(0, 0, Rgba([200, 100, 50, 64]));
        img.put_pixel(1, 0, Rgba([200, 100, 50, 192]));
        let config = TransparentBgConfig {
            pattern: TransparentBgPattern::Gray, // flat 128, so no board phase
            ..Default::default()
        };

        let out = fill_transparent_bg(&DynamicImage::from(img), config);
        for (x, alpha) in [(0u32, 64.0f32), (1, 192.0)] {
            let a = alpha / 255.0;
            for (c, src) in [200.0f32, 100.0, 50.0].into_iter().enumerate() {
                let expected = (a * src + (1.0 - a) * 128.0) as u8;
                assert_eq!(out.get_pixel(x, 0)[c], expected, "x={x} channel={c}");
            }
        }
    }

    #[test]
    fn fill_transparent_bg_is_identity_without_alpha() {
        let rgb = create_test_image(4, 4, Rgb([12, 34, 56]));
        let out = fill_transparent_bg(&rgb, chessboard(2, true));
        assert!(out.pixels().all(|p| p == &Rgb([12, 34, 56])));
    }

    #[test]
    fn fill_transparent_bg_survives_zero_square_size() {
        let transparent =
            DynamicImage::from(image::RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0])));
        let out = fill_transparent_bg(&transparent, chessboard(0, true));
        assert_eq!(out.dimensions(), (4, 4));
    }

    fn reference_blend(px: [u8; 4], bg: u8) -> [u8; 3] {
        let a = f32::from(px[3]) / 255.0;
        [px[0], px[1], px[2]].map(|c| (a * f32::from(c) + (1.0 - a) * f32::from(bg)) as u8)
    }

    #[test]
    fn fill_transparent_bg_blends_every_value_at_every_alpha() {
        const {
            assert!(256 * 256 < TABLE_MIN_PIXELS_PER_LEVEL);
            assert!(256 * 1024 >= 2 * TABLE_MIN_PIXELS_PER_LEVEL);
        }
        let flat = |pattern| TransparentBgConfig {
            pattern,
            ..Default::default()
        };
        let patterns = [
            (flat(TransparentBgPattern::Black), Some(0)),
            (flat(TransparentBgPattern::Gray), Some(128)),
            (flat(TransparentBgPattern::White), Some(255)),
            (chessboard(16, true), None),
            (chessboard(17, true), None),
            (chessboard(3, false), None),
        ];
        for rows in [256, 1024] {
            let rgba = image::RgbaImage::from_fn(256, rows, |value, alpha| {
                Rgba([value as u8, !(value as u8), value as u8 ^ 0x5a, alpha as u8])
            });
            let image = DynamicImage::from(rgba.clone());
            for (config, level) in patterns {
                let out = fill_transparent_bg(&image, config);
                assert_eq!(out.dimensions(), (256, rows));
                for (x, y, px) in rgba.enumerate_pixels() {
                    let bg = level.unwrap_or_else(|| reference_board(config, x, y));
                    assert_eq!(
                        out.get_pixel(x, y).0,
                        reference_blend(px.0, bg),
                        "{config:?} at ({x},{y})"
                    );
                }
            }
        }
    }

    #[test]
    fn fill_transparent_bg_keeps_an_opaque_picture() {
        let white = TransparentBgConfig {
            pattern: TransparentBgPattern::White,
            ..Default::default()
        };
        for rows in [256, 1024] {
            let mut rgba = image::RgbaImage::from_fn(256, rows, |x, y| {
                Rgba([x as u8, y as u8, (x ^ y) as u8, 255])
            });
            for last_alpha in [255, 0] {
                rgba.put_pixel(255, rows - 1, Rgba([200, 100, 50, last_alpha]));
                let image = DynamicImage::from(rgba.clone());
                for (config, level) in [(chessboard(16, true), None), (white, Some(255))] {
                    let out = fill_transparent_bg(&image, config);
                    for (x, y, px) in rgba.enumerate_pixels() {
                        let bg = level.unwrap_or_else(|| reference_board(config, x, y));
                        assert_eq!(
                            out.get_pixel(x, y).0,
                            reference_blend(px.0, bg),
                            "{config:?} at ({x},{y}), last alpha {last_alpha}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fill_transparent_bg_ends_at_the_images_pixels() {
        let mut container = vec![200, 100, 50, 64, 200, 100, 50, 192];
        container.extend_from_slice(&[9; 19]);
        let rgba = image::RgbaImage::from_raw(2, 1, container).expect("2x1 RGBA");
        let image = DynamicImage::from(rgba.clone());
        for config in [TransparentBgConfig::default(), chessboard(1, true)] {
            let out = fill_transparent_bg(&image, config);
            assert_eq!(out.as_raw().len(), 6, "{config:?}");
            for (x, y, px) in rgba.enumerate_pixels() {
                let bg = match config.pattern {
                    TransparentBgPattern::Chessboard => reference_board(config, x, y),
                    _ => 0,
                };
                assert_eq!(
                    out.get_pixel(x, y).0,
                    reference_blend(px.0, bg),
                    "{config:?}"
                );
            }
        }
    }

    #[test]
    fn fill_transparent_bg_converts_another_layout_with_alpha() {
        let grey = image::GrayAlphaImage::from_raw(2, 1, vec![200, 64, 50, 192]).expect("2x1 LA");
        let config = chessboard(1, false);
        let out = fill_transparent_bg(&DynamicImage::ImageLumaA8(grey), config);
        for (x, [luma, alpha]) in [(0u32, [200u8, 64]), (1, [50, 192])] {
            let bg = reference_board(config, x, 0);
            assert_eq!(
                out.get_pixel(x, 0).0,
                reference_blend([luma, luma, luma, alpha], bg)
            );
        }
    }

    #[test]
    fn transparent_bg_config_fills_missing_fields() {
        let config: TransparentBgConfig =
            serde_json::from_str(r#"{"pattern": "chessboard"}"#).unwrap();
        assert_eq!(config.pattern, TransparentBgPattern::Chessboard);
        assert_eq!(
            config.chessboard_square_size,
            TransparentBgConfig::default().chessboard_square_size
        );
    }

    #[test]
    fn paint_rgb_onto_planes_maps_the_image_and_fills_the_margin_with_bias() {
        let rgb: [u8; 12] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let scale = [0.5, 0.25, 2.0];
        let bias = [-1.0, 0.5, 3.0];
        let mut planes = vec![f32::NAN; 3 * 3 * 2];
        paint_rgb_onto_planes(&rgb, (2, 2), (3, 2), scale, bias, &mut planes);
        for c in 0..3 {
            for y in 0..2 {
                for x in 0..3 {
                    let expected = if x < 2 {
                        f32::from(rgb[(y * 2 + x) * 3 + c]) * scale[c] + bias[c]
                    } else {
                        bias[c]
                    };
                    assert_eq!(
                        planes[c * 6 + y * 3 + x].to_bits(),
                        expected.to_bits(),
                        "channel {c} at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn paint_rgb_onto_planes_by_table_matches_to_tensor_and_normalize() {
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([127, 128, 1])));
        let (mean, std) = ([0.5; 3], [0.5; 3]);
        let expected = to_tensor_and_normalize(&image, &mean, &std);
        let (w, h, raw) = rgb_bytes(&image);
        let mut planes = vec![f32::NAN; 3 * 3 * 2];
        let table = to_tensor_and_normalize_table(&mean, &std);
        paint_rgb_onto_planes_by_table(&raw, (w, h), (3, 2), &table, &mut planes);
        for c in 0..3 {
            for y in 0..2 {
                for x in 0..3 {
                    let value = if x < 2 { expected[[c, y, x]] } else { -1.0 };
                    assert_eq!(
                        planes[c * 6 + y * 3 + x].to_bits(),
                        value.to_bits(),
                        "channel {c} at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn deinterleave_by_table_is_bit_identical_banded_and_serial() {
        let pixels = 1 << 20;
        let rgb: Vec<u8> = (0..pixels * 3).map(|i| (i % 251) as u8).collect();
        let table: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|level| (level * 3 + c) as f32 / 7.0));
        let mut serial = vec![0.0_f32; 3 * pixels];
        {
            let (r, rest) = serial.split_at_mut(pixels);
            let (g, b) = rest.split_at_mut(pixels);
            deinterleave_contiguous_by_table(&rgb, r, g, b, &table);
        }
        let mut banded = vec![0.0_f32; 3 * pixels];
        {
            let (r, rest) = banded.split_at_mut(pixels);
            let (g, b) = rest.split_at_mut(pixels);
            deinterleave_rgb_to_planes_by_table(&rgb, r, g, b, &table);
        }
        assert!(serial
            .iter()
            .zip(&banded)
            .all(|(s, b)| s.to_bits() == b.to_bits()));
        assert_eq!(serial[0].to_bits(), table[0][0].to_bits());
        assert_eq!(serial[pixels].to_bits(), table[1][1].to_bits());
    }

    #[test]
    fn extend_planes_by_table_appends_each_image_after_the_last() {
        let table: [[f32; 256]; 3] =
            std::array::from_fn(|c| std::array::from_fn(|level| (level * 3 + c) as f32 / 7.0));
        let mut appended = Vec::new();
        let mut expected = Vec::new();
        for (pixels, offset) in [(1027_usize, 0_usize), (333, 97)] {
            let rgb: Vec<u8> = (0..pixels * 3)
                .map(|i| ((i + offset) % 251) as u8)
                .collect();
            let mut planes = vec![0.0_f32; 3 * pixels];
            {
                let (r, rest) = planes.split_at_mut(pixels);
                let (g, b) = rest.split_at_mut(pixels);
                deinterleave_contiguous_by_table(&rgb, r, g, b, &table);
            }
            expected.extend(planes);
            extend_planes_by_table(&mut appended, &rgb, &table);
        }
        assert_eq!(appended.len(), expected.len());
        assert!(appended
            .iter()
            .zip(&expected)
            .all(|(a, e)| a.to_bits() == e.to_bits()));
    }

    #[test]
    fn paint_rgb_onto_planes_crops_an_image_larger_than_the_canvas() {
        let rgb: Vec<u8> = (0..27).collect();
        let mut planes = vec![f32::NAN; 3 * 2 * 2];
        paint_rgb_onto_planes(&rgb, (3, 3), (2, 2), [1.0; 3], [0.0; 3], &mut planes);
        for c in 0..3 {
            for y in 0..2 {
                for x in 0..2 {
                    assert_eq!(
                        planes[c * 4 + y * 2 + x].to_bits(),
                        f32::from(rgb[(y * 3 + x) * 3 + c]).to_bits(),
                        "channel {c} at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn resize_bicubic_torch_aa_f32_carries_the_reference_bits() {
        use sha2::{Digest, Sha256};

        struct Case {
            width: u32,
            height: u32,
            out_w: u32,
            out_h: u32,
            seed: u32,
            digest: &'static str,
            witnesses: [(usize, u32); 4],
        }

        let cases = [
            Case {
                width: 5,
                height: 7,
                out_w: 3,
                out_h: 4,
                seed: 11,
                digest: "d4bfc041c7c9ab5e8f3740ddb25b93c0dfdc4e5a7187b92c32f201c6776cc240",
                witnesses: [
                    (1, 0x4336_b058),
                    (2, 0x42d1_fa32),
                    (3, 0x434e_08f2),
                    (4, 0x4313_c030),
                ],
            },
            Case {
                width: 13,
                height: 1,
                out_w: 7,
                out_h: 1,
                seed: 23,
                digest: "fb846101957b27905415b007ae9cd8daeaf9656d787e71c0d2eeb494dff0afa8",
                witnesses: [
                    (0, 0x4362_6944),
                    (1, 0x4299_0234),
                    (3, 0x4303_883b),
                    (4, 0x421e_1e2c),
                ],
            },
            Case {
                width: 33,
                height: 3,
                out_w: 8,
                out_h: 3,
                seed: 37,
                digest: "de6d9663c4ce3e6c48f5a0d77d081a97667bedc70ff3b1f243861448a3a2d453",
                witnesses: [
                    (0, 0x4302_3f58),
                    (1, 0x42ef_062d),
                    (2, 0x42dc_09e2),
                    (4, 0x430d_68a6),
                ],
            },
            Case {
                width: 11,
                height: 5,
                out_w: 12,
                out_h: 8,
                seed: 5,
                digest: "4c42196b1e0615e6780584fdbfb1e149752ff3248eb4ad4a44d8b1f618d22cca",
                witnesses: [
                    (1, 0xc0ab_e092),
                    (4, 0x434e_ddc0),
                    (5, 0x42d7_239c),
                    (6, 0x4337_999a),
                ],
            },
        ];
        for case in cases {
            let Case {
                width,
                height,
                out_w,
                out_h,
                seed,
                digest,
                witnesses,
            } = case;
            let data = lcg_bytes((width * height * 3) as usize, seed);
            let (x_bounds, x_weights) =
                torch_aa_weights(width as usize, out_w as usize, TorchAaFilter::Bicubic);
            let (y_bounds, y_weights) =
                torch_aa_weights(height as usize, out_h as usize, TorchAaFilter::Bicubic);
            let x = TorchAaAxis {
                bounds: &x_bounds,
                weights: &x_weights,
            };
            let mut y = TorchAaRows {
                identity_band: false,
                axis: TorchAaAxis {
                    bounds: &y_bounds,
                    weights: &y_weights,
                },
                strip: out_h as usize,
                full: |_: &[f32]| (),
                out: Vec::new(),
                scratch: None,
            };
            let bytes_as_floats = |_: usize, byte: u8| f32::from(byte);
            #[cfg(target_arch = "x86_64")]
            let fma = torch_aa_passes_with_fma(&data, width as usize, &x, &mut y, bytes_as_floats);
            #[cfg(not(target_arch = "x86_64"))]
            let fma: Option<Vec<f32>> = None;
            let bodies = [
                (
                    "the dispatching entry point",
                    Some(resize_bicubic_torch_aa_f32(&data, width, height, out_w, out_h).unwrap()),
                ),
                (
                    "the generic body",
                    Some(torch_aa_passes(
                        &data,
                        width as usize,
                        &x,
                        &mut y,
                        bytes_as_floats,
                    )),
                ),
                ("the FMA body", fma),
            ];
            for (body, out) in bodies
                .into_iter()
                .filter_map(|(body, out)| out.map(|out| (body, out)))
            {
                assert_eq!(out.len(), (out_w * out_h * 3) as usize);
                for (index, bits) in witnesses {
                    assert_eq!(
                        out[index].to_bits(),
                        bits,
                        "{width}x{height} -> {out_w}x{out_h} element {index} through {body}"
                    );
                }
                let bytes: Vec<u8> = out.iter().flat_map(|value| value.to_le_bytes()).collect();
                assert_eq!(
                    hex(&Sha256::digest(&bytes)),
                    digest,
                    "{width}x{height} -> {out_w}x{out_h} through {body}"
                );
            }
        }
    }

    fn torch_aa_reference(taps: &[f32], values: impl Iterator<Item = f32>) -> f32 {
        let plain = torch_aa_plain_until(taps.len());
        let mut sum = 0.0_f32;
        for (k, (&weight, value)) in taps.iter().zip(values).enumerate() {
            sum = match k {
                0 => weight * value,
                k if k <= plain => sum + weight * value,
                _ => weight.mul_add(value, sum),
            };
        }
        sum
    }

    #[test]
    fn the_torch_passes_sum_every_value_in_the_reference_order_at_every_width() {
        let (out_w, out_h) = (5_usize, 4_usize);
        for (width, height) in [
            (1_usize, 1_usize),
            (1, 9),
            (2, 3),
            (3, 17),
            (4, 8),
            (7, 5),
            (9, 16),
            (65, 9),
            (128, 3),
            (131, 17),
        ] {
            let data: Vec<u8> = (0..width * height * 3)
                .map(|i| u8::try_from(i * 89 % 256).unwrap())
                .collect();
            let got = resize_bicubic_torch_aa_f32(
                &data,
                u32::try_from(width).unwrap(),
                u32::try_from(height).unwrap(),
                5,
                4,
            )
            .unwrap();
            assert_eq!(got.len(), out_w * out_h * 3);
            let (x_bounds, x_weights) = torch_aa_weights(width, out_w, TorchAaFilter::Bicubic);
            let (y_bounds, y_weights) = torch_aa_weights(height, out_h, TorchAaFilter::Bicubic);
            let across: Vec<f32> = (0..height * out_w * 3)
                .map(|i| {
                    let (y, x, c) = (i / (out_w * 3), i / 3 % out_w, i % 3);
                    let (start, count) = x_bounds[x];
                    let row = &data[y * width * 3..][..width * 3];
                    let values = (start..start + count).map(|j| f32::from(row[j * 3 + c]));
                    torch_aa_reference(&x_weights[x][..count], values)
                })
                .collect();
            for (i, &value) in got.iter().enumerate() {
                let (y, at) = (i / (out_w * 3), i % (out_w * 3));
                let (start, count) = y_bounds[y];
                let values = (start..start + count).map(|r| across[r * out_w * 3 + at]);
                let want = torch_aa_reference(&y_weights[y][..count], values);
                assert_eq!(
                    value.to_bits(),
                    want.to_bits(),
                    "{width}x{height}: value {i}"
                );
            }
        }
    }

    #[test]
    fn torch_aa_band_fill_four_pixels_matches_scalar_across_widths_short_bands_and_nan_scratch() {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let (expect_avx2, road_note) = (
            std::arch::is_x86_feature_detected!("avx2"),
            "runtime AVX2 dispatch",
        );
        #[cfg(any(not(target_arch = "x86_64"), target_feature = "avx2"))]
        let (expect_avx2, road_note) = (false, "inline band-fill loop");

        let mut shapes: Vec<(u32, u32, u32, u32)> = vec![(1919, 13, 64, 6)];
        shapes.extend((1_u32..=40).map(|w| (w, 1 + (w % 15), if w == 7 { 5 } else { 7 }, 5)));
        shapes.extend([
            (1, 1, 3, 2),
            (1, 9, 4, 3),
            (1, 11, 4, 3),
            (2, 8, 7, 5),
            (3, 8, 7, 5),
            (4, 8, 7, 5),
            (16, 16, 7, 5),
            (18, 8, 7, 5),
            (19, 8, 7, 5),
            (20, 8, 7, 5),
            (64, 16, 32, 4),
            (113, 1, 32, 3),
            (113, 9, 32, 5),
            (113, 15, 32, 7),
            (64, 10, 32, 4),
            (65, 11, 32, 4),
        ]);
        for rem in 1_u32..=7 {
            shapes.push((23, 8 + rem, 11, 5));
        }
        let max_in_w = shapes.iter().map(|&(w, ..)| w as usize).max().unwrap();
        let max_out_w = shapes
            .iter()
            .map(|&(_, _, ow, _)| ow as usize)
            .max()
            .unwrap();
        let max_kept = shapes
            .iter()
            .map(|&(_, h, _, _)| (h as usize).next_multiple_of(8))
            .max()
            .unwrap();
        // Pre-sized and refilled with NaN each iteration so `ensure_f32_scratch` never zero-grows.
        let mut scratch = TorchAaScratch::default();
        scratch.work.band.resize(max_in_w * 8 * 4, f32::NAN);
        scratch.work.sums.resize(max_out_w * 8 * 4, f32::NAN);
        scratch.work.rows.resize(max_kept * max_out_w * 3, f32::NAN);
        let pre_rows_len = scratch.work.rows.len();

        let _ = torch_aa_test::take_band_fill();
        for (w, h, ow, oh) in shapes {
            let mut raw: Vec<u8> = (0..(w as usize) * (h as usize) * 3)
                .map(|i| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xff) as u8)
                .collect();
            if w > 1 || h == 9 {
                // Zero the right-edge column so a missed tail write fails only if band starts at NaN.
                for row in 0..h as usize {
                    let off = (row * w as usize + (w as usize - 1)) * 3;
                    raw[off..off + 3].fill(0);
                }
            }
            let weights = TorchAaBicubicWeights::new(w, h, ow, oh).unwrap();
            let want = torch_aa_test::without_band_avx2(|| weights.resize(&raw).unwrap());
            let (sc_full, sc_q, sc_tail, sc_main) = torch_aa_test::take_band_fill();
            assert_eq!(
                (sc_full, sc_q, sc_tail, sc_main),
                (0, 0, 0, w as usize * h as usize),
                "main inline loop reference counts for {w}x{h}->{ow}x{oh}"
            );

            scratch.work.band.fill(f32::NAN);
            scratch.work.sums.fill(f32::NAN);
            scratch.work.rows.fill(f32::NAN);
            let mut got = Vec::new();
            weights
                .resize_strips_with_scratch(&raw, oh as usize, &mut scratch, |strip| {
                    got.extend_from_slice(strip);
                })
                .unwrap();
            assert_eq!(
                scratch.work.rows.len(),
                pre_rows_len,
                "{w}x{h}->{ow}x{oh} must not grow pre-poisoned scratch"
            );
            let (full_q, vec_q, tail_px, main_px) = torch_aa_test::take_band_fill();
            let (wu, hu) = (w as usize, h as usize);
            let (exp_full_q, exp_q, exp_tail, exp_main) = if expect_avx2 {
                let row_q = (wu / 16) * 4 + (wu % 16).saturating_sub(2) / 4;
                (
                    (wu / 16) * 4 * ((hu / 8) * 8),
                    row_q * hu,
                    (wu - row_q * 4) * hu,
                    0,
                )
            } else {
                (0, 0, 0, wu * hu)
            };
            assert_eq!(
                full_q, exp_full_q,
                "{w}x{h}->{ow}x{oh} full-band AVX2 quad count ({road_note})"
            );
            assert_eq!(
                vec_q, exp_q,
                "{w}x{h}->{ow}x{oh} AVX2 quad count ({road_note})"
            );
            assert_eq!(
                tail_px, exp_tail,
                "{w}x{h}->{ow}x{oh} AVX2 tail pixel count ({road_note})"
            );
            assert_eq!(
                main_px, exp_main,
                "{w}x{h}->{ow}x{oh} main inline loop pixel count ({road_note})"
            );
            assert_eq!(got.len(), want.len(), "{w}x{h}->{ow}x{oh}");
            for (idx, (&g, &e)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "{w}x{h}->{ow}x{oh} mismatch at {idx}"
                );
            }
        }
    }

    #[test]
    fn torch_aa_sums_to_window_avx2_matches_scalar_across_widths_rows_and_poisoned_lane3() {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let expect_avx2 = torch_aa_test::sums_avx2_available();
        let _ = torch_aa_test::take_sums_pack();
        let sentinel = f32::from_bits(0x7fa5_a5a5);
        for band_rows in 0_usize..=8 {
            for out_w in 1_usize..=20 {
                let row = out_w * 3;
                let mut sums = vec![[[f32::from_bits(0x7fc0_9999); 4]; 8]; out_w];
                for (x, pixel) in sums.iter_mut().enumerate() {
                    for (r, slot) in pixel.iter_mut().enumerate().take(band_rows) {
                        let base = (r * 31 + x * 7) as f32;
                        let r_val = match (x + r) % 5 {
                            0 => -0.0_f32,
                            1 => f32::MIN_POSITIVE * 0.5,
                            2 => -255.25 - base,
                            3 => 512.75 + base,
                            _ => base * 0.125 - 13.5,
                        };
                        let sign = if r.is_multiple_of(2) { 1.0 } else { -1.0 };
                        *slot = [
                            r_val,
                            (r_val + 1.25).copysign(sign),
                            base * 1.5 + 0.375,
                            f32::from_bits(0x7fc0_1234 + (r as u32) * 16 + x as u32),
                        ];
                    }
                }
                let mut want = vec![sentinel; band_rows * row];
                for (r, want_row) in want.chunks_exact_mut(row).enumerate().take(band_rows) {
                    for (x, pixel) in sums.iter().enumerate() {
                        want_row[x * 3..x * 3 + 3].copy_from_slice(&pixel[r][..3]);
                    }
                }
                let want_bits = bits(&want);
                let mut got_sc = vec![sentinel; band_rows * row];
                torch_aa_sums_to_window_scalar(&sums, &mut got_sc);
                assert_eq!(bits(&got_sc), want_bits, "scalar r={band_rows} w={out_w}");

                let mut got_h = vec![sentinel; band_rows * row];
                let h_ran = torch_aa_test::without_sums_avx2(|| {
                    torch_aa_sums_to_window_try_avx2(&sums, &mut got_h)
                });
                assert!(!h_ran, "hidden r={band_rows} w={out_w}");
                assert_eq!(torch_aa_test::take_sums_pack(), (0, 0));

                let mut got = vec![sentinel; band_rows * row];
                let ran = torch_aa_sums_to_window_try_avx2(&sums, &mut got);
                let exp = if expect_avx2 {
                    ((band_rows / 2) * (out_w / 4), band_rows % 2)
                } else {
                    (0, 0)
                };
                assert_eq!(ran, expect_avx2, "dispatch r={band_rows} w={out_w}");
                assert_eq!(
                    torch_aa_test::take_sums_pack(),
                    exp,
                    "cnt r={band_rows} w={out_w}"
                );
                if ran {
                    assert_eq!(bits(&got), want_bits, "avx2 r={band_rows} w={out_w}");
                }
            }
        }
    }

    #[test]
    fn torch_aa_sums_to_window_end_to_end_matches_scalar_and_extremes() {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        fn dot_ref(taps: &[f32], values: impl Iterator<Item = f32>) -> f32 {
            let plain = torch_aa_plain_until(taps.len());
            taps.iter()
                .zip(values)
                .enumerate()
                .fold(0.0_f32, |s, (k, (&w, v))| match k {
                    0 => w * v,
                    k if k <= plain => s + w * v,
                    _ => w.mul_add(v, s),
                })
        }
        fn resize_ref(
            data: &[u8],
            (iw, ih, ow, oh): (usize, usize, usize, usize),
            filter: TorchAaFilter,
            sample: impl Fn(usize, u8) -> f32,
        ) -> Vec<f32> {
            let (xb, xw) = torch_aa_weights(iw, ow, filter);
            let (yb, yw) = torch_aa_weights(ih, oh, filter);
            let across: Vec<f32> = (0..ih * ow * 3)
                .map(|i| {
                    let (y, x, c) = (i / (ow * 3), i / 3 % ow, i % 3);
                    let (st, n) = xb[x];
                    let row = &data[y * iw * 3..][..iw * 3];
                    dot_ref(&xw[x][..n], (st..st + n).map(|j| sample(c, row[j * 3 + c])))
                })
                .collect();
            (0..oh * ow * 3)
                .map(|i| {
                    let (y, at) = (i / (ow * 3), i % (ow * 3));
                    let (st, n) = yb[y];
                    dot_ref(&yw[y][..n], (st..st + n).map(|r| across[r * ow * 3 + at]))
                })
                .collect()
        }

        let expect_avx2 = torch_aa_test::sums_avx2_available();
        let _ = torch_aa_test::take_sums_pack();
        let shapes = [
            (1_u32, 1_u32, 2_u32, 2_u32),
            (3, 9, 7, 5),
            (3, 9, 8, 5),
            (5, 10, 8, 6),
            (5, 11, 8, 6),
            (9, 13, 11, 9),
            (17, 17, 13, 11),
            (19, 13, 13, 9),
            (33, 25, 19, 17),
            (64, 36, 48, 32),
        ];
        let table: [[f32; 256]; 3] = std::array::from_fn(|c| {
            let m = [0.5_f32, 0.45, 0.4][c];
            std::array::from_fn(|b| (b as f32 / 255.0 - m) / 0.25)
        });
        let mut scratch = TorchAaScratch::default();
        for (w, h, ow, oh) in shapes {
            let dims = (w as usize, h as usize, ow as usize, oh as usize);
            let (iw, ih, o_w, o_h) = dims;
            let n = iw * ih * 3;
            let exp = if expect_avx2 && o_w >= 8 {
                let rem = ih % 8;
                let (rp, ro) = if rem >= 2 { (rem / 2, rem % 2) } else { (0, 0) };
                (((ih / 8) * 4 + rp) * (o_w / 4), ro)
            } else {
                (0, 0)
            };
            let strip = if o_h.is_multiple_of(2) { o_h / 2 } else { 1 };
            for pattern in 0_u8..3 {
                let raw: Vec<u8> = match pattern {
                    0 => vec![0_u8; n],
                    1 => vec![255_u8; n],
                    _ => (0..n)
                        .map(|i| if (i / 3 + i % 3) % 2 == 0 { 0 } else { 255 })
                        .collect(),
                };
                let want = resize_ref(&raw, dims, TorchAaFilter::Bicubic, |_, b| f32::from(b));
                let want_bits = bits(&want);
                let weights = TorchAaBicubicWeights::new(w, h, ow, oh).unwrap();
                let sc = torch_aa_test::without_sums_avx2(|| weights.resize(&raw).unwrap());
                assert_eq!(
                    torch_aa_test::take_sums_pack(),
                    (0, 0),
                    "sc {w}x{h}->{ow}x{oh} p={pattern}"
                );
                assert_eq!(bits(&sc), want_bits, "sc {w}x{h}->{ow}x{oh} p={pattern}");
                scratch.out.fill(f32::from_bits(0x7fc0_beef));
                let mut got = Vec::new();
                weights
                    .resize_strips_with_scratch(&raw, strip, &mut scratch, |s| {
                        got.extend_from_slice(s);
                    })
                    .unwrap();
                assert_eq!(
                    torch_aa_test::take_sums_pack(),
                    exp,
                    "bic {w}x{h}->{ow}x{oh} p={pattern}"
                );
                assert_eq!(
                    got.len(),
                    want.len(),
                    "{w}x{h}->{ow}x{oh} pat={pattern} len"
                );
                assert_eq!(
                    bits(&got),
                    want_bits,
                    "bic {w}x{h}->{ow}x{oh} pat={pattern}"
                );

                let want_b = resize_ref(&raw, dims, TorchAaFilter::Bilinear, |c, b| {
                    table[c][usize::from(b)]
                });
                let mut got_b = Vec::new();
                resize_bilinear_torch_aa_normalized(&raw, w, h, ow, oh, &table, &mut got_b)
                    .unwrap();
                assert_eq!(
                    torch_aa_test::take_sums_pack(),
                    exp,
                    "bil {w}x{h}->{ow}x{oh} p={pattern}"
                );
                let (plane, wb) = (o_w * o_h, want_b.as_slice());
                assert_eq!(
                    got_b.len(),
                    wb.len(),
                    "bil {w}x{h}->{ow}x{oh} pat={pattern} len"
                );
                let want_chw: Vec<u32> = (0..3)
                    .flat_map(|c| (0..plane).map(move |idx| wb[idx * 3 + c].to_bits()))
                    .collect();
                assert_eq!(
                    bits(&got_b),
                    want_chw,
                    "bil {w}x{h}->{ow}x{oh} pat={pattern}"
                );
            }
        }
    }

    #[test]
    fn torch_aa_sums_to_window_panics_on_zero_width_and_matches_scalar_on_oversized_dst() {
        let bits = |xs: &[f32]| xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let avx2 = torch_aa_test::sums_avx2_available();
        for len in [0_usize, 3] {
            assert!(
                std::panic::catch_unwind(|| torch_aa_sums_to_window_scalar(
                    &[],
                    &mut vec![0.0; len]
                ))
                .is_err(),
                "scalar zero-width len={len}"
            );
            if avx2 {
                assert!(
                    std::panic::catch_unwind(|| torch_aa_sums_to_window_try_avx2(
                        &[],
                        &mut vec![0.0; len]
                    ))
                    .is_err(),
                    "avx2 zero-width len={len}"
                );
            }
        }
        let (out_w, sentinel) = (9_usize, f32::from_bits(0x7fa5_a5a5));
        let row = out_w * 3;
        let sums: Vec<[[f32; 4]; 8]> = (0..out_w)
            .map(|x| {
                std::array::from_fn(|r| {
                    [
                        (x * 11 + r) as f32,
                        -((x * 5 + r) as f32),
                        (r * 17 + x) as f32 + 0.5,
                        f32::from_bits(0x7fc0_5555),
                    ]
                })
            })
            .collect();
        for extra_len in [9 * row, 2 * row + 2] {
            let mut sc = vec![sentinel; extra_len];
            torch_aa_sums_to_window_scalar(&sums, &mut sc);
            let written = (extra_len / row).min(8) * row;
            assert!(sc[written..]
                .iter()
                .all(|v| v.to_bits() == sentinel.to_bits()));
            if avx2 {
                let mut av = vec![sentinel; extra_len];
                assert!(torch_aa_sums_to_window_try_avx2(&sums, &mut av));
                assert_eq!(bits(&av), bits(&sc), "oversized len={extra_len}");
            }
        }
    }

    #[cfg(all(debug_assertions, target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    #[should_panic(expected = "a band is whole source rows with one slot per column")]
    fn fill_band_u8_f32_debug_panics_on_short_band() {
        let src = vec![7_u8; 16 * 8 * 3];
        let mut band = vec![[[f32::NAN; 4]; 8]; 15];
        let _ = fill_band_u8_f32(&src, 16, 8, &mut band);
    }

    #[cfg(all(debug_assertions, target_arch = "x86_64", not(target_feature = "avx2")))]
    #[test]
    #[should_panic(expected = "a band is whole source rows with one slot per column")]
    fn fill_band_u8_f32_debug_panics_on_short_src() {
        let src = vec![7_u8; 16 * 8 * 3 - 1];
        let mut band = vec![[[f32::NAN; 4]; 8]; 16];
        let _ = fill_band_u8_f32(&src, 16, 8, &mut band);
    }

    #[test]
    fn fill_band_u8_f32_checked_refuses_invalid_bounds_and_delegates_fallback() {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            assert!(
                !torch_aa_test::without_band_avx2(band_fill_avx2_available),
                "without_band_avx2 must report AVX2 unavailable"
            );
            let ok_src = vec![7_u8; 16 * 8 * 3];
            let short_src = vec![7_u8; 16 * 8 * 3 - 1];
            let cases: &[(&str, &[u8], usize, usize, usize)] = &[
                ("short_band", &ok_src, 16, 8, 15),
                ("short_src", &short_src, 16, 8, 16),
                ("zero_rows", &ok_src, 16, 0, 16),
                ("in_w_past_band", &ok_src, usize::MAX / 2, 8, 16),
            ];
            for hidden in [false, true] {
                for &(label, src, in_w, band_rows, band_len) in cases {
                    let mut band = vec![[[-1.0_f32; 4]; 8]; band_len];
                    let _ = torch_aa_test::take_band_fill();
                    let ran = if hidden {
                        torch_aa_test::without_band_avx2(|| {
                            fill_band_u8_f32_checked(src, in_w, band_rows, &mut band)
                        })
                    } else {
                        fill_band_u8_f32_checked(src, in_w, band_rows, &mut band)
                    };
                    assert!(
                        !ran,
                        "{label} (hidden={hidden}): declined band must return false so caller runs inline loop"
                    );
                    assert_eq!(
                        torch_aa_test::take_band_fill(),
                        (0, 0, 0, 0),
                        "{label} (hidden={hidden}): counters must stay zero"
                    );
                    assert!(
                        band.as_flattened()
                            .as_flattened()
                            .iter()
                            .all(|&v| v.to_bits() == (-1.0_f32).to_bits()),
                        "{label} (hidden={hidden}): band must remain untouched"
                    );
                }
            }
            let mut band = vec![[[-1.0_f32; 4]; 8]; 16];
            let _ = torch_aa_test::take_band_fill();
            assert!(
                !fill_band_u8_f32(&ok_src, 16, 0, &mut band),
                "zero_rows via fill_band_u8_f32 must not panic and must return false"
            );
            assert_eq!(torch_aa_test::take_band_fill(), (0, 0, 0, 0));
            assert!(band
                .as_flattened()
                .as_flattened()
                .iter()
                .all(|&v| v.to_bits() == (-1.0_f32).to_bits()));

            let mut band = vec![[[-1.0_f32; 4]; 8]; 16];
            let _ = torch_aa_test::take_band_fill();
            let ran = torch_aa_test::without_band_avx2(|| {
                fill_band_u8_f32_checked(&ok_src, 16, 8, &mut band)
            });
            assert!(
                !ran,
                "hidden AVX2 must return false so caller runs inline loop"
            );
            assert_eq!(torch_aa_test::take_band_fill(), (0, 0, 0, 0));
            assert!(band
                .as_flattened()
                .as_flattened()
                .iter()
                .all(|&v| v.to_bits() == (-1.0_f32).to_bits()));

            let mut band = vec![[[-1.0_f32; 4]; 8]; 16];
            let _ = torch_aa_test::take_band_fill();
            let expect_avx2 = band_fill_avx2_available();
            let ran = fill_band_u8_f32_checked(&ok_src, 16, 8, &mut band);
            assert_eq!(
                ran, expect_avx2,
                "direct valid-bounds call must match band_fill_avx2_available()"
            );
            if expect_avx2 {
                assert_eq!(
                    torch_aa_test::take_band_fill(),
                    (32, 32, 0, 0),
                    "AVX2 clone must record 32 full-band quads on 16x8"
                );
                assert!(band
                    .as_flattened()
                    .as_flattened()
                    .iter()
                    .all(|&v| v.to_bits() != (-1.0_f32).to_bits()));
            } else {
                assert_eq!(
                    torch_aa_test::take_band_fill(),
                    (0, 0, 0, 0),
                    "default clone must record zero counters on 16x8"
                );
                assert!(band
                    .as_flattened()
                    .as_flattened()
                    .iter()
                    .all(|&v| v.to_bits() == (-1.0_f32).to_bits()));
            }
            assert_eq!(
                band_fill_checked_rows(usize::MAX, usize::MAX / 2, 1, usize::MAX),
                None,
                "in_w * 3 overflow must return None"
            );
            assert_eq!(
                band_fill_checked_rows(usize::MAX, usize::MAX / 4, 8, usize::MAX),
                None,
                "rows * row_bytes overflow must return None"
            );
        }
        #[cfg(any(not(target_arch = "x86_64"), target_feature = "avx2"))]
        {
            assert!(
                !band_fill_avx2_available(),
                "static-AVX2 and non-x86 builds must use the inline loop"
            );
            let ok_src = vec![7_u8; 16 * 8 * 3];
            let mut band = vec![[[-1.0_f32; 4]; 8]; 16];
            assert!(
                !fill_band_u8_f32(&ok_src, 16, 8, &mut band),
                "static-AVX2 and non-x86 stub must return false"
            );
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "identity_band requires the identity sample")]
    fn torch_aa_identity_band_debug_assert_rejects_scaling_sample() {
        let w = TorchAaBicubicWeights::new(8, 8, 4, 4).unwrap();
        let src = vec![12_u8; 8 * 8 * 3];
        let mut rows = TorchAaRows {
            axis: TorchAaAxis {
                bounds: &w.y.0,
                weights: &w.y.1,
            },
            strip: 4,
            full: |_: &[f32]| {},
            out: Vec::new(),
            scratch: None,
            identity_band: true,
        };
        let _ = torch_aa_passes(
            &src,
            8,
            &TorchAaAxis {
                bounds: &w.x.0,
                weights: &w.x.1,
            },
            &mut rows,
            |_, b| f32::from(b) * 0.5,
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "identity_band requires the identity sample")]
    fn torch_aa_identity_band_debug_assert_rejects_scaling_sample_on_tiled_shape() {
        let w = TorchAaBicubicWeights::new(1025, 8, 480, 4).unwrap();
        let src = vec![12_u8; 1025 * 8 * 3];
        let rows = TorchAaRows {
            axis: TorchAaAxis {
                bounds: &w.y.0,
                weights: &w.y.1,
            },
            strip: 4,
            full: |_: &[f32]| {},
            out: Vec::new(),
            scratch: None,
            identity_band: true,
        };
        let _ = torch_aa_resize(
            &src,
            1025,
            &TorchAaAxis {
                bounds: &w.x.0,
                weights: &w.x.1,
            },
            rows,
            |_, b| f32::from(b) * 0.5,
        );
    }

    #[test]
    fn the_torch_passes_read_every_byte_through_its_own_channel() {
        let sample = |channel: usize, byte: u8| match channel {
            0 => f32::from(byte) * 0.75 - 3.0,
            1 => 250.0 - f32::from(byte),
            _ => f32::from(byte) * 1.5 + 0.125,
        };
        for filter in [TorchAaFilter::Bicubic, TorchAaFilter::Bilinear] {
            for (width, height, out_w, out_h) in [
                (1_usize, 1_usize, 3_usize, 2_usize),
                (1, 9, 3, 4),
                (2, 9, 1, 4),
                (6, 11, 13, 4),
                (63, 8, 21, 3),
                (64, 7, 128, 13),
                (65, 17, 9, 5),
                (127, 16, 254, 6),
                (129, 3, 43, 7),
                (200, 25, 61, 9),
            ] {
                let data: Vec<u8> = (0..width * height * 3)
                    .map(|i| u8::try_from((i * 151 + i / 7) % 256).unwrap())
                    .collect();
                let (x_bounds, x_weights) = torch_aa_weights(width, out_w, filter);
                let (y_bounds, y_weights) = torch_aa_weights(height, out_h, filter);
                let across: Vec<f32> = (0..height * out_w * 3)
                    .map(|i| {
                        let (y, x, c) = (i / (out_w * 3), i / 3 % out_w, i % 3);
                        let (start, count) = x_bounds[x];
                        let row = &data[y * width * 3..][..width * 3];
                        let values = (start..start + count).map(|j| sample(c, row[j * 3 + c]));
                        torch_aa_reference(&x_weights[x][..count], values)
                    })
                    .collect();
                let want: Vec<u32> = (0..out_h * out_w * 3)
                    .map(|i| {
                        let (y, at) = (i / (out_w * 3), i % (out_w * 3));
                        let (start, count) = y_bounds[y];
                        let values = (start..start + count).map(|r| across[r * out_w * 3 + at]);
                        torch_aa_reference(&y_weights[y][..count], values).to_bits()
                    })
                    .collect();
                let x = TorchAaAxis {
                    bounds: &x_bounds,
                    weights: &x_weights,
                };
                let rows = || TorchAaRows {
                    identity_band: false,
                    axis: TorchAaAxis {
                        bounds: &y_bounds,
                        weights: &y_weights,
                    },
                    strip: out_h,
                    full: |_: &[f32]| (),
                    out: Vec::new(),
                    scratch: None,
                };
                let bodies = [
                    (
                        "the dispatching entry point",
                        torch_aa_resize(&data, width, &x, rows(), sample),
                    ),
                    (
                        "the generic body",
                        torch_aa_passes(&data, width, &x, &mut rows(), sample),
                    ),
                ];
                for (body, got) in bodies {
                    let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got.len(), want.len());
                    if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                        panic!(
                            "{width}x{height} -> {out_w}x{out_h} through {body}: value {i} \
                             is {:#010x}, the reference's {:#010x}",
                            got[i], want[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_torch_width_pass_is_left_out_only_at_a_kept_width() {
        for filter in [TorchAaFilter::Bicubic, TorchAaFilter::Bilinear] {
            for in_w in 1..=2048_usize {
                for out_w in [in_w - 1, in_w, in_w + 1] {
                    if out_w == 0 {
                        continue;
                    }
                    let (bounds, weights) = torch_aa_weights(in_w, out_w, filter);
                    let x = TorchAaAxis {
                        bounds: &bounds,
                        weights: &weights,
                    };
                    assert_eq!(
                        torch_aa_width_is_kept(in_w, &x),
                        out_w == in_w,
                        "{in_w} -> {out_w}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_torch_center_loses_its_half_at_two_to_the_23() {
        let half = |i: usize| f64::from(torch_aa_center(1.0, i)) - i as f64;
        assert_eq!(half(0), 0.5);
        assert_eq!(half((1 << 23) - 1), 0.5, "the last center below 2^23");
        assert_eq!(half(1 << 23), 0.0, "the center of 2^23");
        for filter in [TorchAaFilter::Bicubic, TorchAaFilter::Bilinear] {
            assert_eq!(filter.weight(0.0), 1.0);
            assert_ne!(filter.weight(0.5), 1.0, "a tap half a pixel off");
        }
    }

    #[test]
    fn a_kept_torch_width_reads_as_its_width_pass() {
        type StripRows<'a> = TorchAaRows<'a, &'a mut dyn FnMut(&[f32])>;
        let mapped = |channel: usize, byte: u8| match channel {
            0 => f32::from(byte) * 0.75 - 3.0,
            1 => 250.0 - f32::from(byte),
            _ => f32::from(byte) * 1.5 + 0.125,
        };
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let widths = (1..=48_usize).chain((64..=2048).step_by(16));
        for filter in [TorchAaFilter::Bicubic, TorchAaFilter::Bilinear] {
            for width in widths.clone() {
                for (height, out_h, strip) in [
                    (1, 1, 1),
                    (9, 16, 16),
                    (9, 16, 1),
                    (17, 17, 1),
                    (8, 3, 3),
                    (8, 3, 1),
                ] {
                    let data: Vec<u8> = (0..width * height * 3)
                        .map(|i| u8::try_from((i * 151 + i / 7) % 256).unwrap())
                        .collect();
                    let (x_bounds, x_weights) = torch_aa_weights(width, width, filter);
                    let (y_bounds, y_weights) = torch_aa_weights(height, out_h, filter);
                    let x = TorchAaAxis {
                        bounds: &x_bounds,
                        weights: &x_weights,
                    };
                    assert!(torch_aa_width_is_kept(width, &x));
                    let strips = |strip: usize, run: &mut dyn FnMut(StripRows<'_>) -> Vec<f32>| {
                        let mut got = Vec::new();
                        let mut push = |rows: &[f32]| {
                            assert_eq!(rows.len(), strip * width * 3, "a strip of {strip} rows");
                            got.extend_from_slice(rows);
                        };
                        let last = run(TorchAaRows {
                            identity_band: false,
                            axis: TorchAaAxis {
                                bounds: &y_bounds,
                                weights: &y_weights,
                            },
                            strip,
                            full: &mut push,
                            out: Vec::new(),
                            scratch: None,
                        });
                        assert_eq!(bits(&last), bits(&got[got.len() - strip * width * 3..]));
                        bits(&got)
                    };
                    for (name, sample) in [
                        (
                            "bytes",
                            &(|_: usize, byte: u8| f32::from(byte)) as &dyn Fn(usize, u8) -> f32,
                        ),
                        ("maps", &mapped as &dyn Fn(usize, u8) -> f32),
                    ] {
                        let whole = strips(out_h, &mut |mut rows| {
                            torch_aa_passes(&data, width, &x, &mut rows, sample)
                        });
                        assert_eq!(whole.len(), out_h * width * 3);
                        let want = strips(strip, &mut |mut rows| {
                            torch_aa_passes(&data, width, &x, &mut rows, sample)
                        });
                        let kept = strips(strip, &mut |mut rows| {
                            torch_aa_passes_of::<_, true>(&data, width, &x, &mut rows, sample)
                        });
                        let entry = strips(strip, &mut |rows| {
                            torch_aa_resize(&data, width, &x, rows, sample)
                        });
                        for (body, got) in [
                            ("the width pass in strips", want),
                            ("the generic body", kept),
                            ("the entry point", entry),
                        ] {
                            assert_eq!(
                                got.len(),
                                whole.len(),
                                "{width}x{height} -> {width}x{out_h}, {name}, through {body}"
                            );
                            if let Some(i) = (0..whole.len()).find(|&i| got[i] != whole[i]) {
                                panic!(
                                    "{width}x{height} -> {width}x{out_h} in strips of {strip}, \
                                     {name}, through {body}: value {i} is {:#010x}, the width \
                                     pass's {:#010x}",
                                    got[i], whole[i]
                                );
                            }
                        }
                    }
                }
            }
        }
        let data: Vec<u8> = (0..256 * 2 * 3)
            .map(|i: usize| (i / 3 % 256) as u8)
            .collect();
        let weights = TorchAaBicubicWeights::new(256, 2, 256, 3).unwrap();
        let x = TorchAaAxis {
            bounds: &weights.x.0,
            weights: &weights.x.1,
        };
        let mut rows = TorchAaRows {
            identity_band: false,
            axis: TorchAaAxis {
                bounds: &weights.y.0,
                weights: &weights.y.1,
            },
            strip: 3,
            full: |_: &[f32]| (),
            out: Vec::new(),
            scratch: None,
        };
        let sample = |_: usize, byte: u8| f32::from(byte);
        assert_eq!(
            bits(&weights.resize(&data).unwrap()),
            bits(&torch_aa_passes(&data, 256, &x, &mut rows, sample))
        );
    }

    fn torch_aa_body_taken(
        (width, height, out_w, out_h): (usize, usize, usize, usize),
        run: impl FnOnce(&[u8], &TorchAaAxis<'_>, TorchAaRows<'_, fn(&[f32])>) -> Vec<f32>,
    ) -> (Vec<f32>, Option<bool>) {
        let data: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let (x_bounds, x_weights) = torch_aa_weights(width, out_w, TorchAaFilter::Bicubic);
        let (y_bounds, y_weights) = torch_aa_weights(height, out_h, TorchAaFilter::Bicubic);
        let x = TorchAaAxis {
            bounds: &x_bounds,
            weights: &x_weights,
        };
        let rows = TorchAaRows {
            identity_band: false,
            axis: TorchAaAxis {
                bounds: &y_bounds,
                weights: &y_weights,
            },
            strip: out_h,
            full: (|_: &[f32]| ()) as fn(&[f32]),
            out: Vec::new(),
            scratch: None,
        };
        let _ = torch_aa_test::take();
        let out = run(&data, &x, rows);
        (out, torch_aa_test::take())
    }

    #[test]
    fn torch_aa_resize_takes_the_kept_body_where_the_width_is_kept() {
        #[cfg(target_arch = "x86_64")]
        let fma = std::arch::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let fma = false;
        let bytes = |_: usize, byte: u8| f32::from(byte);
        let resize = |shape| {
            torch_aa_body_taken(shape, |data, x, rows| {
                torch_aa_resize(data, shape.0, x, rows, bytes)
            })
        };
        for (width, height) in [(1, 1), (5, 9), (64, 17), (333, 24)] {
            let kept = (width, height, width, height + 3);
            let changed = (width, height, width + 1, height + 3);
            let taken = |run: &dyn Fn() -> (Vec<f32>, Option<bool>)| {
                let _ = torch_aa_test::take_fma();
                let (_, width_kept) = run();
                (width_kept, torch_aa_test::take_fma())
            };
            if fma {
                assert_eq!(
                    taken(&|| resize(kept)),
                    (Some(true), true),
                    "{kept:?} on the FMA body"
                );
                assert_eq!(
                    taken(&|| resize(changed)),
                    (Some(false), true),
                    "{changed:?} on the FMA body"
                );
            }
            assert_eq!(
                taken(&|| torch_aa_test::without_fma(|| resize(kept))),
                (Some(true), false),
                "{kept:?} without FMA"
            );
            assert_eq!(
                taken(&|| torch_aa_test::without_fma(|| resize(changed))),
                (Some(false), false),
                "{changed:?} without FMA"
            );
        }
    }

    #[test]
    fn the_portable_passes_take_the_kept_body_where_the_width_is_kept() {
        let bytes = |_: usize, byte: u8| f32::from(byte);
        for (width, height) in [(1, 1), (5, 9), (64, 17), (333, 24)] {
            for (out_w, kept) in [(width, true), (width + 1, false)] {
                let shape = (width, height, out_w, height + 3);
                let (got, ran) = torch_aa_body_taken(shape, |data, x, mut rows| {
                    torch_aa_passes_chosen(data, width, x, &mut rows, bytes)
                });
                assert_eq!(ran, Some(kept), "{shape:?}");
                let (want, _) = torch_aa_body_taken(shape, |data, x, mut rows| {
                    torch_aa_passes(data, width, x, &mut rows, bytes)
                });
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "{shape:?}");
            }
        }
    }

    fn torch_aa_weights_zeroed_reference(
        in_size: usize,
        out_size: usize,
        filter: TorchAaFilter,
    ) -> (Vec<(usize, usize)>, Vec<f32>, usize) {
        let scale = in_size as f32 / out_size as f32;
        let (support, invscale) = if scale >= 1.0 {
            (filter.support() * scale, 1.0 / scale)
        } else {
            (filter.support(), 1.0)
        };
        let max_taps = (support.ceil() as usize) * 2 + 1;
        let mut bounds = Vec::with_capacity(out_size);
        let mut values = vec![0.0_f32; out_size * max_taps];
        for (i, row) in values.chunks_exact_mut(max_taps).enumerate() {
            let center = torch_aa_center(scale, i);
            let start = (f64::from(center - support) + 0.5).max(0.0) as usize;
            let end = ((f64::from(center + support) + 0.5) as usize).min(in_size);
            let count = end.saturating_sub(start).min(max_taps);
            let w = &mut row[..count];
            for (wx, j) in w.iter_mut().zip(start..) {
                let x = (f64::from(j as f32 - center) + 0.5) * f64::from(invscale);
                *wx = filter.weight(x as f32);
            }
            let total: f32 = w.iter().sum();
            if total != 0.0 {
                for wx in w {
                    *wx /= total;
                }
            }
            bounds.push((start, count));
        }
        (bounds, values, max_taps)
    }

    /// Unzeroed `torch_aa_weights` matches the zeroed reference bit for bit on edges and random pairs.
    #[test]
    fn torch_aa_weights_matches_zeroed_reference() {
        let cases = [
            (1, 1, TorchAaFilter::Bilinear),
            (1, 1, TorchAaFilter::Bicubic),
            (1, 8, TorchAaFilter::Bicubic),
            (8, 1, TorchAaFilter::Bicubic),
            (15, 29, TorchAaFilter::Bilinear),
            (15, 29, TorchAaFilter::Bicubic),
            (4096, 1, TorchAaFilter::Bicubic),
            (4096, 1, TorchAaFilter::Bilinear),
            (256, 512, TorchAaFilter::Bicubic),
            (1024, 1024, TorchAaFilter::Bicubic),
            (1920, 1024, TorchAaFilter::Bicubic),
            (3840, 1536, TorchAaFilter::Bicubic),
            (4096, 1536, TorchAaFilter::Bicubic),
            (8192, 2560, TorchAaFilter::Bicubic),
            (8192, 512, TorchAaFilter::Bicubic),
            (3840, 728, TorchAaFilter::Bilinear),
            (4096, 728, TorchAaFilter::Bilinear),
            (8192, 504, TorchAaFilter::Bilinear),
            (300, 100, TorchAaFilter::Bicubic),
        ];
        let mut saw_full = false;
        let mut saw_one = false;
        for (in_size, out_size, filter) in cases {
            let (want_b, want_v, stride) =
                torch_aa_weights_zeroed_reference(in_size, out_size, filter);
            let name = match filter {
                TorchAaFilter::Bilinear => "bilinear",
                TorchAaFilter::Bicubic => "bicubic",
            };
            let (got_b, got_w) = torch_aa_weights(in_size, out_size, filter);
            assert_eq!(got_w.stride, stride);
            assert_eq!(got_w.values.len(), out_size * stride);
            assert_eq!(got_w.values.capacity(), out_size * stride);
            assert_eq!(got_b, want_b, "{in_size}->{out_size} {name}");
            let got_bits: Vec<u32> = got_w.values.iter().map(|v| v.to_bits()).collect();
            let want_bits: Vec<u32> = want_v.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, want_bits, "{in_size}->{out_size} {name}");
            saw_full |= got_b.iter().any(|&(_, c)| c == stride);
            saw_one |= got_b.iter().any(|&(_, c)| c == 1);
        }
        assert!(saw_full, "cases must exercise count == max_taps");
        assert!(saw_one, "cases must exercise count == 1");

        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..2_000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let in_size = ((state >> 32) as usize % 96) + 1;
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let out_size = ((state >> 32) as usize % 96) + 1;
            for (name, filter) in [
                ("bilinear", TorchAaFilter::Bilinear),
                ("bicubic", TorchAaFilter::Bicubic),
            ] {
                let (want_b, want_v, stride) =
                    torch_aa_weights_zeroed_reference(in_size, out_size, filter);
                let (got_b, got_w) = torch_aa_weights(in_size, out_size, filter);
                assert_eq!(got_b, want_b);
                assert_eq!(got_w.stride, stride);
                let got_bits: Vec<u32> = got_w.values.iter().map(|v| v.to_bits()).collect();
                let want_bits: Vec<u32> = want_v.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    got_bits, want_bits,
                    "mismatch on {in_size}->{out_size} {name}"
                );
            }
        }
    }

    #[test]
    fn a_kept_width_fill_writes_its_rows_and_no_others() {
        let bytes = |_: usize, byte: u8| f32::from(byte);
        for shape in [
            (24, 37, 24, 40),
            (7, 8, 7, 3),
            (3, 61, 3, 61),
            (100, 9, 100, 9),
        ] {
            let (_, ran) = torch_aa_body_taken(shape, |data, x, mut rows| {
                torch_aa_passes_of::<_, true>(data, shape.0, x, &mut rows, bytes)
            });
            assert_eq!(ran, Some(true));
        }
        let (width, rows_in_band) = (5, 2);
        let len = width * 3 * rows_in_band;
        let window = |fill: Range<usize>| {
            let mut rows = vec![1.0_f32; 4 * len];
            let slot = len..2 * len;
            let window = torch_aa_test::poison(&mut rows, slot);
            rows[fill].fill(2.0);
            std::panic::catch_unwind(|| torch_aa_test::check_fill(&rows, window)).is_ok()
        };
        assert!(window(len..2 * len));
        assert!(!window(len..2 * len + 3), "one pixel long");
        assert!(!window(len..2 * len - 3), "one pixel short");
        assert!(!window(len..2 * len - width * 3), "one row short");
    }

    #[test]
    fn the_fill_check_covers_each_band_s_rows() {
        let bytes = |_: usize, byte: u8| f32::from(byte);
        for shape in [
            (24, 37, 24, 40),
            (7, 8, 7, 3),
            (3, 61, 3, 61),
            (100, 9, 100, 9),
            (5, 16, 5, 7),
        ] {
            let (width, height) = (shape.0, shape.1);
            let _ = torch_aa_test::slots();
            torch_aa_body_taken(shape, |data, x, mut rows| {
                torch_aa_passes_of::<_, true>(data, width, x, &mut rows, bytes)
            });
            let slots = torch_aa_test::slots();
            let row = width * 3;
            let bands: Vec<usize> = (0..height)
                .step_by(8)
                .map(|first| (height - first).min(8))
                .collect();
            assert_eq!(slots.len(), bands.len(), "{shape:?}");
            for ((slot, window), rows) in slots.iter().zip(&bands) {
                assert_eq!(slot.len(), rows * row, "{shape:?}: {slot:?}");
                assert_eq!(slot.start % row, 0, "{shape:?}: {slot:?}");
                assert!(slot.end <= *window, "{shape:?}: {slot:?} of {window}");
            }
            assert_eq!(
                slots.iter().map(|(slot, _)| slot.len()).sum::<usize>(),
                height * row,
                "{shape:?}"
            );
        }
    }

    #[test]
    fn a_kept_width_hands_on_a_negative_zero_an_infinity_and_a_nan() {
        let data = [0, 9, 9, 7, 9, 9, 7, 9, 9];
        for (value, at, width_pass) in [
            (-0.0_f32, 0, 0.0_f32),
            (f32::INFINITY, 3, f32::NAN),
            (f32::NAN, 3, f32::NAN),
        ] {
            let sample = move |channel: usize, byte: u8| {
                if channel == 0 && byte == 0 {
                    value
                } else {
                    1.0
                }
            };
            let shape = (3, 1, 3, 1);
            let (out, _) = torch_aa_body_taken(shape, |_, x, mut rows| {
                torch_aa_passes(&data, 3, x, &mut rows, sample)
            });
            assert!(
                out[at].to_bits() == width_pass.to_bits()
                    || (width_pass.is_nan() && out[at].is_nan()),
                "{value}: the width pass gives {}",
                out[at]
            );
            let (out, _) = torch_aa_body_taken(shape, |_, x, mut rows| {
                torch_aa_passes_of::<_, true>(&data, 3, x, &mut rows, sample)
            });
            let want: Vec<u32> = data
                .iter()
                .enumerate()
                .map(|(i, &byte)| sample(i % 3, byte).to_bits())
                .collect();
            let got: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "{value}: the kept body");
        }
    }

    #[test]
    fn a_torch_bicubic_strip_that_does_not_divide_the_height_is_refused() {
        let weights = TorchAaBicubicWeights::new(4, 4, 2, 4).unwrap();
        for strip in [0, 3] {
            let got = weights.resize_strips(&[0; 48], strip, |_| ());
            assert!(
                matches!(got, Err(TransformError::ShapeError(_))),
                "a strip of {strip} rows"
            );
        }
    }

    #[test]
    fn the_strips_of_a_torch_bicubic_resize_are_the_rows_of_its_whole_output() {
        let (width, height, out_w, out_h) = (7_u32, 5_u32, 3_u32, 6_u32);
        let data: Vec<u8> = (0..width * height * 3)
            .map(|i| u8::try_from(i * 37 % 251).unwrap())
            .collect();
        let weights = TorchAaBicubicWeights::new(width, height, out_w, out_h).unwrap();
        let whole = weights.resize(&data).unwrap();
        assert_eq!(whole.len(), (out_w * out_h * 3) as usize);
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for strip in [1, 2, 3, 6] {
            let mut strips = Vec::new();
            let last = weights
                .resize_strips(&data, strip, |done| strips.extend_from_slice(done))
                .unwrap();
            assert_eq!(bits(&strips), bits(&whole), "strips of {strip} rows");
            assert_eq!(
                last.len(),
                strip * (out_w * 3) as usize,
                "strips of {strip} rows"
            );
            assert_eq!(
                bits(&last),
                bits(&whole[whole.len() - last.len()..]),
                "the last strip of {strip} rows"
            );
        }
    }

    fn torch_aa_vert_scalar_ref(
        rows: &[f32],
        row: usize,
        first: usize,
        kept: usize,
        weights: &[f32],
        count: usize,
    ) -> Vec<f32> {
        (0..row)
            .map(|i| {
                torch_aa_reference(
                    &weights[..count],
                    (0..count).map(|t| rows[((first + t) % kept) * row + i]),
                )
            })
            .collect()
    }

    fn torch_aa_resize_scalar_ref(
        data: &[u8],
        in_w: usize,
        in_h: usize,
        out_w: usize,
        out_h: usize,
    ) -> Vec<f32> {
        let (xb, xw) = torch_aa_weights(in_w, out_w, TorchAaFilter::Bicubic);
        let (yb, yw) = torch_aa_weights(in_h, out_h, TorchAaFilter::Bicubic);
        let row = out_w * 3;
        let mid: Vec<f32> = (0..in_h * row)
            .map(|i| {
                let (y, x, c) = (i / row, i / 3 % out_w, i % 3);
                let (start, count) = xb[x];
                let src = &data[y * in_w * 3..][..in_w * 3];
                torch_aa_reference(
                    &xw[x][..count],
                    (start..start + count).map(|j| f32::from(src[j * 3 + c])),
                )
            })
            .collect();
        let mut out = vec![0.0_f32; out_h * row];
        for oy in 0..out_h {
            let (start, count) = yb[oy];
            let r = torch_aa_vert_scalar_ref(&mid, row, start, in_h, &yw[oy], count);
            out[oy * row..(oy + 1) * row].copy_from_slice(&r);
        }
        out
    }

    #[test]
    fn torch_aa_vert_4_matches_scalar_and_dispatches_by_count() {
        let to_bits = |s: &[f32]| -> Vec<u32> { s.iter().map(|v| v.to_bits()).collect() };
        let expect_vert_4 = torch_aa_test::vert_4_available();

        let weights = [0.193_71_f32, 0.317_19_f32, 0.289_43_f32, 0.199_67_f32];
        let mut split_diff_found = false;
        for &kept in &[4usize, 8] {
            for &row in &[3usize, 6, 30, 32, 33, 63, 64, 67, 96, 105] {
                let rows: Vec<f32> = (0..kept * row)
                    .map(|i| {
                        ((i.wrapping_mul(73).wrapping_add(19) % 256) as f32) * 1.137_19 - 87.31
                    })
                    .collect();
                for &first in &[0usize, 1, kept - 1, kept - 2] {
                    let want = torch_aa_vert_scalar_ref(&rows, row, first, kept, &weights, 4);
                    let mut got = vec![f32::from_bits(0x7fc0_dead); row];
                    let ran = torch_aa_vert_4(&mut got, &rows, row, first, kept, &weights);
                    assert_eq!(ran, expect_vert_4, "vert_4 dispatch mismatch");
                    if ran {
                        assert_eq!(
                            to_bits(&got),
                            to_bits(&want),
                            "vert_4 parity kept={kept} row={row} first={first}"
                        );
                    }
                    let mut shifted = vec![0.0_f32; row];
                    let r0 = &rows[(first % kept) * row..][..row];
                    let r1 = &rows[((first + 1) % kept) * row..][..row];
                    let r2 = &rows[((first + 2) % kept) * row..][..row];
                    let r3 = &rows[((first + 3) % kept) * row..][..row];
                    for i in 0..row {
                        let v = weights[0] * r0[i] + weights[1] * r1[i];
                        shifted[i] = weights[3].mul_add(r3[i], weights[2].mul_add(r2[i], v));
                    }
                    if to_bits(&shifted) != to_bits(&want) {
                        split_diff_found = true;
                    }
                }
            }
        }
        assert!(
            split_diff_found,
            "4-tap test inputs must distinguish moving the plain/FMA split by one tap"
        );

        let (iw, ih, ow, oh) = (41usize, 360usize, 23usize, 384usize);
        let img360: Vec<u8> = (0..iw * ih * 3)
            .map(|i| ((i.wrapping_mul(37).wrapping_add(11)) % 256) as u8)
            .collect();
        let want360 = torch_aa_resize_scalar_ref(&img360, iw, ih, ow, oh);
        let _ = torch_aa_test::take_vert_taps();
        let got360 =
            resize_bicubic_torch_aa_f32(&img360, iw as u32, ih as u32, ow as u32, oh as u32)
                .unwrap();
        let want_360 = if expect_vert_4 {
            (380, 0, 0, 4)
        } else {
            (0, 0, 0, 384)
        };
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_360,
            "360p 4-tap dispatch"
        );
        assert_eq!(to_bits(&got360), to_bits(&want360), "360p odd-width parity");

        let _ = torch_aa_test::take();
        let _ = torch_aa_test::take_vert_taps();
        let got360_kept =
            resize_bicubic_torch_aa_f32(&img360, iw as u32, ih as u32, iw as u32, oh as u32)
                .unwrap();
        assert_eq!(
            torch_aa_test::take(),
            Some(true),
            "41x360 -> 41x384 must take kept-width body"
        );
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_360,
            "360p kept-width 4-tap dispatch"
        );
        assert_eq!(
            to_bits(&got360_kept),
            to_bits(&torch_aa_resize_scalar_ref(&img360, iw, ih, iw, oh)),
            "360p kept-width bit parity"
        );

        let w360 = TorchAaBicubicWeights::new(iw as u32, ih as u32, ow as u32, oh as u32).unwrap();
        let mut sc = TorchAaScratch::default();
        let mut stripped = Vec::with_capacity(want360.len());
        let _ = torch_aa_test::take_vert_taps();
        w360.resize_strips_with_scratch(&img360, 16, &mut sc, |s| stripped.extend_from_slice(s))
            .unwrap();
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_360,
            "360p multi-strip dispatch"
        );
        assert_eq!(
            to_bits(&stripped),
            to_bits(&want360),
            "360p multi-strip parity"
        );

        let _ = torch_aa_test::take_vert_taps();
        let got_nofma = torch_aa_test::without_fma(|| {
            resize_bicubic_torch_aa_f32(&img360, iw as u32, ih as u32, ow as u32, oh as u32)
                .unwrap()
        });
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            (0, 0, 0, 384),
            "without_fma must stay on generic road"
        );
        assert_eq!(to_bits(&got_nofma), to_bits(&want360), "without_fma parity");

        let (iw3, ih3, ow3, oh3) = (19usize, 60usize, 11usize, 48usize);
        let img_n: Vec<u8> = (0..iw3 * ih3 * 3)
            .map(|i| ((i.wrapping_mul(29).wrapping_add(3)) % 256) as u8)
            .collect();
        let (yb3, _) = torch_aa_weights(ih3, oh3, TorchAaFilter::Bicubic);
        let n4 = yb3.iter().filter(|&&(_, c)| c == 4).count();
        let n5 = yb3.iter().filter(|&&(_, c)| c == 5).count();
        assert!(
            n4 > 0 && n5 > 0,
            "expected both 4- and 5-tap rows: {n4}/{n5}"
        );
        let _ = torch_aa_test::take_vert_taps();
        let got_n =
            resize_bicubic_torch_aa_f32(&img_n, iw3 as u32, ih3 as u32, ow3 as u32, oh3 as u32)
                .unwrap();
        let want_n = if expect_vert_4 {
            (n4, 0, 0, oh3 - n4)
        } else {
            (0, 0, 0, oh3)
        };
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_n,
            "count 5 neighbor must stay on generic road"
        );
        assert_eq!(
            to_bits(&got_n),
            to_bits(&torch_aa_resize_scalar_ref(&img_n, iw3, ih3, ow3, oh3)),
            "count 4/5 neighbor bit parity"
        );
    }

    #[test]
    fn torch_aa_vert_wide_matches_scalar_and_dispatches_by_count() {
        let to_bits = |s: &[f32]| -> Vec<u32> { s.iter().map(|v| v.to_bits()).collect() };
        let expect_fma = torch_aa_test::vert_4_available();

        let weights12 = [
            -0.017_31_f32,
            0.031_47,
            0.089_13,
            0.143_29,
            0.178_51,
            0.181_19,
            0.159_83,
            0.118_71,
            0.071_23,
            0.034_67,
            0.013_19,
            -0.003_91,
        ];
        for count in [11usize, 12] {
            let mut split_diff_found = false;
            for &kept in &[count, 16] {
                for &row in &[3usize, 31, 32, 33, 63, 64, 67, 99, 129] {
                    let rows: Vec<f32> = (0..kept * row)
                        .map(|i| {
                            ((i.wrapping_mul(79).wrapping_add(23) % 256) as f32) * 1.173_13 - 91.47
                        })
                        .collect();
                    for &first in &[0usize, 1, kept - 1, kept - 5] {
                        let want =
                            torch_aa_vert_scalar_ref(&rows, row, first, kept, &weights12, count);
                        let mut got = vec![f32::from_bits(0x7fc0_dead); row];
                        let ran = if count == 12 {
                            torch_aa_vert_wide::<6>(&mut got, &rows, row, first, kept, &weights12)
                        } else {
                            torch_aa_vert_wide::<5>(
                                &mut got,
                                &rows,
                                row,
                                first,
                                kept,
                                &weights12[..11],
                            )
                        };
                        assert_eq!(ran, expect_fma, "vert_{count} dispatch mismatch");
                        if ran {
                            assert_eq!(
                                to_bits(&got),
                                to_bits(&want),
                                "vert_{count} parity kept={kept} row={row} first={first}"
                            );
                        }
                        let shifted: Vec<f32> = (0..row)
                            .map(|i| {
                                let mut acc = weights12[0] * rows[(first % kept) * row + i];
                                for t in 1..8 {
                                    acc += weights12[t] * rows[((first + t) % kept) * row + i];
                                }
                                for t in 8..count {
                                    acc = weights12[t]
                                        .mul_add(rows[((first + t) % kept) * row + i], acc);
                                }
                                acc
                            })
                            .collect();
                        if to_bits(&shifted) != to_bits(&want) {
                            split_diff_found = true;
                        }
                    }
                }
            }
            assert!(
                split_diff_found,
                "{count}-tap inputs must distinguish moving the plain/FMA split by one tap"
            );
        }

        let (iw, ih, ow, oh) = (37usize, 1080usize, 23usize, 384usize);
        let img1080: Vec<u8> = (0..iw * ih * 3)
            .map(|i| ((i.wrapping_mul(53).wrapping_add(7)) % 256) as u8)
            .collect();
        let want1080 = torch_aa_resize_scalar_ref(&img1080, iw, ih, ow, oh);
        let want_1080 = if expect_fma {
            (0, 284, 96, 4)
        } else {
            (0, 0, 0, 384)
        };

        let _ = torch_aa_test::take_vert_taps();
        let got1080 =
            resize_bicubic_torch_aa_f32(&img1080, iw as u32, ih as u32, ow as u32, oh as u32)
                .unwrap();
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_1080,
            "1080p changed-width 11/12-tap dispatch"
        );
        assert_eq!(to_bits(&got1080), to_bits(&want1080), "1080p bit parity");

        let _ = torch_aa_test::take();
        let _ = torch_aa_test::take_vert_taps();
        let got1080_kept =
            resize_bicubic_torch_aa_f32(&img1080, iw as u32, ih as u32, iw as u32, oh as u32)
                .unwrap();
        assert_eq!(
            torch_aa_test::take(),
            Some(true),
            "37x1080 -> 37x384 must take kept-width body"
        );
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            want_1080,
            "1080p kept-width 11/12-tap dispatch"
        );
        assert_eq!(
            to_bits(&got1080_kept),
            to_bits(&torch_aa_resize_scalar_ref(&img1080, iw, ih, iw, oh)),
            "1080p kept-width bit parity"
        );

        let w1080 = TorchAaBicubicWeights::new(iw as u32, ih as u32, ow as u32, oh as u32).unwrap();
        for strip in [1usize, 16] {
            let mut sc = TorchAaScratch::default();
            let mut stripped = Vec::with_capacity(want1080.len());
            let _ = torch_aa_test::take_vert_taps();
            w1080
                .resize_strips_with_scratch(&img1080, strip, &mut sc, |s| {
                    stripped.extend_from_slice(s);
                })
                .unwrap();
            assert_eq!(
                torch_aa_test::take_vert_taps(),
                want_1080,
                "1080p strip={strip} dispatch"
            );
            assert_eq!(
                to_bits(&stripped),
                to_bits(&want1080),
                "1080p strip={strip} reuse parity"
            );
        }

        let _ = torch_aa_test::take_vert_taps();
        let got_nofma = torch_aa_test::without_fma(|| {
            resize_bicubic_torch_aa_f32(&img1080, iw as u32, ih as u32, ow as u32, oh as u32)
                .unwrap()
        });
        assert_eq!(
            torch_aa_test::take_vert_taps(),
            (0, 0, 0, 384),
            "1080p without_fma must stay on generic road"
        );
        assert_eq!(
            to_bits(&got_nofma),
            to_bits(&want1080),
            "1080p without_fma parity"
        );

        for (nh, target_taps) in [(900usize, 10usize), (1280, 13)] {
            let (yb, _) = torch_aa_weights(nh, oh, TorchAaFilter::Bicubic);
            let n_target = yb.iter().filter(|&&(_, c)| c == target_taps).count();
            let n4 = yb.iter().filter(|&&(_, c)| c == 4).count();
            let n11 = yb.iter().filter(|&&(_, c)| c == 11).count();
            let n12 = yb.iter().filter(|&&(_, c)| c == 12).count();
            assert!(
                n_target > 0,
                "expected {target_taps}-tap neighbor rows for {nh}->{oh}"
            );
            let img_n: Vec<u8> = (0..11 * nh * 3)
                .map(|i| ((i.wrapping_mul(31).wrapping_add(5)) % 256) as u8)
                .collect();
            let _ = torch_aa_test::take_vert_taps();
            let got_n = resize_bicubic_torch_aa_f32(&img_n, 11, nh as u32, 7, oh as u32).unwrap();
            let want_n = if expect_fma {
                (n4, n11, n12, oh - n4 - n11 - n12)
            } else {
                (0, 0, 0, oh)
            };
            assert_eq!(
                torch_aa_test::take_vert_taps(),
                want_n,
                "count {target_taps} neighbor must stay on generic road"
            );
            assert_eq!(
                to_bits(&got_n),
                to_bits(&torch_aa_resize_scalar_ref(&img_n, 11, nh, 7, oh)),
                "count {target_taps} neighbor parity"
            );
        }
    }

    #[test]
    fn torch_aa_horiz_tiled_matches_scalar_and_pins_gates_and_edges() {
        let to_bits = |s: &[f32]| -> Vec<u32> { s.iter().map(|v| v.to_bits()).collect() };
        let expect_tiled = torch_aa_test::horiz_tiled_available();
        let make_img = |w: usize, h: usize, seed: usize| -> Vec<u8> {
            lcg_bytes(
                w * h * 3,
                (seed as u32)
                    .wrapping_mul(0x9e37_79b9)
                    .wrapping_add((w as u32) << 12)
                    ^ (h as u32),
            )
        };

        assert_eq!(
            torch_aa_weights(1920, 1000, TorchAaFilter::Bicubic)
                .0
                .iter()
                .map(|&(_, c)| c)
                .max(),
            Some(8)
        );
        assert_eq!(
            torch_aa_weights(1025, 480, TorchAaFilter::Bicubic)
                .0
                .iter()
                .map(|&(_, c)| c)
                .max(),
            Some(9)
        );

        let gate_cases: [(usize, usize, usize, usize, usize); 12] = [
            (1024, 16, 360, 8, 0),  // between gates: 12 taps, 1 col below gate -> untiled
            (1920, 16, 1344, 8, 0), // between gates: wide enough, 6 taps < 9 -> untiled
            (1920, 16, 1000, 8, 0), // just under tap gate (max_taps == 8) -> untiled
            (1025, 16, 480, 8, 24), // at width gate and at tap gate (9 taps): 2 * 12 = 24
            (1920, 16, 672, 8, 48), // 1080p width (12 taps): 2 bands * (672 / 28) = 48 tiles
            (1920, 9, 673, 5, 50),  // partial band + 1-col partial last tile: 2 * 25 = 50 tiles
            (1920, 8, 7, 4, 0),     // out_w < SUMS_PACK_MIN_WIDTH: untiled
            (1088, 8, 1088, 4, 0),  // kept width: untiled
            (1920, 8, 100, 4, 0),   // max_taps > TORCH_AA_HORIZ_MIRROR: untiled
            (1, 8, 4, 4, 0),        // 1-column frame: untiled
            (640, 16, 672, 8, 0),   // 360p width & 4 taps below both gates: untiled
            (1024, 16, 672, 8, 0),  // 1 col below width gate and 7 taps: untiled
        ];
        for (idx, (iw, ih, ow, oh, literal_tiles)) in gate_cases.into_iter().enumerate() {
            let img = make_img(iw, ih, idx + 1);
            let want = torch_aa_resize_scalar_ref(&img, iw, ih, ow, oh);
            let mut sc = TorchAaScratch::default();
            let weights =
                TorchAaBicubicWeights::new(iw as u32, ih as u32, ow as u32, oh as u32).unwrap();
            let mut got = Vec::with_capacity(want.len());
            let _ = torch_aa_test::take_horiz_tiles();
            weights
                .resize_strips_with_scratch(&img, oh, &mut sc, |s| got.extend_from_slice(s))
                .unwrap();
            let want_tiles = if expect_tiled { literal_tiles } else { 0 };
            assert_eq!(
                torch_aa_test::take_horiz_tiles(),
                want_tiles,
                "tile count mismatch for {iw}x{ih}->{ow}x{oh}"
            );
            #[cfg(target_arch = "x86_64")]
            {
                assert_eq!(
                    sc.work.horiz_ring.is_some(),
                    want_tiles > 0,
                    "horiz_ring allocation must match tiled dispatch for {iw}x{ih}->{ow}x{oh}"
                );
                assert_eq!(
                    sc.work.band.is_empty(),
                    want_tiles > 0 || iw == ow,
                    "whole-row band allocation must match untiled dispatch for {iw}x{ih}->{ow}x{oh}"
                );
            }
            assert_eq!(
                to_bits(&got),
                to_bits(&want),
                "bit parity for {iw}x{ih}->{ow}x{oh}"
            );
        }

        assert!(
            torch_aa_weights(1920, 400, TorchAaFilter::Bilinear)
                .0
                .iter()
                .map(|&(_, c)| c)
                .max()
                .unwrap_or(0)
                >= 9
        );
        let norm_img = make_img(1920, 8, 99);
        let norm_table: [[f32; 256]; 3] = std::array::from_fn(|c| {
            std::array::from_fn(|b| (b as f32 / 255.0 - 0.5 + c as f32 * 0.01) * 2.0)
        });
        let (nxb, nxw) = torch_aa_weights(1920, 400, TorchAaFilter::Bilinear);
        let (nyb, nyw) = torch_aa_weights(8, 4, TorchAaFilter::Bilinear);
        let norm_across: Vec<f32> = (0..8 * 400 * 3)
            .map(|i| {
                let (y, x, c) = (i / (400 * 3), i / 3 % 400, i % 3);
                let (st, n) = nxb[x];
                let row = &norm_img[y * 1920 * 3..][..1920 * 3];
                torch_aa_reference(
                    &nxw[x][..n],
                    (st..st + n).map(|j| norm_table[c][usize::from(row[j * 3 + c])]),
                )
            })
            .collect();
        let norm_want_hwc: Vec<f32> = (0..4 * 400 * 3)
            .map(|i| {
                let (y, at) = (i / (400 * 3), i % (400 * 3));
                let (st, n) = nyb[y];
                torch_aa_reference(
                    &nyw[y][..n],
                    (st..st + n).map(|r| norm_across[r * 400 * 3 + at]),
                )
            })
            .collect();
        let mut norm_want = vec![0.0_f32; 4 * 400 * 3];
        for p in 0..4 * 400 {
            for c in 0..3 {
                norm_want[c * 4 * 400 + p] = norm_want_hwc[p * 3 + c];
            }
        }
        let mut norm_planes = Vec::new();
        let _ = torch_aa_test::take_horiz_tiles();
        resize_bilinear_torch_aa_normalized(
            &norm_img,
            1920,
            8,
            400,
            4,
            &norm_table,
            &mut norm_planes,
        )
        .unwrap();
        assert_eq!(
            torch_aa_test::take_horiz_tiles(),
            0,
            "normalized sample must decline horizontal tiling"
        );
        assert_eq!(
            to_bits(&norm_planes),
            to_bits(&norm_want),
            "normalized bilinear output bits must match independent scalar reference"
        );

        let cap_img = make_img(1920, 9, 77);
        let cap_want = torch_aa_resize_scalar_ref(&cap_img, 1920, 9, 672, 5);
        for (label, got) in [
            (
                "without_fma",
                torch_aa_test::without_fma(|| {
                    let _ = torch_aa_test::take_horiz_tiles();
                    let r = resize_bicubic_torch_aa_f32(&cap_img, 1920, 9, 672, 5).unwrap();
                    assert_eq!(torch_aa_test::take_horiz_tiles(), 0);
                    r
                }),
            ),
            (
                "without_band_avx2",
                torch_aa_test::without_band_avx2(|| {
                    let _ = torch_aa_test::take_horiz_tiles();
                    let r = resize_bicubic_torch_aa_f32(&cap_img, 1920, 9, 672, 5).unwrap();
                    assert_eq!(torch_aa_test::take_horiz_tiles(), 0);
                    r
                }),
            ),
            (
                "without_sums_avx2",
                torch_aa_test::without_sums_avx2(|| {
                    let _ = torch_aa_test::take_horiz_tiles();
                    let r = resize_bicubic_torch_aa_f32(&cap_img, 1920, 9, 672, 5).unwrap();
                    assert_eq!(torch_aa_test::take_horiz_tiles(), 0);
                    r
                }),
            ),
        ] {
            assert_eq!(
                to_bits(&got),
                to_bits(&cap_want),
                "{label} parity on 1920x9->672x5"
            );
        }

        let edge_shapes = [
            (1023, 8, 360, 4),
            (1024, 9, 361, 5),
            (1025, 1, 480, 1),
            (1025, 7, 455, 4),
            (1025, 8, 456, 4),
            (1025, 9, 457, 5),
            (1025, 10, 456, 6),
            (1025, 11, 456, 7),
            (1025, 12, 456, 6),
            (1025, 13, 456, 7),
            (1025, 14, 456, 7),
            (1025, 15, 456, 7),
            (1025, 16, 399, 8),
            (1025, 17, 400, 9),
            (1026, 15, 401, 7),
            (1151, 9, 419, 5),
            (1152, 8, 420, 4),
            (1153, 16, 421, 8),
            (1919, 9, 671, 5),
            (1920, 17, 672, 9),
            (1921, 15, 673, 7),
            (2047, 9, 701, 5),
            (2048, 8, 700, 4),
            (2049, 16, 699, 8),
        ];
        let mut dirty = TorchAaScratch::default();
        for (idx, (iw, ih, ow, oh)) in edge_shapes.into_iter().enumerate() {
            let sentinel = if idx % 2 == 0 {
                f32::from_bits(0x7fc0_beef)
            } else {
                f32::from_bits(0x4123_4567)
            };
            dirty.work.band.fill(sentinel);
            dirty.work.sums.fill(f32::from_bits(0x7fc0_cafe));
            dirty.work.rows.fill(sentinel);
            #[cfg(target_arch = "x86_64")]
            if let Some(ring) = dirty.work.horiz_ring.as_deref_mut() {
                ring.fill([[sentinel; 4]; 8]);
            }
            let img = make_img(iw, ih, idx + 300);
            let want = torch_aa_resize_scalar_ref(&img, iw, ih, ow, oh);
            let weights =
                TorchAaBicubicWeights::new(iw as u32, ih as u32, ow as u32, oh as u32).unwrap();
            let mut got = Vec::with_capacity(want.len());
            weights
                .resize_strips_with_scratch(&img, oh, &mut dirty, |s| got.extend_from_slice(s))
                .unwrap();
            assert_eq!(
                to_bits(&got),
                to_bits(&want),
                "dirty-scratch edge parity {iw}x{ih}->{ow}x{oh}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn torch_aa_horiz_band_scalar_matches_tiled_and_reference() {
        let to_bits = |s: &[f32]| -> Vec<u32> { s.iter().map(|v| v.to_bits()).collect() };
        for &(in_w, rows, out_w, seed) in
            &[(1920_usize, 8_usize, 672_usize, 17_u32), (1920, 5, 673, 29)]
        {
            let row_bytes = in_w * 3;
            let row = out_w * 3;
            let src = lcg_bytes(rows * row_bytes, seed);
            let (bounds, weights) = torch_aa_weights(in_w, out_w, TorchAaFilter::Bicubic);
            let (tile_out, mirror) =
                torch_aa_horiz_tile_width(&bounds, in_w).expect("1920->672/673 must qualify");
            let mut want = vec![0.0_f32; rows * row];
            for r in 0..rows {
                let src_row = &src[r * row_bytes..(r + 1) * row_bytes];
                let dst_row = &mut want[r * row..(r + 1) * row];
                for (ox, &(start, count)) in bounds.iter().enumerate() {
                    let w_row = &weights[ox][..count];
                    for c in 0..3 {
                        dst_row[ox * 3 + c] = torch_aa_reference(
                            w_row,
                            (start..start + count).map(|sx| f32::from(src_row[sx * 3 + c])),
                        );
                    }
                }
            }
            let poison = f32::from_bits(0x7fc0_beef);
            let mut got_scalar = vec![poison; rows * row];
            torch_aa_horiz_band_scalar(
                &src,
                row_bytes,
                rows,
                &bounds,
                &weights.values,
                weights.stride,
                &mut got_scalar,
                row,
            );
            assert_eq!(
                to_bits(&got_scalar),
                to_bits(&want),
                "scalar band parity for {in_w}x{rows}->{out_w}"
            );

            let mut ring = Box::new([[[poison; 4]; 8]; TORCH_AA_HORIZ_SLOTS]);
            let mut sums = vec![[[poison; 4]; 8]; tile_out];
            let mut got_tiled = vec![poison; rows * row];
            torch_aa_horiz_band_tiled(
                &src,
                in_w,
                row_bytes,
                tile_out,
                mirror,
                &bounds,
                &weights.values,
                weights.stride,
                &mut ring,
                &mut sums,
                &mut got_tiled,
                row,
            );
            assert_eq!(
                to_bits(&got_tiled),
                to_bits(&want),
                "tiled band parity for {in_w}x{rows}->{out_w}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn torch_aa_horiz_tile_width_rejects_invalid_and_oversized_synthetic_bounds() {
        let valid: [(usize, usize); 8] = [
            (0, 9),
            (10, 9),
            (20, 9),
            (30, 9),
            (40, 9),
            (50, 9),
            (60, 9),
            (70, 9),
        ];
        assert_eq!(torch_aa_horiz_tile_width(&valid, 1025), Some((56, 9)));
        assert_eq!(torch_aa_horiz_tile_width(&valid, 1024), None);

        let mut tap8 = valid;
        for entry in &mut tap8 {
            entry.1 = 8;
        }
        assert_eq!(torch_aa_horiz_tile_width(&tap8, 1025), None);

        let mut zero_count = valid;
        zero_count[3].1 = 0;
        assert_eq!(torch_aa_horiz_tile_width(&zero_count, 1025), None);

        let mut tap16 = valid;
        tap16[2].1 = 16;
        assert_eq!(torch_aa_horiz_tile_width(&tap16, 1025), Some((56, 16)));
        let mut tap17 = valid;
        tap17[2].1 = 17;
        assert_eq!(torch_aa_horiz_tile_width(&tap17, 1025), None);

        let mut non_mono_start = valid;
        non_mono_start[4] = (29, 10);
        assert_eq!(torch_aa_horiz_tile_width(&non_mono_start, 1025), None);

        let mut non_mono_end = valid;
        non_mono_end[3] = (30, 12);
        non_mono_end[4] = (32, 9);
        assert_eq!(torch_aa_horiz_tile_width(&non_mono_end, 1025), None);

        let mut at_in_w = valid;
        at_in_w[7] = (1016, 9);
        assert_eq!(torch_aa_horiz_tile_width(&at_in_w, 1025), None);
        let at_in_w_fit: [(usize, usize); 8] = [
            (940, 9),
            (950, 9),
            (960, 9),
            (970, 9),
            (980, 9),
            (990, 9),
            (1000, 9),
            (1016, 9),
        ];
        assert_eq!(torch_aa_horiz_tile_width(&at_in_w_fit, 1025), Some((56, 9)));
        let mut past_in_w = at_in_w_fit;
        past_in_w[7] = (1017, 9);
        assert_eq!(torch_aa_horiz_tile_width(&past_in_w, 1025), None);

        let ring_fit: [(usize, usize); 8] = [
            (0, 9),
            (40, 9),
            (80, 9),
            (119, 9),
            (192, 9),
            (232, 9),
            (272, 9),
            (311, 9),
        ];
        assert_eq!(torch_aa_horiz_tile_width(&ring_fit, 1025), Some((4, 9)));
        let mut ring_overflow = ring_fit;
        ring_overflow[3] = (120, 9);
        assert_eq!(torch_aa_horiz_tile_width(&ring_overflow, 1025), None);
    }

    #[test]
    fn resize_bilinear_torch_aa_normalized_carries_the_reference_bits() {
        use sha2::{Digest, Sha256};

        use crate::vision::processors::llava::{CLIP_MEAN, CLIP_STD};

        struct Case {
            width: u32,
            height: u32,
            out_w: u32,
            out_h: u32,
            seed: u32,
            digest: &'static str,
            witnesses: [(usize, u32); 4],
        }

        let cases = [
            Case {
                width: 5,
                height: 7,
                out_w: 3,
                out_h: 4,
                seed: 11,
                digest: "1ad580f42b16fbfb95c1688910bb6e113f6fcc0e5c1cd849c0c7effbf169007f",
                witnesses: [
                    (0, 0x3da4_acce),
                    (1, 0x3f5f_2862),
                    (18, 0xbee5_2ec1),
                    (35, 0x3db8_af89),
                ],
            },
            Case {
                width: 13,
                height: 1,
                out_w: 7,
                out_h: 1,
                seed: 23,
                digest: "bcecf36514b113c486095279637004115fe5f1d65a438c50e509a9ae7653e817",
                witnesses: [
                    (0, 0x3fb1_f1e4),
                    (1, 0xbf20_9217),
                    (10, 0xbf2d_7353),
                    (20, 0xbf6a_e20a),
                ],
            },
            Case {
                width: 33,
                height: 3,
                out_w: 8,
                out_h: 3,
                seed: 37,
                digest: "5eedd24315d20575ad03f6072e6ff4627dff8e21f252e7445d3dd0f6119af767",
                witnesses: [
                    (0, 0x3dd8_e297),
                    (1, 0x3db4_fc90),
                    (36, 0x3e8c_1590),
                    (71, 0x3f6e_548f),
                ],
            },
            Case {
                width: 11,
                height: 5,
                out_w: 12,
                out_h: 8,
                seed: 5,
                digest: "590b83e537a4e8e8749b891c5dd6c17efe27b432c828dbb804ac0c387e3e46f6",
                witnesses: [
                    (0, 0x3fbb_49b2),
                    (1, 0xbfce_fabf),
                    (144, 0xbf3a_00f9),
                    (287, 0xbeb6_b304),
                ],
            },
            Case {
                width: 41,
                height: 29,
                out_w: 728,
                out_h: 728,
                seed: 19,
                digest: "833a98c20a53ba6010c32eec38290280434e90fcd49943a4c7b4c0581585e4ef",
                witnesses: [
                    (0, 0x3f64_d338),
                    (1, 0x3fe7_01d9),
                    (794_976, 0xbfae_fd7d),
                    (1_589_951, 0xbe5b_c8fb),
                ],
            },
            Case {
                width: 97,
                height: 61,
                out_w: 504,
                out_h: 504,
                seed: 41,
                digest: "6c8f02a814ebcf870027b81cbbf295f15496edb0a02072d39cb37e9e467a1a1d",
                witnesses: [
                    (0, 0x3f85_1939),
                    (1, 0x3fd9_8f6d),
                    (381_024, 0xbfcc_472c),
                    (762_047, 0xbf9c_b482),
                ],
            },
            Case {
                width: 1030,
                height: 9,
                out_w: 728,
                out_h: 7,
                seed: 43,
                digest: "b7c7db000d20ad32fca3ec102697a09d3b32bd2d76217e4a583dc08cfd7798f6",
                witnesses: [
                    (0, 0xbebd_7b58),
                    (1, 0xbd1b_d6a9),
                    (7644, 0x3f36_7cc1),
                    (15287, 0xbe59_8f71),
                ],
            },
            Case {
                width: 2,
                height: 3,
                out_w: 504,
                out_h: 504,
                seed: 47,
                digest: "7801aba2fd2ce9afaafca0d1d7f23a3e49a4ecd132cf77e90c3f83ca4738d9c3",
                witnesses: [
                    (0, 0xbe8c_4d29),
                    (1, 0x3f7a_b480),
                    (381_024, 0xbd51_a53b),
                    (762_047, 0x3d29_46d1),
                ],
            },
        ];
        let table = to_tensor_then_normalize_table(&CLIP_MEAN, &CLIP_STD);
        for case in cases {
            let Case {
                width,
                height,
                out_w,
                out_h,
                seed,
                digest,
                witnesses,
            } = case;
            let data = lcg_bytes((width * height * 3) as usize, seed);
            let (x_bounds, x_weights) =
                torch_aa_weights(width as usize, out_w as usize, TorchAaFilter::Bilinear);
            let (y_bounds, y_weights) =
                torch_aa_weights(height as usize, out_h as usize, TorchAaFilter::Bilinear);
            let x = TorchAaAxis {
                bounds: &x_bounds,
                weights: &x_weights,
            };
            let mut y = TorchAaRows {
                identity_band: false,
                axis: TorchAaAxis {
                    bounds: &y_bounds,
                    weights: &y_weights,
                },
                strip: out_h as usize,
                full: |_: &[f32]| (),
                out: Vec::new(),
                scratch: None,
            };
            let mut planes = vec![-1.0; 5];
            resize_bilinear_torch_aa_normalized(
                &data,
                width,
                height,
                out_w,
                out_h,
                &table,
                &mut planes,
            )
            .unwrap();
            let plane = (out_w * out_h) as usize;
            assert_eq!(planes.len(), 5 + 3 * plane);
            assert_eq!(planes[..5], [-1.0; 5]);
            let (_, appended) = planes.split_at(5);
            let bodies = [
                (
                    "the dispatching entry point",
                    (0..3 * plane)
                        .map(|index| appended[index % 3 * plane + index / 3])
                        .collect::<Vec<f32>>(),
                ),
                (
                    "the generic body",
                    torch_aa_passes(&data, width as usize, &x, &mut y, |channel, byte| {
                        table[channel][usize::from(byte)]
                    }),
                ),
            ];
            for (body, out) in bodies {
                assert_eq!(out.len(), (out_w * out_h * 3) as usize);
                for (index, bits) in witnesses {
                    assert_eq!(
                        out[index].to_bits(),
                        bits,
                        "{width}x{height} -> {out_w}x{out_h} element {index} through {body}"
                    );
                }
                let bytes: Vec<u8> = out.iter().flat_map(|value| value.to_le_bytes()).collect();
                assert_eq!(
                    hex(&Sha256::digest(&bytes)),
                    digest,
                    "{width}x{height} -> {out_w}x{out_h} through {body}"
                );
            }
        }
    }
    fn generated_rgba(width: u32, height: u32, seed: u32) -> image::RgbaImage {
        let mut state = seed;
        let mut bytes: Vec<u8> = (0..width * height * 4)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        for (index, pixel) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            match index % 3 {
                0 => pixel[3] = 0,
                1 => pixel[3] = 255,
                _ => {}
            }
        }
        image::RgbaImage::from_raw(width, height, bytes).unwrap()
    }

    #[test]
    fn resize_bicubic_pil_rgba_carries_pillows_bytes() {
        use sha2::{Digest, Sha256};

        for (width, height, out_w, out_h, seed, digest, first_eight) in [
            (
                11,
                7,
                6,
                4,
                3,
                "1c242764fe95e780c2d12292983746425d9ca5c0d6470d688034ed0f0cee921d",
                [136, 153, 112, 118, 23, 188, 106, 153],
            ),
            (
                5,
                3,
                9,
                8,
                5,
                "8d440c419d8017bee119cb4eda912e9b5cbded0311a8783746e9b072780dc7d7",
                [0, 0, 0, 0, 176, 88, 119, 75],
            ),
        ] {
            let image = DynamicImage::ImageRgba8(generated_rgba(width, height, seed));
            let out = resize_bicubic_pil_rgba(&image, out_w, out_h);
            assert_eq!(
                out.as_raw()[..8],
                first_eight,
                "{width}x{height} -> {out_w}x{out_h}: the first eight bytes"
            );
            let actual = hex(&Sha256::digest(out.as_raw()));
            assert_eq!(
                actual, digest,
                "{width}x{height} -> {out_w}x{out_h}: the digest"
            );
        }
    }

    #[test]
    fn resize_bicubic_pil_rgba_agrees_with_the_rgb_kernel_when_opaque_and_copies_an_unchanged_size()
    {
        let (width, height) = (9, 6);
        let mut opaque = generated_rgba(width, height, 17);
        for pixel in opaque.pixels_mut() {
            pixel[3] = 255;
        }
        let rgb: Vec<u8> = opaque
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect();
        let expected = resize_bicubic_pil_rgb(&rgb, width, height, 5, 4).unwrap();
        let out = resize_bicubic_pil_rgba(&DynamicImage::ImageRgba8(opaque), 5, 4);
        for (got, want) in out
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_raw().as_chunks::<3>().0)
        {
            assert_eq!(got[..3], want[..], "the colour bytes of an opaque pixel");
            assert_eq!(got[3], 255, "the alpha of an opaque pixel");
        }

        let translucent = generated_rgba(width, height, 23);
        let same = resize_bicubic_pil_rgba(
            &DynamicImage::ImageRgba8(translucent.clone()),
            width,
            height,
        );
        assert_eq!(
            same.as_raw(),
            translucent.as_raw(),
            "an unchanged size is a copy of the input"
        );
    }

    #[test]
    fn clip_resize_scratch_poisoned_mid_and_out_match_fresh_across_family_and_200_random_ratios() {
        let mut scratch = ClipResizeScratch {
            mid: vec![0xA5_u8; 2 << 20],
            slots: vec![vec![0xA5_u8; 2 << 20], vec![0xA5_u8; 2 << 20]],
        };
        let make_src = |w: u32, h: u32, seed: usize| -> Vec<u8> {
            (0..w as usize * h as usize * 3)
                .map(|i| ((i * 29 + seed * 73 + 11) % 251) as u8)
                .collect()
        };
        let family_ratios = [
            ((640_u32, 360_u32), (448_u32, 252_u32), false),
            ((1920, 1080), (784, 448), false),
            ((640, 360), (384, 384), false),
            ((640, 360), (504, 504), false),
            ((640, 360), (280, 280), true),
            ((640, 360), (336, 336), true),
            ((640, 360), (448, 256), false),
            ((65, 17), (17, 1), false),
            ((17, 1), (65, 3), true),
        ];
        let mut cases = family_ratios.to_vec();
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let odd_widths = [1_u32, 3, 5, 7, 9, 15, 17, 19, 31, 33, 47, 63, 65, 97];
        for idx in 0..200_usize {
            let in_w = if idx % 3 == 0 {
                odd_widths[(next() as usize) % odd_widths.len()]
            } else {
                1 + (next() as u32) % 96
            };
            let in_h = if idx % 7 == 0 {
                1 + (next() as u32) % 3
            } else {
                1 + (next() as u32) % 64
            };
            let out_w = if idx % 2 == 0 {
                odd_widths[(next() as usize) % odd_widths.len()]
            } else {
                1 + (next() as u32) % 96
            };
            let out_h = if idx % 5 == 0 {
                1 + (next() as u32) % 3
            } else {
                1 + (next() as u32) % 64
            };
            if (in_w, in_h) == (out_w, out_h) {
                cases.push(((in_w, in_h), (out_w + 1, out_h), idx % 4 == 0));
            } else {
                cases.push(((in_w, in_h), (out_w, out_h), idx % 4 == 0));
            }
        }
        let mut tested = 0_usize;
        for (i, &(source, target, lanczos)) in cases.iter().enumerate() {
            let kernels = if lanczos {
                ClipBicubic::torch_aa_lanczos(2, source, target)
            } else {
                ClipBicubic::torch_aa(2, source, target)
            };
            let Some(kernels) = kernels else {
                continue;
            };
            tested += 1;
            let src = make_src(source.0, source.1, i);
            let src2 = make_src(source.0, source.1, i + 1000);
            let want = kernels.resize(source.0, source.1, &src).unwrap_or_else(|| {
                panic!("fresh case {i} {source:?}->{target:?} lanczos={lanczos}")
            });
            let want2 = kernels
                .resize(source.0, source.1, &src2)
                .unwrap_or_else(|| {
                    panic!("fresh2 case {i} {source:?}->{target:?} lanczos={lanczos}")
                });
            scratch.mid.fill(0xA5);
            for slot in &mut scratch.slots {
                slot.fill(0xA5);
            }
            let got0 = scratch
                .resize(&kernels, source.0, source.1, &src)
                .unwrap_or_else(|e| {
                    panic!("reserve0 case {i} {source:?}->{target:?} lanczos={lanczos}: {e}")
                })
                .unwrap_or_else(|| {
                    panic!("resize0 case {i} {source:?}->{target:?} lanczos={lanczos}")
                });
            assert_eq!(
                got0,
                want.as_slice(),
                "slot0 case {i} {source:?}->{target:?} lanczos={lanczos}"
            );
            let ok1 = scratch
                .resize_slot(&kernels, source.0, source.1, &src2, 1)
                .unwrap_or_else(|e| {
                    panic!("reserve1 case {i} {source:?}->{target:?} lanczos={lanczos}: {e}")
                });
            assert!(
                ok1,
                "resize1 case {i} {source:?}->{target:?} lanczos={lanczos}"
            );
            assert_eq!(
                scratch.slot(0),
                want.as_slice(),
                "slot0 intact after slot1 case {i} {source:?}->{target:?} lanczos={lanczos}"
            );
            assert_eq!(
                scratch.slot(1),
                want2.as_slice(),
                "slot1 case {i} {source:?}->{target:?} lanczos={lanczos}"
            );

            // A 1-row band exercises the narrowest mid slice where stale trailing bytes would leak.
            if source.0 != target.0 && source.1 != target.1 && i < 20 {
                let mut band_out = vec![0xA5_u8; want.len()];
                let mut mid = vec![0xA5_u8; want.len().max(1024)];
                let width = kernels.kernels.width.as_ref().expect("width");
                let height = kernels.kernels.height.as_ref().expect("height");
                pil_resample_both_into::<3>(
                    &src,
                    (
                        (source.0 as usize, source.1 as usize),
                        (target.0 as usize, target.1 as usize),
                    ),
                    (&width.0, &width.1, height),
                    (target.0 as usize * 3, Buffers::Fresh, Some(&mut mid)),
                    None,
                    &mut band_out,
                );
                assert_eq!(
                    band_out, want,
                    "1-row band case {i} {source:?}->{target:?} lanczos={lanczos}"
                );
            }
        }
        #[cfg(target_arch = "x86_64")]
        assert!(tested >= 200, "expected >= 200 tested ratios, got {tested}");
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(
            tested, 0,
            "off x86-64 ClipBicubic::torch_aa* returns None, got {tested}"
        );
    }

    #[test]
    fn clip_resize_scratch_refuses_wrapping_and_mismatched_sizes_without_allocating() {
        let Some(kernels) = ClipBicubic::torch_aa(2, (32, 24), (16, 16)) else {
            return;
        };
        let mut scratch = ClipResizeScratch::default();
        for (w, h, len) in [
            (3_070_130_189_u32, 2_002_818_875_u32, 509_usize),
            (65_536, 65_536, 0),
            (37_838, 37_838, 175_436),
            (32, 24, 32 * 24 * 3 - 3),
        ] {
            let buf = vec![7_u8; len];
            assert!(
                scratch.resize(&kernels, w, h, &buf).unwrap().is_none(),
                "{w}x{h} len={len}: expected None"
            );
            assert_eq!(
                scratch.mid.capacity(),
                0,
                "{w}x{h} len={len}: mid must stay unallocated"
            );
            assert!(
                scratch.slots.is_empty(),
                "{w}x{h} len={len}: slots must stay empty"
            );
        }
        let good = vec![9_u8; 32 * 24 * 3];
        let expected_out = 16 * 16 * 3;
        for out_len in [0_usize, expected_out - 1, expected_out + 1] {
            let mut out = vec![0x5A_u8; out_len];
            assert!(
                !scratch
                    .resize_into(&kernels, 32, 24, &good, &mut out, false)
                    .unwrap(),
                "out_len={out_len} (expected {expected_out}): resize_into must return false"
            );
            assert_eq!(
                scratch.mid.capacity(),
                0,
                "out_len={out_len}: mid must stay unallocated"
            );
            assert!(
                out.iter().all(|&b| b == 0x5A),
                "out_len={out_len}: out must stay untouched"
            );
        }
        // Mixed-size fallback drops unused slots from `keep` on and frees `mid`; poisoned reused slots match fresh.
        let fresh_a = kernels.resize(32, 24, &good).expect("fresh a");
        assert!(scratch.resize_slot(&kernels, 32, 24, &good, 0).unwrap());
        assert!(scratch.resize_slot(&kernels, 32, 24, &good, 1).unwrap());
        assert_eq!(scratch.slots.len(), 2);
        scratch.slots[1].fill(0xA5);
        scratch.drop_slots_from(1);
        assert_eq!(scratch.slots.len(), 1);
        assert_eq!(scratch.mid.capacity(), 0);
        assert_eq!(scratch.slot(0), fresh_a.as_slice());
        scratch.slots[0].fill(0xA5);
        assert!(scratch.resize_slot(&kernels, 32, 24, &good, 0).unwrap());
        assert_eq!(scratch.slot(0), fresh_a.as_slice());
        scratch.drop_slots_from(0);
        assert!(scratch.slots.is_empty());
        assert_eq!(scratch.mid.capacity(), 0);
    }

    #[test]
    fn clip_resize_scratch_outer_slot_reserve_refusal_keeps_scratch_intact() {
        let kernels = ClipBicubic::pil(2, (32, 24), (16, 16)).expect("pil");
        let good = vec![9_u8; 32 * 24 * 3];
        let fresh = kernels.resize(32, 24, &good).expect("fresh");
        let good2 = vec![42_u8; 32 * 24 * 3];
        let fresh2 = kernels.resize(32, 24, &good2).expect("fresh2");

        let mut empty = ClipResizeScratch::default();
        assert!(
            empty
                .resize_slot(&kernels, 32, 24, &good, usize::MAX / 2)
                .is_err(),
            "empty scratch outer slot refusal must return Err"
        );
        assert!(empty.slots.is_empty());
        assert_eq!(empty.slots.capacity(), 0);
        assert!(empty.resize_slot(&kernels, 32, 24, &good, 0).unwrap());
        assert_eq!(empty.slots.len(), 1);
        assert_eq!(empty.slot(0), fresh.as_slice());

        let mut scratch = ClipResizeScratch::default();
        assert!(scratch.resize_slot(&kernels, 32, 24, &good, 0).unwrap());
        assert_eq!(scratch.slots.len(), 1);
        let slot0_ptr = scratch.slot(0).as_ptr();
        let slot0_cap = scratch.slots[0].capacity();
        assert!(
            scratch
                .resize_slot(&kernels, 32, 24, &good, usize::MAX / 2)
                .is_err(),
            "unmet outer slot reservation must return Err"
        );
        assert_eq!(scratch.slots.len(), 1);
        assert_eq!(scratch.slot(0), fresh.as_slice());
        assert_eq!(scratch.slot(0).as_ptr(), slot0_ptr);
        assert_eq!(scratch.slots[0].capacity(), slot0_cap);
        assert!(scratch.resize_slot(&kernels, 32, 24, &good2, 0).unwrap());
        assert_eq!(scratch.slot(0), fresh2.as_slice());
        assert_eq!(
            scratch.slot(0).as_ptr(),
            slot0_ptr,
            "slot 0 must reuse its buffer after refusal"
        );
        assert_eq!(scratch.slots[0].capacity(), slot0_cap);
        assert!(scratch.resize_slot(&kernels, 32, 24, &good, 1).unwrap());
        assert_eq!(scratch.slots.len(), 2);
        assert_eq!(scratch.slot(1), fresh.as_slice());

        let mut grown = ClipResizeScratch {
            slots: Vec::with_capacity(6),
            ..ClipResizeScratch::default()
        };
        let cap_at_5 = grown.slots.capacity();
        assert!(
            (6..10).contains(&cap_at_5),
            "expected cap in [6, 10) from with_capacity(6), got {cap_at_5}"
        );
        for idx in 0..5 {
            assert!(grown.resize_slot(&kernels, 32, 24, &good, idx).unwrap());
        }
        assert_eq!(
            grown.slots.capacity(),
            cap_at_5,
            "filling five slots inside cap 6 must not grow"
        );
        assert!(grown.resize_slot(&kernels, 32, 24, &good, 5).unwrap());
        assert_eq!(grown.slots.len(), 6);
        assert_eq!(
            grown.slots.capacity(),
            cap_at_5,
            "reserving delta (1) at len=5 must not over-reserve slot_idx (5)"
        );
    }

    #[test]
    fn a_clip_s_kernels_write_the_bytes_of_the_one_off_resize() {
        let frame = |(width, height): (u32, u32), seed: usize| -> Vec<u8> {
            (0..width as usize * height as usize * 3)
                .map(|i| ((i * 31 + seed * 97) % 251) as u8)
                .collect()
        };
        let sizes = [
            ((97, 61), (40, 36)),
            ((40, 36), (97, 61)),
            ((64, 48), (30, 100)),
            ((97, 61), (97, 36)),
            ((97, 61), (40, 61)),
        ];
        for (source, target) in sizes {
            let (w, h, out_w, out_h) = (source.0, source.1, target.0, target.1);
            assert!(ClipBicubic::pil(1, source, target).is_none(), "one frame");
            assert!(
                ClipBicubic::torch_aa(1, source, target).is_none(),
                "one frame"
            );
            let torch = ClipBicubic::torch_aa(2, source, target);
            assert_eq!(torch.is_some(), cfg!(target_arch = "x86_64"));
            let pil = ClipBicubic::pil(2, source, target).unwrap();
            let odd = frame((w + 1, h), 0);
            assert!(pil.resize(w + 1, h, &odd).is_none(), "another size");
            assert!(pil.resize(w, h, &odd).is_none(), "another length");
            for seed in 0..3 {
                let data = frame(source, seed);
                let one_off = resize_bicubic_pil_rgb(&data, w, h, out_w, out_h).unwrap();
                let shared = pil.resize_image(w, h, &data).map(RgbImage::into_raw);
                assert_eq!(shared, Some(one_off.into_raw()), "{source:?} {target:?}");
                let one_off = resize_bicubic_torch_aa_rgb(&data, w, h, out_w, out_h).unwrap();
                if let Some(torch) = &torch {
                    let shared = torch.resize(w, h, &data);
                    assert_eq!(shared, Some(one_off.into_raw()), "{source:?} {target:?}");
                }
            }
        }
        let kept = [
            ((97, 61), (97, 61)),
            ((97, 61), (0, 36)),
            ((0, 61), (40, 36)),
        ];
        for (source, target) in kept {
            assert!(ClipBicubic::pil(2, source, target).is_none(), "{source:?}");
            assert!(
                ClipBicubic::torch_aa(2, source, target).is_none(),
                "{source:?}"
            );
        }
    }

    fn reference_v_band_i64(
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        row_len: usize,
        y0: usize,
        out_rows: usize,
    ) -> Vec<u8> {
        let half = i64::from(kernel.half());
        let shift = kernel.precision;
        let mut out = vec![0_u8; out_rows * row_len];
        for i in 0..out_rows {
            let (start, n) = kernel.bounds[y0 + i];
            let start = start - first_row;
            let taps = &kernel.taps[y0 + i];
            let dst = &mut out[i * row_len..(i + 1) * row_len];
            for col in 0..row_len {
                let mut sum = half;
                for (k, &tap) in taps.iter().take(n).enumerate() {
                    sum += i64::from(src[(start + k) * row_len + col]) * i64::from(tap);
                }
                dst[col] = (sum >> shift).clamp(0, 255) as u8;
            }
        }
        out
    }

    #[test]
    fn height_pass_equals_the_i64_reference_across_every_shape_and_band() {
        #[cfg_attr(
            not(target_arch = "x86_64"),
            expect(unused_mut, reason = "only the x86-64 arm is pushed")
        )]
        let mut passes = vec![HeightPass::new()];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            passes.push(HeightPass::Avx2);
        }
        let pattern = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(seed * 13 + 7)) ^ (i >> 3)) as u8)
                .collect()
        };

        let filters = [
            PilResizeFilter::Bilinear,
            PilResizeFilter::Bicubic,
            PilResizeFilter::Lanczos,
        ];
        let quants = [KernelQuantization::Pillow, KernelQuantization::TorchUint8];
        let height_pairs: &[(usize, usize)] = &[
            (1, 1),     // 1 tap
            (2, 5),     // upscale (DIFF=0 same-4-row pairs)
            (4, 16),    // strong upscale (many DIFF=0 pairs)
            (17, 33),   // upscale non-multiple height
            (32, 32),   // 1:1
            (33, 31),   // slight downscale (1.06:1)
            (45, 32),   // ~1.4:1 (5-6 taps)
            (64, 32),   // 2:1 (7-8 taps: P=4, just under general threshold)
            (73, 32),   // 2.28:1 (9-10 taps: P=5, just over general threshold)
            (100, 32),  // 3.1:1 (odd/even general pairs)
            (160, 20),  // 8:1
            (320, 16),  // 20:1
            (400, 10),  // 40:1 (up to 160+ taps)
            (257, 131), // tall odd height
            (5, 1),     // out_h = 1
            (5, 2),     // out_h = 2
            (7, 3),     // out_h = 3
            (9, 4),     // out_h = 4
            (11, 5),    // out_h = 5
        ];
        let widths = [1_usize, 2, 31, 32, 33, 63, 64, 65];
        for &quant in &quants {
            for &filter in &filters {
                for &(in_h, out_h) in height_pairs {
                    let kernel = FixedKernel::new(in_h, out_h, filter, quant);
                    for &row_len in &widths {
                        let src = pattern(in_h * row_len, in_h ^ out_h ^ row_len);
                        let expected = reference_v_band_i64(&src, 0, &kernel, row_len, 0, out_h);
                        for &pass in &passes {
                            let mut got = vec![0xA5_u8; out_h * row_len];
                            pass.rows(&src, 0, &kernel, row_len, 0, &mut got);
                            assert_eq!(
                                got, expected,
                                "whole band mismatch {filter:?} {quant:?} {in_h}->{out_h} row_len={row_len}"
                            );
                        }
                    }
                }
            }
        }

        for &quant in &quants {
            for &filter in &filters {
                for &(in_h, out_h) in &[(13, 33), (64, 32), (73, 32), (240, 19)] {
                    let kernel = FixedKernel::new(in_h, out_h, filter, quant);
                    for row_len in [32_usize, 33, 65, 1025] {
                        let src = pattern(in_h * row_len, in_h + row_len);
                        let mut y0 = 0;
                        let step = (out_h / 3).max(1);
                        while y0 < out_h {
                            let band_rows = step.min(out_h - y0);
                            let first_row = kernel.bounds[y0].0;
                            let last_row = (y0..y0 + band_rows)
                                .map(|y| kernel.bounds[y].0 + kernel.bounds[y].1)
                                .max()
                                .unwrap();
                            let src_band = &src[first_row * row_len..last_row * row_len];
                            let expected = reference_v_band_i64(
                                src_band, first_row, &kernel, row_len, y0, band_rows,
                            );
                            for &pass in &passes {
                                let mut got = vec![0x5A_u8; band_rows * row_len];
                                pass.rows(src_band, first_row, &kernel, row_len, y0, &mut got);
                                assert_eq!(
                                    got, expected,
                                    "split band mismatch {filter:?} {quant:?} {in_h}->{out_h} y0={y0} row_len={row_len}"
                                );
                            }
                            y0 += band_rows;
                        }
                    }
                }
            }
        }

        for &(in_h, out_h) in &[(8, 17), (64, 32), (75, 31)] {
            let kernel = FixedKernel::new(
                in_h,
                out_h,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            );
            for w in [1_usize, 11, 22, 65] {
                let s1 = pattern(in_h * w, w + 1);
                assert_eq!(
                    pil_resample_vertical::<1>(&s1, out_h, w, &kernel, Buffers::Fresh),
                    reference_v_band_i64(&s1, 0, &kernel, w, 0, out_h)
                );
                let s3 = pattern(in_h * w * 3, w + 3);
                assert_eq!(
                    pil_resample_vertical::<3>(&s3, out_h, w, &kernel, Buffers::Fresh),
                    reference_v_band_i64(&s3, 0, &kernel, w * 3, 0, out_h)
                );
                let s4 = pattern(in_h * w * 4, w + 4);
                assert_eq!(
                    pil_resample_vertical::<4>(&s4, out_h, w, &kernel, Buffers::Fresh),
                    reference_v_band_i64(&s4, 0, &kernel, w * 4, 0, out_h)
                );
            }
        }
    }

    #[test]
    fn height_pass_narrow_rows_1_to_70_bytes_equal_the_i64_reference() {
        #[cfg_attr(
            not(target_arch = "x86_64"),
            expect(unused_mut, reason = "only the x86-64 arm is pushed")
        )]
        let mut passes = vec![HeightPass::new()];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            passes.push(HeightPass::Avx2);
        }
        let pattern = |len: usize, seed: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i.wrapping_mul(41).wrapping_add(seed * 19 + 3)) ^ (i >> 2)) as u8)
                .collect()
        };
        let shapes: &[(usize, usize, PilResizeFilter)] = &[
            (16, 32, PilResizeFilter::Bilinear), // P=1
            (16, 32, PilResizeFilter::Bicubic),  // P=2 (DIFF=0 same-4-row pairs)
            (30, 20, PilResizeFilter::Bicubic),  // P=3
            (40, 20, PilResizeFilter::Bicubic),  // P=4
            (50, 20, PilResizeFilter::Bicubic),  // P=5
            (60, 20, PilResizeFilter::Bicubic),  // P=6
            (80, 20, PilResizeFilter::Bicubic),  // P=8
            (8, 1, PilResizeFilter::Bicubic),    // 1 row (P=4)
            (12, 1, PilResizeFilter::Bicubic),   // 1 row (P=6)
        ];
        for quant in [KernelQuantization::TorchUint8, KernelQuantization::Pillow] {
            for &(in_h, out_h, filter) in shapes {
                let kernel = FixedKernel::new(in_h, out_h, filter, quant);
                for row_len in 1..=70_usize {
                    let src = pattern(in_h * row_len, in_h ^ out_h ^ row_len);
                    let expected = reference_v_band_i64(&src, 0, &kernel, row_len, 0, out_h);
                    for &pass in &passes {
                        let mut got = vec![0xA5_u8; out_h * row_len];
                        pass.rows(&src, 0, &kernel, row_len, 0, &mut got);
                        assert_eq!(
                            got, expected,
                            "narrow mismatch {filter:?} {quant:?} {in_h}->{out_h} row_len={row_len}"
                        );
                        if out_h > 1 {
                            let y0 = out_h / 2;
                            let (first_row, n) = kernel.bounds[y0];
                            let sub = &src[first_row * row_len..(first_row + n) * row_len];
                            let expected_one =
                                reference_v_band_i64(sub, first_row, &kernel, row_len, y0, 1);
                            let mut got_one = vec![0x5A_u8; row_len];
                            pass.rows(sub, first_row, &kernel, row_len, y0, &mut got_one);
                            assert_eq!(
                                got_one, expected_one,
                                "1-row band mismatch {filter:?} {quant:?} {in_h}->{out_h} y0={y0} row_len={row_len}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn height_pass_zero_tap_window_writes_every_byte_like_reference() {
        // The AVX-512 height pass overflows on an empty window in a debug build, so the native
        // entries are left out on a host that takes it.
        #[cfg(target_arch = "x86_64")]
        let native_takes_empty_windows = !avx512::detected();
        #[cfg(not(target_arch = "x86_64"))]
        let native_takes_empty_windows = true;

        let mut passes = vec![HeightPass::Portable];
        if native_takes_empty_windows {
            let empty = DynamicImage::new_rgb8(22, 0);
            let mut out = vec![0xA5_u8; 22 * 3];
            resize_bilinear_pil_pooled_into(&empty, 22, 1, &mut out);
            assert_eq!(out, vec![0_u8; 66]);
            assert_eq!(
                resize_bilinear_pil(&empty, 22, 1).into_bytes(),
                vec![0_u8; 66]
            );
            assert_eq!(
                resize_bicubic_pil(&empty, 22, 1).into_bytes(),
                vec![0_u8; 66]
            );
            assert_eq!(
                resize_lanczos_pil(&empty, 22, 1).into_bytes(),
                vec![0_u8; 66]
            );
            passes.push(HeightPass::new());
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            passes.push(HeightPass::Avx2);
        }
        for quant in [KernelQuantization::Pillow, KernelQuantization::TorchUint8] {
            let kernel = FixedKernel::new(0, 1, PilResizeFilter::Bilinear, quant);
            let want = vec![kernel.clip8(kernel.half()); 66];
            for &pass in &passes {
                let mut dst = vec![0xA5_u8; 66];
                pass.rows(&[], 0, &kernel, 66, 0, &mut dst);
                assert_eq!(dst, want, "zero-tap mismatch quant={quant:?}");
            }
        }
    }

    #[test]
    fn height_pass_reuses_pooled_4k_buffer_and_matches_under_8_and_32_threads() {
        let make_rgb = |w: usize, h: usize, seed: usize| -> Vec<u8> {
            (0..w * h * 3)
                .map(|i| ((i.wrapping_mul(29) ^ (i >> 5)).wrapping_add(seed)) as u8)
                .collect()
        };
        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        let pooled_cases: &[(usize, usize, usize, PilResizeFilter, KernelQuantization)] = &[
            (
                64,
                16,
                64,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            ), // DIFF=0
            (
                65,
                64,
                32,
                PilResizeFilter::Bicubic,
                KernelQuantization::TorchUint8,
            ), // P=4
            (
                65,
                100,
                32,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            ), // P>=5 split
            (
                16,
                40,
                20,
                PilResizeFilter::Bicubic,
                KernelQuantization::Pillow,
            ), // 48B narrow
            (
                22,
                0,
                1,
                PilResizeFilter::Bilinear,
                KernelQuantization::Pillow,
            ), // 0 taps
        ];
        // The AVX-512 height pass overflows on an empty window in a debug build, so that case is
        // left out on a host that takes it.
        #[cfg(target_arch = "x86_64")]
        let native_takes_empty_windows = !avx512::detected();
        #[cfg(not(target_arch = "x86_64"))]
        let native_takes_empty_windows = true;
        buffer_pool::with_pool(&MINE, || {
            for &(w, in_h, out_h, filter, quant) in pooled_cases {
                if in_h == 0 && !native_takes_empty_windows {
                    continue;
                }
                let len = w * out_h * 3;
                let mut dirty = Buffers::Pooled.output(len);
                dirty.fill(0xA5);
                let addr = dirty.as_ptr();
                buffer_pool::recycle(dirty);
                let kernel = FixedKernel::new(in_h, out_h, filter, quant);
                let src = make_rgb(w, in_h, w ^ in_h ^ out_h);
                let expected = reference_v_band_i64(&src, 0, &kernel, w * 3, 0, out_h);
                let got = pil_resample_vertical::<3>(&src, out_h, w, &kernel, Buffers::Pooled);
                assert_eq!(
                    got.as_ptr(),
                    addr,
                    "pooled output did not reuse dirty buffer for {w}x{in_h}->{out_h}"
                );
                assert_eq!(
                    got, expected,
                    "pooled output mismatch for {w}x{in_h}->{out_h}"
                );
                buffer_pool::recycle(got);
            }
        });

        let cases: &[(u32, u32, u32, u32)] = &[
            (16, 16, 64, 64),    // upscale (DIFF=0)
            (96, 108, 96, 112),  // height-only near-1:1 (P=2)
            (65, 64, 65, 32),    // height-only 2:1 (P=4)
            (65, 100, 65, 32),   // height-only 3.1:1 (P>=5 general)
            (129, 257, 129, 31), // height-only 8.3:1 (P>=16 general)
        ];
        let expected: Vec<Vec<u8>> = cases
            .iter()
            .enumerate()
            .map(|(idx, &(iw, ih, ow, oh))| {
                let raw = make_rgb(iw as usize, ih as usize, idx + 7);
                resize_bicubic_torch_aa_rgb(&raw, iw, ih, ow, oh)
                    .expect("expected")
                    .into_raw()
            })
            .collect();

        for threads in [8_usize, 32] {
            std::thread::scope(|s| {
                for t in 0..threads {
                    let expected = &expected;
                    s.spawn(move || {
                        let idx = t % cases.len();
                        let (iw, ih, ow, oh) = cases[idx];
                        let raw = make_rgb(iw as usize, ih as usize, idx + 7);
                        let got = resize_bicubic_torch_aa_rgb(&raw, iw, ih, ow, oh)
                            .expect("threaded")
                            .into_raw();
                        assert_eq!(got, expected[idx], "thread {t} mismatch on case {idx}");
                    });
                }
            });
        }
    }

    #[test]
    fn a_short_pooled_output_is_taken_again_once_handed_back() {
        static MINE: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let len = 64 * 64 * 3;
            let first = Buffers::Pooled.output(len);
            assert_eq!(
                (first.len(), first.capacity()),
                (len, buffer_pool::SMALLEST)
            );
            let address = first.as_ptr();
            buffer_pool::recycle(first);
            assert_eq!(MINE.held(), buffer_pool::SMALLEST);
            let second = Buffers::Pooled.output(len);
            assert_eq!(second.as_ptr(), address);
        });
    }
}

#[cfg(test)]
mod whole_write_tests {
    use ndarray::Array3;

    use super::{
        build_planar_tensor, build_planar_tensor_by_table, planar_storage, torch_cubic_passes,
    };
    use crate::vision::scratch;

    fn plant(cap: usize, given: usize) -> *const f32 {
        // A take first: a thread keeps buffers only once it has taken one.
        let mut buffer = scratch::take_f32(cap);
        buffer.fill(f32::NAN);
        buffer.truncate(given);
        let at = buffer.as_ptr();
        scratch::give_f32(buffer);
        at
    }

    fn shapes(len: usize) -> [(usize, usize); 3] {
        [(len, len), (len + 13, len + 13), (len, len / 2)]
    }

    fn check(what: &str, at: *const f32, marked: &Array3<f32>, clean: &Array3<f32>) {
        assert_eq!(
            marked.as_ptr(),
            at,
            "{what}: the taker took the planted buffer"
        );
        assert!(
            marked.iter().all(|value| !value.is_nan()),
            "{what}: a marker survived"
        );
        assert_eq!(marked.dim(), clean.dim(), "{what}");
        assert!(
            marked
                .iter()
                .zip(clean.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{what}: differs from the run on storage this thread never kept"
        );
    }

    fn bytes(w: usize, h: usize) -> Vec<u8> {
        (0..3 * w * h).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[test]
    fn the_planar_tensor_overwrites_every_float_of_a_kept_buffer() {
        let (scale, bias) = ([1.0 / 255.0, 0.5 / 255.0, 2.0 / 255.0], [-0.5, 0.25, 0.0]);
        for (w, h) in [(1, 1), (7, 5), (333, 221), (1031, 769)] {
            let raw = bytes(w, h);
            for (cap, given) in shapes(3 * w * h) {
                let at = plant(cap, given);
                let marked = build_planar_tensor(&raw, w, h, scale, bias);
                let clean = build_planar_tensor(&raw, w, h, scale, bias);
                check(&format!("{w}x{h} kept {cap}/{given}"), at, &marked, &clean);
            }
        }
    }

    #[test]
    fn the_planar_tensor_by_table_overwrites_every_float_of_a_kept_buffer() {
        let mut table = [[0.0_f32; 256]; 3];
        for (channel, row) in table.iter_mut().enumerate() {
            for (byte, value) in row.iter_mut().enumerate() {
                *value = byte as f32 / 255.0 - channel as f32;
            }
        }
        for (w, h) in [(1, 1), (7, 5), (333, 221), (1031, 769)] {
            let raw = bytes(w, h);
            for (cap, given) in shapes(3 * w * h) {
                let at = plant(cap, given);
                let marked = build_planar_tensor_by_table(&raw, w, h, &table);
                let clean = build_planar_tensor_by_table(&raw, w, h, &table);
                check(
                    &format!("table {w}x{h} kept {cap}/{given}"),
                    at,
                    &marked,
                    &clean,
                );
            }
        }
    }

    #[test]
    fn the_float_resize_overwrites_every_float_of_a_kept_buffer() {
        let axis = |source: usize, out: usize| -> Vec<([usize; 4], [f32; 4])> {
            (0..out)
                .map(|i| {
                    let at = i * source / out;
                    let tap = |k: usize| (at + k).saturating_sub(1).min(source - 1);
                    ([tap(0), tap(1), tap(2), tap(3)], [-0.07, 0.6, 0.55, -0.08])
                })
                .collect()
        };
        for (in_w, in_h, out_w, out_h) in [
            (4, 4, 1, 1),
            (9, 7, 13, 5),
            (31, 17, 67, 41),
            (40, 30, 337, 251),
        ] {
            let tensor = Array3::from_shape_fn((3, in_h, in_w), |(c, y, x)| {
                (c * 100 + y * 10 + x) as f32 / 7.0
            });
            let (x_axis, y_axis) = (axis(in_w, out_w), axis(in_h, out_h));
            for (cap, given) in shapes(3 * out_w * out_h) {
                let at = plant(cap, given);
                let marked = torch_cubic_passes(&tensor, &x_axis, &y_axis);
                let clean = torch_cubic_passes(&tensor, &x_axis, &y_axis);
                check(
                    &format!("resize to {out_w}x{out_h} kept {cap}/{given}"),
                    at,
                    &marked,
                    &clean,
                );
            }
        }
    }

    #[test]
    fn the_planar_storage_fills_only_where_the_bytes_are_not_the_planes() {
        let pixels = 35;
        let bytes = vec![0_u8; 3 * pixels + 1];
        let at = plant(3 * pixels, 3 * pixels);
        let kept = planar_storage(&bytes[..3 * pixels], pixels);
        assert_eq!(kept.as_ptr(), at);
        assert_eq!(kept.len(), 3 * pixels);
        assert!(
            kept.iter().all(|value| value.is_nan()),
            "the kept floats come through"
        );
        scratch::give_f32(kept);
        for len in [3 * pixels - 1, 0, 3 * pixels + 1] {
            plant(3 * pixels, 3 * pixels);
            let filled = planar_storage(&bytes[..len], pixels);
            assert_eq!(filled.len(), 3 * pixels);
            assert!(
                filled.iter().all(|value| *value == 0.0),
                "{len} bytes keep the zero fill"
            );
            scratch::give_f32(filled);
        }
    }

    #[test]
    fn torch_aa_resize_with_poisoned_scratch_overwrites_every_output_float() {
        let mut scratch = super::TorchAaScratch::default();
        for (w, h, out_w, out_h, strip) in [
            (73u32, 51u32, 32u32, 32u32, 16usize),
            (64, 48, 32, 32, 16),
            (32, 51, 32, 32, 16),
            (19, 17, 48, 32, 16),
        ] {
            let raw: Vec<u8> = (0..(w as usize * h as usize * 3))
                .map(|i| ((i * 31 + 7) & 0xff) as u8)
                .collect();
            let want = super::resize_bicubic_torch_aa_f32(&raw, w, h, out_w, out_h).unwrap();
            let weights = super::TorchAaBicubicWeights::new(w, h, out_w, out_h).unwrap();
            scratch.work.rows.fill(f32::NAN);
            scratch.work.band.fill(f32::NAN);
            scratch.work.sums.fill(f32::NAN);
            scratch.out.fill(f32::NAN);
            let mut got = Vec::with_capacity(want.len());
            weights
                .resize_strips_with_scratch(&raw, strip, &mut scratch, |s| got.extend_from_slice(s))
                .unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "{w}x{h}->{out_w}x{out_h}");
        }
    }

    #[test]
    fn torch_aa_scratch_keeps_out_capacity_and_bits_after_mid_clip_refusal() {
        let weights = super::TorchAaBicubicWeights::new(64, 48, 32, 32).unwrap();
        let raw_a: Vec<u8> = (0..(64 * 48 * 3))
            .map(|i| ((i * 19 + 3) & 0xff) as u8)
            .collect();
        let raw_b: Vec<u8> = (0..(64 * 48 * 3))
            .map(|i| ((i * 29 + 11) & 0xff) as u8)
            .collect();
        let want_b = super::resize_bicubic_torch_aa_f32(&raw_b, 64, 48, 32, 32).unwrap();
        let mut scratch = super::TorchAaScratch::default();

        weights
            .resize_strips_with_scratch(&raw_a, 16, &mut scratch, |_| {})
            .unwrap();
        let out_cap = scratch.out.capacity();
        assert!(out_cap >= 16 * 32 * 3);

        assert!(matches!(
            weights.resize_strips_with_scratch(&raw_a[..raw_a.len() - 3], 16, &mut scratch, |_| {}),
            Err(super::TransformError::ShapeError(_))
        ));
        assert_eq!(scratch.out.capacity(), out_cap);
        assert!(matches!(
            weights.resize_strips_with_scratch(&raw_a, 0, &mut scratch, |_| {}),
            Err(super::TransformError::ShapeError(_))
        ));
        assert_eq!(scratch.out.capacity(), out_cap);

        let mut got_b = Vec::with_capacity(want_b.len());
        weights
            .resize_strips_with_scratch(&raw_b, 16, &mut scratch, |s| got_b.extend_from_slice(s))
            .unwrap();
        assert_eq!(scratch.out.capacity(), out_cap);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got_b), bits(&want_b));
    }

    #[test]
    fn resize_bicubic_torch_aa_into_panics_on_mismatched_destination_length() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(24, 18, |x, y| {
            image::Rgb([x as u8, y as u8, (x + y) as u8])
        }));
        for bad_len in [16 * 12 * 3 - 3, 16 * 12 * 3 + 3] {
            let mut out = vec![0xA5u8; bad_len];
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::resize_bicubic_torch_aa_into(&img, 16, 12, &mut out);
            }))
            .is_err();
            assert!(panicked, "expected panic for mismatched len {bad_len}");
        }
    }
}
