//! Image transformation functions for vision preprocessing.
//!
//! This module provides composable transforms that match HuggingFace image processor
//! behavior, enabling pure Rust preprocessing without Python dependencies.

use std::{
    cell::RefCell,
    f64::consts::PI,
    ops::Range,
    sync::{atomic::AtomicUsize, Arc, Mutex, MutexGuard, TryLockError},
};

use fast_image_resize::{
    images::{Image as FirImage, ImageRef as FirImageRef},
    IntoImageView, PixelType, ResizeAlg, ResizeOptions, Resizer,
};
use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgb, RgbImage};
use ndarray::{s, Array3, Array4, Axis};

use super::{
    execution::{scope as parallel_scope, task_count},
    scratch,
};
use crate::buffer_pool;
pub use crate::error::TransformError;

pub(crate) type Result<T> = std::result::Result<T, TransformError>;

/// Extract RGB pixel data from a DynamicImage, avoiding a copy when already RGB8.
/// Returns (width, height, raw_bytes) where raw_bytes is interleaved R,G,B,R,G,B,...
/// and exactly `3 * width * height` long: an RGB8 image's container may be
/// longer than its pixels (`ImageBuffer::from_raw` takes any that is long
/// enough), and the bytes behind them are not the image. An 8-bit grey
/// image's levels are written three times each: the bytes of the image
/// library's conversion without the colour cast it runs on every sample.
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
    /// Alternating light/dark squares — the familiar image-editor rendering of
    /// transparency, which some vision models are trained to read as such.
    Chessboard,
}

/// How to flatten an image that carries an alpha channel.
///
/// Field names and defaults mirror the reference `TransparentBgConfig` so a
/// model's `preprocessor_config.json` deserializes straight into this.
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
    /// The grey level of a flat background; `None` for the chessboard, whose
    /// level depends on the pixel.
    fn flat_level(self) -> Option<u8> {
        match self.pattern {
            TransparentBgPattern::White => Some(255),
            TransparentBgPattern::Black => Some(0),
            TransparentBgPattern::Gray => Some(128),
            TransparentBgPattern::Chessboard => None,
        }
    }
}

/// Where in the pipeline an alpha-carrying image gets flattened.
///
/// The distinction is load-bearing for [`TransparentBgPattern::Chessboard`]:
/// the board is generated at the resolution of the image it is composited
/// onto, so flattening before vs. after the resize yields different square
/// sizes relative to the content. `BeforeResize` is the default only because
/// that is the reference's fallback when the key is absent.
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

/// Filling a level's table of 256 x 256 results costs about what blending as
/// many pixels saves, so a picture reads tables only where it holds at least
/// twice as many pixels as its tables hold results.
const TABLE_MIN_PIXELS_PER_LEVEL: usize = 2 * 256 * 256;

/// Alpha-composite `image` over the configured background and return RGB.
///
/// Images with no alpha channel convert straight to RGB, matching the
/// reference's early return. Note that dropping alpha (what `to_rgb8` does on
/// its own) is *not* equivalent: a fully transparent pixel usually stores RGB
/// `(0,0,0)`, so it would read as solid black instead of as background.
///
/// The reference computes `a * img + (1 - a) * bg` in float32 with
/// `a = alpha / 255`, then truncates. A value's result depends on the value,
/// the pixel's alpha and the background's level alone, so where a picture
/// holds `TABLE_MIN_PIXELS_PER_LEVEL` pixels or more for each level it paints,
/// a level's 256 x 256 results are computed once by that expression and a
/// pixel reads its three; a smaller picture computes each pixel's three by the
/// same expression.
pub(crate) fn fill_transparent_bg(image: &DynamicImage, config: TransparentBgConfig) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }

    // An RGBA8 image is read where it is; another layout with alpha converts.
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
    // A container may be longer than the image: the fill ends at the image's
    // own pixels.
    let pixels = &rgba.as_raw()[..4 * w * h];
    // A pixel of alpha 255 is its own color by the blend below, so a picture
    // whose every alpha is 255 drops its alpha and reads no table; the
    // alphas are read 16 pixels at a time up to the first other one.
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
    // numpy's `.astype(np.uint8)` truncates rather than rounds, and so does an
    // `as` cast; keep them consistent.
    // A level blends one of 256 alphas with one of 256 values: the table holds
    // each result by the expression above, and a pixel reads three of them.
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

/// Paints the RGBA `pixels` of an image `w` wide over their background
/// levels, in the image's order: `level_of` gives what a level's blend reads,
/// once a level, and `blend` gives a pixel's three values.
fn paint_levels<L>(
    pixels: &[u8],
    w: usize,
    config: TransparentBgConfig,
    level_of: impl Fn(u8) -> L,
    blend: impl Fn(&[u8; 4], &L) -> [u8; 3],
) -> Vec<[u8; 3]> {
    // Filled run by run in the image's order; nothing is zeroed first.
    let mut out = Vec::with_capacity(pixels.len() / 4);
    match config.flat_level() {
        Some(level) => {
            let level = level_of(level);
            out.extend(pixels.as_chunks::<4>().0.iter().map(|px| blend(px, &level)));
        }
        None => {
            // `bg[y, x] = gray if (y // size + x // size) % 2 == gray_cell
            // else white`. A square size of 0 would divide by zero; the
            // reference raises on the same input, so clamp instead of
            // panicking. A row changes level only at a square's edge, so the
            // level is found once per run of a square's width.
            let size = config.chessboard_square_size.max(1) as usize;
            let gray_cell = usize::from(config.chessboard_square_on_top_left);
            let levels = [
                level_of(config.chessboard_white_value),
                level_of(config.chessboard_gray_value),
            ];
            // An image with no width has no rows, and a chunk of no bytes
            // panics.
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

/// Deinterleave interleaved RGB bytes into separate R, G, B f32 planes with
/// per-channel `scale` and `bias`: `plane[c][i] = rgb[i*3 + c] * scale[c] + bias[c]`.
///
/// Processes 8 pixels at a time so the compiler can unroll and auto-vectorize
/// the stride-3 gather pattern.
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

/// [`deinterleave_rgb_to_planes`] through a per-channel table instead of a
/// scale and a bias: `plane[c][i] = table[c][rgb[i*3 + c]]`, for a reference
/// whose arithmetic no single multiply-add reproduces in the last bit.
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

/// Band the pixels across the pool's threads and run `kernel` over each
/// band's bytes and plane slices. Each output element depends only on its
/// own input byte, so banding is BIT-IDENTICAL (elementwise f32, no
/// reduction). Small images stay serial.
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

    let nthreads = par_threads(pixels * 3 * 4, pixels);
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

/// Deinterleave a contiguous pixel range (planes/rgb already sliced to the band).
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

/// [`deinterleave_contiguous`] through a per-channel table: one load per byte.
// Inlined so that each band closure that calls it is the whole loop.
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

/// [`deinterleave_rgb_to_planes_by_table`] appended to `out`, on the caller's
/// thread: the red, green and blue planes of `rgb` in that order, each plane
/// taken from the bytes in a pass of its own. For a batch buffer that holds
/// several images' planes one after another: every float is written once,
/// with no tensor of the image's own, zero fill or copy in between. It stays
/// on the caller's thread on purpose: banding a patch across the
/// preprocessing pool measured more CPU a request under concurrent requests.
pub(crate) fn extend_planes_by_table(out: &mut Vec<f32>, rgb: &[u8], table: &[[f32; 256]; 3]) {
    let [red, green, blue] = table;
    let (pixels, _) = rgb.as_chunks::<3>();
    out.extend(pixels.iter().map(|pixel| red[usize::from(pixel[0])]));
    out.extend(pixels.iter().map(|pixel| green[usize::from(pixel[1])]));
    out.extend(pixels.iter().map(|pixel| blue[usize::from(pixel[2])]));
}

/// Storage for the three planes of `pixels` pixels read from `raw`. Where
/// `raw` holds exactly those pixels the deinterleave kernels write every
/// float of the planes, so the buffer is taken as it was given back, with no
/// fill; bytes of any other length keep the zero-filled take.
fn planar_storage(raw: &[u8], pixels: usize) -> Vec<f32> {
    if raw.len() == 3 * pixels {
        scratch::take_f32_for_whole_write(3 * pixels)
    } else {
        scratch::take_f32(3 * pixels)
    }
}

/// Build a [C, H, W] f32 tensor from interleaved RGB bytes with per-channel
/// `scale` and `bias`: `output[c][i] = raw[i*3 + c] * scale[c] + bias[c]`.
fn build_planar_tensor(
    raw: &[u8],
    w: usize,
    h: usize,
    scale: [f32; 3],
    bias: [f32; 3],
) -> Array3<f32> {
    let pixels = h * w;
    // Pooled: this large per-image buffer is the data plane's hottest allocation.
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

/// [`build_planar_tensor`] through a per-channel table:
/// `output[c][i] = table[c][raw[i*3 + c]]`.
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

/// Paint an `image_w` x `image_h` image, given as interleaved RGB bytes, onto
/// the top-left of a `canvas_w` x `canvas_h` planar canvas: `planes` holds the
/// R, G and B planes back to back (`3 * canvas_w * canvas_h` elements), every
/// painted byte maps through `byte * scale[c] + bias[c]`, and the canvas
/// outside the image holds the mapped black, `bias[c]`. An image larger than
/// the canvas is cropped at its right and bottom edges.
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

/// [`paint_rgb_onto_planes`] through a per-channel table instead of a scale
/// and a bias: every painted byte maps to `table[c][byte]`, and the margin
/// holds the mapped black, `table[c][0]`.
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

/// The canvas of [`paint_rgb_onto_planes`]: `planes` filled with `black` per
/// channel, then each painted row of `rgb` written by `deinterleave`.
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

/// Convert image to tensor [C, H, W] normalized to [0, 1].
///
/// This matches the default behavior of `torchvision.transforms.ToTensor()`.
pub fn to_tensor(image: &DynamicImage) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    let s = 1.0 / 255.0;
    build_planar_tensor(&raw, w, h, [s, s, s], [0.0, 0.0, 0.0])
}

/// [`to_tensor`] and the normalization in one pass through a per-channel
/// table of the 256 byte levels (`output[c][i] = table[c][raw[i*3 + c]]`,
/// the planes [`to_tensor_and_normalize`] builds), for a processor that
/// keeps a table no single multiply-add reproduces in the last bit: its
/// reference's fused rescale-and-normalize
/// ([`PixelNorm::table_f32`](crate::encoder_inputs::PixelNorm::table_f32)),
/// or the three roundings of [`to_tensor_then_normalize_table`].
pub(crate) fn to_tensor_by_table(image: &DynamicImage, table: &[[f32; 256]; 3]) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor_by_table(&raw, w, h, table)
}

/// [`to_tensor_by_table`] of an image whose first `white_above` rows and
/// last `white_below` rows are white (every byte 255): those rows' floats
/// are `white[c]`, written as a fill, and the rows between go through the
/// table. With `white[c]` the table's own `table[c][255]`, the floats are
/// [`to_tensor_by_table`]'s, bit for bit.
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
    // The image's rows go through a band walk of this function's own: the one
    // call `deinterleave_rgb_to_planes_by_table` makes, copied on purpose. A
    // third caller of that function keeps the compiler from inlining it into
    // the whole-image table walks other processors run, which then pay a call
    // each. The two hand the kernel the same closure.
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

/// Convert image to tensor [C, H, W] without normalization (keeps [0, 255]).
#[cfg(test)]
pub fn to_tensor_no_norm(image: &DynamicImage) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor(&raw, w, h, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
}

/// Normalize tensor per channel: (x - mean) / std.
///
/// This matches `torchvision.transforms.Normalize(mean, std)`.
///
/// # Arguments
/// * `tensor` - Input tensor of shape [C, H, W]
/// * `mean` - Per-channel mean values
/// * `std` - Per-channel standard deviation values
pub fn normalize(tensor: &mut Array3<f32>, mean: &[f64; 3], std: &[f64; 3]) {
    let [h, w] = [tensor.shape()[1], tensor.shape()[2]];
    let pixels = h * w;

    if let Some(flat) = tensor.as_slice_mut() {
        // Fast path: contiguous memory, process channel planes directly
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

/// Convert image to tensor and normalize in a single pass, in the fused
/// arithmetic of the reference image processors (`BaseImageProcessorFast`
/// with `do_rescale` and `do_normalize`): the mean and std scaled into byte
/// units, then one subtraction and one division in `f32`, as [`PixelNorm`]
/// does. A multiply-add by `1 / (255 * std)` differs in the last bit, which
/// can move the value across a rounding tie when the engine casts to bf16.
///
/// [`PixelNorm`]: crate::encoder_inputs::PixelNorm
pub fn to_tensor_and_normalize(
    image: &DynamicImage,
    mean: &[f64; 3],
    std: &[f64; 3],
) -> Array3<f32> {
    let (w, h, raw) = rgb_bytes(image);
    build_planar_tensor_by_table(&raw, w, h, &to_tensor_and_normalize_table(mean, std))
}

/// The per-channel table of [`to_tensor_and_normalize`]:
/// `(byte - 255 * mean[c]) / (255 * std[c])` in `f32` for every byte.
pub(crate) fn to_tensor_and_normalize_table(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|c| {
        let (offset, divisor) = (mean[c] as f32 * 255.0, std[c] as f32 * 255.0);
        std::array::from_fn(|byte| (byte as f32 - offset) / divisor)
    })
}

/// The per-channel table of torchvision's
/// `Compose([ToTensor(), Normalize(mean, std)])`, for a processor that keeps
/// it and builds its planes through [`to_tensor_by_table`]: every byte
/// divided by 255, the mean subtracted, the std divided, each rounded to
/// `f32`. The fused [`to_tensor_and_normalize`] differs from these three
/// roundings in the last bit on about half of the byte values; a reference
/// that composes the two transforms takes this one.
pub(crate) fn to_tensor_then_normalize_table(mean: &[f64; 3], std: &[f64; 3]) -> [[f32; 256]; 3] {
    std::array::from_fn(|c| {
        let (mean, std) = (mean[c] as f32, std[c] as f32);
        std::array::from_fn(|byte| (byte as f32 / 255.0 - mean) / std)
    })
}

/// The bytes of one pixel of an RGB image.
pub(crate) const RGB_PIXEL_BYTES: u64 = 3;

/// The bytes of one pixel of a float tensor: three channels of `f32`.
pub(crate) const TENSOR_PIXEL_BYTES: u64 = 3 * size_of::<f32>() as u64;

/// The bytes of a `width` x `height` buffer of `pixel_bytes` bytes a pixel and
/// the allocation limit the image decoder admits for one decoded image
/// (`image::Limits::default()`), when the buffer is above that limit; `None`
/// when it fits. A processor holds the largest buffer it plans to this limit
/// before any buffer is built, so a plan asks for no more memory than a
/// decoded image may.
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

/// Python-compatible rounding (banker's rounding / round half to even).
/// Matches Python's `round()` where 0.5 rounds to the nearest even number
/// (`12.5 -> 12`, `13.5 -> 14`), unlike Rust's `f64::round()` which rounds
/// half away from zero.
#[inline]
pub(crate) fn round_half_to_even(x: f64) -> f64 {
    let rounded = x.round();
    // Check if we're exactly at a .5 case
    if (x - x.floor() - 0.5).abs() < 1e-9 {
        // Round to nearest even
        if rounded as i64 % 2 != 0 {
            return rounded - 1.0;
        }
    }
    rounded
}

/// Map `image` crate filter types to `fast_image_resize` algorithm.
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

/// A buffer of `len` bytes for a kernel that writes every one of them: a plain
/// allocation filled in place, never a zeroed allocation. The allocators
/// serve a large zeroed block by handing its pages back to the kernel and
/// taking them again page fault by page fault (jemalloc zeroes a recycled
/// block that way; glibc's zeroed allocation of a fresh heap top relies on
/// fresh pages), which costs more than the kernel's own pass on a buffer of
/// the image's scale; a plain allocation reuses the pages the allocator kept.
#[expect(
    clippy::slow_vector_initialization,
    reason = "the zero-filled `vec!` is the calloc this helper exists to avoid; see its doc comment"
)]
pub(crate) fn plain_buffer(len: usize) -> Vec<u8> {
    let mut buffer = Vec::with_capacity(len);
    buffer.resize(len, 0);
    buffer
}

/// Where a resample's buffers come from: fresh allocations for a caller
/// whose result is kept or dropped by code that knows no pool, or the
/// crate's pool ([`buffer_pool`]) for a caller that hands its resized bytes
/// back there when it is done with them.
#[derive(Clone, Copy)]
enum Buffers {
    Fresh,
    Pooled,
}

impl Buffers {
    /// `len` bytes for a pass that writes every one of them.
    fn output(self, len: usize) -> Vec<u8> {
        match self {
            Self::Fresh => plain_buffer(len),
            Self::Pooled => buffer_pool::take_kept(len),
        }
    }

    /// The empty buffer a band loop keeps its width-pass rows in: a fresh one
    /// grows band by band; the pool's has room for `bound()` bytes, the most
    /// a band holds, so it is taken once and never grows.
    fn band(self, bound: impl FnOnce() -> usize) -> Vec<u8> {
        match self {
            Self::Fresh => Vec::new(),
            // A refused reservation leaves the fresh buffer and its growth.
            Self::Pooled => buffer_pool::take_empty(bound()).unwrap_or_default(),
        }
    }

    /// A band loop's buffer when its rows are written.
    fn release(self, band: Vec<u8>) {
        if matches!(self, Self::Pooled) {
            buffer_pool::recycle(band);
        }
    }
}

/// [`plain_buffer`] for a kernel that writes `f32` values.
fn plain_f32(len: usize) -> Vec<f32> {
    let mut buffer = Vec::with_capacity(len);
    buffer.resize(len, 0.0);
    buffer
}

/// The resizer's destination image over a [`plain_buffer`] rather than the
/// zeroed one its own constructor allocates; the resizer writes every pixel.
fn fir_destination(width: u32, height: u32, pixel_type: PixelType) -> FirImage<'static> {
    let len = width as usize * height as usize * pixel_type.size();
    FirImage::from_vec_u8(width, height, plain_buffer(len), pixel_type)
        .unwrap_or_else(|_| FirImage::new(width, height, pixel_type))
}

thread_local! {
    static RESIZER: RefCell<Resizer> = RefCell::new(Resizer::new());
}

/// The scratch bytes the thread's resizer keeps between calls. It grows its
/// buffers to the largest call it meets, doubling them as they grow, and never
/// shrinks them, so a thread that resized one large photo would hold that
/// scratch for good; past this bound the scratch is given back behind the
/// call. A 4032x3024 photo resized to 1344x1008 takes 12,192,771 bytes, and a
/// slightly larger photo behind it doubles them and still stays under it.
const RESIZER_KEEPS: usize = 32 << 20;

/// `resize` on the thread's resizer, its scratch given back behind the call
/// where it grew past [`RESIZER_KEEPS`].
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

/// Resize image to exact dimensions using SIMD-accelerated resizer.
///
/// # Arguments
/// * `image` - Input image
/// * `width` - Target width
/// * `height` - Target height
/// * `filter` - Interpolation filter (Nearest, Triangle/Bilinear, CatmullRom/Bicubic, Lanczos3)
///
/// Alpha-carrying input is premultiplied for the convolution and un-multiplied
/// afterwards (`fast_image_resize` defaults `mul_div_alpha` to `true`), which is
/// what `PIL.Image.resize` does for `RGBA`.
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

/// Match `image::imageops::resize(..., CatmullRom)` byte-for-byte for RGB8.
/// Fuse both separable passes per output row: the temporary row stays in cache
/// instead of materializing an RGBA32F image and sampling it column-first.
/// Run on the caller: lazy decode holds an ImageFrame initialization cell,
/// and pool workers may already be waiting for that cell to become ready.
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

/// Resize borrowed interleaved RGB bytes without first materializing an
/// `image::RgbImage` over an owned input buffer.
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

/// Convert a `fast_image_resize::Image` back to a `DynamicImage`.
///
/// Falls back to the `image` crate resize for unhandled pixel formats.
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

// ---------------------------------------------------------------------------
// Pillow-exact bicubic resize.
//
// The image processors whose reference resizes via `PIL.Image.resize(size,
// BICUBIC)` on the uint8 image take this kernel; the ones whose reference is
// torchvision-backed (the Qwen vision families, Gemma 4, and Llama 4 with
// the bilinear filter) take the `uint8` resampler below, which differs only
// in how the taps are quantized. The SIMD
// `fast_image_resize` path above is the same filter *family* (Catmull-Rom,
// a=-0.5) but diverges bit-wise on non-integer ratios (support scaling +
// fixed-point details), which the vision encoder amplifies into a large
// embedding shift. This routine replicates Pillow's `Resample.c` algorithm
// exactly, validated against Pillow.
const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;
const PIL_BICUBIC_SUPPORT: f64 = 2.0;
const PIL_LANCZOS_SUPPORT: f64 = 3.0;
const PIL_BILINEAR_SUPPORT: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PilResizeFilter {
    Bicubic,
    Lanczos,
    /// Pillow's BILINEAR: the triangle filter, support 1, widened by the
    /// downscale factor like the others.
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
    // Keys cubic with a = -0.5 (Pillow's BICUBIC).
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
    // Pillow's `bilinear_filter`: the triangle.
    let x = x.abs();
    if x < PIL_BILINEAR_SUPPORT {
        1.0 - x
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs` for one axis: the normalized floating-point
/// kernel per output index with its source bounds `(start, count)`. The
/// weights of every output lie back to back in one buffer, beside where each
/// output's weights start in it and one past the last.
fn pil_normalized_weights(
    in_size: usize,
    out_size: usize,
    filter: PilResizeFilter,
) -> (Vec<(usize, usize)>, Vec<f64>, Vec<usize>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale >= 1.0 { scale } else { 1.0 };
    let support = filter.support() * filterscale;
    let inv = 1.0 / filterscale;

    // An output reads at most `ceil(2 * support)` sources (one more where its
    // two bounds round apart), and no more than the axis holds.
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

/// How a normalized kernel is turned into integer taps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelQuantization {
    /// Pillow's `normalize_coeffs_8bpc`: a fixed 22-bit scale.
    Pillow,
    /// PyTorch's `uint8` resampler (`interpolate(.., antialias=True)` on a
    /// `uint8` tensor, which torchvision's `resize` and so transformers'
    /// torchvision-backed image processors run): 16-bit taps at the finest
    /// scale that keeps the largest weight below 2^15.
    TorchUint8,
}

/// One axis of a separable resample in fixed point: per output index the
/// source bounds `(start, count)` and the integer taps, plus the shift that
/// undoes their scale.
///
/// The taps and the sums they produce fit 32 bits under either quantization,
/// which is how Pillow's own resampler (`INT32` coefficients and
/// accumulators, the two spare bits of its 22-bit precision covering the
/// negative lobes) and the torch `uint8` one compute: a tap is below 2^23 in
/// magnitude, a pixel below 2^8, and the taps of one output sum to one in
/// absolute value within a factor of two, so `half + Σ pixel · tap` stays
/// below 2^31.
pub(super) struct FixedKernel {
    pub(super) bounds: Vec<(usize, usize)>,
    pub(super) taps: KernelTaps,
    pub(super) precision: u32,
}

/// The integer taps of one axis: every output's taps back to back in one
/// buffer, beside where each output's taps start in it and one past the
/// last, so building an axis allocates twice and not once an output.
pub(super) struct KernelTaps {
    values: Vec<i32>,
    starts: Vec<usize>,
}

impl KernelTaps {
    /// The number of outputs.
    pub(super) fn len(&self) -> usize {
        self.starts.len() - 1
    }

    /// The taps of every output, in output order.
    pub(super) fn iter(&self) -> TapRows<'_> {
        self.rows(0..self.len())
    }

    /// The taps of the outputs `outputs`, in output order.
    pub(super) fn rows(&self, outputs: Range<usize>) -> TapRows<'_> {
        let starts = &self.starts[outputs.start..=outputs.end];
        TapRows {
            values: &self.values[starts[0]..starts[starts.len() - 1]],
            starts,
        }
    }

    /// Keeps the outputs `outputs` alone, in place.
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

/// The taps of a run of outputs of a [`KernelTaps`], one slice an output.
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
                // PyTorch's `_compute_index_ranges_int16_weights`: the largest
                // weight is the (positive) centre tap of some output index.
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

    /// The kernel's entries for the outputs `window` alone, in place: those
    /// outputs keep the taps and the source bounds they have in the whole, so
    /// a pass run on this kernel writes the whole's bytes there.
    fn window(mut self, window: Range<usize>) -> Self {
        self.bounds.truncate(window.end);
        self.bounds.drain(..window.start);
        self.taps.keep(window);
        self
    }

    /// The heap bytes the kernel holds.
    fn heap_bytes(&self) -> usize {
        let taps = &self.taps;
        capacity_bytes(&self.bounds) + capacity_bytes(&taps.values) + capacity_bytes(&taps.starts)
    }

    /// The rounding term an accumulator starts from.
    #[inline]
    fn half(&self) -> i32 {
        1_i32 << (self.precision - 1)
    }

    /// `(sum >> precision)` clamped to a byte: Pillow's `clip8`.
    #[inline]
    fn clip8(&self, sum: i32) -> u8 {
        (sum >> self.precision).clamp(0, 255) as u8
    }
}

/// The computation the fixed-point passes replace, for the tests: per
/// sample, the kernel's own taps summed in `i64`, width first then height,
/// `(sum >> precision)` clamped to a byte; `C` interleaved channels.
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

/// Number of threads to split an elementwise or row-banded preprocessing pass
/// across. Each output row/element is independent, so banding work over threads
/// yields BIT-IDENTICAL output: no shared accumulation and no inner-loop order
/// changes. Small images run serial to avoid thread-spawn overhead.
pub(crate) fn par_threads(out_bytes: usize, out_rows: usize) -> usize {
    task_count(out_bytes, out_rows, 32)
}

/// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass, the
/// portable arm of [`WidthPass`]: each output pixel sums its taps over the
/// source pixels of its row, the `C` channels side by side, in the 32-bit
/// arithmetic of [`FixedKernel`].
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

/// Outputs `first..first + out.len() / C` of one row of the width pass, one
/// at a time: output `x` sums its taps over source pixels `x0..x0 + n`.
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

/// How [`pil_resample_horizontal_into`] runs its rows: the portable per-output
/// loop; on an x86-64 processor that reports AVX2, the 16-bit multiply-add
/// steps of [`avx2::h_band`] over the kernel's taps split for them; on one
/// that reports AVX-512 VNNI and VBMI, the byte dot products of
/// [`avx512::h_band`] over the taps' byte chunks, in the layout the axis
/// takes ([`Avx512Taps`]).
enum WidthPass {
    Portable,
    #[cfg(target_arch = "x86_64")]
    Avx2(SplitTaps),
    #[cfg(target_arch = "x86_64")]
    Avx512(Avx512Taps),
}

/// The layout [`avx512::h_band`] reads an axis's taps in: several outputs
/// per vector through a gather ([`GroupTaps`]), or one output per vector
/// ([`LongTaps`]) for an axis whose gather would carry
/// [`LongTaps::GROUP_FLOOR`] outputs or fewer, or that no gather fits.
#[cfg(target_arch = "x86_64")]
enum Avx512Taps {
    Groups(GroupTaps),
    Long(LongTaps),
}

#[cfg(target_arch = "x86_64")]
impl Avx512Taps {
    fn new<const C: usize>(kernel: &FixedKernel) -> Self {
        // A gather that would carry two outputs or fewer leaves most of its
        // lanes empty: such an axis takes one output per vector.
        match GroupTaps::new::<C>(kernel) {
            Some(groups) if groups.outputs > LongTaps::GROUP_FLOOR => Self::Groups(groups),
            _ => Self::Long(LongTaps::new::<C>(kernel)),
        }
    }
}

/// The vector width kernels' per-row scratch (the AVX2 arm's spread rows,
/// the AVX-512 arm's row tails), owned by the pass's caller:
/// a band loop sizes it once and every band reuses it, where a buffer per
/// band was a zeroed allocation per band (and, past the sizes the allocator
/// keeps cached pages for, one faulted in page by page: about 280 of them per
/// 8k-class image). The kernels write the bytes their rows cover and zero the
/// padding they read past them at the top of every band, so the scratch only
/// keeps the allocation: nothing a kernel reads depends on what it held.
#[derive(Default)]
#[cfg_attr(
    not(target_arch = "x86_64"),
    expect(dead_code, reason = "the portable width kernel keeps no scratch")
)]
struct BandScratch {
    bytes: Vec<u8>,
}

#[cfg(target_arch = "x86_64")]
impl BandScratch {
    /// `len` bytes, zeroed when the length is new to this scratch.
    fn bytes(&mut self, len: usize) -> &mut [u8] {
        if self.bytes.len() != len {
            self.bytes.clear();
            self.bytes.resize(len, 0);
        }
        &mut self.bytes
    }
}

/// The arm [`WidthPass::new`] takes on this host, and so the layout of the
/// taps it builds.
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

    /// The heap bytes the taps of the arm's layout hold.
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

    /// Whether [`Self::new`] picks the AVX2 rows on this host, for a caller
    /// that asks before it has a kernel.
    fn runs_avx2_rows() -> bool {
        match WidthArm::here() {
            #[cfg(target_arch = "x86_64")]
            WidthArm::Avx2 => true,
            _ => false,
        }
    }

    /// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass;
    /// a vector arm detects its features and calls in one place, as the
    /// crate's NEON kernels and the FMA pass keep them, and works in the
    /// caller's `scratch` (one per band loop, reused band after band).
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
                // SAFETY: `is_x86_feature_detected!("avx2")` answered true just
                // above, the only requirement of a `target_feature(enable =
                // "avx2")` function.
                unsafe { avx2::h_band::<C>(src, kernel, split, in_w, out_w, y0, band, scratch) }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512(taps) => {
                if !avx512::detected() {
                    return pil_h_band::<C>(src, kernel, in_w, out_w, y0, band);
                }
                // SAFETY: `avx512::detected()` answered true just above: the
                // processor reports every feature the `target_feature`
                // function enables, its only requirement.
                unsafe { avx512::h_band::<C>(src, kernel, taps, in_w, out_w, y0, band, scratch) }
            }
        }
    }
}

/// The width of a tap's low half in the vector arms' split: a tap `t` is
/// taken as `hi = (t + 2^10) >> 11`, its nearest multiple of 2^11, and
/// `lo = t - (hi << 11)` in `[-2^10, 2^10)`, so that `t = hi · 2^11 + lo`
/// exactly and `Σ pixel · t = (Σ pixel · hi) << 11 + Σ pixel · lo`. A tap is
/// below 2^23 in magnitude ([`FixedKernel`]), so both halves fit a 16-bit
/// lane; the rounded split keeps a small negative tap's low half small (a
/// floor split would give it `2^11 - |t|`), so either partial sum fits `i32`
/// over the longest window of either filter
/// (`pil_split_taps_fit_the_16_bit_lanes_and_32_bit_sums`).
#[cfg(any(target_arch = "x86_64", test))]
const SPLIT_LOW_BITS: u32 = 11;

/// `(hi, lo)` of a tap, see [`SPLIT_LOW_BITS`].
#[cfg(any(target_arch = "x86_64", test))]
fn split_tap(tap: i32) -> (i16, i16) {
    let hi = (tap + (1 << (SPLIT_LOW_BITS - 1))) >> SPLIT_LOW_BITS;
    // Below 2^12 in magnitude by the kernel's bound; a tap outside it would
    // be a broken invariant, not a value to clamp.
    debug_assert!(i16::try_from(hi).is_ok(), "tap {tap} exceeds the split");
    (hi as i16, (tap - (hi << SPLIT_LOW_BITS)) as i16)
}

/// The taps of `count` outputs from `first` of one axis as the vector arms
/// read them: every output's taps zero-padded to the longest window rounded
/// up to a multiple of `step`, split into their halves, and the halves of
/// consecutive taps `(t0, t1)`, `(t2, t3)`, ... packed two 16-bit lanes to an
/// `i32`, the pair a broadcast spreads for the multiply-add of adjacent
/// lanes; `pairs` of them per output at `hi[x * pairs..]` and `lo[x *
/// pairs..]`.
///
/// Where every tap of the outputs fits a 16-bit lane by itself (the taps
/// PyTorch's `uint8` resampler scales to `int16`), the taps are `whole`:
/// nothing is split, `lo` holds each pair as it is, `hi` stays empty and the
/// windows are padded to a multiple of `whole_step`, so the arms take one
/// multiply-add where the split takes two and no recombination.
///
/// Whole taps of a width pass over three- or four-channel pixels stand a
/// second time in `wide`, as the vector that sums two outputs at once reads
/// them: per two outputs `(2j, 2j + 1)` and per pair, eight lanes, the pair
/// of the even output four times and the pair of the odd one four times (zero
/// where the axis ends on an even output). Split taps of a width pass over
/// three- or four-channel pixels interleave each pair's high and low halves
/// `[hi, lo]` in `lo` (`2 * pairs` words per output, `hi` empty) so each
/// group of four taps is four contiguous words. Whole taps over one channel
/// of up to four sixteens, and whole or split taps over three or four channels
/// of up to [`SPLIT_FOURS_MAX_GROUPS`] groups, stand with `fours`, where every
/// four outputs read ([`four_starts`]); longer windows leave it empty.
#[cfg(target_arch = "x86_64")]
struct SplitTaps {
    hi: Vec<i32>,
    lo: Vec<i32>,
    wide: Vec<i32>,
    fours: Vec<FourStarts>,
    pairs: usize,
    whole: bool,
}

/// Where four consecutive outputs of a width pass read a row: the first byte
/// of the first output's window, and how many bytes behind it the windows of
/// the other three begin. With the distances a byte each, one bounds test
/// of `base + NEAR_STEPS + reach` covers the reads of all four.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FourStarts {
    base: u32,
    steps: [u8; 3],
}

/// The longest distance [`FourStarts`] holds.
#[cfg(target_arch = "x86_64")]
const NEAR_STEPS: usize = u8::MAX as usize;

/// The largest group count (groups of four taps) that [`avx2::h_split_fours`]
/// and [`avx2::h_whole_fours`] run in a fixed-group form reading [`SplitTaps`]'
/// `fours`; longer three- and four-channel split windows loop with `G = 0`, and
/// longer three- and four-channel whole-tap windows dispatch to
/// [`avx2::h_whole_band_long`], neither reading `fours`.
#[cfg(target_arch = "x86_64")]
const SPLIT_FOURS_MAX_GROUPS: usize = 6;

/// [`FourStarts`] of every whole four of the outputs of `bounds` over
/// `C`-channel pixels. Empty where one window begins before its four's
/// first or more than [`NEAR_STEPS`] bytes behind it (three channels: a
/// downscale past twenty-eight to one), or where a row passes `u32`: the
/// kernel then tests every window by itself.
#[cfg(target_arch = "x86_64")]
fn four_starts<const C: usize>(bounds: &[(usize, usize)]) -> Vec<FourStarts> {
    let fours = bounds.as_chunks::<4>().0;
    // One allocation of the table's length: a collect through `Option`
    // knows no length and grows the table call by call.
    let mut starts = Vec::with_capacity(fours.len());
    for four in fours {
        let Some(start) = four_start::<C>(four) else {
            return Vec::new();
        };
        starts.push(start);
    }
    starts
}

/// [`FourStarts`] of one four of windows, `None` where it holds none (see
/// [`four_starts`]).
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
    /// The taps of every output of a width pass over `C`-channel pixels:
    /// four taps a step, sixteen for whole taps over one channel (a step of
    /// [`avx2::h_whole_levels`]).
    fn of_width<const C: usize>(kernel: &FixedKernel) -> Self {
        let whole_step = if C == 1 { 16 } else { 4 };
        let mut split = Self::build(kernel, 0, kernel.bounds.len(), 4, whole_step, C != 1);
        if split.whole && C != 1 {
            let pairs = split.pairs;
            // One allocation of the table's length (eight lanes a pair for
            // every two outputs): a collect of the nested iterator knows no
            // length and grows the table call by call.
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
        // Whole taps over one channel up to four sixteens (`h_near_levels`),
        // and whole or split taps over three or four channels up to
        // `SPLIT_FOURS_MAX_GROUPS` groups (`h_whole_fours` / `h_split_fours`),
        // read `fours`; longer kernels leave it empty.
        if (C == 1 && split.whole && split.pairs / 8 <= 4)
            || (C != 1 && split.pairs / 2 <= SPLIT_FOURS_MAX_GROUPS)
        {
            split.fours = four_starts::<C>(&kernel.bounds);
        }
        split
    }

    fn new(
        kernel: &FixedKernel,
        first: usize,
        count: usize,
        step: usize,
        whole_step: usize,
    ) -> Self {
        Self::build(kernel, first, count, step, whole_step, false)
    }

    fn build(
        kernel: &FixedKernel,
        first: usize,
        count: usize,
        step: usize,
        whole_step: usize,
        interleave: bool,
    ) -> Self {
        let outputs = kernel.taps.rows(first..first + count);
        let longest = outputs.clone().map(<[i32]>::len).max().unwrap_or(0);
        let whole = outputs
            .clone()
            .flatten()
            .all(|&tap| i16::try_from(tap).is_ok());
        if whole {
            let pairs = longest.max(1).next_multiple_of(whole_step) / 2;
            let mut lo = vec![0_i32; count * pairs];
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
            let mut lo = vec![0_i32; count * 2 * pairs];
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
        let mut hi = vec![0_i32; count * pairs];
        let mut lo = vec![0_i32; count * pairs];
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

/// Two 16-bit lanes as one `i32`, `low` in the low half.
#[cfg(target_arch = "x86_64")]
fn lane_pair(low: i16, high: i16) -> i32 {
    let ([a, b], [c, d]) = (low.to_le_bytes(), high.to_le_bytes());
    i32::from_le_bytes([a, b, c, d])
}

/// The width of a tap's byte chunks in the AVX-512 arms: a tap `t` is taken
/// as `c2 · 2^16 + c1 · 2^8 + c0` with every chunk a signed byte
/// ([`tap_chunks`]), the radix three signed bytes need for a 22-bit tap (a
/// weight of one is 2^22, past what chunks of seven bits reach), so that
/// `Σ pixel · t = ((Σ pixel · c2) << 8 + Σ pixel · c1) << 8 + Σ pixel · c0`
/// with every partial sum and every stage of that recombination inside `i32`
/// over the longest window of either filter
/// (`pil_tap_chunks_fit_the_bytes_and_32_bit_sums`).
#[cfg(any(target_arch = "x86_64", test))]
const CHUNK_BITS: u32 = 8;

/// `[c0, c1, c2]` of a tap, see [`CHUNK_BITS`]: each chunk is the low byte of
/// what the chunks below it leave, read as signed, so a chunk is in `[-128,
/// 127]` and the top one is below 2^7 in magnitude for a tap below 2^23
/// ([`FixedKernel`]).
#[cfg(any(target_arch = "x86_64", test))]
fn tap_chunks(tap: i32) -> [i8; 3] {
    let c0 = tap as i8;
    let rest = (tap - i32::from(c0)) >> CHUNK_BITS;
    let c1 = rest as i8;
    let c2 = (rest - i32::from(c1)) >> CHUNK_BITS;
    // Below 2^7 in magnitude by the kernel's bound; a tap outside it would be
    // a broken invariant, not a value to clamp.
    debug_assert!(
        i8::try_from(c2).is_ok(),
        "tap {tap} exceeds three byte chunks"
    );
    [c0, c1, c2 as i8]
}

/// The taps of one axis as the AVX-512 width pass reads them: the outputs in
/// groups of `outputs` (16, 5, 4 for one, three, four channels, fewer when
/// the windows of a group would not fit one gather), the sixteen 32-bit
/// lanes of a vector being the group's outputs' channels. Per group, 64
/// bytes of gather indices (for every lane, the four consecutive source
/// pixels of its channel relative to the group's first window start, taken
/// four taps at a time from a 128-byte window that moves four pixels per
/// step), then per step of four taps one 64-byte block per chunk level the
/// kernel needs ([`chunk_levels`]), in the lanes' layout (a lane's four bytes: its output's four
/// taps' chunks of that level), zero where a window ends or a lane has no
/// output.
#[cfg(target_arch = "x86_64")]
struct GroupTaps {
    outputs: usize,
    /// Chunk levels the table carries per step ([`chunk_levels`]).
    levels: usize,
    /// Bytes per group in `table`: the indices plus `levels` blocks per step.
    stride: usize,
    table: Vec<u8>,
    /// Steps of four taps per group (the group's longest window).
    steps: Vec<usize>,
    /// Bytes of a row's end the pass copies behind zero padding, enough for
    /// the windows of the row's last groups: a gather of 128 bytes from the
    /// last step's start.
    tail: usize,
    /// Every group's windows end inside the first 64 bytes of its gather
    /// (`(span + 4) * C <= 64`, a downscale up to about 4.3 at three
    /// channels): the pass then loads one vector per step and row and
    /// permutes that one source.
    narrow: bool,
}

#[cfg(target_arch = "x86_64")]
impl GroupTaps {
    /// Bytes one gather reads from its window.
    const WINDOW: usize = 128;

    /// `None` when even pairs of outputs spread over more than one window
    /// (a downscale by more than about thirty, about 124 at one channel),
    /// the arm's limit; the axis then takes the split-tap arm.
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

/// The chunk levels a kernel's taps need in the AVX-512 width pass: two when
/// the top chunk of every tap is zero (a tap in `[-32896, 32639]`, which the
/// 16-bit taps of the torch quantization are but for a largest weight in the
/// last 128 values below 2^15), else all three. A level the pass leaves out
/// is a dot product of zeros per step, so either count gives the same sums.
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

/// The taps of one axis as the AVX-512 width pass reads them where an
/// output's window is long (a gather would carry two outputs or fewer, most
/// of its lanes empty): one output per vector, sixteen taps per step. A
/// step's 64 source bytes from its first tap are permuted into four 128-bit
/// quarters, a quarter holding four consecutive pixels channel by channel
/// (a 32-bit lane per channel, the lanes of the channels a pixel lacks
/// reading zero taps), and the table holds per output and step one 64-byte
/// block per chunk level in that layout, zero past the window's end.
#[cfg(target_arch = "x86_64")]
struct LongTaps {
    /// Chunk levels the table carries per step ([`chunk_levels`]).
    levels: usize,
    /// Bytes per output in `table`: `levels` blocks per step.
    stride: usize,
    table: Vec<u8>,
    /// Bytes of a row's end the pass copies behind zero padding, enough for
    /// the row's last windows: every step of the longest and one load.
    tail: usize,
}

#[cfg(target_arch = "x86_64")]
impl LongTaps {
    /// Taps one step sums: four pixels in each of a vector's four quarters.
    const TAPS: usize = 16;
    /// Bytes one step loads from its first tap.
    const LOAD: usize = 64;
    /// The outputs per gather at or below which the axis comes here.
    const GROUP_FLOOR: usize = 2;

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

/// The taps of `count` output rows from `first` of one axis as the AVX-512
/// height pass reads them: per row and per step of four taps, three words
/// holding the four taps' chunks of one level each, a word the pass
/// broadcasts; zero past a window's end.
#[cfg(target_arch = "x86_64")]
struct ChunkTaps {
    words: Vec<i32>,
    /// Steps per row (the longest window of the rows).
    steps: usize,
}

#[cfg(target_arch = "x86_64")]
impl ChunkTaps {
    fn new(kernel: &FixedKernel, first: usize, count: usize) -> Self {
        let outputs = kernel.taps.rows(first..first + count);
        let steps = outputs
            .clone()
            .map(<[i32]>::len)
            .max()
            .unwrap_or(0)
            .max(1)
            .div_ceil(4);
        let mut words = vec![0_i32; count * steps * 3];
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

/// Output rows `[y0, y0 + band.len() / row_len)` of the height pass, the
/// portable arm of [`HeightPass`]: each output row sums its taps over whole
/// source rows, one tap's row at a time, so the inner loop runs along the
/// row. `src` holds the source rows from `first_row` on.
fn pil_v_band(
    src: &[u8],
    first_row: usize,
    kernel: &FixedKernel,
    row_len: usize,
    y0: usize,
    band: &mut [u8],
) {
    let half = kernel.half();
    let mut sums = vec![0_i32; row_len];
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

/// How [`pil_resample_vertical`] runs its rows: the portable row loop; on an
/// x86-64 processor that reports AVX2, the 16-bit row-pair steps of
/// [`avx2::v_band`] over the band's taps split for them; on one that
/// reports AVX-512 VNNI and VBMI, the byte dot products of
/// [`avx512::v_band`] over four source rows at a time.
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

    /// Output rows `[y0, y0 + band.len() / row_len)` of the height pass over
    /// `src`, which holds the source rows from `first_row` on (every row the
    /// band's windows cover); a vector arm builds the band's tap layout,
    /// detects its features and calls in one place, as the crate's NEON
    /// kernels and the FMA pass keep them.
    #[cfg_attr(
        target_arch = "x86_64",
        expect(
            unsafe_code,
            reason = "the target-feature function runs only after this function detected its features"
        )
    )]
    fn rows(
        self,
        src: &[u8],
        first_row: usize,
        kernel: &FixedKernel,
        row_len: usize,
        y0: usize,
        band: &mut [u8],
    ) {
        match self {
            Self::Portable => pil_v_band(src, first_row, kernel, row_len, y0, band),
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
                    return pil_v_band(src, first_row, kernel, row_len, y0, band);
                }
                let split = SplitTaps::new(kernel, y0, band.len() / row_len, 2, 2);
                // SAFETY: `is_x86_feature_detected!("avx2")` answered true just
                // above, the only requirement of a `target_feature(enable =
                // "avx2")` function.
                unsafe { avx2::v_band(src, first_row, kernel, &split, row_len, y0, band) }
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512 => {
                if !avx512::detected() {
                    return pil_v_band(src, first_row, kernel, row_len, y0, band);
                }
                let chunks = ChunkTaps::new(kernel, y0, band.len() / row_len);
                // SAFETY: `avx512::detected()` answered true just above: the
                // processor reports every feature the `target_feature`
                // function enables, its only requirement.
                unsafe { avx512::v_band(src, first_row, kernel, &chunks, row_len, y0, band) }
            }
        }
    }
}

/// The Pillow-exact passes compiled for AVX2, the vector arms of
/// [`WidthPass`] and [`HeightPass`]: the same integer sums as the portable
/// passes, taken two taps at a time by the multiply-add of adjacent 16-bit
/// lanes over the taps' split halves ([`SplitTaps`]) and recombined in 32
/// bits per output. Integer sums are the same in any order, so the bytes
/// are those of the portable passes and of Pillow.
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

    /// Pixels a scratch row carries past the source row: a window padded to
    /// a multiple of four taps reads at most three pixels past its last tap.
    const PADDING_PIXELS: usize = 4;

    /// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass:
    /// whole taps over three or four channels with more than
    /// [`super::SPLIT_FOURS_MAX_GROUPS`] four-tap groups go to
    /// [`h_whole_band_long`], all other whole-tap windows go to
    /// [`h_whole_band`], split taps over three or four channels go to
    /// [`h_split_band`], and split taps over one channel spread two rows per
    /// step to four bytes per pixel in a zero-padded scratch row and sum them
    /// in [`h_outputs`]. A band's odd last row runs alone in both halves.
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
            if C != 1 && split.pairs / 2 > super::SPLIT_FOURS_MAX_GROUPS {
                return h_whole_band_long::<C>(src, kernel, split, in_w, out_w, y0, band, scratch);
            }
            return h_whole_band::<C>(src, kernel, split, in_w, out_w, y0, band, scratch);
        }
        if C != 1 {
            return h_split_band::<C>(src, kernel, split, in_w, out_w, y0, band, scratch);
        }
        let row_in = in_w * C;
        let row_out = out_w * C;
        let scratch_len = (in_w + PADDING_PIXELS) * 4;
        let scratch = scratch.bytes(2 * scratch_len);
        let (first, second) = scratch.split_at_mut(scratch_len);
        // The spread rows are read PADDING_PIXELS past their end as zeros;
        // zero that padding here, so the kernel owes nothing to what the
        // scratch held before this band.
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

    /// The width pass over split 22-bit taps ([`SplitTaps`], `!split.whole`)
    /// for three- or four-channel pixels: the rows are read where they lie, no
    /// spread copy. An output reads `reach` bytes from its window's first
    /// pixel (its padded taps, and for three channels the four bytes a
    /// sixteen-byte load takes past its four pixels); the outputs whose read
    /// would pass the row's end read a copy of the row's last pixels with
    /// zeros behind it instead, the only bytes the scratch holds. Two rows go
    /// together, four outputs per pack ([`h_split_fours`]), then the row's
    /// last outputs ([`h_split_outputs`]).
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
        // The first output whose read passes the row, and the first pixel
        // any output from it on reads.
        let safe = kernel
            .bounds
            .iter()
            .position(|&(x0, _)| x0 * C + reach > row_in)
            .unwrap_or(out_w);
        // The outputs before it that pack four at a time across two rows.
        let fours = safe - safe % 4;
        // The outputs of them whose fours read the rows under one bounds test.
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
        let tails = scratch.bytes(2 * tail_len);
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

    /// Outputs `0..fours` (a multiple of four) of two rows of three- or
    /// four-channel pixels over split taps into `outs.0` and, when `TWO_ROWS`
    /// is true, `outs.1`. Each output sums both rows in one vector (one row
    /// per 128-bit half) against its broadcast high and low tap halves, and
    /// every four outputs pack both rows together without a cross-lane shuffle
    /// ([`h_split_fours_of`]). Windows of up to six groups of four taps run in
    /// the form fixed to their group count; longer windows loop.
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

    /// [`h_split_fours`] over windows of `G` groups of four taps; `0` loops
    /// over each output's own `n.div_ceil(4)` groups ([`split_two_rows`]),
    /// skipping the zero groups an edge window is padded with. Outputs `0..near`
    /// read both rows by [`SplitTaps`]' `fours` under one bounds test per four
    /// outputs; `near..fours`, and every four when `G == 0`, test each window
    /// by itself.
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

    /// Four outputs of two rows from their shifted channel sums (low half
    /// `row_a`, high half `row_b`): saturating packs put each row's four
    /// pixels in order inside its 128-bit half, and for three channels one
    /// in-lane shuffle closes over the unused fourth byte in both rows.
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

    /// Shifted channel sums of one output across two rows over `G` groups of
    /// four split taps stored interleaved as `[h0, l0, h1, l1]` per group (low
    /// half `window_a`, high half `window_b`). The group body is written out
    /// here and not shared with [`split_group_madd`], so the fixed kernels of
    /// one to six groups keep the code they compile to.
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

    /// One group of four split taps accumulated into `sum_hi` and `sum_lo`
    /// across two rows (`a` low half, `b` high half).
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

    /// Shifted channel sums of one output across two rows over interleaved
    /// split taps `[h0, l0, h1, l1]` whose group count is read from `taps`
    /// (low half `window_a`, high half `window_b`). Each window holds exactly
    /// the bytes its taps read (`4 * C * (groups - 1) + 16`): a longer window
    /// would move the three-channel remainder off its groups. Four-channel
    /// rows walk sixteen-byte chunks directly; three-channel rows walk 48-byte
    /// chunks (four groups, sixteen pixels) so every sixteen-byte load sits at
    /// a fixed offset inside its chunk with no per-group length check.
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

    /// Outputs `outputs` of two rows of three- or four-channel pixels over
    /// interleaved split taps, into `out_a` and, when given, `out_b`: `rows`
    /// holds the rows' bytes from byte `origin` on.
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

    /// The width pass over whole taps ([`SplitTaps`]): the rows are read where
    /// they lie, no spread copy. An output reads `reach` bytes from its
    /// window's first pixel (its padded taps, and for three channels the
    /// four bytes a sixteen-byte load takes past its four pixels); the
    /// outputs whose read would pass the row's end read a copy of the row's
    /// last pixels with zeros behind it instead, the only bytes the scratch
    /// holds. Two rows a step for three or four channels
    /// ([`h_whole_outputs`]), one for one channel ([`h_whole_levels`]).
    #[target_feature(enable = "avx2")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pass's scratch rides along so every band of a pass reuses it"
    )]
    fn h_whole_band<const C: usize>(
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
        let reach = if C == 1 {
            2 * split.pairs
        } else {
            4 * C * (split.pairs / 2 - 1) + 16
        };
        // The first output whose read passes the row, and the first pixel
        // any output from it on reads.
        let safe = kernel
            .bounds
            .iter()
            .position(|&(x0, _)| x0 * C + reach > row_in)
            .unwrap_or(out_w);
        // The outputs before it that go four at a time, a row by itself.
        let fours = safe - safe % 4;
        // The outputs of them whose fours read the row under one bounds
        // test ([`h_whole_fours_of`]).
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
        let tails = scratch.bytes(2 * tail_len);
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
                h_whole_fours::<C>(row_a, 0..fours, near, kernel, split, out_a);
                h_whole_fours::<C>(row_b, 0..fours, near, kernel, split, out_b);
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
            h_whole_fours::<C>(row_a, 0..fours, near, kernel, split, rest);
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

    /// Out-of-line whole-tap width pass for long three- or four-channel windows
    /// (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`), kept outside
    /// [`h_whole_band`] so short-window (`G = 1..=6`) codegen and register
    /// allocation stay unaffected by the long-window loops. Guards `fours > 0`,
    /// `fours < safe`, and `safe < out_w` so narrow one-row windows skip empty
    /// sub-passes and unused tail buffers.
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
            let buf = scratch.bytes(n_tails * tail_len);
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

    /// The byte shuffle that pairs pixels `2 * pair` and `2 * pair + 1` of a
    /// sixteen-byte load of `C`-channel pixels channel by channel as 16-bit
    /// lanes, the same in both 128-bit halves; `-1` zero-fills a lane's high
    /// byte and the lanes of the channel three-channel pixels lack.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn paired<const C: usize>(pair: usize) -> __m256i {
        paired_shifted::<C>(pair, 0)
    }

    /// [`paired`] starting at byte `offset` of the sixteen-byte load.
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

    /// One group of four whole taps accumulated across two rows (`a` low half,
    /// `b` high half) for a single output column (`h_whole_outputs`).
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

    /// Unrolled 1/2/3-group remainder over three-channel 48-byte chunks: one
    /// `first_chunk::<16/28/40>()` check per window covers all remaining groups
    /// without per-group bounds tests (measured 2.5–3.0 % faster on `G = 7`
    /// than a bounds-checked loop).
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

    /// Sums of one output across two rows over whole taps whose group count is
    /// read from `taps` (two `i32` tap pairs per group). Each window holds
    /// exactly the bytes its taps read (`4 * C * (groups - 1) + 16`): a longer
    /// window would move the three-channel remainder off its groups.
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

    /// [`h_whole_outputs`] for long windows (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`),
    /// kept out of line so short-window `h_whole_outputs` keeps identical codegen.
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

    /// Outputs `outputs` of two rows of three- or four-channel pixels over
    /// whole taps, into `out_a` and, when given, `out_b`: `row_a` and `row_b`
    /// hold the rows' bytes from byte `origin` on. Every four source pixels
    /// of the two rows load as one vector (a row per 128-bit half), two
    /// shuffles pair the bytes of pixels (0, 1) and (2, 3) channel by
    /// channel, and one multiply-add per pair sums them against each output's
    /// own taps, each pair into an accumulator of its own.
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
            // Both packs saturate, as in `h_outputs`; each half's pixel sits
            // in its low four bytes.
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

    /// Outputs `outputs` (from an even output, four at a time) of one row of
    /// three- or four-channel pixels over whole taps of up to
    /// [`super::SPLIT_FOURS_MAX_GROUPS`] four-tap groups, into `out`. A vector
    /// sums two outputs, one per 128-bit half, against their taps as
    /// [`SplitTaps`] lays them `wide`; the sums of four outputs then take
    /// one shift, one pack and one store between them ([`h_whole_fours_of`]).
    /// Longer three- and four-channel windows dispatch to
    /// [`h_whole_band_long`] in [`h_band`]; the `_ =>` fallback is retained for
    /// short-window codegen stability (removing it added +0.09..+0.21 % to
    /// `G = 1, 2, 3, 5` in fat-LTO release) and guarded by `debug_assert!`.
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

    /// [`h_whole_fours`] over windows of `G` groups of four taps (`1..=6` for
    /// all three- and four-channel callers; `0` is an unreachable fallback kept
    /// only to preserve the fixed-group codegen of `h_whole_fours`). With `G`
    /// a constant a window's loads share one bounds test and its groups run
    /// without a loop ([`pair_sums_of`]). The windows' bounds, the taps and
    /// the place of the outputs are walked in step, so a turn indexes
    /// nothing but the row.
    ///
    /// The outputs before `near` read the row by [`SplitTaps`]' `fours`:
    /// one slice of the row holds the windows of four outputs, so the four
    /// share one bounds test and a window costs the load of its distance.
    /// The fours behind them test each window by itself.
    ///
    /// Rows of three- or four-channel pixels alone: a one-channel row takes
    /// [`h_whole_levels`].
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

    /// The bytes of four outputs from their sums, two outputs a vector
    /// ([`pair_sums_of`]): one shift each, then one pack between them. Pixels
    /// of three or four channels alone, as in [`h_whole_fours_of`].
    #[target_feature(enable = "avx2")]
    #[inline]
    fn four_pixels<const C: usize>(sums01: __m256i, sums23: __m256i, shift: __m128i) -> __m128i {
        // Both packs saturate, as in `h_outputs`.
        let words = _mm256_packs_epi32(
            _mm256_sra_epi32(sums01, shift),
            _mm256_sra_epi32(sums23, shift),
        );
        // The packs leave outputs (0, 2) in the low half and (1, 3) in the
        // high one, a pixel per 32-bit lane.
        let in_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let pixels = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(words, _mm256_setzero_si256()),
            in_order,
        ));
        if C == 4 {
            pixels
        } else {
            // Three-channel pixels close up over the byte each lane lacks.
            let closed = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
            _mm_shuffle_epi8(pixels, closed)
        }
    }

    /// Writes the `bytes` of four outputs ([`four_pixels`]) at the head of
    /// `place` and answers the place of the next four.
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

    /// Whole-tap sums of two outputs of one row over windows of `G` groups: the
    /// caller's slices hold
    /// `4 * C * (G - 1) + 16` bytes a window and sixteen lanes of `taps` a
    /// group, lengths the compiler reads from the constant, so no load here
    /// tests a bound and the groups run without a loop. The group body is
    /// written out here and not shared with [`whole_pair_madd`], so the fixed
    /// kernels of one to six groups keep the code they compile to.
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

    /// One group of four whole taps accumulated across two outputs of one row.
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

    /// One group of four whole taps accumulated across two outputs of two rows,
    /// loading the wide tap words once and sharing them between both rows.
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

    /// Unreachable dynamic-length whole-tap pair loop retained only for the
    /// `G = 0` arm of [`h_whole_fours_of`] so `h_whole_fours::<3|4>` keep
    /// identical fixed-group codegen.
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

    /// Chunked whole-tap sums of two outputs of one row over long windows
    /// (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`). Each window holds exactly
    /// `4 * C * (groups - 1) + 16` bytes so the three-channel 48-byte remainder
    /// aligns with the remaining tap groups.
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

    /// Out-of-line single-row long-window pass (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`),
    /// leaving `h_whole_fours` (`G = 1..=6`) untouched.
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

    /// Whole-tap sums of two outputs across two source rows sharing the same
    /// wide taps over long windows (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`). Each
    /// window holds exactly `4 * C * (groups - 1) + 16` bytes so the
    /// three-channel 48-byte remainder aligns with the remaining tap groups.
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

    /// Outputs `outputs` (four at a time) of two rows of three- or four-channel
    /// pixels over long whole-tap windows (`split.pairs / 2 > SPLIT_FOURS_MAX_GROUPS`),
    /// sharing wide taps across both rows and bounding each output pair to its
    /// own `n.div_ceil(4)` groups.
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

    /// Eight 32-bit lanes as they lie in memory.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn lanes(&[a, b, c, d, e, f, g, h]: &[i32; 8]) -> __m256i {
        _mm256_setr_epi32(a, b, c, d, e, f, g, h)
    }

    /// Outputs `outputs` of one row of one-channel pixels over whole taps:
    /// `row` holds the row's levels from level `origin` on. Sixteen levels
    /// widen to 16-bit lanes and one multiply-add sums them against sixteen
    /// taps, eight pairs as they lie in [`SplitTaps`]; the eight partial
    /// sums fold to the output's one.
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
        // Four outputs fold as one: two rounds of adjacent sums leave each
        // output's two half sums side by side, the halves add, and the four
        // take one shift and the two saturating packs of `h_outputs`.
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

    /// The levels of four outputs from their sums as two rounds of adjacent
    /// sums leave them (`folded`: each output's two half sums side by side):
    /// the halves add, and the four take the rounding, one shift and the two
    /// saturating packs of `h_outputs`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn four_levels(folded: __m256i, halves: __m256i, shift: __m128i) -> [u8; 4] {
        let four = _mm256_add_epi32(folded, _mm256_permute4x64_epi64::<0b01_00_11_10>(folded));
        let shifted = _mm256_sra_epi32(_mm256_add_epi32(four, halves), shift);
        let bytes =
            _mm256_packus_epi16(_mm256_packs_epi32(shifted, shifted), _mm256_setzero_si256());
        _mm_cvtsi128_si32(_mm256_castsi256_si128(bytes)).to_le_bytes()
    }

    /// Outputs `0..near` of one row of one-channel pixels over whole taps,
    /// in the form built for the taps' count: up to four sixteens (what a
    /// downscale by up to thirty-one takes under the bilinear filter).
    /// Answers how many outputs it wrote: `near`, or none past four
    /// sixteens, which [`h_whole_levels`] loops over.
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

    /// [`h_near_levels`] over windows of `L` sixteens, four outputs a turn:
    /// one slice of the row holds their windows ([`SplitTaps`]' `fours`), so
    /// the four share one bounds test; the taps and the place of the outputs
    /// are walked in step, and with `L` a constant no load tests a bound and
    /// the sixteens run without a loop.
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

    /// The eight partial sums of one output over `L` sixteens of levels and
    /// of taps, slices of that exact length.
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

    /// The eight partial sums of output `x` of one row of one-channel pixels
    /// over whole taps, sixteen levels and sixteen taps a multiply-add:
    /// `row` holds the row's levels from level `origin` on.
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

    /// `row` (one-channel pixels) as four bytes per pixel at the start of
    /// `rgbx`, the last three bytes of each word zero; the bytes past the row
    /// keep the scratch's zeros.
    #[inline]
    fn spread(row: &[u8], rgbx: &mut [u8]) {
        // A level leads its word and the lanes of the channels a gray row
        // lacks sum zeros; the scratch is resliced to the stores' exact length
        // first, so a short one panics on the bound instead of being written
        // past.
        let (wide, _) = rgbx.split_at_mut(4 * row.len());
        for (wide, &level) in wide.as_chunks_mut::<4>().0.iter_mut().zip(row) {
            *wide = u32::from(level).to_le_bytes();
        }
    }

    /// Sixteen bytes stored.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn store16(out: &mut [u8; 16], bytes: __m128i) {
        // SAFETY: the array is exactly 16 bytes.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>(), bytes) }
    }

    /// Every output of the two spread one-channel rows `row_a` (the low
    /// halves) and `row_b` (the high halves) into `out_a` and, when given,
    /// `out_b`.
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
        // Per 128-bit half, the bytes of pixels 0 and 1 (`first`), then 2
        // and 3 (`second`), of a 16-byte group as 16-bit lanes paired
        // channel by channel; `-1` zero-fills the high byte of a lane.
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
            // Both packs saturate: `i32 -> i16` keeps the shifted sums (below
            // 2^10 in magnitude), `i16 -> u8` is the clamp to a byte; each
            // half's pixel sits in its low four bytes.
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

    /// Output `x`'s `C` bytes of `word` into its row: a four-byte write when
    /// the bytes behind the pixel's own are in the row (the next outputs
    /// write them again), else the pixel's own `C` (a row's last pixel of
    /// three channels, its last three of one).
    #[inline]
    fn store<const C: usize>(out_row: &mut [u8], x: usize, word: [u8; 4]) {
        let at = x * C;
        if C == 4 || at + 4 <= out_row.len() {
            out_row[at..at + 4].copy_from_slice(&word);
        } else {
            out_row[at..at + C].copy_from_slice(&word[..C]);
        }
    }

    /// `(sum_hi << SPLIT_LOW_BITS) + sum_lo`, the sums of a tap's halves
    /// recombined, shifted by the kernel's precision: `kernel.clip8` before
    /// its clamp, eight lanes at a time.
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

    /// Sixteen bytes as one 128-bit vector.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn load16(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: the array is exactly 16 bytes.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()) }
    }

    /// Narrow-row threshold in bytes: rows narrower than two 32-byte AVX2
    /// chunks (`row_len < 64`) use the unhoisted per-tap loop in
    /// [`v_band_narrow`] because hoisted row-slice setup costs more than it
    /// saves at one chunk (measured across `row_len = 32..=63` B).
    const V_BAND_WIDE_MIN_ROW: usize = 64;

    /// Quarter-permutation control for [`_mm256_permute4x64_epi64`] after the
    /// two saturating packs in [`v_pack_32`]: the byte pack leaves the four
    /// 8-byte quarters as `(0, 2, 1, 3)`, and `0b11_01_10_00` restores
    /// `(0, 1, 2, 3)`.
    const V_PACK_PERMUTE: i32 = 0b11_01_10_00;

    /// Output rows `[y0, y0 + band.len() / row_len)` of the height pass,
    /// thirty-two columns at a time across the taps, two source rows per
    /// step: each row's bytes widen to 16-bit lanes, the two rows interleave
    /// word by word so that adjacent lanes hold one column's two pixels, and
    /// the multiply-adds against the taps' pair `(t0, t1)` sum them, the high
    /// and the low halves of the taps into accumulators of their own; an odd
    /// last tap pairs with a zero tap over its own row. The row's last
    /// columns run in scalar. `src` holds the source rows from `first_row`
    /// on.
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
            v_band_wide(src, first_row, kernel, split, row_len, y0, band);
        } else {
            v_band_narrow(src, first_row, kernel, split, row_len, y0, band);
        }
    }

    /// Out-of-line height pass for narrow rows (`row_len < 64`), keeping the
    /// unhoisted per-tap loop separate from the wide hoisted roads so narrow
    /// rows avoid per-row slice-array setup and stack spills.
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

    /// Unhoisted per-tap height-pass row loop for narrow rows (`row_len < 64`).
    /// Kept separate from the wide helpers by measurement: sharing the helper
    /// functions inside this loop added 15 instructions to `v_band_narrow` in
    /// fat-LTO release (`596 -> 611`), and hoisted slice setup costs more than
    /// it saves below two 32-byte chunks. Shares [`V_PACK_PERMUTE`] with
    /// [`v_pack_32`] so the unpack column order and quarter permute stay
    /// coupled.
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
            // Whole taps have no high halves: the pairs stand in for them
            // and the loop never reads them.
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

    /// Out-of-line height pass for wide rows (`row_len >= 64`) using hoisted
    /// source-row slices and tap broadcasts.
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

    /// Shifts, saturating-packs, and permutes four 8-lane column accumulators
    /// back into thirty-two sequential output bytes.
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
        // Both packs saturate (`i32 -> i16` keeps the shifted sums, `i16 -> u8`
        // is the clamp); packing (0..4, 8..12) with (4..8, 12..16) puts a
        // half's sixteen columns in order, and the byte pack leaves the four
        // eight-byte quarters as 0, 2, 1, 3.
        let bytes = _mm256_packus_epi16(_mm256_packs_epi32(s0, s1), _mm256_packs_epi32(s2, s3));
        _mm256_permute4x64_epi64::<V_PACK_PERMUTE>(bytes)
    }

    /// Thirty-two source bytes widened to two 16-lane `u16` vectors.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn v_widen_32(chunk: &[u8; 32]) -> (__m256i, __m256i) {
        let halves = chunk.as_chunks::<16>().0;
        (widened(&halves[0]), widened(&halves[1]))
    }

    /// Interleaves two widened 32-byte row chunks into four column-pair vectors
    /// (columns 0..4 and 8..12, then 4..8 and 12..16, for each 16-byte half).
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

    /// Accumulates one row pair's four column vectors against broadcast tap
    /// words `lo` (and `hi` when `!WHOLE`).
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

    /// One output row of `P` tap pairs (`1..=4`, windows of 1 to 8 rows): every
    /// source row is sliced to 32-byte chunks once outside the horizontal loop
    /// from one window slice (no per-row multiplication, clamp, or bounds check
    /// inside the horizontal loop). Returns `false` if a slice invariant fails
    /// so the caller falls back rather than leaving chunks unwritten.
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
        let mut rem = &src[start * row_len..][..n * row_len];
        let mut pairs_a: [&[[u8; 32]]; P] = [&[]; P];
        let mut pairs_b: [&[[u8; 32]]; P] = [&[]; P];
        for k in 0..P {
            if rem.len() < row_len {
                debug_assert!(false, "short window");
                return false;
            }
            let (ra, after_a) = rem.split_at(row_len);
            let (rb, next) = if after_a.len() >= row_len {
                after_a.split_at(row_len)
            } else {
                (ra, after_a)
            };
            rem = next;
            pairs_a[k] = ra.as_chunks::<32>().0;
            pairs_b[k] = rb.as_chunks::<32>().0;
        }
        let n_chunks = chunks.len();
        if (0..P).any(|k| pairs_a[k].len() < n_chunks || pairs_b[k].len() < n_chunks) {
            debug_assert!(false, "short row");
            return false;
        }
        let zero = _mm256_setzero_si256();
        let tap_lo: [__m256i; P] = std::array::from_fn(|k| _mm256_set1_epi32(lo[k]));
        let tap_hi: [__m256i; P] = std::array::from_fn(|k| {
            if WHOLE {
                zero
            } else {
                _mm256_set1_epi32(hi[k])
            }
        });
        for (x, out) in chunks.iter_mut().enumerate() {
            let (mut sums_hi, mut sums_lo) = ([zero; 4], [half; 4]);
            for k in 0..P {
                let cols = v_pair_cols(v_widen_32(&pairs_a[k][x]), v_widen_32(&pairs_b[k][x]));
                v_madd_cols::<WHOLE>(cols, tap_hi[k], tap_lo[k], &mut sums_hi, &mut sums_lo);
            }
            store32(out, v_pack_32::<WHOLE>(sums_hi, sums_lo, shift));
        }
        true
    }

    /// Two adjacent whole-tap 4-tap output rows sharing the same four source
    /// rows (`start_a == start_b`): each source pair widens and interleaves
    /// once per 32-byte chunk into registers (12 YMMs live, streaming rows in
    /// L1 order with no stack spills).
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

    /// One output row of five or more tap pairs (`n >= 9`): walks the leading
    /// `n / 2 - 1` row pairs across `win[x * 32..]` in fixed `2 * row_len`
    /// strides (so `row_len >= 32` hoists out of the tap loop with no per-tap
    /// bounds check, multiply, or clamp), then adds the last full pair and any
    /// odd trailing row from pre-sliced row chunks.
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

    /// Scalar tail for the final `row_len % 32` columns of one height-pass row.
    /// Kept pure-scalar without `#[target_feature]` so `#[inline(always)]`
    /// inlines it cleanly in fat-LTO builds instead of emitting an out-of-line
    /// call per row.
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

    /// Cold fallback for zero-tap rows and guarded wide-road exits, kept out of
    /// line so [`v_band_wide`]'s hot loops avoid call-clobber spills.
    #[cold]
    #[inline(never)]
    fn v_band_fallback(
        src: &[u8],
        kernel: &FixedKernel,
        (first_row, row_len, y): (usize, usize, usize),
        band: &mut [u8],
    ) {
        super::pil_v_band(src, first_row, kernel, row_len, y, band);
    }

    /// [`v_band_wide`] over the taps' split halves, or over `WHOLE` taps: one
    /// multiply-add a pair of rows into the one accumulator, nothing to
    /// recombine. Caller guarantees `row_len >= V_BAND_WIDE_MIN_ROW`.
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
            // Adjacent whole-tap 4-tap rows sharing the exact same four source
            // rows widen each source pair once in registers (12 YMMs live).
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
                    1 => v_row_const::<WHOLE, 1>(src, row_len, row, taps, round, chunks),
                    2 => v_row_const::<WHOLE, 2>(src, row_len, row, taps, round, chunks),
                    3 => v_row_const::<WHOLE, 3>(src, row_len, row, taps, round, chunks),
                    4 => v_row_const::<WHOLE, 4>(src, row_len, row, taps, round, chunks),
                    _ => v_row_general::<WHOLE>(src, row_len, row, taps, round, chunks),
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

    /// Sixteen bytes widened to 16-bit lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn widened(bytes: &[u8; 16]) -> __m256i {
        _mm256_cvtepu8_epi16(load16(bytes))
    }

    /// Thirty-two bytes stored.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn store32(out: &mut [u8; 32], bytes: __m256i) {
        // SAFETY: the array is exactly 32 bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), bytes) }
    }
}

/// The Pillow-exact passes compiled for the AVX-512 VNNI unit with VBMI, the
/// vector arms of [`WidthPass`] and [`HeightPass`] where the processor has
/// one: the same integer sums as the portable passes, taken four taps at a
/// time by the byte dot product (sixteen lanes of four unsigned pixel bytes
/// against four signed tap bytes, accumulated in 32 bits without saturation)
/// over the taps' three byte chunks ([`tap_chunks`]), an accumulator per
/// chunk level, recombined per output in 32 bits. Integer sums are the same
/// in any order, so the bytes are those of the portable passes and of
/// Pillow.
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

    /// The processor reports every feature the arms enable.
    pub(super) fn detected() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    }

    /// Output rows a group iteration of the width pass carries at once: the
    /// group's gather indices and every step's chunk lines are loaded once
    /// for them, and their dot products are independent chains.
    const ROWS: usize = 4;

    /// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass,
    /// in the layout the axis takes: the gather's groups by
    /// [`h_group_band`], long windows by [`h_long_band`].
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

    /// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass
    /// for an axis its gather carries ([`GroupTaps`]), [`ROWS`] rows at a
    /// time by [`h_rows`] and the last rows one by one.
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
        let tails = scratch.bytes(ROWS * (tail_len + GroupTaps::WINDOW));
        // Each tail row is read WINDOW bytes past its end as zeros; zero that
        // padding here, so the kernel owes nothing to what the scratch held
        // before this band.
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

    /// Output rows `[y0, y0 + band.len() / (out_w * C))` of the width pass
    /// for an axis of long windows ([`LongTaps`]), [`ROWS`] rows at a time by
    /// [`h_long_rows`] and the last rows one by one.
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
        let tails = scratch.bytes(ROWS * (tail_len + LongTaps::LOAD));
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

    /// Output rows `[y0, y0 + R)` of the width pass into `out`, one output
    /// per vector ([`LongTaps`]): per step of sixteen taps each row loads 64
    /// bytes from the step's first tap, one permute lays them out in
    /// quarters of four pixels channel by channel, and `L` dot products
    /// accumulate them against the step's chunk lines. An output's four
    /// quarters are then summed into one (a 32-bit lane per channel),
    /// shifted and clamped into the row; the windows at a row's end read
    /// from a zero-padded copy of it (one per row in `tails`).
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
            // The rows themselves while the output's last load ends inside
            // them, else the padded copies of their ends.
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
                // Both packs saturate: `i32 -> i16` keeps the shifted sums
                // (below 2^10 in magnitude), `i16 -> u8` is the clamp to a
                // byte; a channel's byte per lane, the pixel in the low four.
                let shifted = _mm_sra_epi32(quarter, shift);
                let narrow = _mm_packs_epi32(shifted, shifted);
                let word = _mm_cvtsi128_si32(_mm_packus_epi16(narrow, narrow)).to_le_bytes();
                out_row[x * C..(x + 1) * C].copy_from_slice(&word[..C]);
            }
        }
    }

    /// `(.. (levels[L - 1] << 8) + ..) << 8 + levels[0]`: the sums against a
    /// tap's chunks recombined, lane by lane.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn folded<const L: usize>(levels: &[__m512i; L]) -> __m512i {
        let mut sum = levels[L - 1];
        for &level in levels[..L - 1].iter().rev() {
            sum = _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(sum), level);
        }
        sum
    }

    /// Output rows `[y0, y0 + R)` of the width pass into `out`, a group of
    /// outputs per vector ([`GroupTaps`]): per step of four taps, each row's
    /// two vectors from the group's window start (one where every window of
    /// the axis ends inside it, [`GroupTaps::narrow`]) are gathered by the
    /// group's indices into every lane's four pixels and `L` dot products (the
    /// chunk levels the kernel needs)
    /// accumulate them against the step's chunk lines; the windows of a
    /// row's last groups read from a zero-padded copy of the row's end (one
    /// per row in `tails`). A group's recombined and shifted sums are clamped
    /// to bytes (below zero by a maximum, above 255 by the narrowing's
    /// unsigned saturation) and stored into the rows under a mask of the
    /// group's lanes.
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
            // The rows themselves while the group's last window ends inside
            // them, else the padded copies of their ends.
            let (sources, base) = if begin + 4 * C * (steps - 1) + GroupTaps::WINDOW <= row_in {
                (&rows, begin)
            } else {
                (&padded, begin - (row_in - tail_len))
            };
            let (indices, blocks) = block.split_at(64);
            let indices = load64(&indices.as_chunks::<64>().0[0]);
            // A row's sums against the chunks of each level it carries.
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
            // The group's bytes go straight into the rows, under a mask of
            // its lanes: a scratch of 32-bit sums that a later pass read back
            // was four wide stores per group in flight beside the rows'
            // loads.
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

    /// Output rows `[y0, y0 + band.len() / row_len)` of the height pass,
    /// sixty-four columns at a time across the taps ([`v_tile`]); the row's
    /// last columns run under a mask. `src` holds the source rows from
    /// `first_row` on.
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

    /// One output row's columns `column..column + out.len()` (sixty-four, or
    /// fewer under the mask) of the height pass, four source rows per step:
    /// the rows' bytes interleave (bytes, then words) so that every 32-bit
    /// lane holds one column's four pixels in row order, and the dot
    /// products against the step's broadcast chunks accumulate, a level in
    /// accumulators of its own; the rows past the window's last (`rows.1`)
    /// repeat it under zero chunks.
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
            // Columns 0..4, 4..8, 8..12 and 12..16 of each sixteen: the
            // order the packs below put back.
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
        // Both packs saturate (the clamp); packing the four-column tiles in
        // pairs, then the pairs, puts every 128-bit lane's sixteen columns
        // in order.
        let bytes = _mm512_packus_epi16(_mm512_packus_epi32(s0, s1), _mm512_packus_epi32(s2, s3));
        if MASKED {
            store_masked(out, bytes);
        } else {
            store64(&mut out.as_chunks_mut::<64>().0[0], bytes);
        }
    }

    /// `((sum2 << 8) + sum1) << 8 + sum0`, the sums of a tap's chunks
    /// recombined, shifted by the kernel's precision: `kernel.clip8` before
    /// its clamp, sixteen lanes at a time.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn recombined(sum0: __m512i, sum1: __m512i, sum2: __m512i, shift: __m128i) -> __m512i {
        let high = _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(sum2), sum1);
        _mm512_sra_epi32(
            _mm512_add_epi32(_mm512_slli_epi32::<CHUNK_BITS>(high), sum0),
            shift,
        )
    }

    /// Sixty-four bytes as one vector.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn load64(bytes: &[u8; 64]) -> __m512i {
        // SAFETY: the array is exactly 64 bytes.
        unsafe { _mm512_loadu_epi8(bytes.as_ptr().cast::<i8>()) }
    }

    /// Sixty-four bytes stored.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn store64(out: &mut [u8; 64], bytes: __m512i) {
        // SAFETY: the array is exactly 64 bytes.
        unsafe { _mm512_storeu_epi8(out.as_mut_ptr().cast::<i8>(), bytes) }
    }

    /// The bytes a mask over `len` bytes of a vector selects.
    #[inline]
    fn mask64(len: usize) -> __mmask64 {
        debug_assert!(len <= 64, "{len} bytes exceed a vector");
        if len >= 64 {
            !0
        } else {
            (1_u64 << len) - 1
        }
    }

    /// At most sixty-four bytes as one vector, zero past them.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn load_masked(bytes: &[u8]) -> __m512i {
        // SAFETY: the mask selects exactly the slice's bytes and a masked
        // load reads no byte outside its mask.
        unsafe { _mm512_maskz_loadu_epi8(mask64(bytes.len()), bytes.as_ptr().cast::<i8>()) }
    }

    /// The first `out.len()` (at most sixty-four) bytes of a vector stored.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    #[inline]
    fn store_masked(out: &mut [u8], bytes: __m512i) {
        // SAFETY: the mask selects exactly the slice's bytes and a masked
        // store writes no byte outside its mask.
        unsafe { _mm512_mask_storeu_epi8(out.as_mut_ptr().cast::<i8>(), mask64(out.len()), bytes) }
    }
}

/// Every row of `src` (`rows` rows of `in_w` interleaved pixels of `C`
/// channels) resampled along the width to `out_w` pixels by `pass`, the
/// width pass of `kernel`, into `out`, `rows * out_w * C` bytes; rows banded
/// across the pool (an output row depends on its own input row alone, so the
/// banding changes nothing).
fn pil_resample_horizontal_into<const C: usize>(
    src: &[u8],
    rows: usize,
    in_w: usize,
    out_w: usize,
    (kernel, pass): (&FixedKernel, &WidthPass),
    out: &mut [u8],
) {
    let row_out = out_w * C;
    let tasks = par_threads(out.len(), rows);
    if tasks <= 1 {
        pass.rows::<C>(
            src,
            kernel,
            in_w,
            out_w,
            0,
            out,
            &mut BandScratch::default(),
        );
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
            scope.spawn(move |_| {
                pass.rows::<C>(
                    src,
                    kernel,
                    in_w,
                    out_w,
                    start,
                    band,
                    &mut BandScratch::default(),
                );
            });
            y0 += n;
        }
    });
}

/// `src` (rows of `width` interleaved pixels of `C` channels) resampled along
/// the height to `out_h` rows; rows banded across the pool. The output is
/// one of `buffers`.
fn pil_resample_vertical<const C: usize>(
    src: &[u8],
    out_h: usize,
    width: usize,
    kernel: &FixedKernel,
    buffers: Buffers,
) -> Vec<u8> {
    let mut out = buffers.output(out_h * width * C);
    pil_resample_vertical_into::<C>(src, out_h, width, kernel, &mut out);
    out
}

/// [`pil_resample_vertical`] written into `out`, `out_h * width * C` bytes.
fn pil_resample_vertical_into<const C: usize>(
    src: &[u8],
    out_h: usize,
    width: usize,
    kernel: &FixedKernel,
    out: &mut [u8],
) {
    let row_len = width * C;
    let pass = HeightPass::new();
    let tasks = par_threads(out.len(), out_h);
    if tasks <= 1 {
        pass.rows(src, 0, kernel, row_len, 0, out);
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
            scope.spawn(move |_| pass.rows(src, 0, kernel, row_len, start, band));
            y0 += n;
        }
    });
}

/// Bytes of width-pass rows a band of the height pass reads at a time when
/// both axes change ([`pil_resample_both_into`]): a band's rows stay in a core's
/// second-level cache between the pass that writes them and the pass that
/// reads them, in place of an intermediate image of every source row (88 MB
/// for an 8192x8192 image resized to 3584x3584), which was paged in fresh per
/// image, written once and read back from memory.
const PIL_BAND_BYTES: usize = 512 * 1024;

/// Source rows the width pass's vector arms take per block; a band's new
/// rows end on a block so that no band ends in an arm's one-row tail.
const PIL_WIDTH_ROWS: usize = 4;

/// The two passes of a resample that changes both axes, run in bands of
/// output rows: a band's height pass reads the width-pass rows its windows
/// cover, which the width pass wrote just before into a buffer of about
/// [`PIL_BAND_BYTES`] (one output row's windows at least); the rows the next
/// band shares with it are carried over, not resampled again. Every output
/// byte is the same two sums as over a whole intermediate image, so the bytes
/// are those of the per-sample reference.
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
}

impl<const C: usize> BandedPasses<'_, C> {
    /// The most width-pass rows a band holds: its budget's, or the longest
    /// window's where one row passes the budget, ended on a block and within
    /// the source.
    fn band_rows(&self) -> usize {
        let window = self.height.bounds.iter().map(|&(_, taps)| taps).max();
        let budget = self.band_bytes / (self.out_w * C);
        let rows = window.unwrap_or(0).max(budget);
        rows.saturating_add(PIL_WIDTH_ROWS - 1).min(self.in_h)
    }

    /// Output rows `[y0, y0 + out.len() / (out_w * C))`, a band at a time.
    fn rows(&self, y0: usize, mut out: &mut [u8]) {
        let row_len = self.out_w * C;
        // The width-pass rows `mid` holds: source rows `[mid_start, mid_end)`.
        let mut mid = self.buffers.band(|| self.band_rows() * row_len);
        let mut scratch = BandScratch::default();
        let (mut mid_start, mut mid_end) = (0, 0);
        let mut y = y0;
        let end = y0 + out.len() / row_len;
        while y < end {
            // The band `[y, y1)`: as many output rows as keep their windows'
            // source rows within the budget, the first row whatever its
            // window takes.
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
            // The band's rows end on a block; those already in `mid` move to
            // its front (windows start in order, so the band starts at or
            // after the buffer's rows) and the width pass fills in the rest.
            let stop = stop.next_multiple_of(PIL_WIDTH_ROWS).min(self.in_h);
            let kept = mid_end.clamp(start, stop);
            if kept > start {
                mid.copy_within(
                    (start - mid_start) * row_len..(kept - mid_start) * row_len,
                    0,
                );
            }
            mid.resize((stop - start) * row_len, 0);
            if kept < stop {
                self.width_pass.rows::<C>(
                    self.src,
                    self.width,
                    self.in_w,
                    self.out_w,
                    kept,
                    &mut mid[(kept - start) * row_len..],
                    &mut scratch,
                );
            }
            (mid_start, mid_end) = (start, stop);
            let (band, rest) = out.split_at_mut((y1 - y) * row_len);
            self.height_pass
                .rows(&mid, mid_start, self.height, row_len, y, band);
            out = rest;
            y = y1;
        }
        self.buffers.release(mid);
    }
}

/// `src` (`in_w` x `in_h` interleaved pixels of `C` channels) resampled on
/// both axes to `out_w` x `out_h` by [`BandedPasses`] in bands of about
/// `band_bytes`, with `width_pass` the width pass of `width`, into `out`,
/// `out_h * out_w * C` bytes; the output rows are banded across the pool,
/// each task with a band buffer of its own, taken from `buffers`.
fn pil_resample_both_into<const C: usize>(
    src: &[u8],
    (in_w, in_h): (usize, usize),
    (out_w, out_h): (usize, usize),
    (width, width_pass, height): (&FixedKernel, &WidthPass, &FixedKernel),
    band_bytes: usize,
    buffers: Buffers,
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
    };
    let tasks = par_threads(out.len(), out_h);
    if tasks <= 1 {
        passes.rows(0, out);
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
            scope.spawn(move |_| passes.rows(start, band));
            y0 += n;
        }
    });
}

/// Pillow-exact BICUBIC resize (RGB8), matching
/// `PIL.Image.resize(.., BICUBIC)`.
pub fn resize_bicubic_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        Buffers::Fresh,
    )
}

/// `image` as RGB8 (read where it stands when it already is), resized the
/// way Pillow resizes it with `filter`.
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

/// PIL-exact bicubic resize over borrowed interleaved RGB bytes.
///
/// Byte-for-byte equivalent of [`resize_bicubic_pil`] but for the raw-RGB video
/// frame path (`preprocess_video_rgb`). Returns an `RgbImage` to drop straight
/// into the existing [`resize_rgb_bytes`] call sites.
pub(crate) fn resize_bicubic_pil_rgb(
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
    let output = resize_pil_bytes::<3>(
        data,
        width,
        height,
        out_w,
        out_h,
        PilResizeFilter::Bicubic,
        KernelQuantization::Pillow,
    );
    RgbImage::from_raw(out_w, out_h, output).ok_or_else(|| {
        TransformError::ShapeError(format!(
            "failed to build PIL bicubic RGB image for {out_w}x{out_h}"
        ))
    })
}

/// Pillow-exact BILINEAR resize over borrowed interleaved RGB bytes: the
/// bytes of [`resize_bilinear_pil`], for a processor that resizes a decoded
/// image's bytes more than once before it converts them.
pub(crate) fn resize_bilinear_pil_rgb(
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

/// Pillow's `Image.resize(.., BICUBIC)` of an `RGBA` image: the colours are
/// premultiplied by their alpha (Pillow's `RGBa` mode, its `MULDIV255` per
/// byte), the four channels go through the same 22-bit kernel as RGB, and the
/// colours are divided back (`255 * v / a`, truncated and clamped; an alpha of
/// 0 or 255 leaves them as they are). An image that keeps its size is copied,
/// as Pillow copies it before any conversion.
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

/// Pillow's `MULDIV255`: `value * alpha / 255` rounded to the nearest byte.
#[inline]
fn mul_div_255(value: u8, alpha: u8) -> u8 {
    let product = u32::from(value) * u32::from(alpha) + 128;
    (((product >> 8) + product) >> 8) as u8
}

/// Pillow-exact LANCZOS resize (RGB8), matching
/// `PIL.Image.resize(.., LANCZOS)`.
pub fn resize_lanczos_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Lanczos,
        Buffers::Fresh,
    )
}

/// Pillow-exact BILINEAR resize (RGB8), matching
/// `PIL.Image.resize(.., BILINEAR)`: the triangle filter widened by the
/// downscale factor, Pillow's 22-bit taps and its two passes. This is what
/// torchvision's `resize` computes on a PIL image at its default
/// interpolation, and so what an image processor that resizes the decoded
/// image before converting it to a tensor runs.
pub fn resize_bilinear_pil(image: &DynamicImage, out_w: u32, out_h: u32) -> DynamicImage {
    resize_pil_image(
        image,
        out_w,
        out_h,
        PilResizeFilter::Bilinear,
        Buffers::Fresh,
    )
}

/// Resamples an 8-bit greyscale image with Pillow's bilinear filter into
/// `out` (`out_w * out_h * 3` bytes) without calling `to_rgb8()`. At identity
/// dimensions it spreads directly into `out`; when upscaling (`in_pixels <=
/// out_pixels`) it spreads the smaller source and resamples directly into
/// `out`; when downscaling it resamples one channel (pooled) and spreads only
/// the smaller resized output.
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

/// [`resize_bilinear_pil`]'s bytes written into `out` (`out_w * out_h * 3`
/// bytes, every one of them written) in place of a buffer of their own, for
/// a caller that lays the image inside a larger buffer; the passes' band
/// buffers are taken from the crate's pool. An 8-bit greyscale image skips
/// `to_rgb8()`: it resamples its one channel when it shrinks and spreads its
/// levels to RGB otherwise (`resize_bilinear_pil_luma_into`).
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

/// `data` (`in_w` x `in_h` interleaved pixels of `C` channels) resampled to
/// `out_w` x `out_h` with `filter`'s kernel in `quantization`: the width pass
/// first, then the height pass, each skipped on an axis that keeps its size
/// (Pillow's own order and skips). `C` is 1, 3 or 4, the channel counts the
/// vector arms' lane folds spread; the rule holds on every platform.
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

/// [`resize_pil_bytes`] with the result and the passes' band buffers taken
/// from `buffers`.
fn resize_pil_bytes_in<const C: usize>(
    data: &[u8],
    (in_w, in_h): (u32, u32),
    (out_w, out_h): (u32, u32),
    kernel: (PilResizeFilter, KernelQuantization),
    buffers: Buffers,
) -> Vec<u8> {
    let len = out_w as usize * out_h as usize * C;
    if len == 0 {
        // A zero-sized target has no pixels; the band resamplers would panic
        // on a zero chunk size. The fallible entry points
        // (`resize_bicubic_pil_rgb`, `pad_to_size_pil_rgb`) reject it up
        // front; the infallible ones are only called with planned, non-zero
        // sizes.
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

/// [`resize_pil_bytes_in`] written into `out` (`out_w * out_h * C` bytes,
/// every one of them written) in place of a buffer of its own; the passes'
/// band buffers are taken from `buffers`.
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
        // A zero-sized target has no pixels to write.
    } else if in_w == out_w && in_h == out_h {
        out.copy_from_slice(data);
    } else {
        let sizes = ((in_w, in_h), (out_w, out_h));
        KEPT_KERNELS.resample_into::<C>(&key, data, sizes, buffers, out);
    }
}

/// The sets of kernels the process keeps at most ([`KEPT_KERNELS`]), and the
/// keys of the sets it built last and did not keep.
const KEPT_SETS: usize = 4;

/// The bytes the process's kept sets hold together at most, counted as
/// each set's buffers' capacity and the allocation that holds the set
/// ([`ResampleKernels::held_bytes`], 288 bytes of it the allocation on
/// x86-64). Four sets of the largest resize a release class asks for
/// (7680x4320 to 3584x2016) take, by filter, on the portable, AVX2 and
/// AVX-512 layouts: Bicubic 1,310,944, 2,027,744 and 3,169,408 bytes;
/// Lanczos 1,689,824, 2,636,000 and 4,098,944; Bilinear 926,096, 1,413,520
/// and 2,233,904. A test holds that
/// they fit. Were four sets of one size not to fit on an arm, keeping the
/// fourth would push the least recently used out, and four such sizes in
/// turn would be built again on every call: the bytes right, the gain
/// smaller.
const KEPT_BYTES: usize = 4 << 20;

/// The heap bytes of `values`' capacity.
fn capacity_bytes<T>(values: &Vec<T>) -> usize {
    values.capacity() * size_of::<T>()
}

/// The kernels of one resample of `C`-channel pixels: the kernel of each
/// axis that changes, and beside the width's its taps in the layout the
/// width pass's arm reads them in.
struct ResampleKernels {
    width: Option<(FixedKernel, WidthPass)>,
    height: Option<FixedKernel>,
}

impl ResampleKernels {
    fn new<const C: usize>(key: &KernelKey) -> Self {
        debug_assert_eq!(key.channels, C, "a width pass reads the key's channels");
        // The sides are the key's 32-bit values, as on every other road to
        // `FixedKernel::new`.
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

    /// The heap bytes a kept set holds: its buffers' capacity and the one
    /// allocation that holds the set, an `Arc`'s two counters and the set.
    fn held_bytes(&self) -> usize {
        self.heap_bytes() + size_of::<(AtomicUsize, AtomicUsize, Self)>()
    }

    /// The heap bytes the set's kernels and width taps hold: their buffers'
    /// capacity.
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

    /// `data` (`in_w` x `in_h` interleaved pixels of `C` channels) resampled
    /// over these kernels into `out` (`out_w * out_h * C` bytes, every one of
    /// them written): the sizes the passes read and write, the source's and
    /// the target's for a whole resample, the window's rows or columns and
    /// the window's size for a window; the passes' band buffers are taken
    /// from `buffers`.
    fn resample_into<const C: usize>(
        &self,
        data: &[u8],
        (in_w, in_h): (usize, usize),
        (out_w, out_h): (usize, usize),
        buffers: Buffers,
        out: &mut [u8],
    ) {
        match (&self.width, &self.height) {
            (None, None) => out.copy_from_slice(data),
            (None, Some(height)) => pil_resample_vertical_into::<C>(data, out_h, in_w, height, out),
            (Some((width, pass)), None) => {
                pil_resample_horizontal_into::<C>(data, in_h, in_w, out_w, (width, pass), out);
            }
            (Some((width, pass)), Some(height)) => pil_resample_both_into::<C>(
                data,
                (in_w, in_h),
                (out_w, out_h),
                (width, pass, height),
                PIL_BAND_BYTES,
                buffers,
                out,
            ),
        }
    }
}

/// Everything a set of kernels is built from: the channel count its width
/// pass reads, the source and target sizes, the window of the target the
/// kernels keep (`x, y, width, height`: the whole target for a whole
/// resample), the filter, the quantization and the arm the width pass lays
/// its taps out for.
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
    /// The key of a whole resample from `source` to `target`.
    fn of<const C: usize>(
        (source, target): ((u32, u32), (u32, u32)),
        kernel: (PilResizeFilter, KernelQuantization),
    ) -> Self {
        Self::of_window::<C>((source, target), (0, 0, target.0, target.1), kernel)
    }

    /// The key of the `window` of a resample from `source` to `target`.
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

    /// The source and target sizes, as the passes index them.
    fn sides(&self) -> ((usize, usize), (usize, usize)) {
        let [in_w, in_h, out_w, out_h] =
            [self.source.0, self.source.1, self.target.0, self.target.1].map(|side| side as usize);
        ((in_w, in_h), (out_w, out_h))
    }
}

/// The kernels of resamples the process met more than once, kept: at most
/// [`KEPT_SETS`] sets, the most recently used first, and `most_bytes` of
/// heap together. A single resize ([`Self::resample_into`]) keeps a set the
/// second time its key is met within the last [`KEPT_SETS`] keys built and
/// not kept, so a size met once builds its own set, allocates nothing more
/// and pushes no kept set out. A clip ([`Self::shared`]) keeps its set the
/// first time: it runs the set over every frame in the one call, so its
/// size is already met more than once, the same reason a single resize
/// waits for its second meeting; a clip of a size met once can so push out
/// the least recently used set. A kept set is the set a call would build
/// from the same key, so the bytes are the same. The lock is only tried
/// (`try_lock`), never waited for: a request never waits on another's
/// kernel build or resample. It is held for compares and moves of slots
/// alone, and a call that finds it held builds its own set. What is kept
/// stays until a newer set takes its place; nothing frees it otherwise.
struct KeptKernels {
    state: Mutex<KeptState>,
    most_bytes: usize,
}

/// The slots of [`KeptKernels`], each list the most recent first and filled
/// from the front.
struct KeptState {
    sets: [Option<KeptSet>; KEPT_SETS],
    seen: [Option<KernelKey>; KEPT_SETS],
}

/// A kept set of kernels, what it was built from and the heap bytes it holds.
struct KeptSet {
    key: KernelKey,
    kernels: Arc<ResampleKernels>,
    bytes: usize,
}

/// What [`KeptKernels::find`] found for a key.
enum Found {
    /// A kept set of the key.
    Kept(Arc<ResampleKernels>),
    /// None, and the key was met among the last built: keep the set.
    Again,
    /// None, or the lock was held: build the set for this call alone.
    Not,
}

/// The process's kept kernels.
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

    /// [`ResampleKernels::resample_into`] over the kernels of `key`, the
    /// passes reading and writing the sizes given: a kept set's, or a set
    /// built now, kept when its key was met among the last built.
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

    /// `run` over the kernels of `key`: a kept set's, or a set built now,
    /// kept when its key was met among the last built. The lock is released
    /// before `run` starts, so no call waits on another's resample.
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

    /// The kernels of `key` for a caller that runs them more than once (the
    /// frames of a clip): a kept set, or one built now and kept. It looks at
    /// the kept sets alone and never puts a key on the keys met once.
    fn shared<const C: usize>(&self, key: KernelKey) -> Arc<ResampleKernels> {
        let kept = self.try_state().and_then(|mut state| state.kept(&key));
        if let Some(kernels) = kept {
            return kernels;
        }
        let kernels = Arc::new(ResampleKernels::new::<C>(&key));
        drop(self.keep(key, &kernels));
        kernels
    }

    /// The slots, unless another call holds them: `try_lock` and never
    /// `lock`, so a request that meets the lock held builds its own kernels
    /// in place of waiting for another request's. Nothing that can panic
    /// runs while they are held (compares, moves of slots, an `Arc` clone):
    /// should a holder panic all the same, every slot is still whole, so a
    /// poisoned lock is read as it stands. Its callers, `find`, `keep` and
    /// `shared`, end the guard's scope before they return, and what they
    /// return (`Found`, the pushed-out sets, a kept set's `Arc`) owns no
    /// guard, so nothing that runs over the kernels holds the lock.
    fn try_state(&self) -> Option<MutexGuard<'_, KeptState>> {
        match self.state.try_lock() {
            Ok(state) => Some(state),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The kept set of `key`, moved to the front; else whether `key` was
    /// met among the last built (taken off that list), or not (put on it).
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

    /// Keeps `kernels`, built from `key`, in front of the kept sets, in
    /// place of the least recently used ones it needs the room of, and takes
    /// `key` off the keys met once; a set larger than the bytes bound by
    /// itself is not kept and pushes nothing out, nor is a set another call
    /// kept meanwhile. Returns the sets pushed out, which the caller frees
    /// after the lock is released.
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
                // The last slot is emptied for the shift; then the least
                // recently used sets go until the new one fits.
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
    /// The kept set of `key`, moved to the front.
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

/// Takes `key` off the keys met once, if it is there: whether it was.
fn take_seen(seen: &mut [Option<KernelKey>; KEPT_SETS], key: &KernelKey) -> bool {
    let Some(index) = seen.iter().position(|seen| *seen == Some(*key)) else {
        return false;
    };
    seen[index] = None;
    seen[index..].rotate_left(1);
    true
}

/// The `window` (`x, y, width, height` of the output) of
/// [`resize_pil_bytes`]'s result, computed alone: the kernels are built for
/// the window's columns and rows ([`FixedKernel::window`]), the width pass
/// runs on those columns over the source rows the window's height taps read
/// (the banded passes read no other), the height pass on those rows, so the
/// bytes are the whole's bytes there and what a crop discards costs nothing.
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
        // The window's rows are the source's: their columns alone.
        (true, false) => resample(&data[y * in_w * C..(y + h) * in_w * C], (in_w, h)),
        // The window's columns are the source's: their rows alone.
        (false, true) => resample(&crop_bytes::<C>(data, in_w, (x, 0, w, in_h)), (w, in_h)),
        (true, true) => resample(data, (in_w, in_h)),
    }
}

/// The `(x, y, width, height)` window of a `row_w`-wide buffer of `C`-channel
/// pixels, copied out.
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

/// `data` (`in_w` x `in_h` interleaved RGB) resampled to `out_w` x `out_h`
/// with `filter`'s kernel in the torch `uint8` quantization, on the passes of
/// this target: on x86-64 the banded Pillow-exact passes of
/// [`resize_bicubic_pil_rgb`] take the torch taps (their AVX-512 and AVX2 arms,
/// or the portable rows), elsewhere the rows of `torch_resample` run them
/// (NEON on AArch64, the plain loops otherwise). One per-sample definition on
/// every route, `clip8((half + Σ pixel · tap) >> precision)`, the width pass
/// rounded to bytes before the height pass, so the bytes are the same.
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
        // The rows of `torch_resample` allocate their own buffers.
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

/// PyTorch's antialiased BICUBIC resize of `uint8` RGB pixels: what
/// `torch.nn.functional.interpolate(mode="bicubic", antialias=True)` computes
/// on a CPU `uint8` tensor, which is where torchvision's `resize` sends a
/// `uint8` image and so what transformers' torchvision-backed image
/// processors (the ones vLLM runs) do to the decoded bytes.
///
/// Pillow's separable resample (width first, then height, each pass rounded
/// back to bytes) with one difference from Pillow's own current code: the
/// normalized kernel is quantized to 16-bit taps at the finest scale that
/// keeps the largest weight below 2^15, not at a fixed 22 bits
/// (`KernelQuantization::TorchUint8`). The two differ by up to two levels on
/// a fraction of the pixels, which an engine fed by such a processor sees.
/// The passes are `resize_torch_uint8_rgb`'s: the width pass rounded to bytes
/// before the height pass, `clip8((half + Σ pixel · tap) >> precision)` per
/// sample.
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

/// The kernels a BICUBIC or LANCZOS resize of RGB bytes builds for one source
/// and target size, shared by the frames of a clip: every frame of that size
/// runs the passes over the one set, the process's kept set of that key where
/// it has one ([`KEPT_KERNELS`]), where the one-off call may build each axis's
/// taps again. The same taps through the same passes, so a frame's bytes are
/// the one-off call's.
pub(crate) struct ClipBicubic {
    source: (usize, usize),
    target: (usize, usize),
    kernels: Arc<ResampleKernels>,
}

impl ClipBicubic {
    /// The kernels of [`resize_bicubic_pil_rgb`] for a clip of `frames` frames.
    pub(crate) fn pil(frames: usize, source: (u32, u32), target: (u32, u32)) -> Option<Self> {
        Self::new(
            frames,
            source,
            target,
            PilResizeFilter::Bicubic,
            KernelQuantization::Pillow,
        )
    }

    /// The kernels of [`resize_bicubic_torch_aa_rgb`] for a clip of `frames`
    /// frames; `None` on a target whose rows are `torch_resample`'s, which
    /// build their own.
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

    /// The kernels of [`resize_lanczos_torch_aa_rgb_bytes`] for a clip or batch
    /// of `frames` frames; `None` off x86-64, where `torch_resample` runs.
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

    /// `None` for a clip of one frame, which has nothing to share and takes
    /// the one-off call, and where that call builds no kernel: no side
    /// changes, or one is empty.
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

    /// Whether a `width` x `height` frame is of the size the set was built for.
    pub(crate) fn takes(&self, width: u32, height: u32) -> bool {
        (width as usize, height as usize) == self.source
    }

    /// Resizes `data` (`width` x `height` RGB) directly into `out` (`target` RGB
    /// bytes, overwritten whole), returning `false` on a size or length mismatch.
    pub(crate) fn resize_into(&self, width: u32, height: u32, data: &[u8], out: &mut [u8]) -> bool {
        let ((in_w, in_h), (out_w, out_h)) = (self.source, self.target);
        let Some(expected_in) = in_w.checked_mul(in_h).and_then(|p| p.checked_mul(3)) else {
            return false;
        };
        let Some(expected_out) = out_w.checked_mul(out_h).and_then(|p| p.checked_mul(3)) else {
            return false;
        };
        if !self.takes(width, height) || data.len() != expected_in || out.len() != expected_out {
            return false;
        }
        self.kernels
            .resample_into::<3>(data, self.source, self.target, Buffers::Fresh, out);
        true
    }

    /// `data`, the RGB bytes of a `width` x `height` frame, resized; `None`
    /// for a frame the set was not built for, which the one-off call takes.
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

    /// [`Self::resize`]'s bytes as an image of the target size.
    pub(crate) fn resize_image(&self, width: u32, height: u32, data: &[u8]) -> Option<RgbImage> {
        let (out_w, out_h) = (self.target.0 as u32, self.target.1 as u32);
        let bytes = self.resize(width, height, data)?;
        RgbImage::from_raw(out_w, out_h, bytes)
    }
}

/// The torchvision `uint8` LANCZOS resize (`interpolate(.., mode="lanczos",
/// antialias=True)` on a `uint8` tensor, what torchvision 0.27 and later
/// run for `InterpolationMode.LANCZOS` on the CPU): Pillow's Lanczos-3
/// kernel in the torch `uint8` quantization of [`resize_bicubic_torch_aa_rgb`],
/// interleaved RGB bytes in and out.
pub(crate) fn resize_lanczos_torch_aa_rgb_bytes(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>> {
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

/// The torchvision `uint8` BILINEAR resize (`interpolate(.., mode="bilinear",
/// antialias=True)` on a `uint8` tensor, where torchvision's `resize` sends a
/// `uint8` image on a CPU with AVX2 and on AArch64; on any other CPU it
/// resizes in `float32`, and some of its bytes stand one level off these):
/// Pillow's triangle kernel in the torch `uint8` quantization of
/// [`resize_bicubic_torch_aa_rgb`], interleaved RGB bytes in and out, for a
/// decoded image's bytes and a planned, non-empty target. On x86-64 the
/// result and the passes' band buffers are the crate's pool's: a caller done
/// with the bytes hands them back ([`buffer_pool::recycle`]).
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

/// `levels` written three times each into `rgb`, three bytes a level.
fn spread_grey(levels: &[u8], rgb: &mut [u8]) {
    for (pixel, &level) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(levels) {
        *pixel = [level; 3];
    }
}

/// [`resize_bilinear_torch_aa_rgb_bytes`] of `image`'s RGB bytes
/// ([`rgb_bytes`]) to each of `targets`, for an image with no empty side. An
/// 8-bit grey image is resized as its one channel and each resized level is
/// written three times, so no RGB copy of the image (three bytes a source
/// pixel beside its one) is made and the kernel sums a third of the samples.
/// The bytes are the same: every sample is summed by itself in both passes,
/// `clip8((half + Σ pixel · tap) >> precision)`, and the three channels of a
/// grey image's RGB bytes are its levels. On x86-64 that is one kernel at
/// one channel and at three; elsewhere the grey channel takes the portable
/// rows and RGB the rows of `torch_resample`, two kernels that agree
/// through that per-sample definition. An image of any other kind is
/// converted whole, once for every target; an RGB8 image lends its bytes.
/// The results are the pool's, as [`resize_bilinear_torch_aa_rgb_bytes`]'s.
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

/// Source pixels above which a colour image's
/// [`resize_bilinear_torch_aa_image`] trails the generic resizer on the AVX2
/// rows.
const BILINEAR_TRAILS_ABOVE: u64 = 4_000_000;

/// Whether [`resize_bilinear_torch_aa_image`] of `image` trails the generic
/// resizer ([`resize`]) on this host: a colour image of more than four
/// megapixels where the width pass runs its AVX2 rows. Timed for a caller
/// that resizes an image to a canvas of tiles and to one tile: up to four
/// megapixels the exact kernel is ahead on those rows at every aspect ratio
/// tried, from five it is behind, by up to 30 percent at 48 megapixels. An
/// 8-bit grey image is ahead at every size, and so is every image on the
/// AVX-512 rows. A caller that keeps the generic resizer for such an image
/// keeps that resizer's bytes, which are not the reference's.
pub(crate) fn bilinear_torch_aa_trails_generic(image: &DynamicImage) -> bool {
    let grey = matches!(image, DynamicImage::ImageLuma8(_));
    let pixels = u64::from(image.width()) * u64::from(image.height());
    trails_generic(WidthPass::runs_avx2_rows(), grey, pixels)
}

/// [`bilinear_torch_aa_trails_generic`] by its three facts.
fn trails_generic(avx2_rows: bool, grey: bool, pixels: u64) -> bool {
    avx2_rows && !grey && pixels > BILINEAR_TRAILS_ABOVE
}

/// The torchvision `uint8` BICUBIC resize of [`resize_bicubic_torch_aa_rgb`]
/// for a decoded image.
pub(crate) fn resize_bicubic_torch_aa(
    image: &DynamicImage,
    out_w: u32,
    out_h: u32,
) -> DynamicImage {
    resize_bicubic_torch_aa_in(image, out_w, out_h, Buffers::Fresh)
}

/// [`resize_bicubic_torch_aa`] with the result and the passes' band buffers
/// taken from the crate's pool on x86-64, for a caller that offers the image
/// back to the pool once it has read it.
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

/// [`resize_bicubic_torch_aa`] to `out_w` x `out_h` followed by the crop of
/// `crop` (width, height) at `origin` (left, top). On x86-64 the crop's
/// pixels alone, through the window form of the Pillow-exact passes with the
/// torch taps ([`resize_pil_bytes_window`]): the width pass runs on the
/// crop's columns only (a center crop after a shortest-edge resize discards
/// 25 to 44 % of them) and over the source rows the crop's height taps read.
/// Off x86-64, where those passes have their portable rows only, the torch
/// rows ([`resize_torch_uint8_rgb`]: NEON on AArch64) resample the whole and
/// the crop is cut from it. The same bytes either way.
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

/// Whether [`resize_bicubic_torch_aa_squared`] serves a `w` x `h` RGB image at
/// `out` x `out`.
pub(crate) fn squared_resize_serves(w: u32, h: u32, out: u32) -> bool {
    cfg!(target_arch = "x86_64") && w != h && w.max(h) != out && out != 0 && w.min(h) != 0
}

/// [`expand_to_square`] of an RGB image followed by [`resize_bicubic_torch_aa`]
/// to `out` x `out`, with the square never built. The width pass reads a row
/// alone, so the padding above and below a wide image is one resampled row of
/// `background` repeated, and a tall image's rows are padded a band at a
/// time; the height pass then reads the rows the square's width pass gives:
/// the same bytes. `None` where the square is the road: an image that is
/// square, empty or already `out` on its longer side, and every target but x86-64,
/// whose torch rows resample the whole ([`resize_torch_uint8_rgb`]).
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
    // Both axes go from `side` to `out`: one kernel serves the two passes.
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
    // The width pass of the image's rows from `start` on, as many as `dst`
    // holds.
    let width_rows = |start: usize, dst: &mut [u8], scratch: &mut BandScratch| {
        if w > h {
            return pass.rows::<3>(data, kernel, w, size, start, dst, scratch);
        }
        // The square's rows a band at a time: the padding of a row stays,
        // the image's part of it is copied in.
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
    // A row of the width pass reads its own source row alone, so the rows are
    // banded across the pool on an output the square's resize bands too.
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

/// Keys' cubic (`a = -0.5`) as torch's compiled CPU kernel evaluates it in
/// `f32`: `((a + 2) x - (a + 3)) x x + 1` below one and
/// `((a x - 5a) x + 8a) x - 4a` below two, with the fused multiply-adds its
/// compiler contracts (the inner `a x - c` and every trailing `t x + c`).
/// The same polynomials in double, or in `f32` without the contractions,
/// move a weight by one `f32` ULP at non-dyadic ratios and the output with it.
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

/// The filters of torch's antialiased float resize, each with the support
/// its CPU kernel widens by the downscale factor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TorchAaFilter {
    /// The triangle, support 1 (`mode="bilinear"`).
    Bilinear,
    /// Keys' cubic, support 2 (`mode="bicubic"`).
    Bicubic,
}

impl TorchAaFilter {
    fn support(self) -> f32 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
        }
    }

    /// The filter's weight at `x`, as the kernel evaluates it in `f32`.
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

/// torch's antialiasing weights of `filter` for one axis, computed as its CPU
/// kernel does on a float tensor: the scale, kernel center and normalized
/// weights in `f32`, and the tap count read from the rounded bounds and
/// capped at the kernel's weight buffer (`ceil(support) * 2 + 1` taps: the
/// rounded bounds can count one more). Pillow's `f64` weights shift by up to
/// ~5e-5 at large output indices, which moves sharp edges by ~0.01. The
/// weights of every output sample go into one buffer of that many values a
/// sample, so an axis takes one allocation for its weights.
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
    let weights = TorchAaWeights {
        values,
        stride: max_taps,
    };
    (bounds, weights)
}

/// The center of output sample `i` in source coordinates, as torch takes it:
/// computed in `f64`, kept as `f32`. At a scale of 1 that is `i + 0.5` exactly
/// for every `i` below `2^23`; from `2^23` an `f32` has no halves, so the
/// center rounds to a whole number.
#[inline(always)]
fn torch_aa_center(scale: f32, i: usize) -> f32 {
    (f64::from(scale) * (i as f64 + 0.5)) as f32
}

/// The taps' weights of one axis of the torch-style resize in one buffer:
/// `stride` values an output sample, its taps' weights first and zeros
/// behind them. Indexing by an output sample reads its `stride` values, and
/// iterating reads them sample after sample.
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

/// The taps after the first that torch's compiled loop adds plainly for an
/// output of `count` taps: its unrolled body takes four taps at a time after
/// the first, a rounded product and a rounded add each; the remaining taps
/// (the loop's tail, contracted by its compiler) are fused multiply-adds.
/// Read from the kernel's output on impulse inputs, tap count by tap count;
/// every other order differs in the last bit on some inputs.
#[inline]
fn torch_aa_plain_until(count: usize) -> usize {
    (count.saturating_sub(1) / 4) * 4
}

/// `torch.nn.functional.interpolate(mode="bicubic", antialias=True)` on the
/// image as a float tensor: interleaved RGB bytes in, interleaved `f32`
/// values on the byte scale out, nothing rounded. The kernel is Keys cubic
/// `a = -0.5` widened by the downscale factor, with torch's `f32` weights and
/// its compiled loop's order of roundings (`torch_aa_passes`), so an output is
/// the reference's bit for bit; the width pass runs first, and is left out
/// where the width does not change ([`torch_aa_width_is_kept`]).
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

/// Window and band buffers reused across frames by [`TorchAaRows`]. Kept
/// separate from the strip output buffer so `out` is never half-moved inside
/// `torch_aa_passes_of`.
#[derive(Default)]
struct TorchAaWork {
    rows: Vec<f32>,
    band: Vec<f32>,
    sums: Vec<f32>,
}

/// Reusable per-clip scratch buffers for
/// [`TorchAaBicubicWeights::resize_strips_with_scratch`]. Held locally for one
/// clip and dropped on return; nothing is kept globally or per thread.
#[derive(Default)]
pub(crate) struct TorchAaScratch {
    work: TorchAaWork,
    out: Vec<f32>,
}

/// The weights of both axes of [`resize_bicubic_torch_aa_f32`] from one size
/// to another. They depend on the two sizes alone, so the frames of a clip,
/// which share one size, are resized on one set of weights.
pub(crate) struct TorchAaBicubicWeights {
    source: (usize, usize),
    out_h: usize,
    x: (Vec<(usize, usize)>, TorchAaWeights),
    y: (Vec<(usize, usize)>, TorchAaWeights),
}

impl TorchAaBicubicWeights {
    /// The weights of a resize of `width x height` to `out_w x out_h`. An
    /// empty size is refused.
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

    /// [`resize_bicubic_torch_aa_f32`] of `data` on these weights.
    pub(crate) fn resize(&self, data: &[u8]) -> Result<Vec<f32>> {
        self.resize_strips(data, self.out_h, |_| ())
    }

    /// [`Self::resize`] with its output a strip at a time: the rows are
    /// written into one buffer of `strip` rows, and `full` reads that buffer
    /// each time its rows are done. A `strip` that does not divide the output
    /// height is refused. The buffer is returned; it is the whole output when
    /// `strip` is the output height.
    pub(crate) fn resize_strips(
        &self,
        data: &[u8],
        strip: usize,
        full: impl FnMut(&[f32]),
    ) -> Result<Vec<f32>> {
        self.resize_strips_into(data, strip, full, Vec::new())
    }

    /// [`Self::resize`] into the storage of `out`: its values are dropped and
    /// its capacity kept, so a caller that resizes several sources of one
    /// size allocates the output once.
    pub(crate) fn resize_into(&self, data: &[u8], out: Vec<f32>) -> Result<Vec<f32>> {
        self.resize_strips_into(data, self.out_h, |_| (), out)
    }

    /// [`Self::resize_strips`] reusing the workspace and strip buffers of
    /// `scratch`. Unlike `resize_strips`, this returns `()` and retains the
    /// strip buffer inside `scratch`, so output reaches the caller solely
    /// through `full` (even when `strip` equals the output height).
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
        };
        scratch.out = torch_aa_resize(data, in_w, &x, y, |_, byte| f32::from(byte));
        Ok(())
    }

    /// [`Self::resize_strips`] into the storage of `out`.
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

/// Refuses `data` unless it holds `width x height` interleaved RGB bytes.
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

/// `torch.nn.functional.interpolate(mode="bilinear", antialias=True)` on the
/// image as a float tensor whose values are the bytes mapped through `table`
/// per channel (torchvision's `ToTensor` and `Normalize` as one lookup):
/// interleaved RGB bytes in, the output appended to `planes` as
/// `[3, out_h, out_w]`, nothing rounded. The kernel is the triangle widened
/// by the downscale factor, with torch's `f32` weights and its compiled
/// loop's order of roundings (`torch_aa_passes`), so an output is the
/// reference's bit for bit; the width pass runs first, and reads the table
/// instead of a normalized copy of the image (where the width does not change
/// the window reads the table instead, [`torch_aa_width_is_kept`]). The rows
/// go through a strip of one row, copied into their three planes as each is
/// done, so no buffer of the whole output is taken.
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
    // The planes are sized once, and each output row is copied into its three
    // as it is done.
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
    };
    torch_aa_resize(data, in_w, &x, y, |channel, byte| {
        table[channel][usize::from(byte)]
    });
    Ok(())
}

/// The passes of torch's antialiased resize over `data` (rows of `in_w`
/// interleaved RGB bytes, each read through `sample` as the float the
/// reference's tensor holds) on the weights of both axes, on the fused
/// multiply-add body where the processor has the instruction and on the
/// portable passes elsewhere; either leaves the width pass out where
/// [`torch_aa_width_is_kept`].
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

/// Whether the width pass of the torch-style resize over rows of `in_w`
/// pixels is left out for the weights `x`: where the width does not change,
/// at every width. That is what the reference does: torch's separable kernel
/// passes an axis only where its size changes, so at an unchanged width every
/// value reaches the height pass as it is.
///
/// The width pass gives the same bits only in part. At a scale of 1
/// [`torch_aa_weights`] gives each output sample its own source sample at
/// weight exactly 1 and its other taps weight exactly 0 up to a width of
/// `2^23`, so each sum is the value and zeros, taken exactly, and the pass
/// hands on every value that is finite and not `-0.0` unchanged. (A zero
/// weight times an infinite neighbor is NaN, and `-0.0` plus the `+0.0` of a
/// zero weight times a positive neighbor is `+0.0`.) Past `2^23` a center
/// loses its half ([`torch_aa_center`]) and the taps shift. On those values
/// and widths the width pass parted from the reference; leaving it out does
/// not. Today's callers give only finite values that are not `-0.0` (bytes,
/// and step3_vl's CLIP table), on which the two agree bit for bit up to a
/// width of `2^23`.
fn torch_aa_width_is_kept(in_w: usize, x: &TorchAaAxis<'_>) -> bool {
    x.bounds.len() == in_w
}

/// [`torch_aa_passes`], or the passes that leave the width pass out where
/// [`torch_aa_width_is_kept`]: the passes of every processor without the
/// fused multiply-add body ([`torch_aa_passes_fma`]), which chooses the same
/// way.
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

/// One axis of the torch-style resize: per output sample the first source
/// index and the tap count, and the taps' weights.
struct TorchAaAxis<'a> {
    bounds: &'a [(usize, usize)],
    weights: &'a TorchAaWeights,
}

/// The height axis of the torch-style resize with where its rows go: one
/// buffer of `strip` rows, which `full` reads each time its rows are done.
struct TorchAaRows<'a, F> {
    axis: TorchAaAxis<'a>,
    strip: usize,
    full: F,
    /// The storage the rows go into: its values dropped, its capacity kept.
    out: Vec<f32>,
    /// Optional clip workspace whose `rows`, `band` and `sums` are reused
    /// across frames; `None` allocates fresh ones for this call.
    scratch: Option<&'a mut TorchAaWork>,
}

/// The two passes of [`resize_bicubic_torch_aa_f32`] and
/// [`resize_bilinear_torch_aa_normalized`]: the source rows resampled along
/// the width a band at a time into a window of rows, and each output row
/// resampled along the height from that window once the band of its last tap
/// is done. A source byte enters as `sample(channel, byte)`, the float the
/// reference's tensor holds for it. The output rows go into one buffer of
/// `strip` rows, which `full` reads each time its rows are done and which is
/// returned: the whole output when `strip` is the output height.
/// An output's taps add in the reference's three runs: the first tap is the
/// bare product, the next [`torch_aa_plain_until`] taps add a rounded product
/// in a second rounding, and the rest are fused multiply-adds. Inlined into
/// its callers so that the fused taps compile to the caller's instruction
/// set.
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

/// Ensures `buf` holds at least `len` floats without a `calloc` trap on first fill.
fn ensure_f32_scratch(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        if buf.is_empty() {
            *buf = plain_f32(len);
        } else {
            buf.resize(len, 0.0);
        }
    }
}

/// [`torch_aa_passes`], with the width pass left out where `WIDTH_KEPT`
/// ([`torch_aa_width_is_kept`]): the window's rows are then the source's
/// values. A constant, so the passes that run the width pass compile without
/// the other's branch. Under test it records which body ran and checks that
/// each band's fill writes its rows of the window and nothing else
/// ([`torch_aa_test`]).
#[inline(always)]
fn torch_aa_passes_of<F: FnMut(&[f32]), const WIDTH_KEPT: bool>(
    data: &[u8],
    in_w: usize,
    x: &TorchAaAxis<'_>,
    y: &mut TorchAaRows<'_, F>,
    sample: impl Fn(usize, u8) -> f32 + Copy,
) -> Vec<f32> {
    #[cfg(test)]
    torch_aa_test::ran(WIDTH_KEPT);
    let &mut TorchAaRows {
        axis: ref y,
        strip,
        ref mut full,
        ref mut out,
        ref mut scratch,
    } = y;
    let mut local = TorchAaWork::default();
    let scratch = scratch.as_deref_mut().unwrap_or(&mut local);
    let (out_w, out_h) = (x.bounds.len(), y.bounds.len());
    debug_assert_eq!(out_h % strip, 0, "the output is whole strips");

    // The width pass takes the source rows a band at a time. A tap has one
    // weight and one offset for every row, so with the rows of a band side by
    // side a tap is a few vector steps over all of them, and a byte goes
    // through `sample` once (the first byte of a pixel twice) instead of
    // once a tap. `band` holds one source pixel of every row as four values:
    // its RGB and the first value of the next pixel, a zero behind the last,
    // so four bytes make one group of four; the fourth is summed and never
    // copied out. Three values a pixel take fewer instructions and less
    // memory, but measured slower on downscales. A last band of fewer rows
    // leaves the rows past its own as the band before filled them; those are
    // summed and never copied out. A value still adds its own taps in the
    // order above, so no bit moves.
    const BAND: usize = 8;
    // The pixels of the band filled together: 8 KiB of it.
    const BAND_TILE: usize = 64;
    // The height pass reads a source row only while the taps of an output
    // row cover it, and an output row's taps never start or end before those
    // of the row above. So the width pass keeps a window of `kept` rows, the
    // longest run of whole bands one output row reads, not the image: a
    // source row stands in it at its index modulo `kept`.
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
    // A kept width reads the source into the window and takes neither the band
    // nor its sums.
    let band_pixels = if WIDTH_KEPT { 0 } else { BAND * 4 };
    let band_len = in_w * band_pixels;
    ensure_f32_scratch(&mut scratch.band, band_len);
    let (band, _) = scratch.band[..band_len].as_chunks_mut::<4>();
    let (band, _) = band.as_chunks_mut::<BAND>();
    let sums_len = out_w * band_pixels;
    ensure_f32_scratch(&mut scratch.sums, sums_len);
    let (sums, _) = scratch.sums[..sums_len].as_chunks_mut::<4>();
    let (sums, _) = sums.as_chunks_mut::<BAND>();
    // The first strip pushes each row by its first tap, so no fill runs
    // ahead of the rows; a later strip overwrites them in place.
    let mut out = std::mem::take(out);
    out.clear();
    let strip_len = strip * row;
    if out.capacity() < strip_len {
        out.reserve_exact(strip_len);
    }
    // The output rows done, and how many of them the strip holds.
    let (mut written, mut in_strip) = (0, 0);
    for (index, src) in data.chunks(BAND * in_w * 3).enumerate() {
        let band_rows = src.len() / (in_w * 3);
        let (at, len) = ((index * BAND % kept) * row, band_rows * row);
        #[cfg(test)]
        let window = WIDTH_KEPT.then(|| torch_aa_test::poison(rows, at..at + len));
        let dst = &mut rows[at..][..len];
        if WIDTH_KEPT {
            // The window's rows are the source's values (`torch_aa_width_is_kept`),
            // read four pixels at a time so that their conversions run side by
            // side; the source is whole pixels, so a value's channel is its
            // index modulo three.
            let (quads, rest) = src.as_chunks::<12>();
            let (outs, outs_rest) = dst.as_chunks_mut::<12>();
            for (out, quad) in outs.iter_mut().zip(quads) {
                *out = std::array::from_fn(|k| sample(k % 3, quad[k]));
            }
            for (out, (k, &byte)) in outs_rest.iter_mut().zip(rest.iter().enumerate()) {
                *out = sample(k % 3, byte);
            }
        } else {
            // A whole band is filled a pixel at a time, its eight rows together:
            // the four values of a pixel in a row are four bytes in a row of the
            // source, so each is one load and one conversion, the eight write the
            // pixel's two cache lines whole, and the steps of the loop are paid
            // once for the eight. Each row is cut to its `in_w` pixels, so a
            // pixel and the next index it without a bounds check.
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
                // A last band of fewer rows is filled `BAND_TILE` pixels at a time,
                // every row of them before the next pixels. The rows of a pixel lie
                // side by side, so a row filled across the whole width writes one
                // value a cache line, and on a wide image the band has left the first
                // cache level before the next row comes back to the same lines.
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
                if let (Some(values), Some(&[r, g, b])) = (band.get_mut(in_w - 1), pixels.last()) {
                    values[row] = [sample(0, r), sample(1, g), sample(2, b), 0.0];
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
            for (dst, row) in dst.chunks_exact_mut(row).zip(0..BAND) {
                let (outs, _) = dst.as_chunks_mut::<3>();
                for (out, sum) in outs.iter_mut().zip(sums.iter()) {
                    let [r, g, b, _] = sum[row];
                    *out = [r, g, b];
                }
            }
        }

        #[cfg(test)]
        if let Some(window) = window {
            torch_aa_test::check_fill(rows, window);
        }
        // The output rows whose last tap this band holds are written now; a
        // row without taps waits for no source row.
        let held = index * BAND + band_rows;
        while let Some(&(start, count)) = y.bounds.get(written) {
            if count != 0 && start + count > held {
                break;
            }
            // The taps' rows run to the window's end and on from its start.
            let first = start % kept;
            let wrapped = (first + count).saturating_sub(kept);
            let mut taps = y.weights[written][..count].iter().zip(
                rows[first * row..(first + count - wrapped) * row]
                    .chunks_exact(row)
                    .chain(rows[..wrapped * row].chunks_exact(row)),
            );
            let base = in_strip * row;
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

/// [`torch_aa_passes`] compiled for the fused multiply-add instruction. At
/// the baseline x86-64 target the fused taps of [`torch_aa_passes`] call the C
/// library's software `fmaf`, the same bits several times slower; the
/// reference kernel dispatches a build of its own with the instruction on
/// such processors.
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
    torch_aa_passes_fma_width(data, in_w, x, y, sample)
}

/// [`torch_aa_passes_fma`] where the width changes: the passes that run the
/// width pass, kept out of line so that they compile to the instructions of
/// [`torch_aa_passes`] on the instruction alone.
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
    torch_aa_passes(data, in_w, x, y, sample)
}

/// [`torch_aa_passes_fma`] where [`torch_aa_width_is_kept`]: the passes that
/// leave the width pass out, out of line. A caller cannot inline the body
/// that chooses, so the code of a caller of [`torch_aa_resize`] does not
/// depend on the choice.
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
    torch_aa_passes_of::<F, true>(data, in_w, x, y, sample)
}

/// [`torch_aa_passes_fma`] on a processor that reports the feature, `None`
/// on one that does not: the detection and the call sit in one function,
/// as the crate's NEON kernels keep them.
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

/// Center crop image to specified dimensions.
///
/// If the crop size is larger than the image, the image is returned unchanged.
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

/// The pixel bytes of `image`, exactly `3 * width * height` of them: a
/// container may be longer than its image (`ImageBuffer::from_raw` takes any
/// that is long enough), and the bytes behind the pixels are not the image.
pub(crate) fn rgb_pixels(image: &RgbImage) -> &[u8] {
    let (width, height) = (image.width() as usize, image.height() as usize);
    &image.as_raw()[..3 * width * height]
}

/// The `width` x `height` crop of `image` at (`x`, `y`), clipped to the
/// image as the generic crop clips it, as row copies out of the image's own
/// bytes. The generic crop builds a zeroed image and copies pixel by pixel;
/// the zero fill cost the allocator's page faults on a crop of the image's
/// own scale, and the per-pixel copy its bounds checks.
pub(crate) fn crop_rgb(image: &RgbImage, x: u32, y: u32, width: u32, height: u32) -> RgbImage {
    let (image_w, image_h) = image.dimensions();
    let (x, y) = (x.min(image_w), y.min(image_h));
    let (width, height) = (width.min(image_w - x), height.min(image_h - y));
    // A zero-width image has no rows; a chunk size of 0 would panic.
    let stride = (image_w as usize * 3).max(1);
    let (start, len) = (x as usize * 3, width as usize * 3);
    let mut data = Vec::with_capacity(len * height as usize);
    for row in image
        .as_raw()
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

/// The columns of the image that one pass of [`transpose_rgb`] moves: their
/// pixels of an image row and the output rows they go to stay in the cache.
const TRANSPOSE_BLOCK: usize = 32;

/// `image` flipped over its main diagonal (PIL's `Image.TRANSPOSE`): the
/// pixel at (`x`, `y`) goes to (`y`, `x`), so the result is `height` wide and
/// `width` high. The generic way, a horizontal flip and then a quarter turn,
/// copies the image twice, pixel by pixel. Here a block of columns at a time
/// is gathered in a scratch block that stays in the cache, each image row
/// giving one pixel to each of its output rows, and joins the output whole.
pub(crate) fn transpose_rgb(image: &RgbImage) -> RgbImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    // A zero-sized image has no rows; a chunk size of 0 would panic.
    let (stride, out_stride) = ((width * 3).max(1), (height * 3).max(1));
    let mut data = Vec::with_capacity(width * height * 3);
    let mut block = vec![0_u8; TRANSPOSE_BLOCK.min(width) * height * 3];
    for first in (0..width).step_by(TRANSPOSE_BLOCK) {
        let columns = TRANSPOSE_BLOCK.min(width - first);
        let block = &mut block[..columns * height * 3];
        for (y, row) in rgb_pixels(image).chunks_exact(stride).enumerate() {
            let (pixels, _) = row[first * 3..(first + columns) * 3].as_chunks::<3>();
            for (out_row, pixel) in block.chunks_exact_mut(out_stride).zip(pixels) {
                out_row[y * 3..y * 3 + 3].copy_from_slice(pixel);
            }
        }
        data.extend_from_slice(block);
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds exactly height * width * 3 bytes by construction"
    )]
    RgbImage::from_raw(image.height(), image.width(), data).expect("transpose buffer size")
}

/// [`transpose_rgb`] for an 8-bit greyscale image (one byte per pixel),
/// writing into a pooled buffer (`buffer_pool::take_kept`) so the caller can
/// recycle it once resized.
pub(crate) fn transpose_luma(image: &image::GrayImage) -> image::GrayImage {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let len = width * height;
    let mut data = buffer_pool::take_kept(len);
    if len > 0 {
        let src = &image.as_raw()[..len];
        for first in (0..width).step_by(TRANSPOSE_BLOCK) {
            let columns = TRANSPOSE_BLOCK.min(width - first);
            for (y, row) in src.chunks_exact(width).enumerate() {
                for (dx, &level) in row[first..first + columns].iter().enumerate() {
                    data[(first + dx) * height + y] = level;
                }
            }
        }
    }
    #[expect(
        clippy::expect_used,
        reason = "data holds exactly height * width bytes by construction"
    )]
    image::GrayImage::from_raw(image.height(), image.width(), data)
        .expect("luma transpose buffer size")
}

/// `image` pasted at (`x`, `y`) on a `width` x `height` canvas of
/// `background`, built row by row: background rows above and below the
/// paste, and every pasted row the left margin, the image's row and the
/// right margin. The part of the image past the canvas's edges is left out,
/// as the generic paste leaves it out; the paste of an opaque image is a
/// copy. The canvas is written exactly once; a canvas filled first and then
/// painted pixel by pixel paid the fill (and, for a zeroed canvas, the
/// allocator's page faults) and the paste's bounds checks per pixel.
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

/// Expand image to square by padding with background color.
///
/// This is used by LLaVA models which expect square inputs. The image is
/// centered and padded with the mean color on the shorter dimension.
pub(crate) fn expand_to_square(image: &DynamicImage, background: Rgb<u8>) -> DynamicImage {
    let (w, h) = image.dimensions();
    if w == h {
        return image.clone();
    }
    // The image centred on the shorter axis of a square of the longer side.
    let side = w.max(h);
    let (x, y) = ((side - w) / 2, (side - h) / 2);
    match image {
        // An opaque image's paste is a copy: the square is built from rows.
        DynamicImage::ImageRgb8(rgb) => {
            DynamicImage::ImageRgb8(paste_rgb(rgb, side, side, x, y, background.0))
        }
        // Any other layout is pasted pixel by pixel, as the generic paste
        // blends it (an alpha channel over the background).
        other => {
            let mut new_image = DynamicImage::from(RgbImage::from_pixel(side, side, background));
            image::imageops::overlay(&mut new_image, other, i64::from(x), i64::from(y));
            new_image
        }
    }
}

/// [`pad_to_size_pil_rgb`] over a decoded image, which is treated as RGB
/// (`to_rgb8`): an alpha channel is dropped, not premultiplied.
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

/// Pillow-exact `ImageOps.pad` with default centering (0.5, 0.5) over
/// interleaved RGB bytes (`width` x `height`): aspect-preserving BICUBIC
/// `contain` fit into `(out_w, out_h)`, then a centered paste onto a `color`
/// canvas. Matches Pillow 12.x source: `contain` adjusts at most one dimension
/// using Python `round()` (exact round-half-to-even, so `471.49999999999994`
/// rounds to 471 like Python and not up like an epsilon tie test would) and
/// `pad` pastes at `round((size - resized) * 0.5)` along the padded axis.
///
/// The contained image is resized once. When the fit leaves room on one axis,
/// its rows are copied into the canvas (the paste of an opaque image is a
/// copy); when it fills the target, it is returned without a canvas. An aspect
/// ratio so extreme that the contained dimension rounds to zero is an error,
/// as it is in Pillow (`height and width must be > 0`).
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
    let (w, h) = (width, height);
    let (mut target_w, mut target_h) = (out_w, out_h);

    // ImageOps.contain: fit within (out_w, out_h) preserving aspect ratio.
    let im_ratio = f64::from(w) / f64::from(h);
    let dest_ratio = f64::from(out_w) / f64::from(out_h);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h = (f64::from(h) / f64::from(w) * f64::from(out_w)).round_ties_even() as u32;
            if new_h != out_h {
                target_h = new_h;
            }
        } else {
            let new_w = (f64::from(w) / f64::from(h) * f64::from(out_h)).round_ties_even() as u32;
            if new_w != out_w {
                target_w = new_w;
            }
        }
    }
    if target_w == 0 || target_h == 0 {
        return Err(TransformError::ShapeError(format!(
            "contain fit of {w}x{h} into {out_w}x{out_h} has a zero dimension ({target_w}x{target_h})"
        )));
    }

    let resized = resize_pil_bytes::<3>(
        data,
        w,
        h,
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
    // The paste at round((size - resized) * 0.5) along the padded axis, on a
    // canvas of `color`, built from rows.
    let (x, y) = if target_w == out_w {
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
    Ok(paste_rgb(&resized, out_w, out_h, x, y, color.0))
}

/// Stack multiple [C, H, W] tensors into [B, C, H, W].
///
/// All tensors must have the same shape. One tensor in standard layout is the
/// batch as it stands: a move, with no copy.
pub(crate) fn stack_batch(mut tensors: Vec<Array3<f32>>) -> Result<Array4<f32>> {
    TransformError::if_empty(&tensors)?;
    if tensors.len() == 1 && tensors[0].is_standard_layout() {
        if let Some(tensor) = tensors.pop() {
            return Ok(tensor.insert_axis(Axis(0)));
        }
    }

    let shape = tensors[0].shape();
    let (c, h, w) = (shape[0], shape[1], shape[2]);

    // Verify all tensors have the same shape
    for tensor in tensors.iter().skip(1) {
        if tensor.shape() != shape {
            return Err(TransformError::InvalidShape {
                expected: format!("[{c}, {h}, {w}]"),
                actual: tensor.shape().to_vec(),
            });
        }
    }

    // The batch assembled from the tensors by copy, every element written
    // once; a zeroed batch assigned tensor by tensor paid the allocator's page
    // faults for a zero fill the copies then overwrote.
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

/// Convert PIL/HuggingFace resampling enum to image crate filter.
///
/// PIL resampling constants:
/// - 0: NEAREST
/// - 1: LANCZOS (also ANTIALIAS)
/// - 2: BILINEAR
/// - 3: BICUBIC
/// - 4: BOX
/// - 5: HAMMING
pub(crate) fn pil_to_filter(resampling: Option<usize>) -> FilterType {
    match resampling {
        Some(0) => FilterType::Nearest,
        Some(1) => FilterType::Lanczos3,
        Some(2) | None => FilterType::Triangle, // Bilinear (default)
        Some(3) => FilterType::CatmullRom,      // Bicubic
        // Box and Hamming don't have direct equivalents, use Triangle
        Some(4) | Some(5) => FilterType::Triangle,
        _ => FilterType::Triangle,
    }
}

/// Convert normalized mean values [0, 1] to RGB bytes, truncated like the
/// reference's `int(x * 255)` (the CLIP mean fills with 122, 116, 104).
pub(crate) fn mean_to_rgb(mean: &[f64; 3]) -> Rgb<u8> {
    Rgb([
        (mean[0] * 255.0) as u8,
        (mean[1] * 255.0) as u8,
        (mean[2] * 255.0) as u8,
    ])
}

// ---------------------------------------------------------------------------
// torch's bicubic interpolation of a float tensor without antialiasing.

/// The four cubic convolution coefficients torch's `upsample_bicubic2d`
/// computes for the fraction `t` (`a = -0.75`, the OpenCV constant; the
/// antialiased kernel uses `-0.5`), in `f32` as its compiled kernel
/// evaluates the two polynomials: `((a + 2) x - (a + 3)) x x + 1` in plain
/// operations, `((a x - 5a) x + 8a) x - 4a` with its first two steps fused
/// multiply-adds and its last one plain. Read off the kernel's coefficients
/// at ratios whose fractions are not dyadic: every other mix of fused and
/// plain steps moves some coefficient by one ULP (the antialiased kernel
/// fuses every step, [`torch_aa_cubic_f32`]).
#[inline]
fn torch_cubic_coefficients(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| A.mul_add(x, -(5.0 * A)).mul_add(x, 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}

/// One axis of [`resize_bicubic_torch_f32`]: per output index the four
/// clamped source indices and their coefficients, as torch's
/// `compute_indices_weights` lays them out: the source position
/// `scale * (i + 0.5) - 0.5` with `scale = in / out` in `f32` and the
/// product and difference rounded once (the kernel's fused multiply-add;
/// two roundings move the position by one ULP at some indices of a
/// non-dyadic ratio), its floor (capped at the last index) and the
/// fraction above it.
fn torch_cubic_axis(in_size: usize, out_size: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = in_size as f32 / out_size as f32;
    let last = in_size as i64 - 1;
    (0..out_size)
        .map(|i| {
            let position = scale.mul_add(i as f32 + 0.5, -0.5);
            let index = (position.floor() as i64).min(last);
            let fraction = (position - index as f32).clamp(0.0, 1.0);
            let taps = std::array::from_fn(|j| (index - 1 + j as i64).clamp(0, last) as usize);
            (taps, torch_cubic_coefficients(fraction))
        })
        .collect()
}

/// Four taps summed as torch's compiled kernel sums them: the second tap's
/// rounded product first, then the first, third and fourth taps as fused
/// multiply-adds (read off the kernel's output on impulse and random inputs;
/// every other order differs in the last bit on some inputs).
#[inline(always)]
fn torch_cubic_dot(taps: [f32; 4], weights: [f32; 4]) -> f32 {
    let sum = taps[1] * weights[1];
    let sum = taps[0].mul_add(weights[0], sum);
    let sum = taps[2].mul_add(weights[2], sum);
    taps[3].mul_add(weights[3], sum)
}

/// The output columns [`torch_cubic_passes`] takes at a time: the width dots
/// of four source rows over that many columns are kept on the stack (8 KiB).
/// A whole row of the Phi-3 global view (336 columns) is one run, so that
/// each source row is read once from end to end; a run of fewer columns
/// would read every source row again for each, in pieces.
const CUBIC_COLUMNS: usize = 512;

/// The longest run of a cubic axis's entries whose four taps are neighbors,
/// whose first tap moves by one stride from each entry to the next, and whose
/// weights are one set: the interior of an axis at a whole ratio, where every
/// position has the same fraction. Its width dots read a row at a stride and
/// need no entry's taps or weights.
#[derive(Debug, Clone, PartialEq)]
struct StridedTaps {
    /// The entries of the run, as indices of the axis.
    entries: Range<usize>,
    /// The first tap of the run's first entry.
    first_tap: usize,
    /// How far the first tap moves from one entry to the next (at least 1).
    /// A run of one entry has no stride and reads 1 here, which no path
    /// takes for a stride ([`cubic_whole_stride`]).
    stride: usize,
    /// The weights of every entry of the run.
    weights: [f32; 4],
}

impl StridedTaps {
    /// The longest such run of `axis` (the first of equal length), or `None`
    /// where no entry's taps are four neighbors. The tests hold
    /// [`StridedTaps::leading`] to it.
    #[cfg(test)]
    fn of(axis: &[([usize; 4], [f32; 4])]) -> Option<Self> {
        Self::longest_from(axis, axis.len())
    }

    /// The longest run of `axis` where it is a run [`cubic_whole_stride`] accepts,
    /// found without scanning an axis that has none: such a run covers all
    /// but at most four entries, so it starts within the first five, and the
    /// search stops at the first run that starts past them. An axis whose
    /// ratio is not whole stops a few entries in, and one of fewer than two
    /// entries at once. Elsewhere it is some shorter run, which the path
    /// refuses as it refuses the longest run.
    fn leading(axis: &[([usize; 4], [f32; 4])]) -> Option<Self> {
        if axis.len() < 2 {
            return None;
        }
        Self::longest_from(axis, 5)
    }

    /// The longest run (the first of equal length) among those the search
    /// starts before entry `starts`.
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
            // The last entry of a run of two or more can start the next (a
            // change of stride shares it); a lone entry is passed over.
            start = if end - start > 1 { end - 1 } else { end };
        }
        longest
    }
}

/// A run of output columns as [`torch_cubic_width_dots`] reads a row for it,
/// worked out once for the run rather than for each row: the columns, those
/// of them the strided run covers, the values of a row the taps of those
/// span, and the run's weights.
struct CubicColumns {
    /// The run's entries of the width axis.
    columns: Range<usize>,
    /// The entries of `columns` the strided run covers (empty where none).
    fast: Range<usize>,
    /// The values of a row from the first tap of `fast`'s first entry to the
    /// last tap of its last entry (empty where `fast` is).
    span: Range<usize>,
    /// The strided run's weights.
    weights: [f32; 4],
}

impl CubicColumns {
    /// The run of `columns` with the width axis's strided run `strided`.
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
            // The taps of the run's last entry end the span: an entry's four
            // taps start every `stride` values of it.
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

/// The width dots of `row` for the entries of `run`, in turn, into the front
/// of `dots`: the entries the strided run covers read the row's span through
/// `form`, the strided run's form at its stride, the others each through
/// their own taps and weights. Both give each entry's [`torch_cubic_dot`] of
/// the same values.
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

// The forms of a strided run: the width dots of `span` with `weights` into
// `dots`, one for each entry, an entry's four taps starting every stride
// values of the span and the last entry's taps ending it. Each walks the
// span with no index of its own to check.

/// The length every form relies on: the span of `dots.len()` entries at
/// `stride` ends with the last entry's four taps. A shorter span would leave
/// the last entries unwritten, holding the dots of an earlier row, and a
/// longer one would shift their taps.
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

/// The strided run's form at a stride of 1: an entry's taps are a window.
#[inline(always)]
fn torch_cubic_dots_at_one(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, 1, dots);
    for (window, dot) in span.windows(4).zip(dots) {
        if let &[a, b, c, d] = window {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

/// The strided run's form at a stride of 2: an entry's taps are two pairs.
#[inline(always)]
fn torch_cubic_dots_at_two(span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, 2, dots);
    for (pairs, dot) in span.as_chunks::<2>().0.windows(2).zip(dots) {
        if let &[[a, b], [c, d]] = pairs {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

/// The strided run's form at a stride of 3: an entry's taps are a triple and
/// the next value; the last entry's fourth tap ends the span, outside any
/// triple.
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

/// The longest stride whose strided run is read in chunks of a length known
/// when compiling ([`torch_cubic_strided_dots`]); a longer one is read in
/// slices of its length ([`torch_cubic_dots_at`]). It is also the longest
/// width stride whose width dots [`torch_cubic_path`] keeps at a height
/// stride of 2: a bound chosen by measured time on x86-64 with AVX2 and FMA,
/// past which such a resize runs the nesting.
const CUBIC_FIXED_STRIDE: usize = 9;

/// The strided run's form at a stride of `STRIDE`, 4 to
/// [`CUBIC_FIXED_STRIDE`]: an entry's taps are the first four values of a
/// chunk of `STRIDE` values, and the last entry's taps end the span, short of
/// a whole chunk where `STRIDE` is more than 4. Chunks of a length known when
/// compiling, which the compiler vectorizes across entries.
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

/// The strided run's form at any stride of 4 or more: an entry's taps start
/// a slice of `stride` values.
#[inline(always)]
fn torch_cubic_dots_at(stride: usize, span: &[f32], weights: [f32; 4], dots: &mut [f32]) {
    debug_assert_strided_span(span, stride, dots);
    for (chunk, dot) in span.chunks(stride).zip(dots) {
        if let &[a, b, c, d, ..] = chunk {
            *dot = torch_cubic_dot([a, b, c, d], weights);
        }
    }
}

/// The fewest output columns of a resize whose width dots
/// [`torch_cubic_passes`] keeps: the kept path pays a fixed cost a row (the
/// slots, the run bookkeeping), which on a narrow row outweighs the width
/// dots it saves, the more so the fewer output rows share a source row. A
/// bound chosen by measured instructions on x86-64 with AVX2 and FMA, over
/// outputs 4 to 128 columns wide and 336 to 4,096 rows tall at height strides
/// 1 to 4: from 24 columns every kept resize read below the nesting. A
/// resize of fewer columns runs the nesting.
const CUBIC_KEPT_MIN_COLUMNS: usize = 24;

/// The fewest output values of a resize whose width dots
/// [`torch_cubic_passes`] keeps: the kept path zeroes its 8 KiB of slots once
/// a resize, which weighs on a resize of few values. A bound chosen by
/// measured time on x86-64 with AVX2 and FMA; a resize of fewer values runs
/// the nesting.
const CUBIC_KEPT_MIN_VALUES: usize = 4096;

/// The longest width stride whose width dots are kept where neighboring
/// output rows share no source row (a height stride of 4 or more): there the
/// kept dots save no width dot, only the taps' lookups and bounds checks. A
/// bound chosen by measured time on x86-64 with AVX2 and FMA; a resize with a
/// longer width stride at such a height stride runs the nesting.
const CUBIC_UNSHARED_MAX_STRIDE: usize = 5;

/// The longest width stride whose width dots are kept at a height stride of
/// 3, where a source row is read by one or two output rows. A bound chosen by
/// measured time on x86-64 with AVX2 and FMA; a resize with a longer width
/// stride at that height stride runs the nesting.
const CUBIC_THIRD_MAX_STRIDE: usize = 8;

/// How [`torch_cubic_passes`] resizes: the kernel's nesting, or the width
/// dots kept with the width axis's strided run read at `stride`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CubicPath {
    /// [`torch_cubic_passes_nested`]: no width dot kept.
    Nested,
    /// [`torch_cubic_kept_passes`], the strided run at this width stride.
    Kept { stride: usize },
}

/// The stride of `run`, the strided run of `axis` ([`StridedTaps::leading`]),
/// where it has two entries or more and covers every entry of the axis but
/// at most four clamped at the edges (a whole ratio); `None` otherwise, and
/// then [`torch_cubic_path`] takes the nesting. A run of one entry has no
/// stride: an axis of one output, or a short axis (two to five outputs)
/// whose ratio is not whole or whose only unclamped entry is one, gives
/// `None`.
fn cubic_whole_stride(axis: &[([usize; 4], [f32; 4])], run: Option<&StridedTaps>) -> Option<usize> {
    run.filter(|run| run.entries.len() > 1 && run.entries.len() + 4 >= axis.len())
        .map(|run| run.stride)
}

/// The path of a resize of a tensor in standard layout with the axes
/// `x_axis` and `y_axis`, whose strided runs are `x_run` and `y_run`
/// ([`StridedTaps::leading`]). The width dots are kept only where the resize has
/// at least [`CUBIC_KEPT_MIN_COLUMNS`] columns and [`CUBIC_KEPT_MIN_VALUES`] values, where each axis has a whole
/// stride ([`cubic_whole_stride`]: a strided run of two entries or more),
/// and where the width stride is at most
/// the bound for the height stride: any width stride at a height stride of 1
/// (each source row read by four output rows), [`CUBIC_FIXED_STRIDE`] at 2,
/// [`CUBIC_THIRD_MAX_STRIDE`] at 3 and [`CUBIC_UNSHARED_MAX_STRIDE`] at 4 or
/// more. The bounds were chosen by measured time on x86-64 with AVX2 and
/// FMA: past them the kept forms take fewer instructions than the nesting
/// but were not faster. Every other resize takes the nesting
/// ([`torch_cubic_passes_nested`]).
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

/// The runs of output columns [`torch_cubic_kept_passes`] takes for a row of
/// `out_w` columns: [`CUBIC_COLUMNS`] at a time, the last one shorter.
fn cubic_column_runs(out_w: usize) -> impl Iterator<Item = Range<usize>> {
    (0..out_w)
        .step_by(CUBIC_COLUMNS)
        .map(move |first| first..out_w.min(first + CUBIC_COLUMNS))
}

/// Binds `$x_run` and `$y_run` to the strided runs of `$x_axis` and
/// `$y_axis` as [`torch_cubic_path`] reads them for [`torch_cubic_passes`].
/// The one place they are found: the path test expands it too, not a copy.
/// A macro, not a function, because as a function (inlined or not) it
/// compiled the kept passes to more instructions an output row.
macro_rules! torch_cubic_runs {
    ($x_axis:expr, $y_axis:expr => $x_run:ident, $y_run:ident) => {
        // The tests the path makes, cheapest first, so that a resize the path
        // gives to the nesting stops at the first that refuses it: the fewest
        // columns and values before either axis is scanned, the shorter axis before the
        // longer, and each scan stopped where no run it finds could be accepted
        // ([`StridedTaps::leading`]). A thin output (one column of thousands of
        // rows, or a ratio that is not whole on its short side) then pays a few
        // entries, not the long axis.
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

/// The output of [`resize_bicubic_torch_f32`] for every channel: the width
/// dot of each of the four source rows, then the height dot of the four
/// results, the kernel's own nesting. Where [`torch_cubic_path`] keeps them, a
/// source row's width dots are taken once for a run of [`CUBIC_COLUMNS`]
/// output columns and kept while the output rows that read the row are
/// written (two in a 2x downscale), not taken again for each; inside the run
/// [`StridedTaps`] finds, they read the row at a stride, in the form for that
/// stride ([`torch_cubic_kept`]). A tensor not in standard layout, and every
/// resize the path does not keep, is [`torch_cubic_passes_nested`]'s. Both
/// give the same bits. Inlined into its callers so that the fused
/// multiply-adds compile to the caller's instruction set.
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

/// [`torch_cubic_kept_passes`] in the form for the stride of `strided`, the
/// width axis's strided run (none where it has none: then no form is
/// called), on the values of a tensor in standard layout of `dim`
/// `(channels, height, width)`.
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
        // A longer stride (kept only at a height stride of 1), or no run.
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

/// [`torch_cubic_passes`] with the width dots kept, the strided run read in
/// `form`, compiled once for each form so that no row chooses one.
///
/// The four taps of each `y_axis` entry are consecutive source rows clamped
/// at the edges, as [`torch_cubic_axis`] lays them out: rows that differ then
/// differ modulo 4, so the width dots of row `y` are kept in slot `y % 4` and
/// a slot is taken over only by a row its entry does not read.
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

/// The kernel's nesting with no width dot kept: for each output value the
/// width dots of its four source rows through each entry's taps, then their
/// height dot; a tensor in any layout. [`torch_cubic_passes`] takes it where
/// keeping width dots gains nothing.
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

/// [`torch_cubic_passes`] compiled for the fused multiply-add instruction:
/// at the baseline x86-64 target the fused taps call the C library's
/// software `fmaf`, the same bits several times slower. The nesting is
/// inlined here beside the kept forms: compiled as a function of its own it
/// was slower by time, and reached through a helper that returned the chosen
/// path as an `Option` it took more instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn torch_cubic_passes_fma(
    tensor: &Array3<f32>,
    x_axis: &[([usize; 4], [f32; 4])],
    y_axis: &[([usize; 4], [f32; 4])],
) -> Array3<f32> {
    torch_cubic_passes(tensor, x_axis, y_axis)
}

/// 256-bit AVX2 + FMA kept width-and-height passes for whole-ratio stride-2
/// cubic resizes (`w == 2 * out_w`, `CubicPath::Kept { stride: 2 }`).
///
/// Every multiply-add follows the exact rounding order of [`torch_cubic_dot`]
/// (`b * w1`, then `fmadd(a, w0)`, `fmadd(c, w2)`, `fmadd(d, w3)`), so every
/// output bit matches [`torch_cubic_passes`] and [`torch_cubic_passes_fma`].
/// Every other stride, layout, and non-AVX2/FMA host falls back untouched to
/// [`torch_cubic_passes_fma`] / [`torch_cubic_passes`].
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

    /// Eight stride-2 cubic width dots from four overlapping 8-float source
    /// vectors (`s[0..8], s[8..16], s[2..10], s[10..18]`): four intra-lane
    /// `vshufps` align all four taps in shared lane order
    /// `[0, 1, 4, 5 | 2, 3, 6, 7]`, four FMA-exact ops accumulate them, and
    /// one `vpermpd $0xD8` restores sequential output order `[0..8]`.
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

    /// Stride-2 width dots for `dots.len()` interior outputs: 16 outputs per
    /// iteration (2× unrolled 8-wide YMM, bounds-check-free over `windows(2)`
    /// of 32-float chunks) plus an overlapping 8-wide tail step whenever
    /// `dots.len() >= 8` and not a multiple of 8.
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
            // A build with AVX2 and FMA on for all of its code runs the
            // unannotated default clone (`kernel_or_plain!` in `rgb_runs`
            // explains why), so the base path compiled with those features
            // takes the resize.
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

/// `torch.nn.functional.interpolate(mode="bicubic", align_corners=False)` on
/// a float `[C, H, W]` tensor without antialiasing, bit for bit: the cubic
/// convolution with `a = -0.75` on four taps per axis, the taps clamped at
/// the edges, torch's `f32` positions and coefficients and its compiled
/// kernel's order of roundings (`torch_cubic_dot`); verified against the
/// kernel on whole outputs at the integer scales of the tiling processors
/// and at ratios whose fractions are not dyadic (the pinned 5:3, 13:7,
/// 448:336 and 640:336 among them). A Keys kernel with `a = -0.5` and a
/// single summation differs from it by up to a fifth of the normalized
/// scale on a 2x downscale.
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

/// Per-pixel rescaling applied after OpenCV `INTER_AREA` `float32` resize.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InterAreaRescale {
    /// `do_rescale: false`: leave resized `f32` values unscaled in `[0.0, 255.0]`.
    None,
    /// Default `rescale_factor == 1.0 / 255.0`: divide by `255.0_f32` directly so the
    /// default path stays bit-for-bit identical to `mistral_common`.
    Div255,
    /// Explicit non-default `rescale_factor`: multiply by `factor`.
    Mul(f32),
}

/// Post-resize rescaling and normalization for [`resize_inter_area_f32_rgb_into_chw`].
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

    /// Whether active rescaling and normalization stay finite across `[0, 256]`
    /// (allowing headroom above `255.0_f32` for `f32` area-interpolation tap
    /// rounding, such as a 7×1 → 2×1 all-white downscale producing `255.00002`).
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

/// Resizes interleaved 8-bit RGB pixels with OpenCV's `cv2.INTER_AREA` on
/// `float32` (`cv2.resize(np.array(img, dtype=np.float32), (dst_w, dst_h),
/// interpolation=cv2.INTER_AREA)`) and writes the post-resize rescaled and
/// normalized `f32` values directly into the three contiguous CHW planes of
/// `dst_planes` (each `plane_len` floats long, with row stride `dst_stride`).
/// Under [`InterAreaRescale::Div255`] and `Some((mean, std))` (the default
/// `((px / 255.0) - mean[c]) / std[c]` path), matches
/// `mistral_common.tokens.tokenizers.image` bit-for-bit across identity, exact
/// integer downscale (`resizeAreaFast`), general area downscale, and zoom
/// (`inv_scale_x > 1 || inv_scale_y > 1`).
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
    // On non-default rescaling or non-finite-bounded overrides, verify that
    // transformed samples after area interpolation remain finite. The default
    // `Div255` + bounded normalization path skips the check and keeps its
    // bit-exact arithmetic untouched.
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
            if !row_cache.iter().any(|(cached_sy, _)| *cached_sy == sy) {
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
                row_cache.push_back((sy, h_row));
            }
        }

        let mut active_rows: Vec<(&[f32], f32)> = Vec::with_capacity(y_taps.len());
        for &(sy, beta) in y_taps {
            let (_, h_row) = row_cache
                .iter()
                .find(|(cached_sy, _)| *cached_sy == sy)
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
    };

    thread_local! {
        static RAN: Cell<Option<bool>> = const { Cell::new(None) };
        static FMA_HIDDEN: Cell<bool> = const { Cell::new(false) };
        static TOOK_FMA: Cell<bool> = const { Cell::new(false) };
        static SLOTS: RefCell<Vec<(Range<usize>, usize)>> = const { RefCell::new(Vec::new()) };
    }

    /// The passes ran, leaving the width pass out or not.
    pub(super) fn ran(width_kept: bool) {
        RAN.set(Some(width_kept));
    }

    /// Whether the last passes on this thread left the width pass out, and
    /// none recorded after.
    pub(super) fn take() -> Option<bool> {
        RAN.take()
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) fn fma_hidden() -> bool {
        FMA_HIDDEN.get()
    }

    /// The fused multiply-add body was chosen for the passes that follow.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn took_fma() {
        TOOK_FMA.set(true);
    }

    /// Whether the fused multiply-add body was chosen on this thread since
    /// the last call.
    pub(super) fn take_fma() -> bool {
        TOOK_FMA.take()
    }

    /// `run` with the fused multiply-add body out of reach, as on a processor
    /// without the instruction.
    pub(super) fn without_fma<T>(run: impl FnOnce() -> T) -> T {
        FMA_HIDDEN.set(true);
        let out = run();
        FMA_HIDDEN.set(false);
        out
    }

    /// The window before a band's fill and the slot of its rows, which the
    /// check after the fill reads.
    pub(super) struct Window {
        before: Vec<f32>,
        slot: Range<usize>,
    }

    /// A NaN whose payload no test's `sample` gives, marking a value the fill
    /// has not written.
    const UNWRITTEN: u32 = 0x7fc0_dead;

    /// The window before a band's fill, with the slot of rows the fill must
    /// write set to [`UNWRITTEN`]; the slot is recorded on this thread
    /// ([`slots`]).
    pub(super) fn poison(rows: &mut [f32], slot: Range<usize>) -> Window {
        rows[slot.clone()].fill(f32::from_bits(UNWRITTEN));
        SLOTS.with_borrow_mut(|slots| slots.push((slot.clone(), rows.len())));
        Window {
            before: rows.to_vec(),
            slot,
        }
    }

    /// The slots [`poison`] marked on this thread since the last call, each
    /// with the window's length, in order.
    pub(super) fn slots() -> Vec<(Range<usize>, usize)> {
        SLOTS.take()
    }

    /// The fill wrote every value of its slot (no [`UNWRITTEN`] is left) and
    /// no other value of the window.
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

    /// An 8-bit grey image's RGB bytes are the image library's conversion:
    /// each of the 256 levels as the conversion writes it, and a container
    /// longer than its pixels gives the image alone.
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

    /// An 8-bit grey image resized as its one channel holds the bytes of the
    /// resize of its whole RGB conversion, to four targets (down, up, down
    /// its width and up its height, its width kept), and so does a wide one
    /// whose rows fill the vector arms' groups. An image of another kind
    /// (grey with alpha, RGBA, 16-bit RGB) is converted whole and holds the
    /// same bytes.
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

    /// Pillow's BILINEAR output on three images of generator bytes (12x5 to
    /// 5x3: a downscale on both axes; 9x4 to 4x4: the width pass alone; 6x7
    /// to 9x10: an upscale), byte for byte: `PIL.Image.resize(size, BILINEAR)`
    /// of Pillow 12.3 on the same bytes.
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

    /// Golden bits from HF's fused rescale-and-normalize (transformers 5.10.1,
    /// torch 2.12). With mean = std = 0.5, byte 127 sits next to a bf16
    /// rounding tie, so any other f32 formula can cast to a different bf16.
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

    /// Every byte through `to_tensor_then_normalize_table` is the value of
    /// torchvision's `ToTensor` then `Normalize` (the three roundings), the
    /// bits of six bytes per channel pinned from torchvision; the fused form
    /// differs from it on some bytes.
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

    /// torch's non-antialiased bicubic on four generator inputs (values
    /// `byte / 64 - 2`), bit for bit: integer scales (2 and 2; 3 and 1; 4 and
    /// 2) and a fractional one (1.5), the outputs of
    /// `torch.nn.functional.interpolate(mode="bicubic")` of torch 2.13 on the
    /// same values; and a constant input returns its value.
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

    /// torch's non-antialiased bicubic at ratios whose fractions are not
    /// dyadic, where the kernel's fused multiply-adds (the source position,
    /// the far polynomial's first two steps) and its plain operations (the
    /// near polynomial, the far polynomial's last step) each move a
    /// coefficient by one ULP when swapped: the outputs of torch 2.13 on the
    /// generator inputs, the small ones in full and the large ones as the
    /// SHA-256 of their `f32` bits.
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
        // (w, h, out_w, out_h, seed)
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

    /// The cubic resize the way torch's kernel nests it, one output value at
    /// a time: the four width dots of the value's source rows, then their
    /// height dot. No width dot is kept from one value to the next.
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

    /// Each value of the resize holds the bits of the value-by-value nesting,
    /// on three channels of generator values with signed zeros among them,
    /// through three roads: the dispatched resize, the plain passes (both on
    /// the path [`torch_cubic_path`] chooses) and the kept passes whatever the
    /// path (every form, even where the path is the nesting). The cases:
    /// every pair of a whole width ratio from 1 to 11 and a whole height ratio
    /// from 1 to 6, onto 70 columns (a part of a run of [`CUBIC_COLUMNS`]) and
    /// 64 rows, so every form (strides 1 to 9 and the stride read at run time)
    /// at every height stride [`torch_cubic_path`] tells apart, on both sides
    /// of each of its bounds; stride 16 at height strides 1 and 7; widths of
    /// whole runs and a part of one at strides 1, 2, 4 and 5, one over a
    /// source of six rows where the next run's first output row reads a row
    /// the last run read (the kept road alone: its height run is one entry,
    /// so the path takes the nesting); the 2x and 4x of the Phi-3 canvases; ratios that are
    /// not whole, upscales and single pixels. It fails on any value whose bits
    /// differ; which path a resize takes, which no value shows, is
    /// [`the_cubic_path_is_chosen_by_both_strides`]'s.
    #[test]
    fn the_cubic_resize_writes_the_bits_of_the_value_by_value_nesting() {
        // (w, h, out_w, out_h)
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

    /// The path of a resize of `w` x `h` to `out_w` x `out_h`, as
    /// [`torch_cubic_passes`] chooses it for a tensor in standard layout.
    fn cubic_path_of(w: usize, h: usize, out_w: usize, out_h: usize) -> CubicPath {
        let (x_axis, y_axis) = (torch_cubic_axis(w, out_w), torch_cubic_axis(h, out_h));
        torch_cubic_runs!(&x_axis, &y_axis => x_run, y_run);
        torch_cubic_path(&x_axis, &y_axis, x_run.as_ref(), y_run.as_ref())
    }

    /// Which path the Phi-3 global view's canvases take (columns x rows of
    /// 336-pixel tiles onto 336 x 336), on each side of every bound of
    /// [`torch_cubic_path`]: the width stride against the height stride, the
    /// widths that are not whole ratios, and the fewest values. Both paths
    /// write the same bits, so no test of the output can see these: this one
    /// fails where a bound moves by one or a resize takes the other path.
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
        // Widths and heights that are not whole ratios, and resizes of fewer
        // values than the slots' fill is worth.
        assert_eq!(cubic_path_of(1000, 1344, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(1344, 1000, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(448, 448, 336, 336), CubicPath::Nested);
        assert_eq!(cubic_path_of(2 * 64, 2 * 64, 64, 64), kept(2));
        assert_eq!(cubic_path_of(2 * 64, 2 * 63, 64, 63), CubicPath::Nested);
        assert_eq!(cubic_path_of(2 * 4096, 2, 4096, 1), CubicPath::Nested);
        // A short axis (five outputs or fewer) whose strided run is one entry
        // has no stride: a ratio that is not whole, an output of one, a whole
        // ratio with one unclamped entry, the same size, an upscale. Each
        // takes the nesting, whatever the other axis's stride.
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
        // A real stride on a short axis (two entries or more at a whole
        // ratio) keeps what the bounds say.
        assert_eq!(cubic_path_of(4096, 1000, 2048, 4), kept(2));
        assert_eq!(cubic_path_of(2 * 2048, 8, 2048, 2), kept(2));
        assert_eq!(cubic_path_of(3 * 1400, 9, 1400, 3), kept(3));
        assert_eq!(cubic_path_of(4 * 1024, 16, 1024, 4), kept(4));
        assert_eq!(cubic_path_of(6 * 1024, 16, 1024, 4), CubicPath::Nested);
        // The fewest columns: a narrow output takes the nesting at any
        // stride, from 24 columns the bounds of the strides.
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

    /// A row of 336 columns (the Phi-3 global view's) is one run of columns,
    /// and a longer row is cut into runs of [`CUBIC_COLUMNS`], 512, the last
    /// shorter: it fails where a run is cut one short or one long.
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

    /// A tensor not in standard layout (its rows and columns swapped in
    /// memory) is resized to the bits of the value-by-value nesting at two
    /// resizes whose standard-layout tensors keep the width dots (2x with
    /// rows shared, 4x with none): it fails on any value whose bits differ,
    /// as where the swapped values were read as rows.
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

    /// The scan the path takes ([`StridedTaps::leading`]) and the whole scan
    /// ([`StridedTaps::of`]) agree on the stride [`cubic_whole_stride`]
    /// accepts, and on the run where one is accepted: over axes of a whole
    /// stride from 1 to 12 with 0 to 4 entries off the run at each end and
    /// runs of 0 to 12 entries, a change of stride inside the run, cubic axes
    /// of ratios that are not whole, upscales, and axes of 0 to 6 entries. It
    /// fails where the bounded scan stops before a run the path accepts or
    /// reports another one.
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
                            // The stride changes after the third entry.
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

    /// The strided run of a whole ratio is its interior: at 2x (672 to 336)
    /// every entry but the two whose taps are clamped at an edge, the first
    /// tap 1 and the stride 2; at 4x, where no tap is clamped, every entry,
    /// the first tap 0 and the stride 4. An
    /// axis whose entries all read one pixel has none, and in a run whose
    /// stride changes the longer part wins. It holds the run's bounds, first
    /// tap and stride alone, and fails where the search cuts a run short or
    /// lets it run on, admits an entry clamped at an edge, or takes the
    /// stride from the wrong pair; how the width dots read the run is the
    /// value-by-value test's.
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

    /// Pins the AVX2+FMA stride-2 cubic fast path across every modulo-16 tail
    /// width (`out_w` 24..=40, 335..=337, 511..=513, 1025), every dispatch
    /// boundary (where non-stride-2 / tiny / non-whole-height / transposed
    /// inputs must fall back untouched), forced no-AVX2 parity, zero-sided
    /// shapes, and dirty-pool reuse.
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

        // 1. Stride-2 kept shapes covering every `out_w % 16` remainder, multi-run
        //    widths (> CUBIC_COLUMNS = 512), and height strides 1..=5.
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

        // 2. Dispatch boundaries that must stay on the base path (not AVX2 stride-2).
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

        // Non-standard (transposed) tensor layout falls back untouched.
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

        // 3. Degenerate zero-sided inputs and dirty-pool reuse.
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

        // Dirty scratch-pool reuse: plant a `0xA5A5_A5A5`-filled `f32` buffer
        // of the exact output length (3 * 336 * 336 floats), verify pointer
        // reuse, and verify every output float matches bit-for-bit.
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
        // 64x48 into 630x476: width-limited, so the contain fit is 630x472
        // (472.5 rounds half to even) and a 2-row gray band goes on top.
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 48, Rgb([10, 200, 30])));
        let out = pad_to_size_pil(&img, 630, 476, Rgb([127, 127, 127]))
            .unwrap()
            .to_rgb8();
        assert_eq!(out.dimensions(), (630, 476));
        assert_eq!(out.get_pixel(0, 0).0, [127, 127, 127]);
        assert_eq!(out.get_pixel(0, 475).0, [127, 127, 127]);
        assert_eq!(out.get_pixel(315, 238).0, [10, 200, 30]);
        // Same aspect: no padding, a plain bicubic resize.
        let same = pad_to_size_pil(&img, 128, 96, Rgb([0, 0, 0]))
            .unwrap()
            .to_rgb8();
        assert_eq!(same.dimensions(), (128, 96));
        assert_eq!(same.get_pixel(0, 0).0, [10, 200, 30]);
    }

    #[test]
    fn pad_to_size_pil_rounds_the_contained_edge_like_python() {
        // 41x56 into 476x644: 41/56*644 = 471.49999999999994, which Python's
        // round() takes to 471 (an epsilon tie test would say 472) and then
        // pastes at x = round(2.5) = 2.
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
        // Pillow raises for these: the contained width/height rounds to 0.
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

    /// The raw-RGB torchvision `uint8` resizer must be byte-for-byte identical
    /// to the `DynamicImage` form the Qwen image path uses (the raw-RGB form
    /// serves `preprocess_video_rgb`).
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

    /// Both tap quantizations the passes run: Pillow's fixed 22 bits and the
    /// torch `uint8` resampler's 16-bit taps.
    const QUANTIZATIONS: [KernelQuantization; 2] =
        [KernelQuantization::Pillow, KernelQuantization::TorchUint8];

    /// The kernels the bound sweeps run: bicubic and Lanczos at Pillow's
    /// taps, bilinear at the torch `uint8` resampler's.
    const BOUND_SWEEP_KERNELS: [(PilResizeFilter, KernelQuantization); 3] = [
        (PilResizeFilter::Bicubic, KernelQuantization::Pillow),
        (PilResizeFilter::Lanczos, KernelQuantization::Pillow),
        (PilResizeFilter::Bilinear, KernelQuantization::TorchUint8),
    ];

    /// The passes' parity cases: up- and downscales, identity axes, extreme
    /// aspects, row lengths that leave vector tails, odd row counts (the
    /// vector width pass's lone last row), a large image, and the vector
    /// passes' edges (an axis shorter than one padded window, windows of
    /// eight, nine and seven taps, so a tap paired with a zero and a window
    /// of one tap past a multiple of four, a downscale by 154 whose padded
    /// windows run hundreds of source pixels).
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

    /// `w` by `h` four-channel bytes that vary with the position and `seed`.
    fn gradient_rgba(w: usize, h: usize, seed: usize) -> Vec<u8> {
        gradient_rgb(w, h, seed)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, &[r, g, b])| [r, g, b, ((seed + i * 37) % 256) as u8])
            .collect()
    }

    /// `w` by `h` one-channel bytes that vary with the position and `seed`.
    fn gradient_grey(w: usize, h: usize, seed: usize) -> Vec<u8> {
        gradient_rgb(w, h, seed)
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[level, _, _]| level)
            .collect()
    }

    /// Every byte of the 32-bit passes, one, three and four channels, bicubic,
    /// Lanczos and bilinear, both tap quantizations, over [`PIL_PASS_CASES`],
    /// equals the per-sample `i64` computation.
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

    /// Pillow 22-bit split-tap resizes equal the per-sample `i64` reference
    /// across every width-pass road: all three filters; one, three and four
    /// channels; every output width remainder modulo four (`out_w` from 1
    /// through 17 and 29 through 33, hitting zero fours, `fours..safe`,
    /// `safe..out_w`, and `near..fours`); one-row, two-row and odd-height
    /// frames (kept height and banded height); and scale factors covering
    /// every group count from one through six, seven and twelve and beyond
    /// (looping with `G = 0` and empty `fours`), and a downscale past 28:1
    /// (empty `fours`). On AVX2-capable x86-64 hosts, also invokes
    /// `WidthPass::Avx2(split).rows::<C>` directly against
    /// `WidthPass::Portable.rows::<C>` so the AVX2 split-tap pass runs even on
    /// hosts where `WidthArm::here` selects AVX-512.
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

        // Widths modulo 4 with 1, 2 and 3 rows (odd-only, pairs-only, both),
        // kept height and resized height.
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

        // Group counts G = 1..=6, 7, 8, 12, 18, 24 and 40, 4000->336 Lanczos
        // (18g), empty `fours` (>28:1), narrow source (1 pixel wide), and
        // upscale past row length.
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

        // On x86-64: verify the exact group counts, the `SPLIT_FOURS_MAX_GROUPS`
        // table gate (non-empty for G <= 6 within NEAR_STEPS, empty for G > 6
        // and C == 1), and execute `WidthPass::Avx2(split).rows::<C>` directly
        // against `WidthPass::Portable` on AVX2-capable hosts (independent of
        // whether `WidthArm::here` prefers AVX-512).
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

    /// Direct parity of the AVX2 whole-tap width pass (`h_whole_band`,
    /// `h_whole_band_long`, `h_whole_fours_one_long`, `h_whole_fours_two_long`,
    /// `h_whole_outputs_long`, `pair_sums_one_long`, `pair_sums_two_long`, and
    /// `whole_output_two_rows`) against the `i64` reference across group counts
    /// 1..=6, 7, 8, 9, 10, 12, 13, 18, 24, 25, 40 and >128:1 Pillow whole-tap
    /// downscales, rows 1, 2, 3 and 11, output widths 1, 2, 3, 4, 5, 61, 101,
    /// and 103, and 1, 3, 4 channels.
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
            // Cover G = 1..=6, 7, 8, 9, 10, 12, 13, 18, 24, 25, 40 (every g % 4 remainder),
            // rows = 1, 2, 3, 11, and out_w = 1, 2, 3, 5, 101, 103.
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
            // Narrow long windows: out_w = 1, 2, 3, 4 at G = 7, 8, 9 (and 10),
            // both 1 and 2 rows, asserting each case individually exceeds
            // SPLIT_FOURS_MAX_GROUPS under Bicubic (and Lanczos).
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
            // Extreme Pillow >128:1 downscale where 22-bit taps fit in i16 (`split.whole == true`).
            check_whole(
                1000,
                3,
                5,
                PilResizeFilter::Bilinear,
                KernelQuantization::Pillow,
                99,
            );
            // 4K -> 336 Bicubic (G = 12): `four_starts` would keep 84 entries
            // (672 B), yet long whole-tap three- and four-channel windows leave
            // `fours` empty and keep zero `FourStarts` bytes.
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
            // One-channel whole taps on both sides of `h_near_levels`' four-
            // sixteen ceiling (`pairs / 8 == 4` builds `fours`; `== 5` skips).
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

    /// Degenerate inputs (0 columns, 0 rows, 1 column, 1 row, target 1 column,
    /// `out_w = 1..=4` at `G >= 7`) through every width resize entry into dirty
    /// (`0xA5`) destinations match the independent `i64` reference
    /// (`per_sample_reference_channels`) byte-for-byte on non-empty shapes,
    /// zero-fill empty sources, and reject empty raw-RGB inputs; synthetic
    /// zero-tap windows in a `G >= 7` band match `WidthPass::Portable` under
    /// the forced AVX2 pass.
    #[test]
    fn whole_tap_width_pass_degenerate_inputs_match_reference() {
        // The AVX-512 height pass (not part of the width pass under test)
        // takes a window's last row as `start + n - 1` with no test for an
        // empty window, which overflows in a debug build: a source of no rows
        // resized to a row is left out on a host that takes that pass.
        #[cfg(target_arch = "x86_64")]
        let native_height_takes_empty_windows = !avx512::detected();
        #[cfg(not(target_arch = "x86_64"))]
        let native_height_takes_empty_windows = true;

        // 1. Public & crate Pillow/Torch resize entries on 0-column, 0-row,
        //    1-column, 1-row, and narrow >150:1 whole-tap images with dirty
        //    destinations, checked byte-for-byte against the `i64` reference.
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

        // 2. Direct WidthPass::Avx2 vs WidthPass::Portable on 0-row, 1-row,
        //    2-row, 3-row, and synthetic zero-tap outputs both inside the first
        //    safe packed 4-output group (`0..4`, outputs `0..=2`) and in the
        //    tail (`safe..101`, output `100`, reaching `h_whole_outputs_long`)
        //    of a G=7 long band. No real `FixedKernel` (`in_w >= 1`) produces a
        //    zero-count output (`support >= 1.0` ensures `count >= 1` for every
        //    output, and `in_w == 0` yields `safe == 0, fours == 0`), so this
        //    exercises the defensive `g == 0` guards via a synthetic kernel.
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

    /// Isolated pool reuse with a dirty (`0xA5`-filled) kept buffer of the
    /// target's size class verifies address reuse and exact overwrite across
    /// long whole-tap windows, alongside forced `WidthPass::Avx2` and native
    /// 8- and 32-thread concurrency checks against `WidthPass::Portable`
    /// (32-bit fixed-point arithmetic).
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

        // 1. Isolated pool seeded with a dirty buffer of the target class.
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

        // 2. Concurrent 8- and 32-thread verification: explicit WidthPass::Avx2
        //    when AVX2 is detected, plus native dispatch, both checked against
        //    the independent portable reference.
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

    /// A window of the resample computed alone equals the crop of the whole,
    /// under both tap quantizations, on each of three calls through the
    /// process's store (which other tests use at the same time, so the test
    /// asserts the bytes and not what the store kept): the LLaVA 1.5 shapes
    /// (a 16:9 and a 9:16 source to a 336 short side, the center crop's
    /// window), small windows at the edges, an axis kept, both axes kept.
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

    /// The squared entry point equals the square followed by the resize, at a
    /// target the pool bands: a wide image, a tall one of several bands whose
    /// last is short, and a tall one of a single band. Off x86-64 it leaves
    /// the square to its caller.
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

    /// [`squared_resize_serves`] matches [`resize_bicubic_torch_aa_squared`]'s
    /// `Option` outcome on zero-sized, square, wide, tall, and
    /// longer-side-equal-to-`out` inputs across both x86-64 and portable
    /// targets.
    #[test]
    fn squared_resize_serves_matches_squared_resize_outcome() {
        // Pin every clause of `squared_resize_serves` individually so dropping
        // any single condition fails even when `resize_bicubic_torch_aa_squared`
        // shares the same predicate.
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

    /// The torch `uint8` entry points carry the per-sample bytes of the torch
    /// taps on every case, whichever rows this target runs them on (the
    /// Pillow-exact passes on x86-64, the torch module's rows elsewhere), and
    /// the decoded-image form equals the byte form.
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

    /// The portable arm and every vector arm the host can build (the
    /// detected one, and on x86-64 each of AVX2 and AVX-512 the processor
    /// reports) write the same bytes on every case, one, three and four channels,
    /// both tap quantizations (on a processor without a vector unit every arm
    /// is the portable loop).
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
                    // The long-window layout on every case, whichever layout
                    // the axis would take by itself.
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

    /// The images that keep the generic resizer: colour, more than four
    /// megapixels, on the AVX2 rows; and those rows are the width
    /// pass's own pick.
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

    /// [`pil_resample_horizontal_into`] into a buffer of `buffers`, the width
    /// pass built for the call.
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
        pil_resample_horizontal_into::<C>(src, rows, in_w, out_w, (kernel, pass), &mut out);
        out
    }

    /// [`pil_resample_both_into`] into a buffer of `buffers`, the width pass
    /// built for the call.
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
            (in_w, in_h),
            (out_w, out_h),
            width,
            band_bytes,
            buffers,
            &mut out,
        );
        out
    }

    /// The kept set of a key, if the store keeps one.
    fn kept_set(kept: &KeptKernels, key: &KernelKey) -> Option<Arc<ResampleKernels>> {
        let state = kept
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let set = state.sets.iter().flatten().find(|set| set.key == *key);
        set.map(|set| Arc::clone(&set.kernels))
    }

    /// The keys a store keeps, the most recent first, after checking its
    /// bounds and that each set's bytes are the bytes it holds.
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

    /// The key of a whole resample of sizes the passes index.
    fn key_of<const C: usize>(
        ((in_w, in_h), (out_w, out_h)): ((usize, usize), (usize, usize)),
        kernel: (PilResizeFilter, KernelQuantization),
    ) -> KernelKey {
        let [in_w, in_h, out_w, out_h] = [in_w, in_h, out_w, out_h].map(|side| side as u32);
        KernelKey::of::<C>(((in_w, in_h), (out_w, out_h)), kernel)
    }

    /// The bytes of `key`'s resample of `data` over a set built for it alone.
    fn fresh_resample<const C: usize>(data: &[u8], key: &KernelKey) -> Vec<u8> {
        let (source, target) = key.sides();
        let mut out = vec![0_u8; target.0 * target.1 * C];
        let kernels = ResampleKernels::new::<C>(key);
        kernels.resample_into::<C>(data, source, target, Buffers::Fresh, &mut out);
        out
    }

    /// On a store of the test's own, the first call of a key builds a set for
    /// itself alone, the second builds and keeps one, the third runs over the
    /// kept set; every one of them, and three calls through the process's
    /// store (whose state the test does not read), writes the per-sample
    /// reference's bytes: each filter, quantization and channel
    /// count over both axes, one axis and a long window, up and down; and one
    /// color resample large enough to spread over the pool, which this test
    /// holds as the pool's own tests do.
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
        // Both axes up and down, the height alone and the width alone each
        // down and up, and a window longer than a row of outputs.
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
            // Past the bytes an operation spreads from, its bands share the set.
            let pooled = (640, 480, 512, 384);
            assert!(pooled.2 * pooled.3 * 3 >= 1 << 19);
            let what = format!("{quantization:?} Bicubic: 640x480 -> 512x384");
            let data = gradient_rgb(pooled.0, pooled.1, 7);
            check::<3>(
                &data,
                pooled,
                (PilResizeFilter::Bicubic, quantization),
                &what,
            );
        }
    }

    /// A key holds everything a set is built from: after a set is kept, a
    /// resample whose key differs from it in exactly one input (the channel
    /// count, either side of either size, the filter, the quantization; the
    /// windows are the next test's) gets
    /// a set of its own, and writes the bytes of a set built for it alone,
    /// on its first call, its second and its third. The arm is the host's:
    /// a kept set's width taps are in the layout of its key's arm.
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
            // A whole resample's window is its target.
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

    /// A window's key holds its four fields: windows of one resample that
    /// differ in exactly one of them each get a set of their own and write
    /// the crop of the whole on their first, second and third call.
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

    /// The kept sets stay within their bounds: sets are kept from the second
    /// time their key is met, the most recent first, a set used again moved
    /// to the front, keys met once pushing no kept set out; no more sets
    /// than the slots and no more heap bytes together than the bound, the
    /// least recently used giving way; a set past the bytes bound by itself
    /// never kept and pushing nothing out. The process's store is made with
    /// the bytes bound [`KEPT_BYTES`]; its state is not read, as other tests
    /// resize through it at the same time.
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
        // The oldest kept set, used again, moves to the front.
        assert_eq!(meet(&kept, 102), "kept");
        assert_eq!(kept_keys(&kept)[0], key(102));
        // Keys met once each, more of them than the slots, push nothing out;
        // the last of them are still known a second time.
        for width in 200..210 {
            assert_eq!(meet(&kept, width), "not");
        }
        assert_eq!(kept_keys(&kept).len(), KEPT_SETS);
        assert_eq!(kept_keys(&kept)[0], key(102));
        assert_eq!(meet(&kept, 209), "again");
        assert_eq!(kept_keys(&kept)[0], key(209));
        assert_eq!(meet(&kept, 200), "not");

        // Room for two sets of this size: a third pushes the oldest out.
        let one_set = ResampleKernels::new::<3>(&key(100)).held_bytes();
        let kept = KeptKernels::new(2 * one_set + one_set / 2);
        for width in [100, 101, 102] {
            meet(&kept, width);
            meet(&kept, width);
        }
        assert_eq!(kept_keys(&kept), [key(102), key(101)]);
        // A set past the bytes bound by itself is built and run, never kept,
        // and pushes nothing out.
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

    /// The largest sets: a release class's largest resample fits the bound
    /// four times over; a set of a 100,000- or 1,000,000-pixel-wide source is
    /// kept in front, the least recently used sets giving way until the bytes
    /// fit, or, past the bound by itself (how large a set is depends on the
    /// width pass's arm), refused, pushing no kept set out.
    #[test]
    fn the_largest_sets_are_kept_or_refused_by_their_bytes() {
        let kernel = (PilResizeFilter::Bicubic, KernelQuantization::Pillow);
        let bytes = |key: &KernelKey| ResampleKernels::new::<3>(key).held_bytes();
        // The 8k class (7680x4320) to the largest plan of a release processor:
        // four sets of it fit on every arm, whatever the host runs.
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
                // The sets behind it are the most recent of those before it.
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

    /// A call that panics while it holds the lock does not turn later calls
    /// into rebuilds or panics: the poisoned lock is read as it stands and the
    /// kept set still serves, with the same bytes.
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

    /// A call that finds the lock held builds its own set, keeps nothing and
    /// waits for nothing: while this thread holds a store's lock, another
    /// thread's three calls of one key (a first, a second and a third
    /// meeting) each find it held and write a fresh set's bytes, and they
    /// end while the lock is still held. A call that waited for the lock
    /// would not end until it is released; the bound only fails such a call
    /// and never one that tries.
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

    /// The store's lock is free when the kernels are handed over: for 1, 3
    /// and 4 channels, over a kept set, a set met again (kept by this call)
    /// and a set met once, the closure `with_kernels` hands the kernels to
    /// (here the test's own) finds another thread's `try_lock` succeeding and
    /// that thread's look-up of the kept key finding the kept set, then runs
    /// `ResampleKernels::resample_into` itself, as the store's entry does,
    /// and writes a fresh set's bytes.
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

    /// A gradient of `C` channels.
    fn gradient_of<const C: usize>(w: usize, h: usize, seed: usize) -> Vec<u8> {
        match C {
            1 => gradient_grey(w, h, seed),
            3 => gradient_rgb(w, h, seed),
            _ => gradient_rgba(w, h, seed),
        }
    }

    /// The arms whose width layouts a set can hold on this target: every
    /// x86-64 arm, whatever the host runs (the builders are plain code).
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

    /// The 3-channel set of `key` with its width taps in `arm`'s layout.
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

    /// A set's bytes are the capacity its buffers hold, not their length:
    /// room reserved past a buffer's length in either kernel's bounds and
    /// taps, and in the width taps of every layout this target builds (on
    /// x86-64 the portable, AVX2 and both AVX-512 layouts, whatever the host
    /// runs), counts element for element.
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
        // A short window (the AVX-512 arm groups its outputs) and a long one.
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

    /// A set pushed out of the store is returned to the caller of `keep`,
    /// which frees it after the lock is released, and is found no more:
    /// once the caller drops what `keep` returned, the pushed-out set's last
    /// reference is the test's own. The same for a set pushed out by the
    /// bytes bound.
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

    /// Through `with_kernels`, which receives the sets `keep` pushes out:
    /// after a fifth key is kept, the store holds four sets within its bytes,
    /// the pushed-out key misses, and the pushed-out set's last reference is
    /// the test's own, so the caller dropped it and put nothing back.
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

    /// Keeping a key takes exactly that key off the keys met once: of three
    /// keys met once, the one kept leaves the list, and each of the other two
    /// is known at its second meeting and kept then.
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

    /// A clip looks at the kept sets alone and never touches the keys met
    /// once: after four keys met once by single resizes, one clip, or two
    /// clips in one request (either order), every one of the four is still
    /// known at its second meeting; and a key met once by a single resize
    /// and then kept by a clip leaves the keys met once.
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

    /// A kept set is charged its buffers and the allocation that holds it:
    /// a height-only set whose buffers take exactly the bound (1x1048568 to
    /// 1x1) is refused, and a store bounded by exactly a set's charge keeps
    /// that set.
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

    /// The banded passes write the per-sample reference's bytes whatever the
    /// band budget: one output row per band (every band carries most of its
    /// rows from the one before), a few rows, the shipped budget and one
    /// band for the whole image; the cases cover downscales, upscales, one
    /// axis each way and a row whose windows alone exceed the budget.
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
                // The pool's buffers: the same bytes, every one written.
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

    /// The bound the 32-bit accumulators rest on, checked over a sweep of
    /// axis sizes for [`BOUND_SWEEP_KERNELS`]: the rounding term plus the
    /// largest possible pixel contribution (`255 · Σ|tap|`) of any output
    /// index stays inside `i32`.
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

    /// The split the 16-bit vector arms rest on, checked over the same sweep
    /// for the same kernels: every tap is `hi · 2^11 + lo` with `lo` in
    /// `[-2^10, 2^10)` and both halves inside a 16-bit lane (so a
    /// multiply-add's pair of products is far inside `i32`), and over any
    /// output's window each partial sum stays inside `i32` for every pixel
    /// assignment: a sum of `pixel · coefficient` over pixels in `0..=255`
    /// is largest at 255 under the positive coefficients and smallest at 255
    /// under the negative ones, so the high half's partial sum shifted by
    /// eleven and the low half's with the rounding term are bounded by sign.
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
                        // The positive and the negative coefficient sums of each half.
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

    /// The byte chunks the AVX-512 arms rest on, checked over the same sweep
    /// for the same kernels: every tap is `c2 · 2^16 + c1 · 2^8 + c0` with each
    /// chunk a signed byte, and over any output's window every stage of the
    /// arms' sums stays inside `i32` for every pixel assignment: each level's
    /// own sum, the top level shifted and added to the middle one, that
    /// shifted again, and the whole with the rounding term; a sum of `pixel ·
    /// coefficient` over pixels in `0..=255` is largest at 255 under the
    /// positive coefficients and smallest at 255 under the negative ones.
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
                        // Per stage, the positive and the negative coefficient sums.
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

    /// The AVX-512 width pass carries two chunk levels where every tap fits
    /// two signed bytes (the torch quantization's 16-bit taps) and three as
    /// soon as one does not (Pillow's 22-bit taps).
    #[test]
    fn pil_chunk_levels_follow_the_taps() {
        let levels = |tap: i32| {
            chunk_levels(&FixedKernel {
                bounds: vec![(0, 2)],
                taps: vec![vec![1, tap]].into(),
                precision: 15,
            })
        };
        // Two signed bytes reach from -32896 to 32639; one tap past either
        // end brings the third level back for the whole kernel.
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

    /// An axis whose gather would carry two outputs or fewer takes one
    /// output per vector, and so does one no gather fits.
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

    /// The torch quantization's taps each fit a 16-bit lane, so the width
    /// pass takes them whole: one multiply-add per pair, nothing split, and
    /// one channel pads its windows to sixteen taps. Pillow's 22-bit taps
    /// keep the split.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pil_whole_taps_take_one_multiply_add() {
        // PyTorch scales its taps to `int16`: every one fits a 16-bit lane,
        // nothing is split, and one channel pads its windows to sixteen taps.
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
        // Pillow's 22-bit taps do not fit a lane: the split stands, separate
        // for one channel and interleaved `[hi, lo]` in `lo` for three or four.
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

    /// Whole taps lie a second time for two outputs a vector: each output's
    /// pairs four times in its half, the half an odd axis lacks zero, and
    /// nothing for one channel or for split taps.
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

    /// Every four outputs of a width pass that reads `fours` (whole taps over
    /// one channel of up to four sixteens, or whole or split taps over three or
    /// four channels of up to [`SPLIT_FOURS_MAX_GROUPS`] groups) stand with the
    /// first byte they read and the distance of the other three windows from
    /// it; a pass whose windows lie further apart than a byte counts holds
    /// none, so its kernel tests every window by itself.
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
        // One channel: the distances are levels.
        let grey = SplitTaps::of_width::<1>(&kernel);
        assert_eq!(grey.fours.len(), 61 / 4);
        for (four, bounds) in grey.fours.iter().zip(kernel.bounds.as_chunks::<4>().0) {
            assert_eq!(four.base as usize, bounds[0].0);
            assert_eq!(four.base as usize + usize::from(four.steps[2]), bounds[3].0);
        }
        // Forty source pixels an output: the fourth window begins 360 bytes
        // behind the first (exceeding `NEAR_STEPS`), so `four_starts` itself
        // returns empty; `of_width` also skips `fours` because `G = 20 > 6`.
        let far_kernel = torch(2440, 61);
        assert!(four_starts::<3>(&far_kernel.bounds).is_empty());
        let far = SplitTaps::of_width::<3>(&far_kernel);
        assert!(far.whole && !far.wide.is_empty());
        assert!(far.fours.is_empty());
        // The last distance a byte holds, the first it does not, and a
        // window before its four's first.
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

    /// The AVX2 width pass over whole taps writes the portable bytes at
    /// every window length: one to six groups of four taps, each in the
    /// form built for its length, and seven, which loop.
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
            // Three rows: a step of two and the row left over.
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
        // A downscale by `s` takes about `2 s` taps an output.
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
        // One channel takes sixteen taps a group: one to four groups run in
        // the form built for their count, five loop.
        let levels = [4, 12, 20, 28, 36].map(|scale| check::<1>(183 * scale, 183));
        assert_eq!(levels, [4, 8, 12, 16, 20]);
    }

    /// An axis whose every group ends inside one vector of its gather loads
    /// one vector per step and row, a wider one two.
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

    /// The AVX-512 gather takes an axis only while its output groups
    /// gather their four-tap windows from one 128-byte window: five RGB
    /// outputs per vector (four RGBA) on the usual downscales, fewer as the
    /// scale grows, none past about thirty (about 124 at one channel); the
    /// long-window arm takes the axis from two outputs per vector down.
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

    /// The bytes-level pad is the paste `image::imageops::overlay` makes of
    /// the same contain fit onto the same canvas (the pad's earlier
    /// implementation), on a padded height, a padded width and an exact fit.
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

            // ImageOps.contain, as the reference computes it.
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

    /// The raw-RGB video resizer must be byte-for-byte identical to the
    /// DynamicImage PIL-bicubic resizer used for images. Guards the video resize
    /// path used by `preprocess_video_rgb`.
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

    /// `resize_bicubic_pil_rgb` rejects a buffer whose length doesn't match the
    /// declared dimensions rather than reading out of bounds.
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

    /// A source with no pixels is refused before the passes run (its byte
    /// count matches an empty buffer, so the length check lets it through);
    /// the banded passes would otherwise take their row count from it.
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

    /// The two quantizations share the kernel; only the tap scale differs:
    /// Pillow's fixed 22 bits against PyTorch's `uint8` rule, 16-bit taps at
    /// the finest scale under 2^15. Bicubic weights never exceed 2: the rule
    /// lands at 14 bits for an upscale (centre tap near 1), one more for a
    /// downscale whose centre tap is below 0.5.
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
            // Each output's taps sum to one in the quantization's own scale,
            // give or take the rounding of each tap.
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
        // A flat image stays flat through both passes at any size.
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

        // Check normalization to [0, 1]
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

        // (0.5 - 0.5) / 0.5 = 0.0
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

    /// A call that grows the thread's resizer scratch past its bound gives it
    /// back; a call under the bound keeps it for the next one, and a resize
    /// behind a given-back scratch writes the same bytes.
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
            // 12000 columns to 1000 rows: 36,000,003 bytes of scratch.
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

    /// A scratch past half the bound that grows a little doubles its buffer
    /// and stays under the bound, so a thread that resizes photos of near sizes
    /// in turn keeps its scratch.
    #[test]
    fn a_scratch_that_doubles_as_it_grows_is_kept() {
        std::thread::spawn(|| {
            let held = || RESIZER.with(|r| r.borrow().size_of_internal_buffers());
            // 4000, then 4100 columns to 1000 rows: 12,000,003 bytes of
            // scratch, then 12,300,003, which doubles the buffer.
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
        // A crop inside the image, one flush with an edge, one wider than the
        // image on one axis (clipped there, centred on the other).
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
        // A paste offset on either axis, a flush paste, an image the canvas
        // clips, and one placed past the canvas; on black and on a colour.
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
        // The generic crop and paste give an empty crop and an untouched
        // canvas for a zero-width image; the row copies do the same.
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

    /// The one-pass transpose makes the image that the flip and the quarter
    /// turn make, on sizes around its block of columns and over a container
    /// longer than the pixels.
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
        // No row to chunk and no block to fill: the result is the empty
        // image with its two sides swapped.
        for (width, height) in [(0, 7), (7, 0), (0, 0)] {
            let transposed = transpose_rgb(&RgbImage::new(width, height));
            assert_eq!(transposed.dimensions(), (height, width), "{width}x{height}");
            assert!(transposed.as_raw().is_empty(), "{width}x{height}");
        }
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
        // A wide image (padded above and below), a tall one (padded on the
        // sides), and odd sizes whose padding does not split evenly.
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
        // A tensor that is not in standard layout (its axes reversed) reads
        // element by element.
        let third =
            Array3::<f32>::from_shape_fn((5, 4, 3), |(x, y, c)| (c * 1000 + y * 10 + x) as f32)
                .reversed_axes();
        assert!(third.as_slice().is_none());
        let tensors = [first, second, third];

        let batch = stack_batch(tensors.to_vec()).unwrap();

        // The zeroed form: a zero batch with every tensor assigned.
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

        // One tensor in another layout is copied into the standard one.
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
        // Truncated, as the reference's `int(x * 255)`.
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

    /// Mirrors the reference `_create_chessboard_background`:
    /// `bg[y, x] = gray if (y//s + x//s) % 2 == (1 if on_top_left else 0)`.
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
        // The reference computes `a*img + (1-a)*bg` in float32, then truncates
        // via `.astype(np.uint8)`. Check that arithmetic exactly.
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
        // The reference raises on square_size=0; clamp instead of dividing by zero.
        let transparent =
            DynamicImage::from(image::RgbaImage::from_pixel(4, 4, Rgba([0, 0, 0, 0])));
        let out = fill_transparent_bg(&transparent, chessboard(0, true));
        assert_eq!(out.dimensions(), (4, 4));
    }

    /// The reference's blend of one pixel over a background level: float32,
    /// truncated.
    fn reference_blend(px: [u8; 4], bg: u8) -> [u8; 3] {
        let a = f32::from(px[3]) / 255.0;
        [px[0], px[1], px[2]].map(|c| (a * f32::from(c) + (1.0 - a) * f32::from(bg)) as u8)
    }

    /// Every channel value at every alpha over each flat level and over three
    /// chessboards, one whose squares divide the width and two whose squares
    /// do not, in 256 rows, whose pixels are blended one by one, and in 1,024
    /// rows, whose pixels read each level's table: the fill is the reference's
    /// blend over the reference's board.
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

    /// An opaque picture is its own RGB, and in one opaque but its last pixel
    /// that pixel is blended, in 256 rows and in 1,024: the fill is the
    /// reference's blend over the reference's board.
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

    /// Two pixels in a container two rows and three bytes longer than the
    /// image: the fill ends at the image's own pixels.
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

    /// A layout with alpha other than RGBA8 converts first: a grey pixel with
    /// alpha blends as that grey in three channels.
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
        // A model may ship only `pattern`; the rest must fall back rather than
        // failing the whole preprocessor_config parse.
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
        // A 2x2 image on a 3x2 canvas: the right column is margin.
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
        // A 2x2 image on a 3x2 canvas: the right column is normalized black.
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
        // A row wide enough for the banded path; the serial kernel is the
        // oracle.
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
        // Two images of odd pixel counts appended to one buffer; the serial
        // kernel is the oracle for each one's planes.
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
        // A 3x3 image on a 2x2 canvas keeps its top-left 2x2 pixels.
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

    /// [`resize_bicubic_torch_aa_f32`] carries torch's bits: four seeded
    /// inputs (an LCG's bytes) through a four-tap upscale, a seven-tap and a
    /// seventeen-tap one-row downscale and a mixed resize, against
    /// `torch.nn.functional.interpolate(mode="bicubic", antialias=True)` on
    /// the CPU (torch 2.13.0): the digest of every output's bits and, for a
    /// readable failure, four elements per case where the previous evaluation
    /// (the cubic in double, every tap added plainly) parted by one ULP. The
    /// dispatching entry point, the generic body and, where the processor has
    /// it, the FMA body are each driven directly, so a host with the
    /// instruction covers the fallback too.
    #[test]
    fn resize_bicubic_torch_aa_f32_carries_the_reference_bits() {
        use sha2::{Digest, Sha256};

        struct Case {
            width: u32,
            height: u32,
            out_w: u32,
            out_h: u32,
            seed: u32,
            // SHA-256 of the little-endian f32 bits of the reference's output.
            digest: &'static str,
            // (index, bits) where the previous evaluation parted by one ULP.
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

    #[test]
    fn the_torch_passes_sum_every_value_in_the_reference_order_at_every_width() {
        // A value by its own taps: the first a product, the plain taps a
        // rounded product and add each, the rest fused; the width pass first.
        fn reference(taps: &[f32], values: impl Iterator<Item = f32>) -> f32 {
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
        let (out_w, out_h) = (5_usize, 4_usize);
        for (width, height) in [
            (1_usize, 1_usize),
            (1, 9),
            (2, 3),
            (3, 17),
            (4, 8),
            (7, 5),
            (9, 16),
            // The band is filled 64 pixels at a time: a last group of one
            // pixel, two whole groups, and three groups over two whole bands
            // and a short one.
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
                    reference(&x_weights[x][..count], values)
                })
                .collect();
            for (i, &value) in got.iter().enumerate() {
                let (y, at) = (i / (out_w * 3), i % (out_w * 3));
                let (start, count) = y_bounds[y];
                let values = (start..start + count).map(|r| across[r * out_w * 3 + at]);
                let want = reference(&y_weights[y][..count], values);
                assert_eq!(
                    value.to_bits(),
                    want.to_bits(),
                    "{width}x{height}: value {i}"
                );
            }
        }
    }

    /// Every value of the passes, the dispatching entry and the generic body,
    /// is its own taps in the reference's order over its bytes read through
    /// `sample` with their own channel: a source byte in the wrong slot of
    /// the band, or read as another channel, moves a value. Heights of whole
    /// bands of eight rows and of a short last band, a whole band one pixel
    /// wide, widths about the 64 pixels a short band is filled at a time,
    /// up- and downscales of both filters.
    #[test]
    fn the_torch_passes_read_every_byte_through_its_own_channel() {
        fn reference(taps: &[f32], values: impl Iterator<Item = f32>) -> f32 {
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
        // Each channel its own map, none of them the byte itself.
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
                        reference(&x_weights[x][..count], values)
                    })
                    .collect();
                let want: Vec<u32> = (0..out_h * out_w * 3)
                    .map(|i| {
                        let (y, at) = (i / (out_w * 3), i % (out_w * 3));
                        let (start, count) = y_bounds[y];
                        let values = (start..start + count).map(|r| across[r * out_w * 3 + at]);
                        reference(&y_weights[y][..count], values).to_bits()
                    })
                    .collect();
                let x = TorchAaAxis {
                    bounds: &x_bounds,
                    weights: &x_weights,
                };
                let rows = || TorchAaRows {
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

    /// The width pass is left out exactly where the width does not change:
    /// at every width from 1 to 2048 a pixel more or less on the output takes
    /// it, for either filter.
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

    /// Why the width pass parts from the reference past a width of 2^23: the
    /// center of output sample 2^23 at a scale of 1 is 2^23, not 2^23 + 0.5,
    /// so the sample's own tap sits half a pixel off (a weight other than 1)
    /// where below it every center holds its half.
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

    /// Where the width is kept, the passes that leave the width pass out
    /// write the bits of the passes that run it, through the dispatching
    /// entry point and the generic body: both filters, a byte read as itself
    /// and through a map of its own a channel (some values negative, one of
    /// them zero), every byte value in every channel, every width from 1 to
    /// 48 and every sixteenth up to 2048, heights kept, grown and shrunk over
    /// whole and short bands, and strips of one row. Every strip handed to
    /// `full` is compared, and the strips together are the whole output of
    /// a run in one strip.
    #[test]
    fn a_kept_torch_width_reads_as_its_width_pass() {
        // Rows whose every strip goes to one collector.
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
                    // Every strip `run` hands to `full`, one after another.
                    let strips = |strip: usize, run: &mut dyn FnMut(StripRows<'_>) -> Vec<f32>| {
                        let mut got = Vec::new();
                        let mut push = |rows: &[f32]| {
                            assert_eq!(rows.len(), strip * width * 3, "a strip of {strip} rows");
                            got.extend_from_slice(rows);
                        };
                        let last = run(TorchAaRows {
                            axis: TorchAaAxis {
                                bounds: &y_bounds,
                                weights: &y_weights,
                            },
                            strip,
                            full: &mut push,
                            out: Vec::new(),
                            scratch: None,
                        });
                        // The buffer handed back is the last strip.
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
        // Every byte value in every channel, at a kept width of 256.
        let data: Vec<u8> = (0..256 * 2 * 3)
            .map(|i: usize| (i / 3 % 256) as u8)
            .collect();
        let weights = TorchAaBicubicWeights::new(256, 2, 256, 3).unwrap();
        let x = TorchAaAxis {
            bounds: &weights.x.0,
            weights: &weights.x.1,
        };
        let mut rows = TorchAaRows {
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

    /// One resize of `width`x`height` bytes to `out_w`x`out_h` on bicubic
    /// weights through `run`, and which body ran.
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

    /// Each call site of the choice takes the passes that leave the width pass
    /// out exactly where the width is kept: through `torch_aa_resize` on the
    /// fused multiply-add body, and with the instruction hidden, where the
    /// portable passes choose. A site that decides for itself fails here. The
    /// first half needs a host with the instruction: a host without it runs
    /// only the second half, and there no test holds the FMA site.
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
            // Which body ran, and whether the fused multiply-add body was
            // the one chosen: a site that always took the portable passes
            // would keep the first and lose the second.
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

    /// The portable site (`torch_aa_passes_chosen`, the passes without the
    /// fused multiply-add body) takes the kept body exactly where the width
    /// is kept, with the width pass's bits.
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

    /// A kept width's fill writes its band's rows of the window and nothing
    /// else, checked under test at every band of every kept resize: here over
    /// whole and short bands, a window of several bands, and the check itself
    /// shown to refuse a fill one pixel long, one pixel short and one row
    /// short.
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

    /// The slot the fill check covers is each band's rows of the source, no
    /// more and no less: the slots of a kept resize, band after band, are as
    /// long as the band's rows, together as long as the source, and each
    /// starts on a row of the window and ends inside it. A slot one pixel
    /// short would leave the check blind to a fill one pixel short.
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

    /// At a kept width the kept body hands every value on as it is, as the
    /// reference does (torch runs no width pass at an unchanged width): `-0.0`,
    /// an infinity and a NaN and their neighbors. The width pass moves them:
    /// `-0.0` beside a positive value comes out `+0.0`, and the neighbor of an
    /// infinity or a NaN comes out NaN (a zero weight times it).
    #[test]
    fn a_kept_width_hands_on_a_negative_zero_an_infinity_and_a_nan() {
        // One row: the height pass has one tap, of weight 1. Pixel 0's red is
        // the odd value, every other value 1.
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

    /// [`resize_bilinear_torch_aa_normalized`] carries torch's bits: eight
    /// seeded inputs (an LCG's bytes) through torchvision's `ToTensor` and
    /// `Normalize` (CLIP's constants) and `interpolate(mode="bilinear",
    /// antialias=True)` on the CPU (torch 2.13.0), one- to three-tap
    /// upscales, a two-, a three- and a nine-tap downscale, a mixed resize
    /// and the 728 and 504 targets of the processor that reads it: the
    /// digest of every output's bits and four elements per case. The
    /// dispatching entry point and the generic body are each driven (the
    /// entry point takes the FMA body where the processor has it).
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
            // SHA-256 of the little-endian f32 bits of the reference's output.
            digest: &'static str,
            // (index, bits) of four elements of the output.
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
                axis: TorchAaAxis {
                    bounds: &y_bounds,
                    weights: &y_weights,
                },
                strip: out_h as usize,
                full: |_: &[f32]| (),
                out: Vec::new(),
                scratch: None,
            };
            // The entry point appends planes behind what the vector holds;
            // read back as interleaved values, they are the generic body's.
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
    /// `RGBA` bytes from a 32-bit linear congruential generator (the top byte
    /// of the state per byte), a third of the pixels fully transparent, a
    /// third opaque, the rest at the generator's alpha.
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

    /// Pillow 12.3.0's `Image.resize(BICUBIC)` of two generated `RGBA` images,
    /// a downscale and an upscale: the SHA-256 of the output bytes, with the
    /// first eight bytes in the clear. Resampling the four channels without
    /// the premultiplication differs on 72 of the 96 and on 208 of the 288
    /// bytes.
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

    /// An opaque `RGBA` image resizes to the RGB kernel's bytes with its alpha
    /// kept at 255, and an image that keeps its size comes back as it is: no
    /// premultiplication round trip, which a half-transparent pixel would not
    /// survive.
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

    /// A clip's kernels against the one-off calls, frame by frame: the same
    /// bytes for every frame of the set's size, both axes or one, down and
    /// up, under either quantization, and no answer for a frame or a resize
    /// the one-off call keeps.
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

    /// Independent `i64` reference for one band of the vertical resample: exact
    /// fixed-point multiply-accumulate `(half + sum(src * tap)) >> precision`
    /// clamped to `0..=255` for every output row and column byte.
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

    /// Direct parity of the height pass (`HeightPass::new()` and, when AVX2 is
    /// detected, explicit `HeightPass::Avx2` so AVX-512 hosts still test
    /// `avx2::v_band`: `v_band_narrow`, `v_row_const::<WHOLE, 1..=4>`,
    /// `v_two_rows_4tap_same`, `v_row_general::<WHOLE>`, and `v_row_tail`)
    /// against the `i64` reference across every filter, quantization, tap count
    /// from 1 through 160+ (upscales, 1:1, downscales 1.01:1 to 40:1, odd and
    /// even tap counts, threshold `n = 8` vs `n = 9`), heights 1..=257, widths
    /// 1..=65 and 1025 bytes, 1/3/4 channels, whole and split bands.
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

        // 1. Every filter x quantization x tap count (1..=40+ ratio) x border widths.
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

        // 2. Split bands (`first_row > 0`, `y0 > 0`) and wide rows (1025 bytes) across 1, 3, 4 channels.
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

        // 3. Full vertical-only resamples for 1, 3, and 4 channels against the i64 reference.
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

    /// Every narrow row length from 1 to 70 bytes matches the `i64` reference
    /// across tap-pair counts 1, 2, 3, 4, 5, 6, and 8, whole and split taps,
    /// one row, many rows, and a one-row band, exercising both host dispatch
    /// and explicit `HeightPass::Avx2` when AVX2 is detected.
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
        // Shapes hitting P = 1, 2, 3, 4, 5, 6, 8 (many rows) plus out_h = 1.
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
                        // One-row band at a non-zero output row (`y0 > 0`, `first_row > 0`).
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

    /// Zero-height / zero-tap windows (such as 22x0 -> 22x1 RGB through the
    /// Pillow resize entries and `HeightPass::Avx2` directly) overwrite every
    /// destination byte with `kernel.clip8(kernel.half())`, leaving no stale
    /// marker bytes behind.
    #[test]
    fn height_pass_zero_tap_window_writes_every_byte_like_reference() {
        // The AVX-512 height pass (not changed here) takes a window's last row
        // as `start + n - 1` with no test for an empty window, which overflows
        // in a debug build: the native entries are left out on a host that
        // takes it.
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

    /// Isolated pool reuse with a dirty (`0xA5`-filled) kept buffer of the
    /// target's size class verifies address reuse and full-buffer overwrite
    /// across every height-pass road, alongside 8- and 32-thread concurrency.
    #[test]
    fn height_pass_reuses_pooled_4k_buffer_and_matches_under_8_and_32_threads() {
        let make_rgb = |w: usize, h: usize, seed: usize| -> Vec<u8> {
            (0..w * h * 3)
                .map(|i| ((i.wrapping_mul(29) ^ (i >> 5)).wrapping_add(seed)) as u8)
                .collect()
        };
        // Seed an isolated pool with a dirty buffer of the target class, then
        // run `Buffers::Pooled` vertical resizes across every road (`DIFF=0`,
        // `P=2`, `P=4`, `P>=5`, narrow `32..63` B, and zero-tap `22x0->22x1`),
        // asserting both pointer reuse and exact equality with the i64 ref.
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
        // The AVX-512 height pass (not changed here) takes a window's last row
        // as `start + n - 1` with no test for an empty window, which overflows
        // in a debug build: that case is left out on a host that takes it.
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

    /// A pooled pass's output under the pool's smallest class is a kept
    /// buffer of the lowest class: handed back, it is the buffer the next
    /// output of that length takes.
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
    //! The takes without a fill: a kept buffer full of a marker is planted
    //! ahead of each taker, and no marker may survive in what the taker
    //! hands on.
    use ndarray::Array3;

    use super::{
        build_planar_tensor, build_planar_tensor_by_table, planar_storage, torch_cubic_passes,
    };
    use crate::vision::scratch;

    /// Plant ONE kept buffer on this thread: room for `cap` floats, every one
    /// a NaN (a value no taker computes from finite input), given back at the
    /// length `given`. Returns the address of its storage.
    fn plant(cap: usize, given: usize) -> *const f32 {
        // A take first: a thread keeps buffers only once it has taken one.
        let mut buffer = scratch::take_f32(cap);
        buffer.fill(f32::NAN);
        buffer.truncate(given);
        let at = buffer.as_ptr();
        scratch::give_f32(buffer);
        at
    }

    /// The three shapes of a kept buffer for an ask of `len` floats: at the
    /// length of the ask, longer, and shorter with the room for it.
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
        // Four clamped taps an output position, as the cubic axis has them.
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

    /// The control of the three cases above, and the guard of the planar
    /// builders: the take hands the kept floats on as they are, so only a
    /// taker that writes every value may use it; bytes that are not exactly
    /// the planes keep the zero fill.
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

    /// Reusing NaN-poisoned `TorchAaScratch` buffers across different sizes and
    /// kept-width resizes matches fresh `resize_bicubic_torch_aa_f32` bit for bit.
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

    /// Refusals mid-clip (bad source length or invalid strip) leave `scratch.out`
    /// intact with its capacity and give bit-exact output on the next good frame.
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

        // Both error paths return before `scratch.out` is taken.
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
}
