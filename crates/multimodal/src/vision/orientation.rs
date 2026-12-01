//! Applying an image's orientation tag (the EXIF orientation the decoders
//! report) to decoded RGB8 pixels: the eight transforms with the geometry of
//! `DynamicImage::apply_orientation`, as tile transposes and row reversals on
//! the vector unit (AArch64 and x86-64) and plain loops elsewhere. Pure
//! permutations of the pixels, so every path writes the same bytes; images of
//! other types take the `image` crate's own transform.
//!
//! The turned pixels go into a buffer of the pool the decoders take theirs
//! from (`buffer_pool`): a permutation writes every byte of its output, so the
//! buffer need not arrive zeroed, and a zeroed allocation of a photo's size
//! is fresh pages on every request. The source's buffer returns to the pool
//! here, because the frame only ever holds the turned image.
//!
//! The AArch64 path is the module's only use of `core::arch` vector loads and
//! stores, hence the local override of the workspace-wide
//! `unsafe_code = "deny"`; every pointer it forms comes from an exact-size
//! slice (a 48-byte run), so a wrong length or offset is a bounds check,
//! never an out-of-bounds vector access. The x86-64 path carries no `unsafe`:
//! `multiversion` selects its AVX2 clones at the first call, and every vector
//! word enters and leaves them through a `bytemuck` cast of an exact-size
//! byte array.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

use image::{metadata::Orientation, DynamicImage, RgbImage};

use crate::buffer_pool;

/// `image` with `orientation` applied: the pixels `DynamicImage::apply_orientation`
/// produces, by the fast paths for RGB8 and the `image` crate for the rest.
pub(crate) fn oriented(image: DynamicImage, orientation: Orientation) -> DynamicImage {
    if orientation == Orientation::NoTransforms {
        return image;
    }
    match image {
        DynamicImage::ImageRgb8(rgb) => {
            let turned = oriented_rgb8(&rgb, orientation);
            buffer_pool::recycle(rgb.into_raw());
            DynamicImage::ImageRgb8(turned)
        }
        mut other => {
            // A quarter turn builds a new image where `apply_orientation`
            // would free the one it replaces: it is taken here, so that the
            // decoder's buffer goes back to the pool. The rest of the
            // orientation moves the pixels where they are.
            let (quarter, rest) = match orientation {
                Orientation::Rotate90 => (Some(other.rotate90()), Orientation::NoTransforms),
                Orientation::Rotate270 => (Some(other.rotate270()), Orientation::NoTransforms),
                Orientation::Rotate90FlipH => (Some(other.rotate90()), Orientation::FlipHorizontal),
                Orientation::Rotate270FlipH => {
                    (Some(other.rotate270()), Orientation::FlipHorizontal)
                }
                in_place => (None, in_place),
            };
            if let Some(turned) = quarter {
                buffer_pool::recycle_image(std::mem::replace(&mut other, turned));
            }
            other.apply_orientation(rest);
            other
        }
    }
}

/// Where a transposed tile's rows and columns land: the four 90-degree
/// orientations are the transpose with its rows, its columns, or both in
/// reverse order.
#[derive(Clone, Copy)]
struct Transpose {
    reverse_rows: bool,
    reverse_columns: bool,
}

impl Transpose {
    /// The destination row of source column `x`, `out_h` the rows of the
    /// transposed image.
    fn row_of(self, out_h: usize, x: usize) -> usize {
        if self.reverse_rows {
            out_h - 1 - x
        } else {
            x
        }
    }

    /// The destination column of source row `y`, `out_w` the width of the
    /// transposed image.
    fn col_of(self, out_w: usize, y: usize) -> usize {
        if self.reverse_columns {
            out_w - 1 - y
        } else {
            y
        }
    }
}

fn oriented_rgb8(image: &RgbImage, orientation: Orientation) -> RgbImage {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let src = image.as_raw();
    let (out_w, out_h, out) = match orientation {
        Orientation::NoTransforms => (w, h, src.clone()),
        Orientation::FlipHorizontal => (w, h, flipped(src, w, h, false, true)),
        Orientation::FlipVertical => (w, h, flipped(src, w, h, true, false)),
        Orientation::Rotate180 => (w, h, flipped(src, w, h, true, true)),
        // out[x][y] = in[y][x]
        Orientation::Rotate90FlipH => (
            h,
            w,
            transposed(
                src,
                w,
                h,
                Transpose {
                    reverse_rows: false,
                    reverse_columns: false,
                },
            ),
        ),
        // clockwise: out[x][h - 1 - y] = in[y][x]
        Orientation::Rotate90 => (
            h,
            w,
            transposed(
                src,
                w,
                h,
                Transpose {
                    reverse_rows: false,
                    reverse_columns: true,
                },
            ),
        ),
        // counter-clockwise: out[w - 1 - x][y] = in[y][x]
        Orientation::Rotate270 => (
            h,
            w,
            transposed(
                src,
                w,
                h,
                Transpose {
                    reverse_rows: true,
                    reverse_columns: false,
                },
            ),
        ),
        // out[w - 1 - x][h - 1 - y] = in[y][x]
        Orientation::Rotate270FlipH => (
            h,
            w,
            transposed(
                src,
                w,
                h,
                Transpose {
                    reverse_rows: true,
                    reverse_columns: true,
                },
            ),
        ),
    };
    #[expect(
        clippy::expect_used,
        reason = "the buffer is exactly out_w * out_h * 3 bytes by construction"
    )]
    RgbImage::from_raw(out_w as u32, out_h as u32, out).expect("oriented image buffer size")
}

/// Rows in reverse order (`rows`) and/or the pixels of each row in reverse
/// order (`pixels`).
fn flipped(src: &[u8], w: usize, h: usize, rows: bool, pixels: bool) -> Vec<u8> {
    let row_len = w * 3;
    let mut out = buffer_pool::take(src.len());
    for (y, row) in src.chunks_exact(row_len).enumerate() {
        let target = if rows { h - 1 - y } else { y };
        let out_row = &mut out[target * row_len..(target + 1) * row_len];
        if pixels {
            reverse_pixels(row, out_row);
        } else {
            out_row.copy_from_slice(row);
        }
    }
    out
}

/// `out_row` = the pixels of `row` in reverse order.
fn reverse_pixels(row: &[u8], out_row: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON was detected.
        unsafe { neon::reverse_pixels(row, out_row) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        avx2::reverse_pixels(row, out_row);
        return;
    }
    reverse_pixels_scalar(row, out_row);
}

fn reverse_pixels_scalar(row: &[u8], out_row: &mut [u8]) {
    for (pixel, out) in row
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out_row.as_chunks_mut::<3>().0.iter_mut().rev())
    {
        *out = *pixel;
    }
}

/// The transpose of `src` (`w` x `h`) into an `h` x `w` buffer, rows and
/// columns of the result reversed as `layout` says: 16 x 16 pixel tiles on
/// the vector unit, the border tiles pixel by pixel.
fn transposed(src: &[u8], w: usize, h: usize, layout: Transpose) -> Vec<u8> {
    let mut out = buffer_pool::take(src.len());
    let (out_w, out_h) = (h, w);
    // Destination row of source column x, destination column of source row y.
    let row_of = |x: usize| layout.row_of(out_h, x);
    let col_of = |y: usize| layout.col_of(out_w, y);
    let (tiles_x, tiles_y) = (w / 16, h / 16);
    #[cfg(target_arch = "aarch64")]
    let vector = std::arch::is_aarch64_feature_detected!("neon");
    #[cfg(target_arch = "x86_64")]
    let vector = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let vector = false;
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            if vector {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: NEON was detected (the tile's runs are bounds-checked
                // slices inside).
                unsafe {
                    neon::transpose_tile(src, w, &mut out, out_w, tx * 16, ty * 16, layout);
                }
                #[cfg(target_arch = "x86_64")]
                avx2::transpose_tile(src, w, &mut out, out_w, tx * 16, ty * 16, layout);
            } else {
                transpose_block(
                    src,
                    w,
                    &mut out,
                    out_w,
                    tx * 16,
                    ty * 16,
                    16,
                    16,
                    &row_of,
                    &col_of,
                );
            }
        }
    }
    // The border: the columns past the last whole tile for every row, and the
    // rows past the last whole tile for the columns the tiles covered.
    if tiles_x * 16 < w {
        transpose_block(
            src,
            w,
            &mut out,
            out_w,
            tiles_x * 16,
            0,
            w - tiles_x * 16,
            h,
            &row_of,
            &col_of,
        );
    }
    if tiles_y * 16 < h {
        transpose_block(
            src,
            w,
            &mut out,
            out_w,
            0,
            tiles_y * 16,
            tiles_x * 16,
            h - tiles_y * 16,
            &row_of,
            &col_of,
        );
    }
    out
}

/// Pixel-by-pixel transpose of the `cols` x `rows` block at (`x0`, `y0`).
#[expect(
    clippy::too_many_arguments,
    reason = "a block of a transpose: two buffers, origin, size, the mappings"
)]
fn transpose_block(
    src: &[u8],
    w: usize,
    out: &mut [u8],
    out_w: usize,
    x0: usize,
    y0: usize,
    cols: usize,
    rows: usize,
    row_of: &dyn Fn(usize) -> usize,
    col_of: &dyn Fn(usize) -> usize,
) {
    for y in y0..y0 + rows {
        let col = col_of(y);
        let row = &src[(y * w + x0) * 3..(y * w + x0 + cols) * 3];
        for (i, pixel) in row.as_chunks::<3>().0.iter().enumerate() {
            let o = (row_of(x0 + i) * out_w + col) * 3;
            out[o..o + 3].copy_from_slice(pixel);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        uint8x16_t, uint8x16x3_t, vdupq_n_u8, vextq_u8, vld3q_u8, vreinterpretq_u16_u8,
        vreinterpretq_u32_u8, vreinterpretq_u64_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
        vreinterpretq_u8_u64, vrev64q_u8, vst3q_u8, vtrn1q_u16, vtrn1q_u32, vtrn1q_u64, vtrn1q_u8,
        vtrn2q_u16, vtrn2q_u32, vtrn2q_u64, vtrn2q_u8,
    };

    use super::Transpose;

    /// The pixels of `row` in reverse order into `out_row` (cut to `row`'s
    /// length): sixteen pixels per de-interleaving load, each plane reversed,
    /// stored into the mirrored 48-byte chunk of the destination; the
    /// remainder (the source's tail, the destination's head) pixel by pixel.
    /// Every pointer comes from a 48-byte chunk of a slice, so a short
    /// `out_row` is a bounds-check panic, not an out-of-bounds store.
    #[target_feature(enable = "neon")]
    pub(super) fn reverse_pixels(row: &[u8], out_row: &mut [u8]) {
        let out_row = &mut out_row[..row.len()];
        let (chunks, rest) = row.as_chunks::<48>();
        let (out_rest, out_chunks) = out_row.as_rchunks_mut::<48>();
        for (chunk, out) in chunks.iter().zip(out_chunks.iter_mut().rev()) {
            // SAFETY: both pointers come from 48-byte arrays.
            unsafe {
                let planes = vld3q_u8(chunk.as_ptr());
                vst3q_u8(
                    out.as_mut_ptr(),
                    uint8x16x3_t(reversed(planes.0), reversed(planes.1), reversed(planes.2)),
                );
            }
        }
        super::reverse_pixels_scalar(rest, out_rest);
    }

    /// The sixteen bytes of a vector in reverse order.
    #[inline]
    #[target_feature(enable = "neon")]
    fn reversed(v: uint8x16_t) -> uint8x16_t {
        let halves = vrev64q_u8(v);
        vextq_u8::<8>(halves, halves)
    }

    /// A 16 x 16 byte matrix held as sixteen row vectors, transposed: four
    /// rounds of pairwise interleaves at 8, 16, 32 and 64 bits, after which
    /// vector `c` holds column `c`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose16(mut t: [uint8x16_t; 16]) -> [uint8x16_t; 16] {
        for i in (0..16).step_by(2) {
            let (a, b) = (t[i], t[i + 1]);
            t[i] = vtrn1q_u8(a, b);
            t[i + 1] = vtrn2q_u8(a, b);
        }
        for i in [0, 1, 4, 5, 8, 9, 12, 13] {
            let (a, b) = (vreinterpretq_u16_u8(t[i]), vreinterpretq_u16_u8(t[i + 2]));
            t[i] = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
            t[i + 2] = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
        }
        for i in [0, 1, 2, 3, 8, 9, 10, 11] {
            let (a, b) = (vreinterpretq_u32_u8(t[i]), vreinterpretq_u32_u8(t[i + 4]));
            t[i] = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
            t[i + 4] = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
        }
        for i in 0..8 {
            let (a, b) = (vreinterpretq_u64_u8(t[i]), vreinterpretq_u64_u8(t[i + 8]));
            t[i] = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
            t[i + 8] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
        }
        t
    }

    /// The 16 x 16 pixel tile at (`x0`, `y0`) of `src` (`w` pixels wide)
    /// transposed into `out` (`out_w` pixels wide) under `layout`: the
    /// source rows are loaded in the order the destination columns take, so
    /// the transposed vectors store straight into their destination rows.
    #[target_feature(enable = "neon")]
    pub(super) fn transpose_tile(
        src: &[u8],
        w: usize,
        out: &mut [u8],
        out_w: usize,
        x0: usize,
        y0: usize,
        layout: Transpose,
    ) {
        let h = src.len() / (w * 3);
        let out_h = w;
        let zero = vdupq_n_u8(0);
        let (mut r, mut g, mut b) = ([zero; 16], [zero; 16], [zero; 16]);
        for k in 0..16 {
            // Destination column `col0 + k` holds source row `y`.
            let y = if layout.reverse_columns {
                y0 + 15 - k
            } else {
                y0 + k
            };
            // The source run: a 48-byte slice (a wrong origin is a bounds
            // check, not an out-of-bounds load).
            let start = (y * w + x0) * 3;
            let run = &src[start..start + 48];
            // SAFETY: `run` is 48 bytes.
            let planes = unsafe { vld3q_u8(run.as_ptr()) };
            r[k] = planes.0;
            g[k] = planes.1;
            b[k] = planes.2;
        }
        let (r, g, b) = (transpose16(r), transpose16(g), transpose16(b));
        let col0 = if layout.reverse_columns {
            h - 16 - y0
        } else {
            y0
        };
        for j in 0..16 {
            let x = x0 + j;
            let row = layout.row_of(out_h, x);
            // The destination run, a 48-byte slice as above.
            let start = (row * out_w + col0) * 3;
            let run = &mut out[start..start + 48];
            // SAFETY: `run` is 48 bytes.
            unsafe {
                vst3q_u8(run.as_mut_ptr(), uint8x16x3_t(r[j], g[j], b[j]));
            }
        }
    }
}

/// The x86-64 path: a row's pixels reversed with three byte shuffles per
/// word, and a 16 x 16 pixel tile transposed as 4 x 4 blocks of 32-bit
/// lanes, each pixel widened to four bytes on the way in and narrowed on the
/// way out. `multiversion` compiles each entry with AVX2 and
/// without and selects the clone at the first call; the clone without AVX2
/// is the plain loop, reached only through a call built without the
/// detection, which none is. No `unsafe`: the words move through `bytemuck`
/// casts of exact-size arrays.
///
/// A build with AVX2 on for all of its code runs the plain loop and calls no
/// kernel: `kernel_or_plain!` says why.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 on for all of its code calls no kernel"
    )
)]
mod avx2 {
    use core::arch::x86_64::{
        __m128i, _mm_or_si128, _mm_shuffle_epi8, _mm_unpackhi_epi32, _mm_unpackhi_epi64,
        _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    };

    use multiversion::multiversion;

    use super::Transpose;
    use crate::vision::rgb_runs::avx2::{kernel_or_plain, place};

    /// The pixels of `row` in reverse order into `out_row` (cut to `row`'s
    /// length).
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn reverse_pixels(row: &[u8], out_row: &mut [u8]) {
        kernel_or_plain!(
            reverse_pixels_avx2(row, out_row),
            super::reverse_pixels_scalar(row, out_row)
        );
    }

    /// The 16 x 16 pixel tile at (`x0`, `y0`) of `src` (`w` pixels wide)
    /// transposed into `out` (`out_w` pixels wide) under `layout`.
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn transpose_tile(
        src: &[u8],
        w: usize,
        out: &mut [u8],
        out_w: usize,
        x0: usize,
        y0: usize,
        layout: Transpose,
    ) {
        kernel_or_plain!(
            transpose_tile_avx2(src, w, out, out_w, x0, y0, layout),
            super::transpose_block(
                src,
                w,
                out,
                out_w,
                x0,
                y0,
                16,
                16,
                &|x| layout.row_of(w, x),
                &|y| layout.col_of(out_w, y),
            )
        );
    }

    /// The reverse of sixteen pixels: the masks of output word `out_word`,
    /// whose byte `i` is output byte `g = 16 out_word + i` of the 48, source
    /// byte `45 - 3 (g / 3) + g % 3`, gathered from the three source words.
    const fn reverse_masks(out_word: usize) -> [[u8; 16]; 3] {
        let mut masks = [[0x80; 16]; 3];
        let mut word = 0;
        while word < 3 {
            let mut i = 0;
            while i < 16 {
                let g = 16 * out_word + i;
                masks[word][i] = place(45 - 3 * (g / 3) + g % 3, word);
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const REVERSE_0: [[u8; 16]; 3] = reverse_masks(0);
    const REVERSE_1: [[u8; 16]; 3] = reverse_masks(1);
    const REVERSE_2: [[u8; 16]; 3] = reverse_masks(2);

    /// Forty-eight bytes (sixteen pixels) with the pixels in reverse order.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn reversed_pixels(chunk: [u8; 48]) -> [u8; 48] {
        let words: [__m128i; 3] = bytemuck::must_cast(chunk);
        let word = |masks: &[[u8; 16]; 3]| {
            _mm_or_si128(
                _mm_or_si128(
                    _mm_shuffle_epi8(words[0], bytemuck::must_cast(masks[0])),
                    _mm_shuffle_epi8(words[1], bytemuck::must_cast(masks[1])),
                ),
                _mm_shuffle_epi8(words[2], bytemuck::must_cast(masks[2])),
            )
        };
        bytemuck::must_cast([word(&REVERSE_0), word(&REVERSE_1), word(&REVERSE_2)])
    }

    /// Sixteen pixels per step from the source's head into the destination's
    /// tail; the remainder (the source's tail, the destination's head) pixel
    /// by pixel.
    #[target_feature(enable = "avx2")]
    fn reverse_pixels_avx2(row: &[u8], out_row: &mut [u8]) {
        let out_row = &mut out_row[..row.len()];
        let (chunks, rest) = row.as_chunks::<48>();
        let (out_rest, out_chunks) = out_row.as_rchunks_mut::<48>();
        for (chunk, out) in chunks.iter().zip(out_chunks.iter_mut().rev()) {
            *out = reversed_pixels(*chunk);
        }
        super::reverse_pixels_scalar(rest, out_rest);
    }

    /// Sixteen pixels of a row as four words of four-byte pixels (`r g b 0`),
    /// so the tile transposes as 32-bit lanes: the masks of word `q`, which
    /// holds pixels `4 q` to `4 q + 3`, byte `i` of it source byte
    /// `3 (4 q + i / 4) + i % 4` for a channel and zero for the pad, gathered
    /// from the `WORDS` source words from `first` on.
    const fn widen_masks<const WORDS: usize>(q: usize, first: usize) -> [[u8; 16]; WORDS] {
        // The words from `first` hold all twelve channel bytes of the four pixels.
        assert!(16 * first <= 12 * q && 12 * q + 12 <= 16 * (first + WORDS));
        let mut masks = [[0x80; 16]; WORDS];
        let mut word = 0;
        while word < WORDS {
            let mut i = 0;
            while i < 16 {
                if i % 4 != 3 {
                    masks[word][i] = place(3 * (4 * q + i / 4) + i % 4, first + word);
                }
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const WIDEN_0: [[u8; 16]; 1] = widen_masks(0, 0);
    const WIDEN_1: [[u8; 16]; 2] = widen_masks(1, 0);
    const WIDEN_2: [[u8; 16]; 2] = widen_masks(2, 1);
    const WIDEN_3: [[u8; 16]; 1] = widen_masks(3, 2);

    /// Back to 48 packed bytes: the masks of output word `o`, whose byte `i`
    /// is packed byte `g = 16 o + i`, channel `g % 3` of pixel `g / 3`, at
    /// `4 (g / 3) + g % 3` of the four-byte-pixel words, gathered from words
    /// `o` and `o + 1`.
    const fn narrow_masks(o: usize) -> [[u8; 16]; 2] {
        let mut masks = [[0x80; 16]; 2];
        let mut word = 0;
        while word < 2 {
            let mut i = 0;
            while i < 16 {
                let g = 16 * o + i;
                masks[word][i] = place(4 * (g / 3) + g % 3, o + word);
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const NARROW_0: [[u8; 16]; 2] = narrow_masks(0);
    const NARROW_1: [[u8; 16]; 2] = narrow_masks(1);
    const NARROW_2: [[u8; 16]; 2] = narrow_masks(2);

    /// A run of sixteen pixels as four words of four-byte pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widened(run: [u8; 48]) -> [[u8; 16]; 4] {
        let [w0, w1, w2]: [__m128i; 3] = bytemuck::must_cast(run);
        let two = |a: __m128i, b: __m128i, masks: &[[u8; 16]; 2]| {
            _mm_or_si128(
                _mm_shuffle_epi8(a, bytemuck::must_cast(masks[0])),
                _mm_shuffle_epi8(b, bytemuck::must_cast(masks[1])),
            )
        };
        [
            bytemuck::must_cast(_mm_shuffle_epi8(w0, bytemuck::must_cast(WIDEN_0[0]))),
            bytemuck::must_cast(two(w0, w1, &WIDEN_1)),
            bytemuck::must_cast(two(w1, w2, &WIDEN_2)),
            bytemuck::must_cast(_mm_shuffle_epi8(w2, bytemuck::must_cast(WIDEN_3[0]))),
        ]
    }

    /// Four words of four-byte pixels as the 48 packed bytes of their
    /// sixteen pixels.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn narrowed(words: [[u8; 16]; 4]) -> [u8; 48] {
        let [w0, w1, w2, w3]: [__m128i; 4] = bytemuck::must_cast(words);
        let two = |a: __m128i, b: __m128i, masks: &[[u8; 16]; 2]| {
            _mm_or_si128(
                _mm_shuffle_epi8(a, bytemuck::must_cast(masks[0])),
                _mm_shuffle_epi8(b, bytemuck::must_cast(masks[1])),
            )
        };
        bytemuck::must_cast([
            two(w0, w1, &NARROW_0),
            two(w1, w2, &NARROW_1),
            two(w2, w3, &NARROW_2),
        ])
    }

    /// Four words of four 32-bit lanes, transposed: lane `c` of input `r`
    /// becomes lane `r` of output `c`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose4x4(rows: [__m128i; 4]) -> [__m128i; 4] {
        let [a0, a1, a2, a3] = rows;
        let (t0, t1) = (_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
        let (t2, t3) = (_mm_unpacklo_epi32(a2, a3), _mm_unpackhi_epi32(a2, a3));
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    /// The source rows are loaded in the order the destination columns take
    /// and widened to four-byte pixels into one stack scratch; each group of
    /// four destination rows is then transposed from the scratch as four
    /// 4 x 4 blocks of 32-bit lanes and narrowed back to packed bytes
    /// straight from the registers into its destination rows. Every run is a
    /// 48-byte slice (a wrong origin is a bounds check).
    #[target_feature(enable = "avx2")]
    fn transpose_tile_avx2(
        src: &[u8],
        w: usize,
        out: &mut [u8],
        out_w: usize,
        x0: usize,
        y0: usize,
        layout: Transpose,
    ) {
        let h = src.len() / (w * 3);
        let out_h = w;
        // `rows[k]`: source row `y` of destination column `col0 + k`.
        let rows: [[[u8; 16]; 4]; 16] = std::array::from_fn(|k| {
            let y = if layout.reverse_columns {
                y0 + 15 - k
            } else {
                y0 + k
            };
            let start = (y * w + x0) * 3;
            let run: [u8; 48] = bytemuck::pod_read_unaligned(&src[start..start + 48]);
            widened(run)
        });
        let col0 = if layout.reverse_columns {
            h - 16 - y0
        } else {
            y0
        };
        // The four blocks of source column group `q`: `blocks[g][c]` is
        // destination row `4 q + c`, its word `g` (destination columns
        // `col0 + 4 g` onwards).
        let blocks_of = |q: usize| -> [[__m128i; 4]; 4] {
            std::array::from_fn(|g| {
                transpose4x4(std::array::from_fn(|i| {
                    bytemuck::must_cast(rows[4 * g + i][q])
                }))
            })
        };
        for (q, blocks) in (0..4).map(blocks_of).enumerate() {
            let row_words = |c: usize| -> [u8; 48] {
                narrowed(std::array::from_fn(|g| bytemuck::must_cast(blocks[g][c])))
            };
            for (c, words) in (0..4).map(row_words).enumerate() {
                let x = x0 + 4 * q + c;
                let row = layout.row_of(out_h, x);
                let start = (row * out_w + col0) * 3;
                out[start..start + 48].copy_from_slice(&words);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    fn gradient(w: u32, h: u32, seed: u32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            Rgb([
                ((seed + x * 7 + y * 3) % 256) as u8,
                ((seed + x * 5 + y * 11) % 256) as u8,
                ((seed + x + y * 2) % 256) as u8,
            ])
        })
    }

    const ORIENTATIONS: [Orientation; 8] = [
        Orientation::NoTransforms,
        Orientation::FlipHorizontal,
        Orientation::FlipVertical,
        Orientation::Rotate180,
        Orientation::Rotate90,
        Orientation::Rotate270,
        Orientation::Rotate90FlipH,
        Orientation::Rotate270FlipH,
    ];

    /// Every orientation on sizes with whole tiles, tails on either axis and
    /// a single pixel: the same pixels `apply_orientation` produces.
    #[test]
    fn every_orientation_matches_the_image_crates_transform() {
        for (seed, &(w, h)) in [
            (1, 1),
            (16, 16),
            (17, 16),
            (16, 17),
            (37, 23),
            (33, 65),
            (64, 48),
            (100, 20),
        ]
        .iter()
        .enumerate()
        {
            let image = gradient(w, h, seed as u32 * 17);
            for orientation in ORIENTATIONS {
                let expected = {
                    let mut copy = DynamicImage::ImageRgb8(image.clone());
                    copy.apply_orientation(orientation);
                    copy
                };
                let actual = oriented(DynamicImage::ImageRgb8(image.clone()), orientation);
                assert_eq!(
                    (actual.width(), actual.height()),
                    (expected.width(), expected.height()),
                    "{w}x{h} {orientation:?}"
                );
                assert!(
                    actual.as_bytes() == expected.as_bytes(),
                    "{w}x{h} {orientation:?}: pixels differ"
                );
            }
        }
    }

    /// Rows of every length from 0 to 40 pixels (whole vectors and every
    /// remainder) reversed by the dispatching path and by the plain loop:
    /// the same bytes.
    #[test]
    fn every_row_length_reverses_like_the_plain_loop() {
        for n in 0..=40 {
            let row: Vec<u8> = (0..3 * n).map(|i| (i * 37 % 251) as u8).collect();
            let (mut fast, mut plain) = (vec![0u8; 3 * n], vec![0u8; 3 * n]);
            reverse_pixels(&row, &mut fast);
            reverse_pixels_scalar(&row, &mut plain);
            assert_eq!(fast, plain, "{n} pixels");
        }
    }

    /// Other image types go through the `image` crate's transform unchanged.
    #[test]
    fn other_image_types_take_the_crates_transform() {
        let rgba = image::RgbaImage::from_fn(9, 5, |x, y| image::Rgba([x as u8, y as u8, 7, 200]));
        let mut expected = DynamicImage::ImageRgba8(rgba.clone());
        expected.apply_orientation(Orientation::Rotate90);
        let actual = oriented(DynamicImage::ImageRgba8(rgba), Orientation::Rotate90);
        assert!(actual.as_bytes() == expected.as_bytes());
    }

    /// A quarter turn of a layout other than RGB builds a new image: the
    /// pixels are `apply_orientation`'s and the source's buffer is idle in
    /// the pool again. A turn that moves the pixels in place keeps its
    /// buffer.
    #[test]
    fn a_quarter_turn_of_another_layout_returns_the_decoders_buffer() {
        static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&POOL, || {
            let (w, h) = (320, 240);
            let rgba = image::RgbaImage::from_fn(w, h, |x, y| {
                image::Rgba([x as u8, y as u8, (x ^ y) as u8, (x + y) as u8])
            });
            for orientation in ORIENTATIONS.into_iter().skip(1) {
                let mut expected = DynamicImage::ImageRgba8(rgba.clone());
                expected.apply_orientation(orientation);
                let mut pixels = buffer_pool::take(rgba.as_raw().len());
                pixels.copy_from_slice(rgba.as_raw());
                let source = image::RgbaImage::from_raw(w, h, pixels).expect("a 320x240 frame");
                let actual = oriented(DynamicImage::ImageRgba8(source), orientation);
                assert!(actual.as_bytes() == expected.as_bytes(), "{orientation:?}");
                let returned = if actual.width() == h { 512 << 10 } else { 0 };
                assert_eq!(POOL.held(), returned, "{orientation:?}");
            }
        });
    }

    /// A frame the size of a decoded photo, above the pool's floor, where a
    /// taken buffer arrives holding the debug sentinel, and one pixel past a
    /// whole tile on each axis, so the tiles, the border blocks and the row
    /// tails all write into it: every turn still writes the pixels
    /// `apply_orientation` produces, its output is a pool buffer and the
    /// source's buffer is idle in the pool again.
    #[test]
    fn a_photo_sized_frame_turns_inside_the_pool() {
        static POOL: buffer_pool::BufferPool = buffer_pool::BufferPool::new();
        buffer_pool::with_pool(&POOL, || {
            let (w, h) = (641, 481);
            let image = gradient(w, h, 5);
            let len = image.as_raw().len();
            for orientation in ORIENTATIONS.into_iter().skip(1) {
                let mut expected = DynamicImage::ImageRgb8(image.clone());
                expected.apply_orientation(orientation);
                let mut pixels = buffer_pool::take(len);
                pixels.copy_from_slice(image.as_raw());
                let source = RgbImage::from_raw(w, h, pixels).expect("a 641x481 frame");
                let actual = oriented(DynamicImage::ImageRgb8(source), orientation);
                assert!(
                    actual.as_bytes() == expected.as_bytes(),
                    "{orientation:?}: pixels differ"
                );
                buffer_pool::recycle_image(actual);
                assert_eq!(
                    POOL.held(),
                    2 * buffer_pool::allocation_capacity(len),
                    "{orientation:?}: the source's buffer and the turned one are both idle in the pool"
                );
            }
        });
    }
}
