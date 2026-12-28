//! The local `allow(unsafe_code)` is for the AArch64 `core::arch` vector loads and stores; every
//! pointer comes from an exact-size 48-byte slice, so a bad offset is a bounds check.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

use image::{metadata::Orientation, DynamicImage, RgbImage};

use crate::buffer_pool;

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
            // A quarter turn builds a new image where `apply_orientation` would free the one it
            // replaces, so it is taken here to return the decoder's buffer to the pool.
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

#[derive(Clone, Copy)]
struct Transpose {
    reverse_rows: bool,
    reverse_columns: bool,
}

impl Transpose {
    fn row_of(self, out_h: usize, x: usize) -> usize {
        if self.reverse_rows {
            out_h - 1 - x
        } else {
            x
        }
    }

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

/// `rows` reverses the row order, `pixels` reverses the pixels within each row.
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

fn transposed(src: &[u8], w: usize, h: usize, layout: Transpose) -> Vec<u8> {
    let mut out = buffer_pool::take(src.len());
    let (out_w, out_h) = (h, w);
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
                // SAFETY: NEON was detected (the tile's runs are bounds-checked slices inside).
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

    /// Every pointer comes from a 48-byte chunk of a slice, so a short `out_row` is a bounds-check
    /// panic, not an out-of-bounds store.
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

    #[inline]
    #[target_feature(enable = "neon")]
    fn reversed(v: uint8x16_t) -> uint8x16_t {
        let halves = vrev64q_u8(v);
        vextq_u8::<8>(halves, halves)
    }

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
            let start = (row * out_w + col0) * 3;
            let run = &mut out[start..start + 48];
            // SAFETY: `run` is 48 bytes.
            unsafe {
                vst3q_u8(run.as_mut_ptr(), uint8x16x3_t(r[j], g[j], b[j]));
            }
        }
    }
}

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

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn reverse_pixels(row: &[u8], out_row: &mut [u8]) {
        kernel_or_plain!(
            reverse_pixels_avx2(row, out_row),
            super::reverse_pixels_scalar(row, out_row)
        );
    }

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

    const fn widen_masks<const WORDS: usize>(q: usize, first: usize) -> [[u8; 16]; WORDS] {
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

    #[test]
    fn other_image_types_take_the_crates_transform() {
        let rgba = image::RgbaImage::from_fn(9, 5, |x, y| image::Rgba([x as u8, y as u8, 7, 200]));
        let mut expected = DynamicImage::ImageRgba8(rgba.clone());
        expected.apply_orientation(Orientation::Rotate90);
        let actual = oriented(DynamicImage::ImageRgba8(rgba), Orientation::Rotate90);
        assert!(actual.as_bytes() == expected.as_bytes());
    }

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

    /// Photo-sized (above the pool's floor, where a taken buffer holds the debug sentinel), one
    /// pixel past a whole tile on each axis.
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
