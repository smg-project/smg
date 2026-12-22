//! Splits a run of interleaved RGB pixels into three channel runs, the inner step of the
//! channel-by-channel patch layouts.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

#[cfg(test)]
use std::cell::Cell;

#[derive(Debug, Clone, Copy)]
pub(crate) struct RgbSplitter {
    vector: bool,
}

impl RgbSplitter {
    #[must_use]
    pub(crate) fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        let vector = std::arch::is_aarch64_feature_detected!("neon");
        #[cfg(target_arch = "x86_64")]
        let vector = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let vector = false;
        Self { vector }
    }

    #[cfg(test)]
    pub(crate) fn scalar() -> Self {
        Self { vector: false }
    }

    #[cfg(test)]
    pub(crate) fn is_vector(self) -> bool {
        self.vector
    }

    #[inline]
    pub(crate) fn split(self, pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
        debug_assert_eq!(pixels.len(), r.len() * 3);
        debug_assert_eq!(r.len(), g.len());
        debug_assert_eq!(r.len(), b.len());
        #[cfg(target_arch = "aarch64")]
        if self.vector {
            // SAFETY: `vector` is set by `detect` alone, which detected NEON.
            unsafe { neon::split(pixels, r, g, b) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.vector {
            avx2::split(pixels, r, g, b);
            return;
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let _ = self.vector;
        split_scalar(pixels, r, g, b);
    }

    #[inline]
    pub(crate) fn split_rows(
        self,
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        debug_assert!(run > 0 && r.len().is_multiple_of(run));
        debug_assert_eq!(r.len(), g.len());
        debug_assert_eq!(r.len(), b.len());
        #[cfg(test)]
        WHOLE_CALLS.set(WHOLE_CALLS.get() + 1);
        #[cfg(target_arch = "x86_64")]
        if self.vector {
            avx2::split_rows(pixels, stride, r, g, b, run);
            return;
        }
        split_rows_with(pixels, stride, r, g, b, run, |pixels, r, g, b| {
            self.split(pixels, r, g, b);
        });
    }

    /// `pixels` may extend past the last run: pass the rest of the frame, not a slice ending at the
    /// last pixel.
    #[inline]
    pub(crate) fn split_rows_short(
        self,
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        debug_assert!(
            (SHORT_RUN..WHOLE_RUN).contains(&run),
            "a run of {run} pixels: the in-place steps cover eight to fifteen"
        );
        debug_assert!(r.len().is_multiple_of(run));
        debug_assert_eq!(r.len(), g.len());
        debug_assert_eq!(r.len(), b.len());
        debug_assert!(
            r.is_empty() || pixels.len() >= 3 * ((r.len() / run - 1) * stride + run),
            "the last run ends past `pixels`"
        );
        #[cfg(test)]
        SHORT_CALLS.set(SHORT_CALLS.get() + 1);
        #[cfg(target_arch = "x86_64")]
        if self.vector {
            avx2::split_rows_short(pixels, stride, r, g, b, run);
            return;
        }
        split_rows_with(pixels, stride, r, g, b, run, |pixels, r, g, b| {
            self.split(pixels, r, g, b);
        });
    }
}

/// The shortest run RgbSplitter::split_rows_short takes: one eight-pixel step fits in a row.
pub(crate) const SHORT_RUN: usize = 8;

pub(crate) const WHOLE_RUN: usize = 16;

#[cfg(test)]
thread_local! {
    static SHORT_CALLS: Cell<usize> = const { Cell::new(0) };
    static WHOLE_CALLS: Cell<usize> = const { Cell::new(0) };
    static EIGHT_STEPS: Cell<usize> = const { Cell::new(0) };
    static ONE_RUN_ENTRIES: Cell<usize> = const { Cell::new(0) };
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitCounts {
    pub(crate) whole: usize,
    pub(crate) short: usize,
    pub(crate) eight_steps: usize,
    pub(crate) one_run_entries: usize,
}

#[cfg(test)]
pub(crate) fn split_counts() -> SplitCounts {
    SplitCounts {
        whole: WHOLE_CALLS.get(),
        short: SHORT_CALLS.get(),
        eight_steps: EIGHT_STEPS.get(),
        one_run_entries: ONE_RUN_ENTRIES.get(),
    }
}

#[inline]
fn split_rows_with(
    pixels: &[u8],
    stride: usize,
    r: &mut [u8],
    g: &mut [u8],
    b: &mut [u8],
    run: usize,
    mut split: impl FnMut(&[u8], &mut [u8], &mut [u8], &mut [u8]),
) {
    for (k, ((r, g), b)) in r
        .chunks_exact_mut(run)
        .zip(g.chunks_exact_mut(run))
        .zip(b.chunks_exact_mut(run))
        .enumerate()
    {
        let at = 3 * k * stride;
        split(&pixels[at..at + 3 * run], r, g, b);
    }
}

fn split_scalar(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
    for (((pixel, r), g), b) in pixels
        .as_chunks::<3>()
        .0
        .iter()
        .zip(r.iter_mut())
        .zip(g.iter_mut())
        .zip(b.iter_mut())
    {
        *r = pixel[0];
        *g = pixel[1];
        *b = pixel[2];
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{vld3_u8, vld3q_u8, vst1_u8, vst1q_u8};

    #[target_feature(enable = "neon")]
    pub(super) fn split(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
        let (wide, rest) = pixels.as_chunks::<48>();
        let (r_wide, r_rest) = r.as_chunks_mut::<16>();
        let (g_wide, g_rest) = g.as_chunks_mut::<16>();
        let (b_wide, b_rest) = b.as_chunks_mut::<16>();
        for (((pixels, r), g), b) in wide
            .iter()
            .zip(r_wide.iter_mut())
            .zip(g_wide.iter_mut())
            .zip(b_wide.iter_mut())
        {
            // SAFETY: `pixels` is 48 bytes (sixteen pixels); `r`, `g`, `b` are sixteen bytes each.
            unsafe {
                let planes = vld3q_u8(pixels.as_ptr());
                vst1q_u8(r.as_mut_ptr(), planes.0);
                vst1q_u8(g.as_mut_ptr(), planes.1);
                vst1q_u8(b.as_mut_ptr(), planes.2);
            }
        }
        let (half, rest) = rest.as_chunks::<24>();
        let (r_half, r_rest) = r_rest.as_chunks_mut::<8>();
        let (g_half, g_rest) = g_rest.as_chunks_mut::<8>();
        let (b_half, b_rest) = b_rest.as_chunks_mut::<8>();
        for (((pixels, r), g), b) in half
            .iter()
            .zip(r_half.iter_mut())
            .zip(g_half.iter_mut())
            .zip(b_half.iter_mut())
        {
            // SAFETY: `pixels` is 24 bytes (eight pixels); `r`, `g`, `b` are eight bytes each.
            unsafe {
                let planes = vld3_u8(pixels.as_ptr());
                vst1_u8(r.as_mut_ptr(), planes.0);
                vst1_u8(g.as_mut_ptr(), planes.1);
                vst1_u8(b.as_mut_ptr(), planes.2);
            }
        }
        super::split_scalar(rest, r_rest, g_rest, b_rest);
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
pub(crate) mod avx2 {
    use core::arch::x86_64::{__m128i, _mm_or_si128, _mm_shuffle_epi8};

    use multiversion::multiversion;

    /// With AVX2 on for the whole build, `multiversion` runs the clone without `target_feature`,
    /// where `match_target!` still takes the AVX2 arm but a kernel call would need `unsafe`, so
    /// both clones take `$plain`.
    macro_rules! kernel_or_plain {
        ($kernel:expr, $plain:expr $(,)?) => {{
            #[cfg(target_feature = "avx2")]
            {
                $plain
            }
            #[cfg(not(target_feature = "avx2"))]
            {
                multiversion::target::match_target! {
                    "x86_64+avx2" => $kernel,
                    _ => $plain,
                }
            }
        }};
    }
    pub(crate) use kernel_or_plain;

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn split(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
        #[cfg(test)]
        super::ONE_RUN_ENTRIES.set(super::ONE_RUN_ENTRIES.get() + 1);
        kernel_or_plain!(
            split_avx2(pixels, r, g, b),
            super::split_scalar(pixels, r, g, b)
        );
    }

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn split_rows(
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        kernel_or_plain!(
            split_rows_avx2(pixels, stride, r, g, b, run),
            super::split_rows_with(pixels, stride, r, g, b, run, super::split_scalar)
        );
    }

    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn split_rows_short(
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        kernel_or_plain!(
            split_rows_short_avx2(pixels, stride, r, g, b, run),
            super::split_rows_with(pixels, stride, r, g, b, run, super::split_scalar)
        );
    }

    /// Writes the first fourteen bytes of one plane as two overlapping eight-byte stores (`0..8`
    /// and `6..14`), not the three stores (`8 + 4 + 2`) of a fourteen-byte copy.
    #[inline]
    fn store14_two8(dst: &mut [u8; 14], src: &[u8; 16]) {
        dst[..8].copy_from_slice(&src[..8]);
        dst[6..14].copy_from_slice(&src[6..14]);
    }

    /// Out of line, so its six eight-pixel masks do not take registers beside the nine
    /// sixteen-pixel masks of the hot loop.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn split14_tail(pixels: &[u8], r: &mut [u8; 14], g: &mut [u8; 14], b: &mut [u8; 14]) {
        split8_at(pixels, r, g, b, 0);
        split8_at(pixels, r, g, b, 6);
    }

    #[target_feature(enable = "avx2")]
    fn split_rows_short_avx2(
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        if run == 14 {
            for (k, ((r, g), b)) in r
                .as_chunks_mut::<14>()
                .0
                .iter_mut()
                .zip(g.as_chunks_mut::<14>().0)
                .zip(b.as_chunks_mut::<14>().0)
                .enumerate()
            {
                let at = 3 * k * stride;
                if let Some(chunk) = pixels[at..].first_chunk::<48>() {
                    let [rp, gp, bp] = deinterleave16(*chunk);
                    store14_two8(r, &rp);
                    store14_two8(g, &gp);
                    store14_two8(b, &bp);
                } else {
                    split14_tail(&pixels[at..at + 42], r, g, b);
                }
            }
            return;
        }
        for (k, ((r, g), b)) in r
            .chunks_exact_mut(run)
            .zip(g.chunks_exact_mut(run))
            .zip(b.chunks_exact_mut(run))
            .enumerate()
        {
            let at = 3 * k * stride;
            let pixels = &pixels[at..at + 3 * run];
            split8_at(pixels, r, g, b, 0);
            if run > 8 {
                split8_at(pixels, r, g, b, run - 8);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    fn split_rows_avx2(
        pixels: &[u8],
        stride: usize,
        r: &mut [u8],
        g: &mut [u8],
        b: &mut [u8],
        run: usize,
    ) {
        if run == 16 {
            for (k, ((r, g), b)) in r
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(g.as_chunks_mut::<16>().0)
                .zip(b.as_chunks_mut::<16>().0)
                .enumerate()
            {
                let at = 3 * k * stride;
                if let Some(pixels) = pixels[at..at + 48].first_chunk::<48>() {
                    [*r, *g, *b] = deinterleave16(*pixels);
                }
            }
            return;
        }
        for (k, ((r, g), b)) in r
            .chunks_exact_mut(run)
            .zip(g.chunks_exact_mut(run))
            .zip(b.chunks_exact_mut(run))
            .enumerate()
        {
            let at = 3 * k * stride;
            split_avx2(&pixels[at..at + 3 * run], r, g, b);
        }
    }

    /// `0x80` makes the shuffle write zero, so the or of one shuffle per word gathers the whole.
    pub(crate) const fn place(src: usize, word: usize) -> u8 {
        if src / 16 == word {
            (src % 16) as u8
        } else {
            0x80
        }
    }

    const fn plane_masks<const WORDS: usize>(channel: usize, pixels: usize) -> [[u8; 16]; WORDS] {
        assert!(3 * pixels <= 16 * WORDS);
        let mut masks = [[0x80; 16]; WORDS];
        let mut word = 0;
        while word < WORDS {
            let mut i = 0;
            while i < pixels {
                masks[word][i] = place(3 * i + channel, word);
                i += 1;
            }
            word += 1;
        }
        masks
    }
    const RED16: [[u8; 16]; 3] = plane_masks(0, 16);
    const GREEN16: [[u8; 16]; 3] = plane_masks(1, 16);
    const BLUE16: [[u8; 16]; 3] = plane_masks(2, 16);
    const RED8: [[u8; 16]; 2] = plane_masks(0, 8);
    const GREEN8: [[u8; 16]; 2] = plane_masks(1, 8);
    const BLUE8: [[u8; 16]; 2] = plane_masks(2, 8);

    #[inline]
    #[target_feature(enable = "avx2")]
    fn plane16(words: [__m128i; 3], masks: &[[u8; 16]; 3]) -> __m128i {
        _mm_or_si128(
            _mm_or_si128(
                _mm_shuffle_epi8(words[0], bytemuck::must_cast(masks[0])),
                _mm_shuffle_epi8(words[1], bytemuck::must_cast(masks[1])),
            ),
            _mm_shuffle_epi8(words[2], bytemuck::must_cast(masks[2])),
        )
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(in crate::vision) fn deinterleave16(run: [u8; 48]) -> [[u8; 16]; 3] {
        let words: [__m128i; 3] = bytemuck::must_cast(run);
        [
            bytemuck::must_cast(plane16(words, &RED16)),
            bytemuck::must_cast(plane16(words, &GREEN16)),
            bytemuck::must_cast(plane16(words, &BLUE16)),
        ]
    }

    const fn interleave_masks(plane: usize) -> [[u8; 16]; 3] {
        let mut masks = [[0x80; 16]; 3];
        let mut k = 0;
        while k < 3 {
            let mut i = 0;
            while i < 16 {
                let g = 16 * k + i;
                if g % 3 == plane {
                    masks[k][i] = (g / 3) as u8;
                }
                i += 1;
            }
            k += 1;
        }
        masks
    }
    const RED_OUT: [[u8; 16]; 3] = interleave_masks(0);
    const GREEN_OUT: [[u8; 16]; 3] = interleave_masks(1);
    const BLUE_OUT: [[u8; 16]; 3] = interleave_masks(2);

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(crate) fn interleave16(planes: [[u8; 16]; 3]) -> [u8; 48] {
        let [r, g, b]: [__m128i; 3] = bytemuck::must_cast(planes);
        let word = |k: usize| {
            _mm_or_si128(
                _mm_or_si128(
                    _mm_shuffle_epi8(r, bytemuck::must_cast(RED_OUT[k])),
                    _mm_shuffle_epi8(g, bytemuck::must_cast(GREEN_OUT[k])),
                ),
                _mm_shuffle_epi8(b, bytemuck::must_cast(BLUE_OUT[k])),
            )
        };
        bytemuck::must_cast([word(0), word(1), word(2)])
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn plane8(words: [__m128i; 2], masks: &[[u8; 16]; 2]) -> [u8; 8] {
        let gathered = _mm_or_si128(
            _mm_shuffle_epi8(words[0], bytemuck::must_cast(masks[0])),
            _mm_shuffle_epi8(words[1], bytemuck::must_cast(masks[1])),
        );
        let halves: [[u8; 8]; 2] = bytemuck::must_cast(gathered);
        halves[0]
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn split8_at(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8], at: usize) {
        #[cfg(test)]
        super::EIGHT_STEPS.set(super::EIGHT_STEPS.get() + 1);
        if let (Some(pixels), Some(r), Some(g), Some(b)) = (
            pixels[3 * at..].first_chunk::<24>(),
            r[at..].first_chunk_mut::<8>(),
            g[at..].first_chunk_mut::<8>(),
            b[at..].first_chunk_mut::<8>(),
        ) {
            let thirds: [[u8; 8]; 3] = bytemuck::must_cast(*pixels);
            let words: [__m128i; 2] =
                bytemuck::must_cast([thirds[0], thirds[1], thirds[2], [0u8; 8]]);
            *r = plane8(words, &RED8);
            *g = plane8(words, &GREEN8);
            *b = plane8(words, &BLUE8);
        }
    }

    /// A tail shorter than the step is one more step over the run's last pixels, rewriting the
    /// shared pixels with the same bytes.
    #[target_feature(enable = "avx2")]
    fn split_avx2(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
        let run = r.len();
        if run < 8 {
            return super::split_scalar(pixels, r, g, b);
        }
        if run < 16 {
            split8_at(pixels, r, g, b, 0);
            if run > 8 {
                split8_at(pixels, r, g, b, run - 8);
            }
            return;
        }
        for (((pixels, r), g), b) in pixels
            .as_chunks::<48>()
            .0
            .iter()
            .zip(r.as_chunks_mut::<16>().0)
            .zip(g.as_chunks_mut::<16>().0)
            .zip(b.as_chunks_mut::<16>().0)
        {
            [*r, *g, *b] = deinterleave16(*pixels);
        }
        if run.is_multiple_of(16) {
            return;
        }
        if let (Some(pixels), Some(r), Some(g), Some(b)) = (
            pixels.last_chunk::<48>(),
            r.last_chunk_mut::<16>(),
            g.last_chunk_mut::<16>(),
            b.last_chunk_mut::<16>(),
        ) {
            [*r, *g, *b] = deinterleave16(*pixels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_run_length_splits_into_its_channels() {
        for n in 0..=40 {
            let pixels: Vec<u8> = (0..3 * n).map(|i| (i * 37 % 251) as u8).collect();
            for splitter in [RgbSplitter::detect(), RgbSplitter::scalar()] {
                let (mut r, mut g, mut b) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
                splitter.split(&pixels, &mut r, &mut g, &mut b);
                for i in 0..n {
                    assert_eq!(
                        (r[i], g[i], b[i]),
                        (pixels[3 * i], pixels[3 * i + 1], pixels[3 * i + 2]),
                        "n {n} {splitter:?} pixel {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn rows_a_stride_apart_split_into_runs_back_to_back() {
        let rows = 5;
        for run in 1..=40 {
            for stride in [run, run + 13] {
                let len = 3 * ((rows - 1) * stride + run);
                let pixels: Vec<u8> = (0..len).map(|i| (i * 37 % 251) as u8).collect();
                for splitter in [RgbSplitter::detect(), RgbSplitter::scalar()] {
                    let n = rows * run;
                    let (mut r, mut g, mut b) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
                    splitter.split_rows(&pixels, stride, &mut r, &mut g, &mut b, run);
                    for k in 0..rows {
                        for i in 0..run {
                            let p = 3 * (k * stride + i);
                            assert_eq!(
                                (r[k * run + i], g[k * run + i], b[k * run + i]),
                                (pixels[p], pixels[p + 1], pixels[p + 2]),
                                "run {run} stride {stride} {splitter:?} row {k} pixel {i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn short_row_split_14_borders_and_other_short_runs_equal_scalar() {
        let vector = RgbSplitter::detect();
        let scalar = RgbSplitter::scalar();
        let kernels =
            cfg!(all(target_arch = "x86_64", not(target_feature = "avx2"))) && vector.is_vector();

        let check = |pixels: &[u8], stride: usize, rows: usize, run: usize, label: &str| {
            let n = rows * run;
            let (mut vr, mut vg, mut vb) = (vec![0xA5u8; n], vec![0xA5u8; n], vec![0xA5u8; n]);
            let (mut sr, mut sg, mut sb) = (vec![0x5Au8; n], vec![0x5Au8; n], vec![0x5Au8; n]);
            let before = split_counts();
            vector.split_rows_short(pixels, stride, &mut vr, &mut vg, &mut vb, run);
            let after = split_counts();
            scalar.split_rows_short(pixels, stride, &mut sr, &mut sg, &mut sb, run);
            assert!(
                vr == sr && vg == sg && vb == sb,
                "{label}: vector planes differ from scalar"
            );
            after.eight_steps - before.eight_steps
        };

        vector.split_rows_short(&[], 14, &mut [], &mut [], &mut [], 14);
        scalar.split_rows_short(&[], 14, &mut [], &mut [], &mut [], 14);

        for rows in [1usize, 2, 3, 5, 13, 14, 15, 29] {
            for stride in [14usize, 15, 16, 27] {
                let min_len = 3 * ((rows - 1) * stride + 14);
                // 0 and 5 leave 42 and 47 bytes from the row's start (cold tail); 6, 42, 47 and 48
                // leave 48 or more (sixteen-pixel path).
                for extra in [0usize, 5, 6, 42, 47, 48] {
                    let pixels: Vec<u8> = (0..min_len + extra)
                        .map(|i| (i.wrapping_mul(41) % 251) as u8)
                        .collect();
                    let label = format!("rows={rows} stride={stride} extra={extra}");
                    let eight_steps = check(&pixels, stride, rows, 14, &label);
                    if kernels {
                        let expected_tail = usize::from(extra < 6) * 2;
                        assert_eq!(eight_steps, expected_tail, "{label}: eight_steps");
                    }
                }
            }
        }

        for run in SHORT_RUN..WHOLE_RUN {
            for rows in [1usize, 5, 14] {
                for stride in [run, run + 11] {
                    let len = 3 * ((rows - 1) * stride + run);
                    let pixels: Vec<u8> = (0..len + 48)
                        .map(|i| (i.wrapping_mul(53) % 241) as u8)
                        .collect();
                    let label = format!("run={run} rows={rows} stride={stride}");
                    let eight_steps = check(&pixels, stride, rows, run, &label);
                    if kernels && run != 14 {
                        let per_row = if run > SHORT_RUN { 2 } else { 1 };
                        assert_eq!(eight_steps, rows * per_row, "{label}: eight_steps");
                    }
                }
            }
        }
    }
}
