//! Splitting a run of interleaved RGB pixels into its three channel runs: the
//! inner step of the patch layouts that store a patch channel by channel. On
//! AArch64 the vector unit's de-interleaving load reads sixteen pixels into
//! their three planes in one instruction; on x86-64 three byte shuffles per
//! plane gather the same sixteen pixels; elsewhere a plain loop does the
//! same copies. Pure copies, so every path writes the same bytes.
//!
//! The AArch64 path is the module's only use of `core::arch` vector loads and
//! stores, hence the local override of the workspace-wide
//! `unsafe_code = "deny"`; every pointer it forms comes from an exact-size
//! chunk of a slice. The x86-64 path carries no `unsafe`: `multiversion`
//! selects its AVX2 clone at the first call, and every vector word enters and
//! leaves it through a `bytemuck` cast of an exact-size byte array.
#![cfg_attr(target_arch = "aarch64", allow(unsafe_code))]

#[cfg(test)]
use std::cell::Cell;

/// The run splitter for this machine: the vector path where the vector unit
/// was detected, the scalar one otherwise. Only [`detect`](Self::detect)
/// builds one (and the test-only `scalar`), so the vector
/// call it makes rests on a detection of its own, not on a flag a caller
/// passes; a caller detects once and splits many runs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RgbSplitter {
    vector: bool,
}

impl RgbSplitter {
    /// The splitter for this machine, the detection done once.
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

    /// The scalar path, for comparing the two.
    #[cfg(test)]
    pub(crate) fn scalar() -> Self {
        Self { vector: false }
    }

    /// Whether this splitter takes the vector path.
    #[cfg(test)]
    pub(crate) fn is_vector(self) -> bool {
        self.vector
    }

    /// `pixels` (`3 * n` bytes, interleaved) into `r`, `g` and `b` (`n` bytes
    /// each).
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

    /// Runs of `run` pixels that lie `stride` pixels apart in `pixels`, run
    /// `k` from pixel `k * stride`, into `r`, `g` and `b`, where they lie
    /// back to back (`run` bytes each, one run per `run` bytes of `r`): the
    /// rows of a patch in one call, so the vector path is entered once for
    /// all of them rather than once a row.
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

    /// [`split_rows`](Self::split_rows) for runs of eight to fifteen pixels
    /// (the rows of a fourteen-pixel patch): on the vector path a run of
    /// fourteen whose row has 48 bytes from its start is one sixteen-pixel
    /// step (falling back to two eight-pixel steps only when fewer than 48
    /// bytes remain), and every other run of eight to fifteen is the one or
    /// two eight-pixel steps the run's own split takes, in place, with no call
    /// a row. `pixels` may extend past the last run, so pass the rest of the
    /// frame rather than slicing at the last pixel. Every other path splits
    /// each row as `split_rows` does.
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

/// The shortest run [`RgbSplitter::split_rows_short`] takes: one
/// eight-pixel step of the vector path fits in a row of it. A sub-patch
/// whose rows are shorter has no step to take in place, so the image
/// layouts keep a splitter call a row for it.
pub(crate) const SHORT_RUN: usize = 8;

/// The shortest run a sub-patch's rows go to [`RgbSplitter::split_rows`]
/// with in the image layouts: a row of it holds one sixteen-pixel step of
/// the vector path, which `split_rows` takes in place at a run of exactly
/// sixteen. Runs from [`SHORT_RUN`] up to it go to `split_rows_short`.
pub(crate) const WHOLE_RUN: usize = 16;

#[cfg(test)]
thread_local! {
    /// Calls of [`RgbSplitter::split_rows_short`] on this thread: what a test
    /// of the form a caller chose counts.
    static SHORT_CALLS: Cell<usize> = const { Cell::new(0) };
    /// Calls of [`RgbSplitter::split_rows`] on this thread.
    static WHOLE_CALLS: Cell<usize> = const { Cell::new(0) };
    /// Eight-pixel steps of the vector path on this thread, from whichever
    /// split took them.
    static EIGHT_STEPS: Cell<usize> = const { Cell::new(0) };
    /// Entries of the x86-64 split of one run on this thread: one for
    /// every [`RgbSplitter::split`] the vector path takes, so a split of
    /// rows that went back to a call a row shows here.
    static ONE_RUN_ENTRIES: Cell<usize> = const { Cell::new(0) };
}

/// What the calling thread has split so far, as counts.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SplitCounts {
    /// Calls of [`RgbSplitter::split_rows`].
    pub(crate) whole: usize,
    /// Calls of [`RgbSplitter::split_rows_short`].
    pub(crate) short: usize,
    /// Eight-pixel steps of the vector path.
    pub(crate) eight_steps: usize,
    /// Entries of the x86-64 split of one run.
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

/// The loop of [`RgbSplitter::split_rows`], each run split by `split`.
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

    /// Sixteen pixels per de-interleaving load, then eight, then the rest
    /// one by one; every load and store on an exact-size chunk.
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
            // SAFETY: `pixels` is 48 bytes (sixteen pixels); `r`, `g`, `b`
            // are sixteen bytes each.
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
            // SAFETY: `pixels` is 24 bytes (eight pixels); `r`, `g`, `b` are
            // eight bytes each.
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

/// The x86-64 path: a plane of sixteen pixels is three byte shuffles, one per
/// 16-byte word of the run, combined with two ors; eight pixels take one word
/// and a half. `multiversion` compiles the entry with AVX2 and without and
/// selects the clone at the first call; the clone without AVX2 is the plain
/// loop, reached only through a splitter built without the detection, which
/// none is. No `unsafe`: the words move through `bytemuck` casts of
/// exact-size arrays. The detection is the crate's for its other x86-64
/// paths; the shuffles themselves need SSSE3, which every AVX2 core has.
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
pub(crate) mod avx2 {
    use core::arch::x86_64::{__m128i, _mm_or_si128, _mm_shuffle_epi8};

    use multiversion::multiversion;

    /// The body of an entry that `multiversion` compiles with AVX2 and
    /// without: `$kernel` in the clone with AVX2, `$plain` in the other.
    ///
    /// A build with AVX2 on for all of its code (a `target-cpu` that has it)
    /// takes `$plain` in both clones. `multiversion` does not dispatch in
    /// such a build: it runs the clone that carries no `target_feature`
    /// attribute, where `match_target!` takes the AVX2 arm all the same, and
    /// a function without the attribute may not call a kernel. `$plain` is
    /// compiled with the features of the build there.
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

    /// `pixels` (`3 * n` bytes, interleaved) into `r`, `g` and `b` (`n`
    /// bytes each).
    #[multiversion(targets("x86_64+avx2"))]
    pub(super) fn split(pixels: &[u8], r: &mut [u8], g: &mut [u8], b: &mut [u8]) {
        #[cfg(test)]
        super::ONE_RUN_ENTRIES.set(super::ONE_RUN_ENTRIES.get() + 1);
        kernel_or_plain!(
            split_avx2(pixels, r, g, b),
            super::split_scalar(pixels, r, g, b)
        );
    }

    /// [`split`] for runs `stride` pixels apart, as
    /// [`RgbSplitter::split_rows`](super::RgbSplitter::split_rows) lays
    /// them out: one entry for every run.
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

    /// The vector path of
    /// [`RgbSplitter::split_rows_short`](super::RgbSplitter::split_rows_short),
    /// or the portable split a row where the CPU has no AVX2.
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

    /// Writes the first fourteen bytes of one deinterleaved sixteen-byte plane
    /// into `dst` as two overlapping eight-byte stores (`0..8` and `6..14`),
    /// avoiding the three-store (`8 + 4 + 2`) sequence of a fourteen-byte copy.
    #[inline]
    fn store14_two8(dst: &mut [u8; 14], src: &[u8; 16]) {
        dst[..8].copy_from_slice(&src[..8]);
        dst[6..14].copy_from_slice(&src[6..14]);
    }

    /// Out-of-line cold fallback for a fourteen-pixel row with fewer than 48
    /// bytes remaining in `pixels`: kept out of `split_rows_short_avx2` so the
    /// six eight-pixel shuffle masks do not occupy registers alongside the nine
    /// sixteen-pixel masks of the hot loop.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    fn split14_tail(pixels: &[u8], r: &mut [u8; 14], g: &mut [u8; 14], b: &mut [u8; 14]) {
        split8_at(pixels, r, g, b, 0);
        split8_at(pixels, r, g, b, 6);
    }

    /// Each run of eight to fifteen pixels in place on AVX2. A run of fourteen
    /// (the rows of a 14x14 vision patch) takes one sixteen-pixel
    /// [`deinterleave16`] step whenever 48 bytes remain from the row's start
    /// and writes each plane with two overlapping eight-byte stores; only a row
    /// with fewer than 48 bytes left falls back to the cold two-step
    /// [`split14_tail`]. Every other run of eight to fifteen keeps the one or
    /// two eight-pixel steps.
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

    /// The loop of [`split_rows`] with each run split in this clone. A run of
    /// one step (sixteen pixels: the rows of a sixteen-pixel patch) is that
    /// step in place, with no call to [`split_avx2`] and no test of the run
    /// length a row.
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

    /// The shuffle-mask byte that takes source byte `src` of a run when it
    /// lies in 16-byte word `word` of the run, and zero (`0x80`) when it does
    /// not, so the or of one shuffle per word gathers the whole.
    pub(crate) const fn place(src: usize, word: usize) -> u8 {
        if src / 16 == word {
            (src % 16) as u8
        } else {
            0x80
        }
    }

    /// The masks that gather one plane of `pixels` pixels from the run's
    /// `WORDS` words: output byte `i` is source byte `3 i + channel`.
    /// Sixteen pixels span three words; eight pixels span a word and a half,
    /// the rest of the plane zero.
    const fn plane_masks<const WORDS: usize>(channel: usize, pixels: usize) -> [[u8; 16]; WORDS] {
        // The words hold the three channel bytes of every pixel.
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

    /// One plane of sixteen pixels from the run's three words.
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

    /// Sixteen interleaved pixels (48 bytes) as their three planes of
    /// sixteen bytes.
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

    /// The inverse: the masks that spread one `plane` over the three output
    /// words, where output word `k`'s byte `i` is byte `(16 k + i) / 3` of
    /// plane `(16 k + i) % 3`.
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

    /// Three planes of sixteen bytes as sixteen interleaved pixels (48
    /// bytes): the inverse of [`deinterleave16`].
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

    /// One plane of eight pixels from the run's word and a half.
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

    /// Sixteen pixels per step, or eight for a run under sixteen. A tail
    /// shorter than the step is one more step over the run's last pixels,
    /// which rewrites the pixels the two steps share with the same bytes.
    /// Only a run under eight pixels goes one by one.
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

    /// Runs of every length from 0 to 40 pixels (whole sixteens, eights and
    /// remainders): the three channel runs are the pixels' bytes in order,
    /// on the vector path and the scalar one alike.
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

    /// Five runs of every length from 1 to 40 pixels (whole sixteens, eights
    /// and remainders), back to back and a stride wider than the run apart,
    /// the input ending where the last run ends: each channel holds the
    /// pixels' bytes run by run, on the vector path and the scalar one alike.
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

    /// The 14-pixel fast arm of `split_rows_short` against the portable scalar
    /// split at every border:
    /// - one 14x14 patch;
    /// - canvases whose row count is not a multiple of 14 (1, 2, 3, 5, 13, 15, 29);
    /// - the last row of the last patch with 42, 47 and 48 bytes from its start
    ///   (0, 5 and 6 bytes behind the last pixel) and with 42, 47 and 48 bytes
    ///   behind the last pixel, checking both the bytes and whether the cold
    ///   eight-pixel fallback ran;
    /// - every other run length `split_rows_short` serves (8..=15) at tight and
    ///   wide strides against the scalar split.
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

        // 0) Empty output with an empty input exercises the r.is_empty() guard.
        vector.split_rows_short(&[], 14, &mut [], &mut [], &mut [], 14);
        scalar.split_rows_short(&[], 14, &mut [], &mut [], &mut [], 14);

        // 1) One 14x14 patch (exact fit, 0 trailing bytes behind the last pixel)
        //    and canvases whose row count is not a multiple of 14.
        for rows in [1usize, 2, 3, 5, 13, 14, 15, 29] {
            for stride in [14usize, 15, 16, 27] {
                let min_len = 3 * ((rows - 1) * stride + 14);
                // Trailing bytes behind the last row's 42 bytes:
                // 0 -> 42 bytes from last row's start (tail),
                // 5 -> 47 bytes from last row's start (tail),
                // 6 -> 48 bytes from last row's start (16-pixel fast path),
                // plus 42, 47 and 48 extra bytes behind the last pixel.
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

        // 2) Every other run length split_rows_short serves (8..=15) stays equal
        //    to scalar and keeps its eight-pixel step counts.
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
