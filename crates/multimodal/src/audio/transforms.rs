#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use std::arch::x86_64::{__m256d, __m256i};
use std::{
    f32::consts::PI as PI_F32,
    f64::consts::PI,
    mem::size_of,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use crate::{
    audio::reserve_refused,
    error::TransformError,
    vision::scratch::{try_take_f32_from_shelf_lease, F32ShelfLease},
};

pub(super) fn hann_window(window_size: usize) -> Vec<f32> {
    (0..window_size)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / window_size as f64).cos()) as f32)
        .collect()
}

fn hz_to_mel(frequency: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if frequency >= min_log_hz {
        min_log_mel + (frequency / min_log_hz).ln() / logstep
    } else {
        frequency / f_sp
    }
}

fn mel_to_hz(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        mel * f_sp
    }
}

/// An all-zero filter gets an empty band; a product over the band equals the product over the row
/// bit for bit only when every power is finite.
pub(super) fn mel_bands(filters: &[f32], n_mels: usize, fft_bins: usize) -> Vec<(usize, usize)> {
    (0..n_mels)
        .map(|mel| {
            let row = &filters[mel * fft_bins..(mel + 1) * fft_bins];
            match row.iter().position(|weight| *weight != 0.0) {
                Some(first) => {
                    let last = row
                        .iter()
                        .rposition(|weight| *weight != 0.0)
                        .map_or(first, |index| index + 1);
                    (first, last)
                }
                None => (0, 0),
            }
        })
        .collect()
}

pub(super) fn mel_basis(sample_rate: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let fft_bins = n_fft / 2 + 1;
    let mut fft_freqs = Vec::with_capacity(fft_bins);
    for bin in 0..fft_bins {
        fft_freqs.push(bin as f64 * sample_rate as f64 / n_fft as f64);
    }

    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(sample_rate as f64 / 2.0);
    let mut mel_edges = Vec::with_capacity(n_mels + 2);
    for i in 0..n_mels + 2 {
        let t = i as f64 / (n_mels + 1) as f64;
        mel_edges.push(mel_to_hz(mel_min + (mel_max - mel_min) * t));
    }

    let mel_widths: Vec<f64> = mel_edges.windows(2).map(|w| w[1] - w[0]).collect();
    let mut weights = vec![0.0_f32; n_mels * fft_bins];
    for mel in 0..n_mels {
        let enorm = 2.0 / (mel_edges[mel + 2] - mel_edges[mel]);
        for (bin, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - mel_edges[mel]) / mel_widths[mel];
            let upper = (mel_edges[mel + 2] - freq) / mel_widths[mel + 1];
            weights[mel * fft_bins + bin] = lower.min(upper).max(0.0).mul_add(enorm, 0.0) as f32;
        }
    }
    weights
}

/// A kernel over 4 096 coefficients or a table over 2^22 is refused before it is built; a corrupt
/// header rate can otherwise cost minutes. The 4 096 bound keeps the exact accumulator under 2^114
/// in `i128` and each AVX2 `i64` limb sum `<= 2^63 - 2^32`.
const MAX_RESAMPLE_KERNEL_LEN: usize = 1 << 12;
const MAX_RESAMPLE_KERNEL_VALUES: usize = 1 << 22;

const _: () = assert!(
    MAX_RESAMPLE_KERNEL_LEN.next_multiple_of(4) <= PhaseSpan::LEN_MASK as usize
        && (PhaseSpan::LEN_MASK >> PhaseSpan::PAD_SHIFT) == 0
        && (3_u16 << PhaseSpan::PAD_SHIFT) < PhaseSpan::SYM_BIT
);
const _: () = assert!(MAX_RESAMPLE_KERNEL_LEN <= 1 << 12);
const _: () = assert!(MAX_RESAMPLE_KERNEL_VALUES <= u32::MAX as usize);

const MAX_CACHED_KERNELS: usize = 16;
const MAX_CACHED_KERNEL_BYTES: usize = 4 << 20;

#[derive(Clone, Copy)]
struct PhaseSpan {
    tap_start: u32,
    window_offset: u16,
    /// Limb kernels pack `padded_len` in bits `0..=12` (`<= 4096`), `pad = padded_len - raw_len`
    /// (`0..=3`) in bits `13..=14`, and exact symmetry (`orig_freq <= 2`) in bit 15.
    tap_len: u16,
}

impl PhaseSpan {
    const LEN_MASK: u16 = 0x1fff;
    const PAD_SHIFT: u32 = 13;
    const SYM_BIT: u16 = 0x8000;

    #[inline(always)]
    const fn unpacked_len(self) -> usize {
        self.tap_len as usize
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    const fn raw_len(self) -> usize {
        ((self.tap_len & Self::LEN_MASK) - ((self.tap_len >> Self::PAD_SHIFT) & 3)) as usize
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    const fn padded_len(self) -> usize {
        (self.tap_len & Self::LEN_MASK) as usize
    }

    #[cfg(all(target_arch = "x86_64", any(test, not(target_feature = "avx2"))))]
    #[inline(always)]
    const fn is_symmetric(self) -> bool {
        (self.tap_len & Self::SYM_BIT) != 0
    }

    #[cfg(test)]
    const fn unpadded(tap_start: u32, window_offset: u16, tap_len: u16) -> Self {
        Self {
            tap_start,
            window_offset,
            tap_len,
        }
    }
}

struct PolyphaseKernel<T> {
    key: (usize, usize),
    kernel_len: usize,
    taps: Vec<T>,
    phases: Vec<PhaseSpan>,
    limbs: bool,
}

impl<T> PolyphaseKernel<T> {
    fn byte_size(&self) -> usize {
        self.taps.capacity() * size_of::<T>() + self.phases.capacity() * size_of::<PhaseSpan>()
    }
}

struct KernelCache<T>(Mutex<Vec<Arc<PolyphaseKernel<T>>>>);

impl<T> KernelCache<T> {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn entries(&self) -> MutexGuard<'_, Vec<Arc<PolyphaseKernel<T>>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lookup(
        entries: &mut Vec<Arc<PolyphaseKernel<T>>>,
        key: (usize, usize),
    ) -> Option<Arc<PolyphaseKernel<T>>> {
        let pos = entries.iter().rposition(|kernel| kernel.key == key)?;
        let hit = Arc::clone(&entries[pos]);
        if pos + 1 < entries.len() {
            let entry = entries.remove(pos);
            entries.push(entry);
        }
        Some(hit)
    }

    fn get_or_build(
        &self,
        key: (usize, usize),
        build: impl FnOnce() -> Result<PolyphaseKernel<T>, TransformError>,
    ) -> Result<Arc<PolyphaseKernel<T>>, TransformError> {
        if let Some(hit) = Self::lookup(&mut self.entries(), key) {
            return Ok(hit);
        }

        let built = Arc::new(build()?);
        let cost = built.byte_size();
        if cost > MAX_CACHED_KERNEL_BYTES {
            return Ok(built);
        }

        let mut evicted: [Option<Arc<PolyphaseKernel<T>>>; MAX_CACHED_KERNELS] =
            [const { None }; MAX_CACHED_KERNELS];
        let out = {
            let mut entries = self.entries();
            if let Some(existing) = Self::lookup(&mut entries, key) {
                existing
            } else {
                let mut held: usize = entries.iter().map(|kernel| kernel.byte_size()).sum();
                let mut slot = 0;
                while !entries.is_empty()
                    && (entries.len() >= MAX_CACHED_KERNELS
                        || held + cost > MAX_CACHED_KERNEL_BYTES)
                {
                    let old = entries.remove(0);
                    held -= old.byte_size();
                    evicted[slot] = Some(old);
                    slot += 1;
                }
                entries.push(Arc::clone(&built));
                built
            }
        };
        drop(evicted);
        Ok(out)
    }
}

static SINGLE_KERNELS: KernelCache<f32> = KernelCache::new();
static EXACT_KERNELS: KernelCache<i64> = KernelCache::new();

/// Support for half-width `width` falls in `shift + 1..=shift + 2 * width`.
/// The extra taps on each end cover `f32` rounding of the tap coordinate.
fn build_polyphase_kernel<T: Copy + PartialEq>(
    key: (usize, usize),
    width: usize,
    kernel_len: usize,
    zero: T,
    mut tap_at: impl FnMut(usize, usize) -> T,
) -> Result<PolyphaseKernel<T>, TransformError> {
    let (orig_freq, new_freq) = key;
    let tap_budget = new_freq.saturating_mul(2 * width).saturating_add(5);
    let mut taps = Vec::new();
    taps.try_reserve_exact(tap_budget)
        .map_err(|error| reserve_refused("failed to allocate audio resample kernel", error))?;
    let mut phases = Vec::new();
    phases
        .try_reserve_exact(new_freq)
        .map_err(|error| reserve_refused("failed to allocate audio resample phases", error))?;

    for phase in 0..new_freq {
        let start = taps.len();
        let mut end = start;
        let mut window_offset = 0_u16;
        let shift = ((phase as u64 * orig_freq as u64) / new_freq as u64) as usize;
        let k_lo = shift.saturating_sub(2);
        let k_hi = shift.saturating_add(2 * width + 3).min(kernel_len);
        for kernel_index in k_lo..k_hi {
            let weight = tap_at(phase, kernel_index);
            if taps.len() == start {
                if weight == zero {
                    continue;
                }
                window_offset = kernel_index as u16;
            }
            taps.push(weight);
            if weight != zero {
                end = taps.len();
            }
        }
        taps.truncate(end);
        phases.push(PhaseSpan {
            tap_start: start as u32,
            window_offset,
            tap_len: (end - start) as u16,
        });
    }

    Ok(PolyphaseKernel {
        key,
        kernel_len,
        taps,
        phases,
        limbs: false,
    })
}

fn resample_kernel_size(
    src_sample_rate: usize,
    dst_sample_rate: usize,
    orig_freq: usize,
    new_freq: usize,
    width: usize,
) -> Result<(usize, usize), TransformError> {
    let kernel_len = width
        .checked_mul(2)
        .and_then(|value| value.checked_add(orig_freq))
        .ok_or_else(|| TransformError::ShapeError("audio resample kernel is too large".into()))?;
    let kernel_values = new_freq
        .checked_mul(kernel_len)
        .ok_or_else(|| TransformError::ShapeError("audio resample kernel size overflow".into()))?;
    if kernel_len > MAX_RESAMPLE_KERNEL_LEN || kernel_values > MAX_RESAMPLE_KERNEL_VALUES {
        return Err(TransformError::ShapeError(format!(
            "audio sample rate {src_sample_rate} Hz has no resampling kernel of a practical \
             size for {dst_sample_rate} Hz ({kernel_len} coefficients per output, \
             {kernel_values} in the table)"
        )));
    }
    Ok((kernel_len, kernel_values))
}

pub(super) fn resampled_len(
    samples: usize,
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<usize, TransformError> {
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples == 0 || src_sample_rate == dst_sample_rate {
        return Ok(samples);
    }
    let len = (samples as u128 * dst_sample_rate as u128).div_ceil(src_sample_rate as u128);
    usize::try_from(len)
        .map_err(|_| TransformError::ShapeError("resampled audio length exceeds usize".to_string()))
}

/// Refused where the output would exceed `SMG_AUDIO_MAX_DECODED_BYTES`; the returned length is the
/// one to reserve.
pub(super) fn ensure_resampled_within_cap(
    samples: usize,
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<usize, TransformError> {
    let resampled = resampled_len(samples, src_sample_rate, dst_sample_rate)?;
    super::decode::ensure_audio_byte_limit(
        "resampled",
        resampled.saturating_mul(size_of::<f32>()),
        super::decode::audio_max_decoded_bytes(),
    )?;
    Ok(resampled)
}

/// Resamples `samples` into `output`, clearing prior elements and reusing its capacity.
pub(super) fn bandlimited_resample_into(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    output: &mut Vec<f32>,
) -> Result<(), TransformError> {
    const LOWPASS_FILTER_WIDTH: f32 = 6.0;
    const ROLLOFF: f32 = 0.99;

    output.clear();
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples.is_empty() || src_sample_rate == dst_sample_rate {
        if output.capacity() < samples.len() {
            output
                .try_reserve_exact(samples.len())
                .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
        }
        output.extend_from_slice(samples);
        return Ok(());
    }
    let target_len = ensure_resampled_within_cap(samples.len(), src_sample_rate, dst_sample_rate)?;

    let gcd = greatest_common_divisor(src_sample_rate, dst_sample_rate);
    let orig_freq = src_sample_rate / gcd;
    let new_freq = dst_sample_rate / gcd;
    let base_freq = orig_freq.min(new_freq) as f32 * ROLLOFF;
    let width = (LOWPASS_FILTER_WIDTH * orig_freq as f32 / base_freq).ceil() as usize;
    let (kernel_len, _) =
        resample_kernel_size(src_sample_rate, dst_sample_rate, orig_freq, new_freq, width)?;
    let kernel = SINGLE_KERNELS.get_or_build((orig_freq, new_freq), || {
        let orig_freq_f32 = orig_freq as f32;
        let new_freq_f32 = new_freq as f32;
        let scale = base_freq / orig_freq_f32;
        build_polyphase_kernel(
            (orig_freq, new_freq),
            width,
            kernel_len,
            0.0_f32,
            |phase, kernel_index| {
                let idx = (kernel_index as f32 - width as f32) / orig_freq_f32;
                let t = (idx - phase as f32 / new_freq_f32) * base_freq;
                // Clamping `t` to `LOWPASS_FILTER_WIDTH` keeps dead end taps non-zero:
                // `(PI_F32 / 2.0).cos().powi(2)` is 1.9e-15 in `f32`.
                if t.abs() < LOWPASS_FILTER_WIDTH {
                    let window = (t * PI_F32 / LOWPASS_FILTER_WIDTH / 2.0).cos().powi(2);
                    let radians = t * PI_F32;
                    let sinc = if radians == 0.0 {
                        1.0
                    } else {
                        radians.sin() / radians
                    };
                    sinc * window * scale
                } else {
                    0.0
                }
            },
        )
    })?;

    if output.capacity() < target_len {
        output
            .try_reserve_exact(target_len)
            .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
    }

    #[cfg(target_arch = "x86_64")]
    if uses_wide_polyphase_rows(orig_freq, kernel.key.1, samples.len().div_ceil(orig_freq)) {
        if convolve_rows_wide_polyphase(output, samples, &kernel, orig_freq, width, target_len)? {
            return Ok(());
        }
    } else if convolve_rows(output, samples, &kernel, orig_freq, width, target_len)? {
        return Ok(());
    }
    convolve_blocks(output, samples, &kernel, orig_freq, width, target_len)
}

/// Match torchaudio's default `functional.resample`: band-limited sinc
/// interpolation with a Hann window, filter width 6, and rolloff 0.99.
pub(super) fn bandlimited_resample(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<Vec<f32>, TransformError> {
    let mut output = Vec::new();
    bandlimited_resample_into(samples, src_sample_rate, dst_sample_rate, &mut output)?;
    Ok(output)
}

/// Its output is the bits [`convolve_rows`] must give.
fn convolve_blocks(
    output: &mut Vec<f32>,
    samples: &[f32],
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    width: usize,
    target_len: usize,
) -> Result<(), TransformError> {
    let kernel_len = kernel.kernel_len;
    // The input is padded with `width` zeros before and up to `kernel_len` after; this equals
    // skipping out-of-range taps bit for bit, as the accumulator starts at `+0.0`.
    let blocks = samples.len().div_ceil(orig_freq);
    let padded_len = samples.len().checked_add(kernel_len).ok_or_else(|| {
        TransformError::ShapeError("padded resample input size overflow".to_string())
    })?;
    let mut padded: Vec<f32> = Vec::new();
    padded
        .try_reserve_exact(padded_len)
        .map_err(|error| reserve_refused("failed to allocate padded resample input", error))?;
    padded.resize(width, 0.0);
    padded.extend_from_slice(samples);
    padded.resize(padded_len, 0.0);

    'blocks: for block in 0..blocks {
        let input_start = block * orig_freq;
        let window = &padded[input_start..input_start + kernel_len];
        for span in &kernel.phases {
            if output.len() == target_len {
                break 'blocks;
            }
            let (ts, wo, len) = (
                span.tap_start as usize,
                span.window_offset as usize,
                span.unpacked_len(),
            );
            let mut value = 0.0_f32;
            for (&coefficient, &sample) in
                kernel.taps[ts..ts + len].iter().zip(&window[wo..wo + len])
            {
                value = sample.mul_add(coefficient, value);
            }
            output.push(value);
        }
    }

    Ok(())
}

#[cfg(target_arch = "x86_64")]
const RESAMPLE_TILE_BLOCKS: usize = 64;

#[cfg(target_arch = "x86_64")]
const RESAMPLE_ROW_BLOCKS: usize = 128;

#[cfg(target_arch = "x86_64")]
const _: () = assert!(
    RESAMPLE_TILE_BLOCKS >= 8
        && RESAMPLE_TILE_BLOCKS <= 64
        && RESAMPLE_TILE_BLOCKS.is_multiple_of(8)
        && RESAMPLE_ROW_BLOCKS >= RESAMPLE_TILE_BLOCKS
        && RESAMPLE_ROW_BLOCKS.is_multiple_of(RESAMPLE_TILE_BLOCKS)
);

#[cfg(target_arch = "x86_64")]
const RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ: usize = 16;

/// Adds `row[0..VECS * 8] * coefficient` into `acc` in exact per-lane `mul_add` order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn accumulate_tile_row<const VECS: usize>(
    acc: &mut [[f32; 8]; VECS],
    row: &[f32],
    coefficient: f32,
) {
    for (vec_idx, lane_acc) in acc.iter_mut().enumerate() {
        let chunk = &row[vec_idx * 8..vec_idx * 8 + 8];
        for k in 0..8 {
            lane_acc[k] = chunk[k].mul_add(coefficient, lane_acc[k]);
        }
    }
}

/// Proves strand bounds once at entry and returns the maximum shift reached by `taps_len`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn assert_strand_bounds(
    (strands, strand_len, orig_freq): (&[f32], usize, usize),
    taps_len: usize,
    (strand, shift): (usize, usize),
    width: usize,
) -> usize {
    let max_shift = shift + (strand + taps_len - 1) / orig_freq;
    assert!(
        orig_freq > 0
            && strand < orig_freq
            && max_shift + width <= strand_len
            && strands.len() == orig_freq * strand_len,
        "convolve strand bounds"
    );
    max_shift
}

/// Accumulator sink for [`for_each_strand_row`].
#[cfg(target_arch = "x86_64")]
trait StrandRowSink {
    fn add_row(&mut self, coefficient: f32, row: &[f32]);
}

#[cfg(target_arch = "x86_64")]
impl<const VECS: usize> StrandRowSink for [[f32; 8]; VECS] {
    #[inline(always)]
    fn add_row(&mut self, coefficient: f32, row: &[f32]) {
        accumulate_tile_row(self, row, coefficient);
    }
}

#[cfg(target_arch = "x86_64")]
impl StrandRowSink for [f32] {
    #[inline(always)]
    fn add_row(&mut self, coefficient: f32, row: &[f32]) {
        for (a, &s) in self.iter_mut().zip(row) {
            *a = s.mul_add(coefficient, *a);
        }
    }
}

/// Walks `(coefficient, &strand_row[shift..shift + width])` across `orig_freq == 1` or
/// constant-`shift` strand epochs under a single entry bounds proof.
/// Uses `#[inline(always)]` [`StrandRowSink`] impls instead of closures so LLVM always inlines
/// FMA accumulation into the multiversioned AVX2/FMA caller under every build profile.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn for_each_strand_row(
    grid: (&[f32], usize, usize),
    mut taps: &[f32],
    (mut strand, mut shift): (usize, usize),
    width: usize,
    sink: &mut (impl StrandRowSink + ?Sized),
) {
    let (strands, strand_len, orig_freq) = grid;
    let max_shift = assert_strand_bounds(grid, taps.len(), (strand, shift), width);
    if orig_freq == 1 {
        let span = &strands[shift..max_shift + width];
        for (&c, row) in taps.iter().zip(span.windows(width)) {
            sink.add_row(c, row);
        }
        return;
    }
    while !taps.is_empty() {
        let take = (orig_freq - strand).min(taps.len());
        let (epoch_taps, rest) = taps.split_at(take);
        assert!(shift + width <= strand_len);
        let epoch = &strands[strand * strand_len..(strand + take) * strand_len];
        for (&c, row) in epoch_taps.iter().zip(epoch.chunks_exact(strand_len)) {
            sink.add_row(c, &row[shift..shift + width]);
        }
        taps = rest;
        strand = 0;
        shift += 1;
    }
}

/// Convolves `VECS * 8` consecutive output blocks for one phase in registers,
/// applying the exact per-lane `mul_add` tap chain of [`convolve_blocks`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn convolve_tile<const VECS: usize>(
    taps: &[f32],
    strands: &[f32],
    strand_len: usize,
    orig_freq: usize,
    mut strand: usize,
    mut shift: usize,
) -> [[f32; 8]; VECS] {
    let mut acc = [[0.0_f32; 8]; VECS];
    let tile_width = VECS * 8;
    if taps.is_empty() {
        return acc;
    }
    let grid = (strands, strand_len, orig_freq);
    if orig_freq == 3 && VECS >= 4 {
        let _ = assert_strand_bounds(grid, taps.len(), (strand, shift), tile_width);
        let (s0, rest_s) = strands.split_at(strand_len);
        let (s1, s2) = rest_s.split_at(strand_len);
        let mut rest = taps;
        while strand != 0 && !rest.is_empty() {
            let row = if strand == 1 { s1 } else { s2 };
            accumulate_tile_row(&mut acc, &row[shift..shift + tile_width], rest[0]);
            rest = &rest[1..];
            strand += 1;
            if strand == 3 {
                strand = 0;
                shift += 1;
            }
        }
        let (triples, tail) = rest.as_chunks::<3>();
        if !triples.is_empty() {
            let span_end = shift + triples.len() + tile_width - 1;
            for (&[c0, c1, c2], ((r0, r1), r2)) in triples.iter().zip(
                s0[shift..span_end]
                    .windows(tile_width)
                    .zip(s1[shift..span_end].windows(tile_width))
                    .zip(s2[shift..span_end].windows(tile_width)),
            ) {
                accumulate_tile_row(&mut acc, r0, c0);
                accumulate_tile_row(&mut acc, r1, c1);
                accumulate_tile_row(&mut acc, r2, c2);
            }
            shift += triples.len();
        }
        for (idx, &c) in tail.iter().enumerate() {
            let row = if idx == 0 { s0 } else { s1 };
            accumulate_tile_row(&mut acc, &row[shift..shift + tile_width], c);
        }
        return acc;
    }
    for_each_strand_row(grid, taps, (strand, shift), tile_width, &mut acc);
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn convolve_tail_8(
    taps: &[f32],
    strands: &[f32],
    strand_len: usize,
    orig_freq: usize,
    strand: usize,
    shift: usize,
    len: usize,
) -> [f32; 8] {
    let mut acc = [0.0_f32; 8];
    if taps.is_empty() || len == 0 {
        return acc;
    }
    let grid = (strands, strand_len, orig_freq);
    for_each_strand_row(grid, taps, (strand, shift), len, &mut acc[..len]);
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fill_strands(
    strands: &mut [f32],
    samples: &[f32],
    orig_freq: usize,
    width: usize,
    strand_len: usize,
    first_block: usize,
) {
    // Fast single-pass 3-way deinterleave for interior 3:1 rows (48 kHz -> 16 kHz).
    if orig_freq == 3 {
        if let Some(src_base) = first_block
            .checked_mul(3)
            .and_then(|start| start.checked_sub(width))
        {
            if let Some(src) = strand_len
                .checked_mul(3)
                .and_then(|n| src_base.checked_add(n))
                .and_then(|end| samples.get(src_base..end))
            {
                let (s0, rest) = strands.split_at_mut(strand_len);
                let (s1, s2) = rest.split_at_mut(strand_len);
                let triples = src.as_chunks::<3>().0;
                for (((a, b), c), &[x0, x1, x2]) in s0
                    .iter_mut()
                    .zip(s1.iter_mut())
                    .zip(s2.iter_mut())
                    .zip(triples)
                {
                    *a = x0;
                    *b = x1;
                    *c = x2;
                }
                return;
            }
        }
    }
    for (strand, positions) in strands.chunks_exact_mut(strand_len).enumerate() {
        let start = first_block * orig_freq + strand;
        let lead = width
            .saturating_sub(start)
            .div_ceil(orig_freq)
            .min(strand_len);
        if lead > 0 {
            positions[..lead].fill(0.0);
        }
        let rem = strand_len - lead;
        let copied = if rem > 0 {
            let src_start = start + lead * orig_freq - width;
            if src_start < samples.len() {
                let count = (samples.len() - src_start).div_ceil(orig_freq).min(rem);
                let dst = &mut positions[lead..lead + count];
                if orig_freq == 1 {
                    dst.copy_from_slice(&samples[src_start..src_start + count]);
                } else {
                    let last_idx = src_start + (count - 1) * orig_freq;
                    let (head, tail) = dst.split_at_mut(count - 1);
                    for (slot, chunk) in head
                        .iter_mut()
                        .zip(samples[src_start..last_idx].chunks_exact(orig_freq))
                    {
                        *slot = chunk[0];
                    }
                    tail[0] = samples[last_idx];
                }
                count
            } else {
                0
            }
        } else {
            0
        };
        if lead + copied < strand_len {
            positions[lead + copied..].fill(0.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn emit_fixed_tile<const VECS: usize>(
    strands: &[f32],
    strand_len: usize,
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    tile_start: usize,
    on_tile: &mut impl FnMut(usize, usize, &[f32]),
) {
    for (phase, span) in kernel.phases.iter().enumerate() {
        let (ts, len) = (span.tap_start as usize, span.unpacked_len());
        let shift = span.window_offset as usize / orig_freq + tile_start;
        let strand = span.window_offset as usize % orig_freq;
        let acc = convolve_tile::<VECS>(
            &kernel.taps[ts..ts + len],
            strands,
            strand_len,
            orig_freq,
            strand,
            shift,
        );
        on_tile(tile_start, phase, acc.as_flattened());
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn emit_row_tiles(
    strands: &[f32],
    strand_len: usize,
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    row_blocks: usize,
    mut on_tile: impl FnMut(usize, usize, &[f32]),
) {
    let mut tile_start = 0_usize;
    while row_blocks - tile_start >= RESAMPLE_TILE_BLOCKS {
        emit_fixed_tile::<{ RESAMPLE_TILE_BLOCKS / 8 }>(
            strands,
            strand_len,
            kernel,
            orig_freq,
            tile_start,
            &mut on_tile,
        );
        tile_start += RESAMPLE_TILE_BLOCKS;
    }
    if row_blocks - tile_start >= 32 {
        emit_fixed_tile::<4>(
            strands,
            strand_len,
            kernel,
            orig_freq,
            tile_start,
            &mut on_tile,
        );
        tile_start += 32;
    }
    while row_blocks - tile_start >= 8 {
        emit_fixed_tile::<1>(
            strands,
            strand_len,
            kernel,
            orig_freq,
            tile_start,
            &mut on_tile,
        );
        tile_start += 8;
    }
    let tail = row_blocks - tile_start;
    if tail > 0 {
        for (phase, span) in kernel.phases.iter().enumerate() {
            let (ts, len) = (span.tap_start as usize, span.unpacked_len());
            let shift = span.window_offset as usize / orig_freq + tile_start;
            let strand = span.window_offset as usize % orig_freq;
            let acc = convolve_tail_8(
                &kernel.taps[ts..ts + len],
                strands,
                strand_len,
                orig_freq,
                strand,
                shift,
                tail,
            );
            on_tile(tile_start, phase, &acc[..tail]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
const WIDE_POLYPHASE_MIN_NEW_FREQ: usize = 8;

#[cfg(target_arch = "x86_64")]
const WIDE_POLYPHASE_MIN_BLOCKS: usize = RESAMPLE_TILE_BLOCKS * 2 + 1;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn uses_wide_polyphase_rows(orig_freq: usize, new_freq: usize, blocks: usize) -> bool {
    orig_freq > RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ
        && new_freq >= WIDE_POLYPHASE_MIN_NEW_FREQ
        && blocks >= WIDE_POLYPHASE_MIN_BLOCKS
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn scatter_phase_tile(
    row_out: &mut [f32],
    new_freq: usize,
    tile_start: usize,
    phase: usize,
    vals: &[f32],
) {
    let Some(tail) = row_out.get_mut(tile_start * new_freq..) else {
        return;
    };
    let mut chunks = tail.chunks_exact_mut(new_freq);
    let mut vals_iter = vals.iter();
    for (block_out, &value) in (&mut chunks).zip(&mut vals_iter) {
        block_out[phase] = value;
    }
    if let Some(&value) = vals_iter.next() {
        if let Some(slot) = chunks.into_remainder().get_mut(phase) {
            *slot = value;
        }
    }
}

/// Walk the source sequentially in 8-block strips to avoid strided gather cache misses across wide
/// polyphase rows.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fill_strands_seq_8blk(strands: &mut [f32], src: &[f32], orig_freq: usize, strand_len: usize) {
    assert!(src.len() == strand_len * orig_freq && strands.len() == orig_freq * strand_len);
    let full_blocks = strand_len / 8;
    for (b_tile, block8) in src[..full_blocks * 8 * orig_freq]
        .chunks_exact(8 * orig_freq)
        .enumerate()
    {
        let b0 = b_tile * 8;
        let (r0, rest) = block8.split_at(orig_freq);
        let (r1, rest) = rest.split_at(orig_freq);
        let (r2, rest) = rest.split_at(orig_freq);
        let (r3, rest) = rest.split_at(orig_freq);
        let (r4, rest) = rest.split_at(orig_freq);
        let (r5, rest) = rest.split_at(orig_freq);
        let (r6, r7) = rest.split_at(orig_freq);
        for (s, dst_row) in strands.chunks_exact_mut(strand_len).enumerate() {
            dst_row[b0..b0 + 8]
                .copy_from_slice(&[r0[s], r1[s], r2[s], r3[s], r4[s], r5[s], r6[s], r7[s]]);
        }
    }
    for b in (full_blocks * 8)..strand_len {
        let src_row = &src[b * orig_freq..(b + 1) * orig_freq];
        for (dst_row, &val) in strands.chunks_exact_mut(strand_len).zip(src_row) {
            dst_row[b] = val;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    static WIDE_POLYPHASE_ROW_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static WIDE_POLYPHASE_SEQ_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Out-of-line AVX2/FMA path for wide polyphase rate pairs using source-order strand fills.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn convolve_rows_wide_polyphase(
    output: &mut Vec<f32>,
    samples: &[f32],
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    width: usize,
    target_len: usize,
) -> Result<bool, TransformError> {
    let fused = multiversion::target::match_target! { "x86_64+avx2+fma" => true, _ => false };
    if !fused {
        return Ok(false);
    }
    #[cfg(test)]
    WIDE_POLYPHASE_ROW_ENTRIES.with(|c| c.set(c.get() + 1));
    let (_, new_freq) = kernel.key;
    let kernel_len = kernel.kernel_len;
    let blocks = samples.len().div_ceil(orig_freq);
    let row_limit = RESAMPLE_TILE_BLOCKS;
    let strand_len = blocks.min(row_limit) + (kernel_len - 1) / orig_freq;
    let total_strands = orig_freq.checked_mul(strand_len).ok_or_else(|| {
        TransformError::ShapeError("resample strand buffer size overflow".to_string())
    })?;
    let mut strands: Vec<f32> = Vec::new();
    strands
        .try_reserve_exact(total_strands)
        .map_err(|error| reserve_refused("failed to allocate resample input rows", error))?;
    strands.resize(total_strands, 0.0);
    output.resize(target_len, 0.0);

    for first_block in (0..blocks).step_by(row_limit) {
        let row_blocks = (blocks - first_block).min(row_limit);
        let filled = first_block
            .checked_mul(orig_freq)
            .and_then(|start| start.checked_sub(width))
            .and_then(|src_base| {
                strand_len
                    .checked_mul(orig_freq)
                    .and_then(|n| src_base.checked_add(n))
                    .and_then(|end| samples.get(src_base..end))
            });
        if let Some(src) = filled {
            #[cfg(test)]
            WIDE_POLYPHASE_SEQ_ROWS.with(|c| c.set(c.get() + 1));
            fill_strands_seq_8blk(&mut strands, src, orig_freq, strand_len);
        } else {
            fill_strands(
                &mut strands,
                samples,
                orig_freq,
                width,
                strand_len,
                first_block,
            );
        }
        let row_out = &mut output[first_block * new_freq..];
        emit_row_tiles(
            &strands,
            strand_len,
            kernel,
            orig_freq,
            row_blocks,
            |tile_start, phase, vals| {
                scatter_phase_tile(row_out, new_freq, tile_start, phase, vals);
            },
        );
    }

    Ok(true)
}

/// Fills `output` and returns `true`, or returns `false` so that [`convolve_blocks`] runs instead.
#[cfg(target_arch = "x86_64")]
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn convolve_rows(
    output: &mut Vec<f32>,
    samples: &[f32],
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    width: usize,
    target_len: usize,
) -> Result<bool, TransformError> {
    let fused = multiversion::target::match_target! { "x86_64+avx2+fma" => true, _ => false };
    if !fused {
        return Ok(false);
    }
    let (_, new_freq) = kernel.key;
    let kernel_len = kernel.kernel_len;
    let blocks = samples.len().div_ceil(orig_freq);
    let row_limit = if orig_freq <= RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ {
        RESAMPLE_ROW_BLOCKS
    } else {
        RESAMPLE_TILE_BLOCKS
    };
    let strand_len = blocks.min(row_limit) + (kernel_len - 1) / orig_freq;
    let total_strands = orig_freq.checked_mul(strand_len).ok_or_else(|| {
        TransformError::ShapeError("resample strand buffer size overflow".to_string())
    })?;
    let mut strands: Vec<f32> = Vec::new();
    strands
        .try_reserve_exact(total_strands)
        .map_err(|error| reserve_refused("failed to allocate resample input rows", error))?;
    strands.resize(total_strands, 0.0);
    if new_freq > 1 {
        output.resize(target_len, 0.0);
    }

    for first_block in (0..blocks).step_by(row_limit) {
        let row_blocks = (blocks - first_block).min(row_limit);
        fill_strands(
            &mut strands,
            samples,
            orig_freq,
            width,
            strand_len,
            first_block,
        );
        if new_freq == 1 {
            emit_row_tiles(
                &strands,
                strand_len,
                kernel,
                orig_freq,
                row_blocks,
                |_, _, vals| {
                    let take = vals.len().min(target_len - output.len());
                    output.extend_from_slice(&vals[..take]);
                },
            );
        } else {
            let row_out = &mut output[first_block * new_freq..];
            emit_row_tiles(
                &strands,
                strand_len,
                kernel,
                orig_freq,
                row_blocks,
                |tile_start, phase, vals| {
                    scatter_phase_tile(row_out, new_freq, tile_start, phase, vals);
                },
            );
        }
    }
    debug_assert_eq!(
        output.len(),
        target_len,
        "convolve_rows must write target_len output samples"
    );
    Ok(true)
}

/// Samples sit on a grid of `2^-40` of the clip's peak magnitude bound, which keeps every `f32`
/// sample within `2^-16` of the peak exact.
const EXACT_RESAMPLE_SAMPLE_BITS: i32 = 40;
/// Fractional bits of the filter coefficient grid (`|coefficient| <= 1`).
const EXACT_RESAMPLE_COEFFICIENT_BITS: i32 = 62;
const EXACT_FILTER_WIDTH: f64 = 6.0;
const EXACT_ROLLOFF: f64 = 0.99;

/// Quantized strip target size in `i64` samples (256 KiB), keeping each strip L2-resident.
const EXACT_RESAMPLE_STRIP_SAMPLES: usize = 32_768;

trait ExactOutputBuf {
    fn as_mut_slice(&mut self) -> &mut [f32];
}

impl ExactOutputBuf for Vec<f32> {
    fn as_mut_slice(&mut self) -> &mut [f32] {
        self
    }
}

impl ExactOutputBuf for F32ShelfLease {
    fn as_mut_slice(&mut self) -> &mut [f32] {
        self.as_mut()
    }
}

fn prepare_fresh_exact_vec(target_len: usize) -> Result<Vec<f32>, TransformError> {
    let mut fresh = Vec::new();
    fresh
        .try_reserve_exact(target_len)
        .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
    fresh.resize(target_len, 0.0);
    Ok(fresh)
}

fn prepare_shelf_exact_lease(
    target_len: usize,
    shelf_capacity: impl FnOnce(usize) -> Option<usize>,
) -> Result<F32ShelfLease, TransformError> {
    let Some(min_cap) = shelf_capacity(target_len) else {
        return prepare_fresh_exact_vec(target_len).map(F32ShelfLease::fresh);
    };
    let reserve_len = min_cap.max(target_len);
    let mut lease = try_take_f32_from_shelf_lease(reserve_len)
        .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
    let buf = lease.as_mut();
    // Every element in `0..target_len` is overwritten by the strip loop or copy below; `resize`
    // truncates warm leases without zero-filling already-initialized elements.
    buf.resize(target_len, 0.0);
    Ok(lease)
}

#[cfg(test)]
pub(super) fn bandlimited_resample_exact(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<Vec<f32>, TransformError> {
    bandlimited_resample_exact_with_strip(
        samples,
        src_sample_rate,
        dst_sample_rate,
        EXACT_RESAMPLE_STRIP_SAMPLES,
    )
}

/// Resamples `samples` into a fresh exact-capacity `Vec<f32>`. `peak` must equal
/// `peak_abs_if_finite(samples)` (checked in debug builds; a wrong peak alters output bits or
/// breaks the quantization limb bound in release).
pub(super) fn bandlimited_resample_exact_with_peak(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    peak: f32,
) -> Result<Vec<f32>, TransformError> {
    bandlimited_resample_exact_core(
        samples,
        src_sample_rate,
        dst_sample_rate,
        Some(peak),
        EXACT_RESAMPLE_STRIP_SAMPLES,
        prepare_fresh_exact_vec,
    )
}

/// Resamples `samples` into an `F32ShelfLease` whose capacity is at least `cap` when
/// `shelf_capacity(target_len)` returns `Some(cap)` (computed after cap/kernel checks), or into a
/// fresh exact-capacity `Vec<f32>` without consulting the shelf when it returns `None`. `peak`
/// must equal `peak_abs_if_finite(samples)`; the buffer returns at unpadded length `target_len`.
pub(super) fn bandlimited_resample_exact_into_shelf(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    peak: f32,
    shelf_capacity: impl FnOnce(usize) -> Option<usize>,
) -> Result<F32ShelfLease, TransformError> {
    bandlimited_resample_exact_core(
        samples,
        src_sample_rate,
        dst_sample_rate,
        Some(peak),
        EXACT_RESAMPLE_STRIP_SAMPLES,
        |target_len| prepare_shelf_exact_lease(target_len, shelf_capacity),
    )
}

#[cfg(test)]
fn bandlimited_resample_exact_with_strip(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    strip_target_samples: usize,
) -> Result<Vec<f32>, TransformError> {
    bandlimited_resample_exact_core(
        samples,
        src_sample_rate,
        dst_sample_rate,
        None,
        strip_target_samples,
        prepare_fresh_exact_vec,
    )
}

/// [`bandlimited_resample`]'s Hann-windowed sinc filter (width 6, rolloff 0.99) evaluated on
/// fixed-point `i64` grids in exact `i128` arithmetic, rounding each output to `f32` once.
/// Streaming in L2 strips computes the exact same rational per output as whole-clip quantization.
fn bandlimited_resample_exact_core<B: ExactOutputBuf>(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    verified_peak: Option<f32>,
    strip_target_samples: usize,
    prepare_output: impl FnOnce(usize) -> Result<B, TransformError>,
) -> Result<B, TransformError> {
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples.is_empty() || src_sample_rate == dst_sample_rate {
        let mut output = prepare_output(samples.len())?;
        output.as_mut_slice().copy_from_slice(samples);
        return Ok(output);
    }
    let target_len = ensure_resampled_within_cap(samples.len(), src_sample_rate, dst_sample_rate)?;

    let gcd = greatest_common_divisor(src_sample_rate, dst_sample_rate);
    let orig_freq = src_sample_rate / gcd;
    let new_freq = dst_sample_rate / gcd;
    let base_freq = orig_freq.min(new_freq) as f64 * EXACT_ROLLOFF;
    let width = (EXACT_FILTER_WIDTH * orig_freq as f64 / base_freq).ceil() as usize;
    // The shared bounds refuse an impractical rate before anything is built;
    // the kernel bound (`MAX_RESAMPLE_KERNEL_LEN`) also keeps `i128` sums under 2^114.
    let (kernel_len, _) =
        resample_kernel_size(src_sample_rate, dst_sample_rate, orig_freq, new_freq, width)?;

    let kernel = EXACT_KERNELS.get_or_build((orig_freq, new_freq), || {
        let orig_freq_f64 = orig_freq as f64;
        let new_freq_f64 = new_freq as f64;
        let scale = base_freq / orig_freq_f64;
        let coefficient_scale = 2f64.powi(EXACT_RESAMPLE_COEFFICIENT_BITS);
        let poly = build_polyphase_kernel(
            (orig_freq, new_freq),
            width,
            kernel_len,
            0_i64,
            |phase, kernel_index| {
                let idx = (kernel_index as f64 - width as f64) / orig_freq_f64;
                let mut t = (idx - phase as f64 / new_freq_f64) * base_freq;
                // `(PI / 2.0).cos().powi(2)` is 3.75e-33 (~2^-108), rounding to `0_i64` at 2^-62.
                t = t.clamp(-EXACT_FILTER_WIDTH, EXACT_FILTER_WIDTH);
                let window = (t * PI / EXACT_FILTER_WIDTH / 2.0).cos().powi(2);
                let radians = t * PI;
                let sinc = if radians == 0.0 {
                    1.0
                } else {
                    radians.sin() / radians
                };
                ((sinc * window * scale) * coefficient_scale).round_ties_even() as i64
            },
        )?;
        pack_exact_kernel_limbs(poly, exact_limbs_supported())
    })?;

    // Samples sit on the 2^-40 grid of the peak bound 2^peak_exponent.
    let peak = match verified_peak {
        Some(peak) => {
            debug_assert_eq!(
                peak_abs_if_finite(samples),
                Some(peak),
                "caller peak must match samples"
            );
            peak
        }
        None => peak_abs_if_finite(samples).ok_or_else(|| {
            TransformError::ShapeError("audio samples must be finite".to_string())
        })?,
    };
    let peak_exponent = frexp_exponent(peak);
    let sample_scale = 2f64.powi(EXACT_RESAMPLE_SAMPLE_BITS - peak_exponent);
    let max_abs_scaled = max_abs_scaled_if_finite(Some(peak), sample_scale);
    let output_scale =
        2f64.powi(peak_exponent - EXACT_RESAMPLE_SAMPLE_BITS - EXACT_RESAMPLE_COEFFICIENT_BITS);

    let total_blocks = samples.len().div_ceil(orig_freq);
    let strip_blocks = (strip_target_samples / orig_freq.max(1))
        .max(4)
        .min(total_blocks)
        .max(1);
    let limb_pad = if kernel.limbs { 3 } else { 0 };
    let strip_samples = (strip_blocks - 1) * orig_freq + kernel_len + limb_pad;
    let deint_len = stride2_deint_scratch_len(orig_freq, kernel.limbs, strip_blocks, strip_samples);
    let mut quantized: Vec<i64> = Vec::new();
    quantized
        .try_reserve_exact(strip_samples + deint_len)
        .map_err(|error| reserve_refused("failed to allocate resample input", error))?;
    quantized.resize(strip_samples + deint_len, 0);

    let mut output = prepare_output(target_len)?;
    let out_slice = output.as_mut_slice();

    let mut block0 = 0_usize;
    while block0 < total_blocks {
        let count = (total_blocks - block0).min(strip_blocks);
        let q_len = (count - 1) * orig_freq + kernel_len;
        let q_padded = q_len + limb_pad;
        let v_start = block0 * orig_freq;
        let v_end = v_start + q_len;
        let lead = width.saturating_sub(v_start).min(q_len);
        quantized[..lead].fill(0);
        let s_start = (v_start + lead).saturating_sub(width);
        let s_end = v_end.saturating_sub(width).min(samples.len());
        let mid = s_end.saturating_sub(s_start);
        if mid > 0 {
            let dst = &mut quantized[lead..lead + mid];
            #[cfg(target_arch = "x86_64")]
            if kernel.limbs {
                quantize_exact_strip_limbs_bounded(
                    &samples[s_start..s_end],
                    sample_scale,
                    max_abs_scaled,
                    dst,
                );
            } else {
                quantize_exact_strip_bounded(
                    &samples[s_start..s_end],
                    sample_scale,
                    max_abs_scaled,
                    dst,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            quantize_exact_strip_bounded(
                &samples[s_start..s_end],
                sample_scale,
                max_abs_scaled,
                dst,
            );
        }
        quantized[lead + mid..q_padded].fill(0);

        let out_off = block0 * new_freq;
        let out_end = (out_off + count * new_freq).min(target_len);
        let (q_src, q_deint) = quantized.split_at_mut(strip_samples);
        convolve_exact_strip_with_scratch(
            &q_src[..q_padded],
            &kernel,
            orig_freq,
            new_freq,
            count,
            output_scale,
            &mut out_slice[out_off..out_end],
            q_deint,
        );
        block0 += count;
    }

    Ok(output)
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
pub(super) fn peak_abs_if_finite(samples: &[f32]) -> Option<f32> {
    let mut peak = 0.0_f32;
    let mut all_finite = true;
    for &sample in samples {
        all_finite &= sample.is_finite();
        peak = peak.max(sample.abs());
    }
    all_finite.then_some(peak)
}

/// Tap (31-bit) and sample (20-bit) limb widths for exact `2x2` `vpmuldq` products.
/// Unfolded products stay `<= (2^31 - 1) * 2^20` and folded mirror-pair products stay
/// `<= (2^31 - 1) * 2^21`; both sum to `<= 2^63 - 2^32` over `<= 4,096` taps in `i64`.
#[cfg(target_arch = "x86_64")]
const EXACT_TAP_BITS: u32 = 31;
#[cfg(target_arch = "x86_64")]
const EXACT_TAP_MASK: i64 = (1_i64 << EXACT_TAP_BITS) - 1;
#[cfg(target_arch = "x86_64")]
const EXACT_SAMPLE_BITS: u32 = 20;
#[cfg(target_arch = "x86_64")]
const EXACT_SAMPLE_MASK: i64 = (1_i64 << EXACT_SAMPLE_BITS) - 1;
#[cfg(target_arch = "x86_64")]
const EXACT_LIMB_TAP_MIN: i64 = -(1_i64 << 62) + (1_i64 << 31);
#[cfg(target_arch = "x86_64")]
const EXACT_LIMB_TAP_MAX: i64 = (1_i64 << 62) - 1;

#[cfg(target_arch = "x86_64")]
fn is_exact_symmetric(taps: &[i64]) -> bool {
    let n = taps.len();
    n > 0 && (0..n / 2).all(|k| taps[k] == taps[n - 1 - k])
}

/// Re-packs `kernel` into 4-tap zero-padded `(c0, c1)` base-2^31 limbs and marks symmetric phases
/// with `PhaseSpan::SYM_BIT`; excluding `c1 = -2^31` keeps 4,096-tap `i64` sums within
/// `[-2^63 + 2^32, 2^63 - 2^32]`.
#[cfg(target_arch = "x86_64")]
fn pack_exact_kernel_limbs(
    mut kernel: PolyphaseKernel<i64>,
    use_limbs: bool,
) -> Result<PolyphaseKernel<i64>, TransformError> {
    assert!(!kernel.limbs, "exact kernel limbs already packed");
    if !use_limbs
        || !kernel
            .phases
            .iter()
            .all(|s| usize::from(s.tap_len) <= MAX_RESAMPLE_KERNEL_LEN)
        || !kernel
            .taps
            .iter()
            .all(|&c| (EXACT_LIMB_TAP_MIN..=EXACT_LIMB_TAP_MAX).contains(&c))
    {
        return Ok(kernel);
    }
    let padded_total: usize = kernel
        .phases
        .iter()
        .map(|s| (s.tap_len as usize).next_multiple_of(4))
        .sum();
    let mut packed = Vec::new();
    packed
        .try_reserve_exact(padded_total)
        .map_err(|e| reserve_refused("failed to allocate audio resample kernel", e))?;
    for span in &mut kernel.phases {
        let (ts, len) = (span.tap_start as usize, span.tap_len as usize);
        let raw_taps = &kernel.taps[ts..ts + len];
        let padded_len = len.next_multiple_of(4);
        let sym_flag = if kernel.key.0 <= 2 && is_exact_symmetric(raw_taps) {
            PhaseSpan::SYM_BIT
        } else {
            0
        };
        span.tap_start = packed.len() as u32;
        span.tap_len =
            (padded_len as u16) | (((padded_len - len) as u16) << PhaseSpan::PAD_SHIFT) | sym_flag;
        for &c in raw_taps {
            packed.push(pack_tap_limbs(c));
        }
        // Keep 4-tap zero padding for the general AVX2 kernel and the 1..=3 remainder.
        packed.resize(packed.len() + (padded_len - len), 0);
    }
    kernel.taps = packed;
    kernel.limbs = true;
    Ok(kernel)
}

#[cfg(not(target_arch = "x86_64"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible x86_64 limb-packing signature"
)]
fn pack_exact_kernel_limbs(
    kernel: PolyphaseKernel<i64>,
    _use_limbs: bool,
) -> Result<PolyphaseKernel<i64>, TransformError> {
    assert!(!kernel.limbs, "exact kernel limbs already packed");
    Ok(kernel)
}

fn exact_limbs_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Packs `c in [-2^62 + 2^31, 2^62 - 1]` into `(c0, c1)` base-2^31 signed `i32` limbs.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_tap_limbs(tap: i64) -> i64 {
    (tap & EXACT_TAP_MASK) | ((tap >> EXACT_TAP_BITS) << 32)
}

/// Packs `s` (`|s| <= 2^40`) into `(s0, s1)` base-2^20 signed `i32` limbs.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn pack_sample_limbs(sample: i64) -> i64 {
    (sample & EXACT_SAMPLE_MASK) | ((sample >> EXACT_SAMPLE_BITS) << 32)
}

#[cfg(all(test, target_arch = "x86_64"))]
#[inline(always)]
fn unpack_limbs(packed: i64, bits: u32) -> i128 {
    i128::from(packed as i32) + (i128::from((packed >> 32) as i32) << bits)
}

/// Exact IEEE-754 double bias `3 * 2^51` for ties-to-even `f64 -> i64` conversion. For any
/// finite `|x| <= 2^51 - 1` under the default round-to-nearest-even mode, `x + 3 * 2^51` lands in
/// `[2^52 + 1, 2^53 - 1]` (ULP = 1), so subtracting `EXACT_QUANT_MAGIC_BITS` yields exact `i64`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
const EXACT_QUANT_MAGIC_F64: f64 = 6_755_399_441_055_744.0;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
const EXACT_QUANT_MAGIC_BITS: i64 = EXACT_QUANT_MAGIC_F64.to_bits() as i64;
const EXACT_QUANT_MAGIC_LIMIT: f64 = ((1_u64 << 51) - 1) as f64;

#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
thread_local! {
    static EXACT_QUANT_MAGIC_CHUNKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static EXACT_QUANT_FALLBACK_CHUNKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn max_abs_scaled_if_finite(peak: Option<f32>, scale: f64) -> f64 {
    peak.map_or(f64::NAN, |p| f64::from(p) * scale.abs())
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
#[target_feature(enable = "avx2")]
fn pack_or_store_limbs_avx2<const PACK_LIMBS: bool>(vq: __m256i, mask: __m256i) -> [i64; 4] {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_or_si256, _mm256_slli_epi64, _mm256_srli_epi64,
    };
    if PACK_LIMBS {
        // Logical `>> 20` followed by `<< 32` matches arithmetic shift bit-for-bit.
        let packed = _mm256_or_si256(
            _mm256_and_si256(vq, mask),
            _mm256_slli_epi64::<32>(_mm256_srli_epi64::<20>(vq)),
        );
        bytemuck::must_cast(packed)
    } else {
        bytemuck::must_cast(vq)
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn quantize_exact_strip_avx2<const PACK_LIMBS: bool>(
    src: &[f32],
    scale: f64,
    max_abs_scaled: f64,
    dst: &mut [i64],
) {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_castpd256_pd128, _mm256_castpd_si256, _mm256_cvtps_pd,
        _mm256_extractf128_pd, _mm256_mul_pd, _mm256_round_pd, _mm256_set1_epi64x, _mm256_set1_pd,
        _mm256_sub_epi64, _mm_cvtsd_f64, _mm_round_sd, _mm_set_sd, _mm_setr_ps, _mm_unpackhi_pd,
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };

    const NEAREST_EVEN: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    let sc = _mm256_set1_pd(scale);
    let mask = _mm256_set1_epi64x(EXACT_SAMPLE_MASK);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    if (0.0..=EXACT_QUANT_MAGIC_LIMIT).contains(&max_abs_scaled) {
        #[cfg(test)]
        EXACT_QUANT_MAGIC_CHUNKS.with(|c| c.set(c.get() + s_chunks.len()));
        let magic = _mm256_set1_pd(EXACT_QUANT_MAGIC_F64);
        let magic_bits = _mm256_set1_epi64x(EXACT_QUANT_MAGIC_BITS);
        for (&[a, b, c, d], out) in s_chunks.iter().zip(d_chunks) {
            let v = _mm256_mul_pd(_mm256_cvtps_pd(_mm_setr_ps(a, b, c, d)), sc);
            let biased = _mm256_add_pd(v, magic);
            let vq = _mm256_sub_epi64(_mm256_castpd_si256(biased), magic_bits);
            *out = pack_or_store_limbs_avx2::<PACK_LIMBS>(vq, mask);
        }
    } else {
        #[cfg(test)]
        EXACT_QUANT_FALLBACK_CHUNKS.with(|c| c.set(c.get() + s_chunks.len()));
        for (&[a, b, c, d], out) in s_chunks.iter().zip(d_chunks) {
            let v = _mm256_mul_pd(_mm256_cvtps_pd(_mm_setr_ps(a, b, c, d)), sc);
            let r = _mm256_round_pd::<NEAREST_EVEN>(v);
            let lo = _mm256_castpd256_pd128(r);
            let hi = _mm256_extractf128_pd::<1>(r);
            let q = [
                _mm_cvtsd_f64(lo) as i64,
                _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)) as i64,
                _mm_cvtsd_f64(hi) as i64,
                _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi)) as i64,
            ];
            *out = if PACK_LIMBS {
                pack_or_store_limbs_avx2::<true>(bytemuck::must_cast(q), mask)
            } else {
                q
            };
        }
    }
    for (slot, &sample) in d_rem.iter_mut().zip(s_rem) {
        let v = _mm_set_sd(f64::from(sample) * scale);
        let q = _mm_cvtsd_f64(_mm_round_sd::<NEAREST_EVEN>(v, v)) as i64;
        *slot = if PACK_LIMBS { pack_sample_limbs(q) } else { q };
    }
}

#[inline]
fn quantize_exact_strip_scalar<const PACK_LIMBS: bool>(src: &[f32], scale: f64, dst: &mut [i64]) {
    for (slot, &sample) in dst.iter_mut().zip(src) {
        let q = (f64::from(sample) * scale).round_ties_even() as i64;
        #[cfg(target_arch = "x86_64")]
        let out = if PACK_LIMBS { pack_sample_limbs(q) } else { q };
        #[cfg(not(target_arch = "x86_64"))]
        let out = q;
        *slot = out;
    }
}

#[inline(always)]
fn debug_assert_max_abs_scaled(src: &[f32], scale: f64, max_abs_scaled: f64, dst_len: usize) {
    debug_assert!(
        !(0.0..=EXACT_QUANT_MAGIC_LIMIT).contains(&max_abs_scaled)
            || src[..src.len().min(dst_len)]
                .iter()
                .all(|&s| (f64::from(s) * scale).abs() <= max_abs_scaled),
        "max_abs_scaled ({max_abs_scaled}) does not bound scaled strip"
    );
}

/// Scales `src` by `scale` with ties-to-even rounding; caller's `max_abs_scaled` must upper-bound
/// `|f64::from(s) * scale|` across `src[..src.len().min(dst.len())]` (or be non-finite / outside
/// `0.0..=EXACT_QUANT_MAGIC_LIMIT` whenever any scaled sample is non-finite).
#[cfg_attr(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn quantize_exact_strip_bounded(src: &[f32], scale: f64, max_abs_scaled: f64, dst: &mut [i64]) {
    debug_assert_max_abs_scaled(src, scale, max_abs_scaled, dst.len());
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    multiversion::target::match_target! {
        "x86_64+avx2" => quantize_exact_strip_avx2::<false>(src, scale, max_abs_scaled, dst),
        _ => quantize_exact_strip_scalar::<false>(src, scale, dst),
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        // Static +avx2 builds route to scalar; calling #[target_feature] here fails rustc E0133.
        quantize_exact_strip_scalar::<false>(src, scale, dst);
    }
}

#[cfg(test)]
fn quantize_exact_strip(src: &[f32], scale: f64, dst: &mut [i64]) {
    let max_abs_scaled = max_abs_scaled_if_finite(peak_abs_if_finite(src), scale);
    quantize_exact_strip_bounded(src, scale, max_abs_scaled, dst);
}

/// Scales `src` by `scale` and packs base-2^20 `(s0, s1)` limbs; caller's `max_abs_scaled` must
/// upper-bound `|f64::from(s) * scale|` across `src[..src.len().min(dst.len())]` (or be non-finite
/// / outside `0.0..=EXACT_QUANT_MAGIC_LIMIT` whenever any scaled sample is non-finite).
#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    not(target_feature = "avx2"),
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn quantize_exact_strip_limbs_bounded(
    src: &[f32],
    scale: f64,
    max_abs_scaled: f64,
    dst: &mut [i64],
) {
    debug_assert_max_abs_scaled(src, scale, max_abs_scaled, dst.len());
    #[cfg(not(target_feature = "avx2"))]
    multiversion::target::match_target! {
        "x86_64+avx2" => quantize_exact_strip_avx2::<true>(src, scale, max_abs_scaled, dst),
        _ => quantize_exact_strip_scalar::<true>(src, scale, dst),
    }
    #[cfg(target_feature = "avx2")]
    {
        // Static +avx2 builds route to scalar; calling #[target_feature] here fails rustc E0133.
        quantize_exact_strip_scalar::<true>(src, scale, dst);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
fn quantize_exact_strip_limbs(src: &[f32], scale: f64, dst: &mut [i64]) {
    let max_abs_scaled = max_abs_scaled_if_finite(peak_abs_if_finite(src), scale);
    quantize_exact_strip_limbs_bounded(src, scale, max_abs_scaled, dst);
}

/// Bit-exact IEEE-754 round-to-nearest-even `i128` to `f64`, matching `x as f64` for all `i128`.
#[inline(always)]
fn i128_to_f64_exact(x: i128) -> f64 {
    if x == 0 {
        return 0.0;
    }
    let sign = u64::from(x < 0) << 63;
    let mag: u128 = x.unsigned_abs();
    let hi = (mag >> 64) as u64;
    let lo = mag as u64;
    if hi == 0 {
        return f64::from_bits((lo as f64).to_bits() | sign);
    }
    let lz = hi.leading_zeros();
    // Collapse `mag` into `[2^62, 2^63)` with sticky bit 0 so `i64 as f64` rounds once.
    let (r, k): (u64, u64) = if lz >= 2 {
        let k = 65 - lz;
        let rem = lo << (64 - k);
        (
            (hi << (64 - k)) | (lo >> k) | u64::from(rem != 0),
            u64::from(k),
        )
    } else if lz == 1 {
        (hi | u64::from(lo != 0), 64)
    } else {
        ((hi >> 1) | u64::from(((hi & 1) != 0) | (lo != 0)), 65)
    };
    f64::from_bits(((r as i64 as f64).to_bits() + (k << 52)) | sign)
}

#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Entries of the active AVX2 limb road (`_avx2` default, `_portable` under static `+avx2`).
    static EXACT_LIMBS_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-1 8-output AVX2 loop iterations on this thread.
    static EXACT_LIMBS_STRIDE1_8_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-1 4-output AVX2 tail iterations on this thread.
    static EXACT_LIMBS_STRIDE1_4_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-2 8-output AVX2 loop iterations on this thread.
    static EXACT_LIMBS_STRIDE2_8_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-2 4-output AVX2 tail iterations on this thread.
    static EXACT_LIMBS_STRIDE2_4_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-1 symmetric folded loop iterations on this thread.
    static EXACT_LIMBS_STRIDE1_SYM_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Stride-2 symmetric folded loop iterations on this thread.
    static EXACT_LIMBS_STRIDE2_SYM_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Lane-0 `[p00, p01, p10, p11]` accumulators from the most recent folded block on this thread.
    static EXACT_LIMBS_LAST_FOLDED_LANES: std::cell::Cell<[i64; 4]> = const { std::cell::Cell::new([0; 4]) };
    /// General-stride 4-output AVX2 fast (`chunks_exact`) loop iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_FAST_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 fast 3-chunk preloaded iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_CHUNKS3_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 fast 4-chunk const iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_CHUNKS4_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 fast 6-chunk const iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_CHUNKS6_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 fast generic-chunk iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_GENERIC_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 fallback loop iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_FALLBACK_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// General-stride 4-output AVX2 empty-taps loop iterations on this thread.
    static EXACT_LIMBS_GENERAL_4_EMPTY_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// 1..=3 block remainder epilogue calls on this thread.
    static EXACT_LIMBS_REM_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Fast (`hi >= 4 || hi <= -5`, i.e. `x >= 2^66 || x < -2^66`) AVX2 `i128 -> f64` entries.
    static EXACT_LIMBS_FAST_F64_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Cold (`hi in -4..=3`, i.e. `-2^66 <= x < 2^66`) `i128 -> f64` fallback entries.
    static EXACT_LIMBS_COLD_F64_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn recombine_4_limbs([p00, p01, p10, p11]: [i64; 4]) -> i128 {
    i128::from(p00)
        + (i128::from(p01) << EXACT_SAMPLE_BITS)
        + (i128::from(p10) << EXACT_TAP_BITS)
        + (i128::from(p11) << (EXACT_TAP_BITS + EXACT_SAMPLE_BITS))
}

/// Initializes `[p00, p01, p10, p11]` from the first 4 packed samples without zero-fill or add.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn mul_limbs_4x2(vc0: __m256i, vc1: __m256i, vs0: __m256i) -> [__m256i; 4] {
    use std::arch::x86_64::{_mm256_mul_epi32, _mm256_shuffle_epi32};
    let vs1 = _mm256_shuffle_epi32::<0xf5>(vs0);
    [
        _mm256_mul_epi32(vc0, vs0),
        _mm256_mul_epi32(vc0, vs1),
        _mm256_mul_epi32(vc1, vs0),
        _mm256_mul_epi32(vc1, vs1),
    ]
}

/// Accumulates 4 packed samples into `[p00, p01, p10, p11]` with tap `(vc0, vc1)`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn acc_limbs_4x2(acc: &mut [__m256i; 4], vc0: __m256i, vc1: __m256i, vs0: __m256i) {
    use std::arch::x86_64::{_mm256_add_epi64, _mm256_mul_epi32, _mm256_shuffle_epi32};
    // `0xf5` copies each odd `i32` limb (`s1`) into its paired even lane for `vpmuldq`.
    let vs1 = _mm256_shuffle_epi32::<0xf5>(vs0);
    acc[0] = _mm256_add_epi64(acc[0], _mm256_mul_epi32(vc0, vs0));
    acc[1] = _mm256_add_epi64(acc[1], _mm256_mul_epi32(vc0, vs1));
    acc[2] = _mm256_add_epi64(acc[2], _mm256_mul_epi32(vc1, vs0));
    acc[3] = _mm256_add_epi64(acc[3], _mm256_mul_epi32(vc1, vs1));
}

/// Cold exact `i128` -> `f64` fallback for lanes with `hi in -4..=3` (`-2^66 <= x < 2^66`).
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[cold]
#[inline(never)]
fn i128x4_to_f64x4_cold(lo: [u64; 4], hi: [i64; 4]) -> [f64; 4] {
    #[cfg(test)]
    EXACT_LIMBS_COLD_F64_ENTRIES.with(|count| count.set(count.get() + 1));
    std::array::from_fn(|i| i128_to_f64_exact((i128::from(hi[i]) << 64) | i128::from(lo[i])))
}

/// Recombines 4 independent outputs in `(p00, p01, p10, p11)` lanes to exact `(lo, hi)` vectors
/// using a 2-stage 32/32-bit carry chain (`lo32 <= 3 * (2^32 - 1)`, `hi32 <= 4 * (2^32 - 1) + 2`).
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn recombine_limbs_4_vec_avx2(acc: [__m256i; 4]) -> (__m256i, __m256i) {
    use std::arch::x86_64::{
        _mm256_add_epi64 as add64, _mm256_and_si256 as and, _mm256_or_si256 as or,
        _mm256_set1_epi64x as s1, _mm256_slli_epi64 as shl, _mm256_srli_epi64 as shr,
        _mm256_sub_epi64 as sub64, _mm256_xor_si256 as xor,
    };
    const _: () = assert!(EXACT_TAP_BITS == 31 && EXACT_SAMPLE_BITS == 20);
    const BIAS_HI: i64 = 1_i64 + (1_i64 << 19) + (1_i64 << 30) + (1_i64 << 50);
    let (sign, m32) = (s1(i64::MIN), s1(0xffff_ffff));
    let (u00, u01) = (xor(acc[0], sign), xor(acc[1], sign));
    let (u10, u11) = (xor(acc[2], sign), xor(acc[3], sign));
    let lo32 = add64(
        add64(and(u00, m32), and(shl::<20>(u01), m32)),
        and(shl::<31>(u10), m32),
    );
    let hi32 = add64(
        add64(
            add64(shr::<32>(u00), and(shr::<12>(u01), m32)),
            add64(and(shr::<1>(u10), m32), and(shl::<19>(u11), m32)),
        ),
        shr::<32>(lo32),
    );
    let lo_s = or(and(lo32, m32), shl::<32>(hi32));
    let hi_s = add64(
        add64(shr::<44>(u01), shr::<33>(u10)),
        add64(shr::<13>(u11), shr::<32>(hi32)),
    );
    (
        xor(lo_s, sign),
        add64(sub64(hi_s, s1(BIAS_HI)), shr::<63>(lo_s)),
    )
}

/// Converts 4 recombined limb outputs (`p00..p11`, so `|hi| <= 2^50 < 2^51` keeps `hi_v + mh`
/// in `[2^116, 2^117)`) into 4 exact `f64`s (`x as f64`). When every lane has `hi >= 4 || hi <= -5`
/// (`x >= 2^66 || x < -2^66`), bit-12 sticky collapse makes `hi * 2^64 + lo_sticky52 * 2^12`
/// bit-exact via one `vaddpd`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn limbs_to_f64x4_avx2(p00: __m256i, p01: __m256i, p10: __m256i, p11: __m256i) -> __m256d {
    use std::arch::x86_64::{
        _mm256_add_epi64 as add64, _mm256_add_pd, _mm256_and_si256, _mm256_andnot_si256,
        _mm256_castsi256_pd as to_pd, _mm256_cmpeq_epi64, _mm256_or_si256,
        _mm256_set1_epi64x as s1, _mm256_setzero_si256, _mm256_srli_epi64, _mm256_sub_pd,
        _mm256_testz_si256,
    };
    let (lo_v, hi_v) = recombine_limbs_4_vec_avx2([p00, p01, p10, p11]);
    let zero = _mm256_setzero_si256();
    let small = _mm256_cmpeq_epi64(_mm256_andnot_si256(s1(7), add64(hi_v, s1(4))), zero);
    if _mm256_testz_si256(small, small) != 0 {
        #[cfg(test)]
        EXACT_LIMBS_FAST_F64_ENTRIES.with(|count| count.set(count.get() + 1));
        let (mh, ml) = (
            s1(0x4738_0000_0000_0000_u64 as i64),
            s1(0x43f0_0000_0000_0000_u64 as i64),
        );
        let hi_f64 = _mm256_sub_pd(to_pd(add64(hi_v, mh)), to_pd(mh));
        let sticky = _mm256_andnot_si256(
            _mm256_cmpeq_epi64(_mm256_and_si256(lo_v, s1(0x0fff)), zero),
            s1(1),
        );
        let lo52 = _mm256_or_si256(_mm256_srli_epi64::<12>(lo_v), sticky);
        let lo_f64 = _mm256_sub_pd(to_pd(_mm256_or_si256(lo52, ml)), to_pd(ml));
        _mm256_add_pd(hi_f64, lo_f64)
    } else {
        bytemuck::must_cast(i128x4_to_f64x4_cold(
            bytemuck::must_cast(lo_v),
            bytemuck::must_cast(hi_v),
        ))
    }
}

/// Inlined so phase loops hoist carry/conversion constants and keep ymm accumulators live,
/// while [`i128x4_to_f64x4_cold`] stays out of line.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn limbs_to_f32x4_avx2(
    p00: __m256i,
    p01: __m256i,
    p10: __m256i,
    p11: __m256i,
    output_scale: f64,
) -> [f32; 4] {
    use std::arch::x86_64::{_mm256_cvtpd_ps, _mm256_mul_pd, _mm256_set1_pd};
    bytemuck::must_cast(_mm256_cvtpd_ps(_mm256_mul_pd(
        limbs_to_f64x4_avx2(p00, p01, p10, p11),
        _mm256_set1_pd(output_scale),
    )))
}

/// Horizontally sums one output's `[p00, p01, p10, p11]` 4-tap vectors into `[p00, p01, p10, p11]`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn hsum_one_output(acc: [__m256i; 4]) -> __m256i {
    use std::arch::x86_64::{
        _mm256_add_epi64 as add64, _mm256_permute2x128_si256 as p128,
        _mm256_unpackhi_epi64 as hi64, _mm256_unpacklo_epi64 as lo64,
    };
    let (t0, t1) = (
        add64(lo64(acc[0], acc[1]), hi64(acc[0], acc[1])),
        add64(lo64(acc[2], acc[3]), hi64(acc[2], acc[3])),
    );
    add64(p128::<0x20>(t0, t1), p128::<0x31>(t0, t1))
}

/// Transposes 4 per-output `[p00, p01, p10, p11]` vectors into 4 limb-aligned output vectors.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn transpose_4x4_vecs(r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i) -> [__m256i; 4] {
    use std::arch::x86_64::{
        _mm256_permute2x128_si256 as p128, _mm256_unpackhi_epi64 as hi64,
        _mm256_unpacklo_epi64 as lo64,
    };
    let ((a0, a1), (b0, b1)) = ((lo64(r0, r1), hi64(r0, r1)), (lo64(r2, r3), hi64(r2, r3)));
    [
        p128::<0x20>(a0, b0),
        p128::<0x20>(a1, b1),
        p128::<0x31>(a0, b0),
        p128::<0x31>(a1, b1),
    ]
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_one_4tap_preloaded_avx2<const N: usize>(
    vc0: &[__m256i; N],
    vc1: &[__m256i; N],
    s: &[[i64; 4]],
) -> __m256i {
    let s = &s[..N];
    let mut a = mul_limbs_4x2(vc0[0], vc1[0], bytemuck::must_cast(s[0]));
    for k in 1..N {
        acc_limbs_4x2(&mut a, vc0[k], vc1[k], bytemuck::must_cast(s[k]));
    }
    hsum_one_output(a)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_pair_4tap_const_avx2<const N: usize>(
    tc: &[[i64; 4]],
    s0: &[[i64; 4]],
    s1: &[[i64; 4]],
) -> (__m256i, __m256i) {
    use std::arch::x86_64::_mm256_shuffle_epi32;
    let (tc, s0, s1) = (&tc[..N], &s0[..N], &s1[..N]);
    let vc0: __m256i = bytemuck::must_cast(tc[0]);
    let vc1 = _mm256_shuffle_epi32::<0xf5>(vc0);
    let mut a = mul_limbs_4x2(vc0, vc1, bytemuck::must_cast(s0[0]));
    let mut p = mul_limbs_4x2(vc0, vc1, bytemuck::must_cast(s1[0]));
    for k in 1..N {
        let vc0: __m256i = bytemuck::must_cast(tc[k]);
        let vc1 = _mm256_shuffle_epi32::<0xf5>(vc0);
        acc_limbs_4x2(&mut a, vc0, vc1, bytemuck::must_cast(s0[k]));
        acc_limbs_4x2(&mut p, vc0, vc1, bytemuck::must_cast(s1[k]));
    }
    (hsum_one_output(a), hsum_one_output(p))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_pair_4tap_avx2(tc: &[[i64; 4]], s0: &[[i64; 4]], s1: &[[i64; 4]]) -> (__m256i, __m256i) {
    use std::arch::x86_64::{_mm256_setzero_si256, _mm256_shuffle_epi32};
    let Some((first_k, rest_k)) = tc.split_first() else {
        let z = _mm256_setzero_si256();
        return (z, z);
    };
    let (Some((first_0, rest_0)), Some((first_1, rest_1))) = (s0.split_first(), s1.split_first())
    else {
        let z = _mm256_setzero_si256();
        return (z, z);
    };
    let vc0: __m256i = bytemuck::must_cast(*first_k);
    let vc1 = _mm256_shuffle_epi32::<0xf5>(vc0);
    let mut a = mul_limbs_4x2(vc0, vc1, bytemuck::must_cast(*first_0));
    let mut p = mul_limbs_4x2(vc0, vc1, bytemuck::must_cast(*first_1));
    for ((k, q0), q1) in rest_k.iter().zip(rest_0).zip(rest_1) {
        let vc0: __m256i = bytemuck::must_cast(*k);
        let vc1 = _mm256_shuffle_epi32::<0xf5>(vc0);
        acc_limbs_4x2(&mut a, vc0, vc1, bytemuck::must_cast(*q0));
        acc_limbs_4x2(&mut p, vc0, vc1, bytemuck::must_cast(*q1));
    }
    (hsum_one_output(a), hsum_one_output(p))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn dot_one_4tap_avx2(tc: &[[i64; 4]], s0: &[[i64; 4]]) -> __m256i {
    use std::arch::x86_64::{_mm256_setzero_si256, _mm256_shuffle_epi32};
    let mut a = [_mm256_setzero_si256(); 4];
    for (k, q0) in tc.iter().zip(s0) {
        let vc0: __m256i = bytemuck::must_cast(*k);
        acc_limbs_4x2(
            &mut a,
            vc0,
            _mm256_shuffle_epi32::<0xf5>(vc0),
            bytemuck::must_cast(*q0),
        );
    }
    hsum_one_output(a)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn store_strided_4(out: &mut [f32], out_idx: usize, new_freq: usize, vals: [f32; 4]) {
    if new_freq == 1 {
        out[out_idx..out_idx + 4].copy_from_slice(&vals);
    } else {
        for (i, &v) in vals.iter().enumerate() {
            out[out_idx + i * new_freq] = v;
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
macro_rules! v4 {
    ($w:expr) => {
        bytemuck::must_cast([$w[0], $w[1], $w[2], $w[3]])
    };
}

#[cfg(all(test, target_arch = "x86_64", not(target_feature = "avx2")))]
fn record_folded_lanes(a: [__m256i; 4]) {
    let lanes: [[i64; 4]; 4] = bytemuck::must_cast(a);
    EXACT_LIMBS_LAST_FOLDED_LANES
        .with(|c| c.set([lanes[0][0], lanes[1][0], lanes[2][0], lanes[3][0]]));
}

/// Stride-1 AVX2 limb phase kernel; caller must pass `phase_taps` sliced to `span.raw_len()`
/// (`&taps[ts..ts + span.raw_len()]`).
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "phase loop geometry")]
fn convolve_exact_phase_stride1_avx2(
    q_phase: &[i64],
    phase_taps: &[i64],
    symmetric: bool,
    phase_blocks: usize,
    new_freq: usize,
    phase_idx: usize,
    output_scale: f64,
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::{_mm256_add_epi32, _mm256_set1_epi32, _mm256_setzero_si256};
    let len = phase_taps.len();
    assert!(
        !symmetric || (len > 0 && phase_taps.first() == phase_taps.last()),
        "symmetric stride-1 phase taps must be non-empty and trimmed to raw_len"
    );
    if phase_blocks < 4 {
        return 0;
    }
    let tap_pairs: &[[i32; 2]] = bytemuck::cast_slice(phase_taps);
    let (mut b, mut out_idx) = (0_usize, phase_idx);
    if symmetric && len > 0 {
        let (half, is_odd) = (len / 2, len % 2 == 1);
        while b + 8 <= phase_blocks {
            #[cfg(test)]
            {
                EXACT_LIMBS_STRIDE1_8_ENTRIES.with(|c| c.set(c.get() + 1));
                EXACT_LIMBS_STRIDE1_SYM_ENTRIES.with(|c| c.set(c.get() + 1));
            }
            let (mut a, mut p) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
            if half > 0 {
                let (la, lb) = (&q_phase[b..b + half + 3], &q_phase[b + 4..b + half + 7]);
                let (ha, hb) = (
                    &q_phase[b + len - half..b + len + 3],
                    &q_phase[b + 4 + len - half..b + 4 + len + 3],
                );
                for ((((&[c0, c1], wa_lo), wa_hi), wb_lo), wb_hi) in tap_pairs[..half]
                    .iter()
                    .zip(la.windows(4))
                    .zip(ha.windows(4).rev())
                    .zip(lb.windows(4))
                    .zip(hb.windows(4).rev())
                {
                    let (vc0, vc1) = (_mm256_set1_epi32(c0), _mm256_set1_epi32(c1));
                    acc_limbs_4x2(&mut a, vc0, vc1, _mm256_add_epi32(v4!(wa_lo), v4!(wa_hi)));
                    acc_limbs_4x2(&mut p, vc0, vc1, _mm256_add_epi32(v4!(wb_lo), v4!(wb_hi)));
                }
            }
            if is_odd {
                let [c0, c1] = tap_pairs[half];
                let (vc0, vc1) = (_mm256_set1_epi32(c0), _mm256_set1_epi32(c1));
                let (wa, wb) = (
                    &q_phase[b + half..b + half + 4],
                    &q_phase[b + 4 + half..b + 8 + half],
                );
                acc_limbs_4x2(&mut a, vc0, vc1, v4!(wa));
                acc_limbs_4x2(&mut p, vc0, vc1, v4!(wb));
            }
            #[cfg(test)]
            record_folded_lanes(a);
            store_strided_4(
                out,
                out_idx,
                new_freq,
                limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
            );
            store_strided_4(
                out,
                out_idx + 4 * new_freq,
                new_freq,
                limbs_to_f32x4_avx2(p[0], p[1], p[2], p[3], output_scale),
            );
            b += 8;
            out_idx += 8 * new_freq;
        }
        if b + 4 <= phase_blocks {
            #[cfg(test)]
            {
                EXACT_LIMBS_STRIDE1_4_ENTRIES.with(|c| c.set(c.get() + 1));
                EXACT_LIMBS_STRIDE1_SYM_ENTRIES.with(|c| c.set(c.get() + 1));
            }
            let mut a = [_mm256_setzero_si256(); 4];
            if half > 0 {
                for ((&[c0, c1], wl), wh) in tap_pairs[..half]
                    .iter()
                    .zip(q_phase[b..b + half + 3].windows(4))
                    .zip(q_phase[b + len - half..b + len + 3].windows(4).rev())
                {
                    acc_limbs_4x2(
                        &mut a,
                        _mm256_set1_epi32(c0),
                        _mm256_set1_epi32(c1),
                        _mm256_add_epi32(v4!(wl), v4!(wh)),
                    );
                }
            }
            if is_odd {
                let [c0, c1] = tap_pairs[half];
                let wa = &q_phase[b + half..b + half + 4];
                acc_limbs_4x2(
                    &mut a,
                    _mm256_set1_epi32(c0),
                    _mm256_set1_epi32(c1),
                    v4!(wa),
                );
            }
            #[cfg(test)]
            record_folded_lanes(a);
            store_strided_4(
                out,
                out_idx,
                new_freq,
                limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
            );
            b += 4;
        }
        return b;
    }
    while b + 8 <= phase_blocks {
        #[cfg(test)]
        EXACT_LIMBS_STRIDE1_8_ENTRIES.with(|c| c.set(c.get() + 1));
        let (mut a, mut p) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
        let (qa, qb) = (&q_phase[b..b + len + 3], &q_phase[b + 4..b + len + 7]);
        for ((&[c0, c1], wa), wb) in tap_pairs.iter().zip(qa.windows(4)).zip(qb.windows(4)) {
            let (vc0, vc1) = (_mm256_set1_epi32(c0), _mm256_set1_epi32(c1));
            acc_limbs_4x2(&mut a, vc0, vc1, v4!(wa));
            acc_limbs_4x2(&mut p, vc0, vc1, v4!(wb));
        }
        store_strided_4(
            out,
            out_idx,
            new_freq,
            limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
        );
        store_strided_4(
            out,
            out_idx + 4 * new_freq,
            new_freq,
            limbs_to_f32x4_avx2(p[0], p[1], p[2], p[3], output_scale),
        );
        b += 8;
        out_idx += 8 * new_freq;
    }
    if b + 4 <= phase_blocks {
        #[cfg(test)]
        EXACT_LIMBS_STRIDE1_4_ENTRIES.with(|c| c.set(c.get() + 1));
        let mut a = [_mm256_setzero_si256(); 4];
        for (&[c0, c1], wa) in tap_pairs.iter().zip(q_phase[b..b + len + 3].windows(4)) {
            acc_limbs_4x2(
                &mut a,
                _mm256_set1_epi32(c0),
                _mm256_set1_epi32(c1),
                v4!(wa),
            );
        }
        store_strided_4(
            out,
            out_idx,
            new_freq,
            limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
        );
        b += 4;
    }
    b
}

/// Strip-local scratch length (`2 * samples.div_ceil(2)`) for AVX2 stride-2 deinterleaving, or `0`
/// when unused.
#[inline(always)]
fn stride2_deint_scratch_len(
    orig_freq: usize,
    limbs: bool,
    blocks: usize,
    samples: usize,
) -> usize {
    if cfg!(all(target_arch = "x86_64", not(target_feature = "avx2")))
        && orig_freq == 2
        && limbs
        && blocks >= 4
    {
        2 * samples.div_ceil(2)
    } else {
        0
    }
}

/// Splits `src` into even-indexed and odd-indexed `i64` lanes (zeroing `odd[half - 1]` if `src.len()` is odd).
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn deinterleave_stride2_avx2(src: &[i64], even: &mut [i64], odd: &mut [i64]) {
    use std::arch::x86_64::{
        _mm256_permute4x64_epi64, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
    };
    let half = src.len().div_ceil(2);
    assert!(even.len() >= half && odd.len() >= half);
    let (chunks, rem) = src.as_chunks::<8>();
    let vec_half = chunks.len() * 4;
    let (e_chunks, _) = even[..vec_half].as_chunks_mut::<4>();
    let (o_chunks, _) = odd[..vec_half].as_chunks_mut::<4>();
    for ((chunk, eo), oo) in chunks.iter().zip(e_chunks).zip(o_chunks) {
        let v0: __m256i = bytemuck::must_cast([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let v1: __m256i = bytemuck::must_cast([chunk[4], chunk[5], chunk[6], chunk[7]]);
        *eo = bytemuck::must_cast(_mm256_permute4x64_epi64::<0xd8>(_mm256_unpacklo_epi64(
            v0, v1,
        )));
        *oo = bytemuck::must_cast(_mm256_permute4x64_epi64::<0xd8>(_mm256_unpackhi_epi64(
            v0, v1,
        )));
    }
    let mut j = vec_half;
    let (pairs, tail) = rem.as_chunks::<2>();
    for &[e, o] in pairs {
        even[j] = e;
        odd[j] = o;
        j += 1;
    }
    if let &[last] = tail {
        even[j] = last;
        odd[j] = 0;
    }
}

/// Stride-2 AVX2 limb phase kernel; caller must pass `phase_taps` sliced to `span.raw_len()`
/// (`&taps[ts..ts + span.raw_len()]`) and deinterleaved `(q_even, q_odd)`.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "phase loop geometry")]
fn convolve_exact_phase_stride2_avx2(
    q_even: &[i64],
    q_odd: &[i64],
    wo: usize,
    phase_taps: &[i64],
    symmetric: bool,
    phase_blocks: usize,
    new_freq: usize,
    phase_idx: usize,
    output_scale: f64,
    out: &mut [f32],
) -> usize {
    use std::arch::x86_64::{_mm256_add_epi32, _mm256_set1_epi32, _mm256_setzero_si256};
    let raw_len = phase_taps.len();
    assert!(
        !symmetric || (raw_len > 0 && phase_taps.first() == phase_taps.last()),
        "symmetric stride-2 phase taps must be non-empty and trimmed to raw_len"
    );
    if phase_blocks < 4 {
        return 0;
    }

    let tap_pairs: &[[i32; 2]] = bytemuck::cast_slice(phase_taps);
    let (tap_eo, _) = tap_pairs.as_chunks::<2>();
    let w0 = wo / 2;
    let (p0, p1) = if wo.is_multiple_of(2) {
        (&q_even[w0..], &q_odd[w0..])
    } else {
        (&q_odd[w0..], &q_even[w0 + 1..])
    };
    let (half, is_odd) = (raw_len / 2, raw_len % 2 == 1);
    let (mut b, mut out_idx) = (0_usize, phase_idx);
    if symmetric && raw_len > 0 {
        let (even_pairs, odd_pairs) = (half.div_ceil(2), half / 2);
        let (m_even, m_odd, em_top) = if is_odd {
            (p0, p1, half)
        } else {
            (p1, p0, half.saturating_sub(1))
        };
        while b + 8 <= phase_blocks {
            #[cfg(test)]
            {
                EXACT_LIMBS_STRIDE2_8_ENTRIES.with(|c| c.set(c.get() + 1));
                EXACT_LIMBS_STRIDE2_SYM_ENTRIES.with(|c| c.set(c.get() + 1));
            }
            let (mut a, mut p) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
            if odd_pairs > 0 {
                let (em0, om0) = (em_top + 1 - odd_pairs, half - odd_pairs);
                let (p0a, p0b) = (&p0[b..b + odd_pairs + 3], &p0[b + 4..b + odd_pairs + 7]);
                let (ea, eb) = (
                    &m_even[b + em0..b + em_top + 4],
                    &m_even[b + 4 + em0..b + 4 + em_top + 4],
                );
                let (p1a, p1b) = (&p1[b..b + odd_pairs + 3], &p1[b + 4..b + odd_pairs + 7]);
                let (oa, ob) = (
                    &m_odd[b + om0..b + half + 3],
                    &m_odd[b + 4 + om0..b + 4 + half + 3],
                );
                for ((((((((&[[e0, e1], [o0, o1]], l0a), h0a), l0b), h0b), l1a), h1a), l1b), h1b) in
                    tap_eo[..odd_pairs]
                        .iter()
                        .zip(p0a.windows(4))
                        .zip(ea.windows(4).rev())
                        .zip(p0b.windows(4))
                        .zip(eb.windows(4).rev())
                        .zip(p1a.windows(4))
                        .zip(oa.windows(4).rev())
                        .zip(p1b.windows(4))
                        .zip(ob.windows(4).rev())
                {
                    let (vc0, vc1) = (_mm256_set1_epi32(e0), _mm256_set1_epi32(e1));
                    acc_limbs_4x2(&mut a, vc0, vc1, _mm256_add_epi32(v4!(l0a), v4!(h0a)));
                    acc_limbs_4x2(&mut p, vc0, vc1, _mm256_add_epi32(v4!(l0b), v4!(h0b)));
                    let (vc0, vc1) = (_mm256_set1_epi32(o0), _mm256_set1_epi32(o1));
                    acc_limbs_4x2(&mut a, vc0, vc1, _mm256_add_epi32(v4!(l1a), v4!(h1a)));
                    acc_limbs_4x2(&mut p, vc0, vc1, _mm256_add_epi32(v4!(l1b), v4!(h1b)));
                }
            }
            if even_pairs > odd_pairs {
                let (j, mj, [e0, e1]) = (odd_pairs, em_top - odd_pairs, tap_pairs[2 * odd_pairs]);
                let (vc0, vc1) = (_mm256_set1_epi32(e0), _mm256_set1_epi32(e1));
                let (la, ha) = (&p0[b + j..b + j + 4], &m_even[b + mj..b + mj + 4]);
                let (lb, hb) = (&p0[b + 4 + j..b + 8 + j], &m_even[b + 4 + mj..b + 8 + mj]);
                acc_limbs_4x2(&mut a, vc0, vc1, _mm256_add_epi32(v4!(la), v4!(ha)));
                acc_limbs_4x2(&mut p, vc0, vc1, _mm256_add_epi32(v4!(lb), v4!(hb)));
            }
            if is_odd {
                let ([c0, c1], pc, cj) = (
                    tap_pairs[half],
                    if half.is_multiple_of(2) { p0 } else { p1 },
                    half / 2,
                );
                let (vc0, vc1) = (_mm256_set1_epi32(c0), _mm256_set1_epi32(c1));
                let (wa, wb) = (&pc[b + cj..b + cj + 4], &pc[b + 4 + cj..b + 8 + cj]);
                acc_limbs_4x2(&mut a, vc0, vc1, v4!(wa));
                acc_limbs_4x2(&mut p, vc0, vc1, v4!(wb));
            }
            #[cfg(test)]
            record_folded_lanes(a);
            store_strided_4(
                out,
                out_idx,
                new_freq,
                limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
            );
            store_strided_4(
                out,
                out_idx + 4 * new_freq,
                new_freq,
                limbs_to_f32x4_avx2(p[0], p[1], p[2], p[3], output_scale),
            );
            b += 8;
            out_idx += 8 * new_freq;
        }
        if b + 4 <= phase_blocks {
            #[cfg(test)]
            {
                EXACT_LIMBS_STRIDE2_4_ENTRIES.with(|c| c.set(c.get() + 1));
                EXACT_LIMBS_STRIDE2_SYM_ENTRIES.with(|c| c.set(c.get() + 1));
            }
            let mut a = [_mm256_setzero_si256(); 4];
            if odd_pairs > 0 {
                let (em0, om0) = (em_top + 1 - odd_pairs, half - odd_pairs);
                for ((&[[e0, e1], _], la), ha) in tap_eo[..odd_pairs]
                    .iter()
                    .zip(p0[b..b + odd_pairs + 3].windows(4))
                    .zip(m_even[b + em0..b + em_top + 4].windows(4).rev())
                {
                    acc_limbs_4x2(
                        &mut a,
                        _mm256_set1_epi32(e0),
                        _mm256_set1_epi32(e1),
                        _mm256_add_epi32(v4!(la), v4!(ha)),
                    );
                }
                for ((&[_, [o0, o1]], la), ha) in tap_eo[..odd_pairs]
                    .iter()
                    .zip(p1[b..b + odd_pairs + 3].windows(4))
                    .zip(m_odd[b + om0..b + half + 3].windows(4).rev())
                {
                    acc_limbs_4x2(
                        &mut a,
                        _mm256_set1_epi32(o0),
                        _mm256_set1_epi32(o1),
                        _mm256_add_epi32(v4!(la), v4!(ha)),
                    );
                }
            }
            if even_pairs > odd_pairs {
                let (j, mj, [e0, e1]) = (odd_pairs, em_top - odd_pairs, tap_pairs[2 * odd_pairs]);
                let (la, ha) = (&p0[b + j..b + j + 4], &m_even[b + mj..b + mj + 4]);
                acc_limbs_4x2(
                    &mut a,
                    _mm256_set1_epi32(e0),
                    _mm256_set1_epi32(e1),
                    _mm256_add_epi32(v4!(la), v4!(ha)),
                );
            }
            if is_odd {
                let ([c0, c1], pc, cj) = (
                    tap_pairs[half],
                    if half.is_multiple_of(2) { p0 } else { p1 },
                    half / 2,
                );
                let wa = &pc[b + cj..b + cj + 4];
                acc_limbs_4x2(
                    &mut a,
                    _mm256_set1_epi32(c0),
                    _mm256_set1_epi32(c1),
                    v4!(wa),
                );
            }
            #[cfg(test)]
            record_folded_lanes(a);
            store_strided_4(
                out,
                out_idx,
                new_freq,
                limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
            );
            b += 4;
        }
        return b;
    }
    while b + 8 <= phase_blocks {
        #[cfg(test)]
        EXACT_LIMBS_STRIDE2_8_ENTRIES.with(|c| c.set(c.get() + 1));
        let (mut a, mut p) = ([_mm256_setzero_si256(); 4], [_mm256_setzero_si256(); 4]);
        if half > 0 {
            let (p0a, p0b) = (&p0[b..b + half + 3], &p0[b + 4..b + half + 7]);
            let (p1a, p1b) = (&p1[b..b + half + 3], &p1[b + 4..b + half + 7]);
            for ((((&[[e0, e1], [o0, o1]], w0a), w0b), w1a), w1b) in tap_eo[..half]
                .iter()
                .zip(p0a.windows(4))
                .zip(p0b.windows(4))
                .zip(p1a.windows(4))
                .zip(p1b.windows(4))
            {
                let (vc0, vc1) = (_mm256_set1_epi32(e0), _mm256_set1_epi32(e1));
                acc_limbs_4x2(&mut a, vc0, vc1, v4!(w0a));
                acc_limbs_4x2(&mut p, vc0, vc1, v4!(w0b));
                let (vc0, vc1) = (_mm256_set1_epi32(o0), _mm256_set1_epi32(o1));
                acc_limbs_4x2(&mut a, vc0, vc1, v4!(w1a));
                acc_limbs_4x2(&mut p, vc0, vc1, v4!(w1b));
            }
        }
        if is_odd {
            let [e0, e1] = tap_pairs[raw_len - 1];
            let (vc0, vc1) = (_mm256_set1_epi32(e0), _mm256_set1_epi32(e1));
            let (wa, wb) = (&p0[b + half..b + half + 4], &p0[b + 4 + half..b + 8 + half]);
            acc_limbs_4x2(&mut a, vc0, vc1, v4!(wa));
            acc_limbs_4x2(&mut p, vc0, vc1, v4!(wb));
        }
        store_strided_4(
            out,
            out_idx,
            new_freq,
            limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
        );
        store_strided_4(
            out,
            out_idx + 4 * new_freq,
            new_freq,
            limbs_to_f32x4_avx2(p[0], p[1], p[2], p[3], output_scale),
        );
        b += 8;
        out_idx += 8 * new_freq;
    }
    if b + 4 <= phase_blocks {
        #[cfg(test)]
        EXACT_LIMBS_STRIDE2_4_ENTRIES.with(|c| c.set(c.get() + 1));
        let mut a = [_mm256_setzero_si256(); 4];
        if half > 0 {
            for ((&[[e0, e1], [o0, o1]], w0a), w1a) in tap_eo[..half]
                .iter()
                .zip(p0[b..b + half + 3].windows(4))
                .zip(p1[b..b + half + 3].windows(4))
            {
                acc_limbs_4x2(
                    &mut a,
                    _mm256_set1_epi32(e0),
                    _mm256_set1_epi32(e1),
                    v4!(w0a),
                );
                acc_limbs_4x2(
                    &mut a,
                    _mm256_set1_epi32(o0),
                    _mm256_set1_epi32(o1),
                    v4!(w1a),
                );
            }
        }
        if is_odd {
            let [e0, e1] = tap_pairs[raw_len - 1];
            let wa = &p0[b + half..b + half + 4];
            acc_limbs_4x2(
                &mut a,
                _mm256_set1_epi32(e0),
                _mm256_set1_epi32(e1),
                v4!(wa),
            );
        }
        store_strided_4(
            out,
            out_idx,
            new_freq,
            limbs_to_f32x4_avx2(a[0], a[1], a[2], a[3], output_scale),
        );
        b += 4;
    }
    b
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn store_quad_strided(oc: &mut [f32], new_freq: usize, vals: [f32; 4]) {
    let nf2 = 2 * new_freq;
    let nf3 = 3 * new_freq;
    let slot = &mut oc[..=nf3];
    slot[0] = vals[0];
    slot[new_freq] = vals[1];
    slot[nf2] = vals[2];
    slot[nf3] = vals[3];
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "out-of-line general AVX2 phase kernel takes explicit strip slices and strides"
)]
fn convolve_exact_phase_general_avx2(
    q_phase: &[i64],
    phase_taps: &[i64],
    phase_blocks: usize,
    orig_freq: usize,
    new_freq: usize,
    phase_idx: usize,
    output_scale: f64,
    out: &mut [f32],
) -> usize {
    // Macro keeps one shared 4-output dot/recombine body without target_feature outlining.
    macro_rules! dot_4_avx2 {
        ($tc:expr, $s0:expr, $s1:expr, $s2:expr, $s3:expr, $scale:expr) => {{
            let (r0, r1) = dot_pair_4tap_avx2($tc, $s0, $s1);
            let (r2, r3) = dot_pair_4tap_avx2($tc, $s2, $s3);
            let [p00, p01, p10, p11] = transpose_4x4_vecs(r0, r1, r2, r3);
            limbs_to_f32x4_avx2(p00, p01, p10, p11, $scale)
        }};
    }

    let quads = phase_blocks / 4;
    if quads == 0 {
        return 0;
    }
    let (tc, _) = phase_taps.as_chunks::<4>();
    let tap_len = tc.len() * 4;
    let need_q = (quads * 4 - 1) * orig_freq + tap_len;
    let need_out = phase_idx + (quads * 4 - 1) * new_freq + 1;
    assert!(
        orig_freq > 0 && new_freq > 0 && q_phase.len() >= need_q && out.len() >= need_out,
        "general phase slice too short: phase_blocks={phase_blocks} orig_freq={orig_freq} new_freq={new_freq} phase_idx={phase_idx} q_len={} need_q={need_q} out_len={} need_out={need_out}",
        q_phase.len(),
        out.len(),
    );
    if tc.is_empty() {
        #[cfg(test)]
        EXACT_LIMBS_GENERAL_4_EMPTY_ENTRIES.with(|c| c.set(c.get() + quads));
        let z = (0.0 * output_scale) as f32;
        for q in 0..quads {
            store_strided_4(out, phase_idx + q * 4 * new_freq, new_freq, [z; 4]);
        }
        return quads * 4;
    }
    let mut b = 0_usize;
    if orig_freq >= tap_len {
        let out_tail = &mut out[phase_idx..];
        let (q_step, out_stride) = (4 * orig_freq, 4 * new_freq);
        let fast_quads = quads
            .min(q_phase.len() / q_step)
            .min(out_tail.len() / out_stride);
        let q_fast = &q_phase[..fast_quads * q_step];
        let out_fast = &mut out_tail[..fast_quads * out_stride];

        macro_rules! run_fast_const {
            ($n:literal, $counter:ident) => {{
                let tc_n = &tc[..$n];
                for (qw, oc) in q_fast
                    .chunks_exact(q_step)
                    .zip(out_fast.chunks_exact_mut(out_stride))
                {
                    #[cfg(test)]
                    {
                        EXACT_LIMBS_GENERAL_4_FAST_ENTRIES.with(|c| c.set(c.get() + 1));
                        $counter.with(|c| c.set(c.get() + 1));
                    }
                    let (b0, r) = qw.split_at(orig_freq);
                    let (b1, r) = r.split_at(orig_freq);
                    let (b2, b3) = r.split_at(orig_freq);
                    let s0 = b0[..4 * $n].as_chunks::<4>().0;
                    let s1 = b1[..4 * $n].as_chunks::<4>().0;
                    let s2 = b2[..4 * $n].as_chunks::<4>().0;
                    let s3 = b3[..4 * $n].as_chunks::<4>().0;
                    let (r0, r1) = dot_pair_4tap_const_avx2::<$n>(tc_n, s0, s1);
                    let (r2, r3) = dot_pair_4tap_const_avx2::<$n>(tc_n, s2, s3);
                    let [p00, p01, p10, p11] = transpose_4x4_vecs(r0, r1, r2, r3);
                    let vals = limbs_to_f32x4_avx2(p00, p01, p10, p11, output_scale);
                    store_quad_strided(oc, new_freq, vals);
                }
            }};
        }

        match tc.len() {
            3 => {
                use std::arch::x86_64::_mm256_shuffle_epi32;
                let tc_n = &tc[..3];
                let vc0: [__m256i; 3] = std::array::from_fn(|k| bytemuck::must_cast(tc_n[k]));
                let vc1: [__m256i; 3] =
                    std::array::from_fn(|k| _mm256_shuffle_epi32::<0xf5>(vc0[k]));
                for (qw, oc) in q_fast
                    .chunks_exact(q_step)
                    .zip(out_fast.chunks_exact_mut(out_stride))
                {
                    #[cfg(test)]
                    {
                        EXACT_LIMBS_GENERAL_4_FAST_ENTRIES.with(|c| c.set(c.get() + 1));
                        EXACT_LIMBS_GENERAL_4_CHUNKS3_ENTRIES.with(|c| c.set(c.get() + 1));
                    }
                    let (b0, r) = qw.split_at(orig_freq);
                    let (b1, r) = r.split_at(orig_freq);
                    let (b2, b3) = r.split_at(orig_freq);
                    let r0 =
                        dot_one_4tap_preloaded_avx2::<3>(&vc0, &vc1, b0[..12].as_chunks::<4>().0);
                    let r1 =
                        dot_one_4tap_preloaded_avx2::<3>(&vc0, &vc1, b1[..12].as_chunks::<4>().0);
                    let r2 =
                        dot_one_4tap_preloaded_avx2::<3>(&vc0, &vc1, b2[..12].as_chunks::<4>().0);
                    let r3 =
                        dot_one_4tap_preloaded_avx2::<3>(&vc0, &vc1, b3[..12].as_chunks::<4>().0);
                    let [p00, p01, p10, p11] = transpose_4x4_vecs(r0, r1, r2, r3);
                    let vals = limbs_to_f32x4_avx2(p00, p01, p10, p11, output_scale);
                    store_quad_strided(oc, new_freq, vals);
                }
            }
            4 => run_fast_const!(4, EXACT_LIMBS_GENERAL_4_CHUNKS4_ENTRIES),
            6 => run_fast_const!(6, EXACT_LIMBS_GENERAL_4_CHUNKS6_ENTRIES),
            _ => {
                for (qw, oc) in q_fast
                    .chunks_exact(q_step)
                    .zip(out_fast.chunks_exact_mut(out_stride))
                {
                    #[cfg(test)]
                    {
                        EXACT_LIMBS_GENERAL_4_FAST_ENTRIES.with(|c| c.set(c.get() + 1));
                        EXACT_LIMBS_GENERAL_4_GENERIC_ENTRIES.with(|c| c.set(c.get() + 1));
                    }
                    let (b0, r) = qw.split_at(orig_freq);
                    let (b1, r) = r.split_at(orig_freq);
                    let (b2, b3) = r.split_at(orig_freq);
                    let vals = dot_4_avx2!(
                        tc,
                        b0[..tap_len].as_chunks::<4>().0,
                        b1[..tap_len].as_chunks::<4>().0,
                        b2[..tap_len].as_chunks::<4>().0,
                        b3[..tap_len].as_chunks::<4>().0,
                        output_scale
                    );
                    store_quad_strided(oc, new_freq, vals);
                }
            }
        }
        b = fast_quads * 4;
    }
    while b + 4 <= phase_blocks {
        #[cfg(test)]
        EXACT_LIMBS_GENERAL_4_FALLBACK_ENTRIES.with(|c| c.set(c.get() + 1));
        let base = b * orig_freq;
        let s = |k: usize| {
            q_phase[base + k * orig_freq..base + k * orig_freq + tap_len]
                .as_chunks::<4>()
                .0
        };
        let vals = dot_4_avx2!(tc, s(0), s(1), s(2), s(3), output_scale);
        store_strided_4(out, phase_idx + b * new_freq, new_freq, vals);
        b += 4;
    }
    b
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline]
fn exact_phase_remainder_blocks(phase_blocks: usize, done: usize) -> usize {
    let rem = phase_blocks - done;
    assert!(
        rem <= 3,
        "phase kernel left rem={rem} blocks (done={done}, phase_blocks={phase_blocks})"
    );
    rem
}

/// Exact AVX2 `4x2` `vpmuldq` limb convolution emitting 4 outputs per AVX2 vector epilogue.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "strip convolution geometry and scratch"
)]
fn convolve_exact_strip_limbs_avx2<const MODE: u8>(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
    deint_scratch: &mut [i64],
) {
    #[cfg(test)]
    EXACT_LIMBS_ENTRIES.with(|count| count.set(count.get() + 1));

    assert!(
        kernel.limbs
            && match MODE {
                1 => orig_freq == 1,
                2 => orig_freq == 2,
                0 => orig_freq >= 3,
                _ => false,
            },
        "exact AVX2 strip requires packed limbs matching MODE={MODE} and orig_freq={orig_freq}"
    );

    let need = if MODE == 2 {
        stride2_deint_scratch_len(orig_freq, true, blocks, quantized.len())
    } else {
        0
    };
    let (q_even, q_odd): (&[i64], &[i64]) = if need > 0 {
        assert!(
            deint_scratch.len() >= need,
            "stride-2 scratch too short: have {}, need {need}",
            deint_scratch.len()
        );
        let half = need / 2;
        let (e, o) = deint_scratch[..need].split_at_mut(half);
        deinterleave_stride2_avx2(quantized, e, o);
        (&*e, &*o)
    } else {
        (&[], &[])
    };

    let (phases, taps, out_len) = (&kernel.phases, &kernel.taps, out.len());
    for (phase_idx, span) in phases.iter().enumerate() {
        if phase_idx >= out_len {
            break;
        }
        let phase_blocks = ((out_len - 1 - phase_idx) / new_freq + 1).min(blocks);
        let (ts, wo, len) = (
            span.tap_start as usize,
            span.window_offset as usize,
            span.padded_len(),
        );
        assert!(len.is_multiple_of(4), "limb phases are 4-tap zero-padded");
        let q_phase = &quantized[wo..];
        let phase_taps = &taps[ts..ts + len];
        let b = if MODE == 1 {
            convolve_exact_phase_stride1_avx2(
                q_phase,
                &phase_taps[..span.raw_len()],
                span.is_symmetric(),
                phase_blocks,
                new_freq,
                phase_idx,
                output_scale,
                out,
            )
        } else if MODE == 2 && !q_even.is_empty() {
            convolve_exact_phase_stride2_avx2(
                q_even,
                q_odd,
                wo,
                &phase_taps[..span.raw_len()],
                span.is_symmetric(),
                phase_blocks,
                new_freq,
                phase_idx,
                output_scale,
                out,
            )
        } else {
            convolve_exact_phase_general_avx2(
                q_phase,
                phase_taps,
                phase_blocks,
                orig_freq,
                new_freq,
                phase_idx,
                output_scale,
                out,
            )
        };

        let rem = exact_phase_remainder_blocks(phase_blocks, b);
        if rem > 0 {
            #[cfg(test)]
            EXACT_LIMBS_REM_ENTRIES.with(|c| c.set(c.get() + 1));
            let base = b * orig_freq;
            let out_idx = phase_idx + b * new_freq;
            let (tc, _) = phase_taps.as_chunks::<4>();
            let (s0, _) = q_phase[base..base + len].as_chunks::<4>();
            let r0 = dot_one_4tap_avx2(tc, s0);
            let r1 = if rem > 1 {
                let (s1, _) = q_phase[base + orig_freq..base + orig_freq + len].as_chunks::<4>();
                dot_one_4tap_avx2(tc, s1)
            } else {
                r0
            };
            let r2 = if rem > 2 {
                let (s2, _) =
                    q_phase[base + 2 * orig_freq..base + 2 * orig_freq + len].as_chunks::<4>();
                dot_one_4tap_avx2(tc, s2)
            } else {
                r0
            };
            let [p00, p01, p10, p11] = transpose_4x4_vecs(r0, r1, r2, r0);
            let vals = limbs_to_f32x4_avx2(p00, p01, p10, p11, output_scale);
            for (lane, &val) in vals.iter().take(rem).enumerate() {
                out[out_idx + lane * new_freq] = val;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "strip convolution geometry and scratch"
)]
fn convolve_exact_strip_limbs_general_avx2(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
    deint_scratch: &mut [i64],
) {
    convolve_exact_strip_limbs_avx2::<0>(
        quantized,
        kernel,
        orig_freq,
        new_freq,
        blocks,
        output_scale,
        out,
        deint_scratch,
    );
}

/// Safe portable `2x2` limb walk auto-vectorizing under static `+avx2` and serving non-AVX2 fallback.
#[cfg(target_arch = "x86_64")]
fn convolve_exact_strip_limbs_portable(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
) {
    #[cfg(all(test, target_feature = "avx2"))]
    EXACT_LIMBS_ENTRIES.with(|count| count.set(count.get() + 1));

    assert!(
        kernel.limbs,
        "portable limb path requires packed exact kernel"
    );
    let (phases, taps, out_len) = (&kernel.phases, &kernel.taps, out.len());
    let step = |a: &mut [i64; 4], k: i64, x: i64| {
        let (c0, c1) = (i64::from(k as i32), i64::from((k >> 32) as i32));
        let (x0, x1) = (i64::from(x as i32), i64::from((x >> 32) as i32));
        a[0] = a[0].wrapping_add(c0.wrapping_mul(x0));
        a[1] = a[1].wrapping_add(c0.wrapping_mul(x1));
        a[2] = a[2].wrapping_add(c1.wrapping_mul(x0));
        a[3] = a[3].wrapping_add(c1.wrapping_mul(x1));
    };
    for (phase_idx, span) in phases.iter().enumerate() {
        if phase_idx >= out_len {
            break;
        }
        let phase_blocks = ((out_len - 1 - phase_idx) / new_freq + 1).min(blocks);
        let (ts, wo, raw_len) = (
            span.tap_start as usize,
            span.window_offset as usize,
            span.raw_len(),
        );
        assert!(
            span.padded_len().is_multiple_of(4),
            "limb phases are 4-tap zero-padded"
        );
        let (kt, q_phase) = (&taps[ts..ts + raw_len], &quantized[wo..]);
        let (mut b, mut base, mut out_idx) = (0_usize, 0_usize, phase_idx);
        while b + 2 <= phase_blocks {
            let s0 = &q_phase[base..base + raw_len];
            let s1 = &q_phase[base + orig_freq..base + orig_freq + raw_len];
            let (mut a, mut p) = ([0_i64; 4], [0_i64; 4]);
            for ((&k, &x), &y) in kt.iter().zip(s0).zip(s1) {
                step(&mut a, k, x);
                step(&mut p, k, y);
            }
            out[out_idx] = (i128_to_f64_exact(recombine_4_limbs(a)) * output_scale) as f32;
            out[out_idx + new_freq] =
                (i128_to_f64_exact(recombine_4_limbs(p)) * output_scale) as f32;
            b += 2;
            base += 2 * orig_freq;
            out_idx += 2 * new_freq;
        }
        if b < phase_blocks {
            let mut a = [0_i64; 4];
            for (&k, &x) in kt.iter().zip(&q_phase[base..base + raw_len]) {
                step(&mut a, k, x);
            }
            out[out_idx] = (i128_to_f64_exact(recombine_4_limbs(a)) * output_scale) as f32;
        }
    }
}

#[cfg(test)]
fn convolve_exact_strip(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
) {
    let mut scratch =
        vec![0_i64; stride2_deint_scratch_len(orig_freq, kernel.limbs, blocks, quantized.len())];
    convolve_exact_strip_with_scratch(
        quantized,
        kernel,
        orig_freq,
        new_freq,
        blocks,
        output_scale,
        out,
        &mut scratch,
    );
}

#[cfg_attr(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    multiversion::multiversion(targets("x86_64+avx2"))
)]
#[expect(
    clippy::too_many_arguments,
    reason = "strip convolution geometry and scratch"
)]
fn convolve_exact_strip_with_scratch(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
    deint_scratch: &mut [i64],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if kernel.limbs {
        // Static +avx2 builds route to portable; calling #[target_feature] here fails rustc E0133.
        convolve_exact_strip_limbs_portable(
            quantized,
            kernel,
            orig_freq,
            new_freq,
            blocks,
            output_scale,
            out,
        );
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if kernel.limbs {
        multiversion::target::match_target! {
            "x86_64+avx2" => match orig_freq {
                1 => convolve_exact_strip_limbs_avx2::<1>(quantized, kernel, orig_freq, new_freq, blocks, output_scale, out, deint_scratch),
                2 => convolve_exact_strip_limbs_avx2::<2>(quantized, kernel, orig_freq, new_freq, blocks, output_scale, out, deint_scratch),
                _ => convolve_exact_strip_limbs_general_avx2(quantized, kernel, orig_freq, new_freq, blocks, output_scale, out, deint_scratch),
            },
            _ => convolve_exact_strip_limbs_portable(quantized, kernel, orig_freq, new_freq, blocks, output_scale, out),
        }
        return;
    }
    let _ = deint_scratch;
    convolve_exact_strip_scalar(
        quantized,
        kernel,
        orig_freq,
        new_freq,
        blocks,
        output_scale,
        out,
    );
}

#[inline(always)]
fn convolve_exact_strip_scalar(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
) {
    assert!(
        !kernel.limbs,
        "scalar exact path requires unpacked PhaseSpan"
    );
    let full_blocks = (out.len() / new_freq).min(blocks);
    let mut b = 0_usize;
    let out_stride4 = 4 * new_freq;

    while b + 4 <= full_blocks {
        let base0 = b * orig_freq;
        let out_base = b * new_freq;
        let out_quad = &mut out[out_base..out_base + out_stride4];
        for (phase_idx, span) in kernel.phases.iter().enumerate() {
            let (ts, wo, len) = (
                span.tap_start as usize,
                span.window_offset as usize,
                span.unpacked_len(),
            );
            let taps = &kernel.taps[ts..ts + len];
            let s0 = &quantized[base0 + wo..base0 + wo + len];
            let s1 = &quantized[base0 + orig_freq + wo..base0 + orig_freq + wo + len];
            let s2 = &quantized[base0 + 2 * orig_freq + wo..base0 + 2 * orig_freq + wo + len];
            let s3 = &quantized[base0 + 3 * orig_freq + wo..base0 + 3 * orig_freq + wo + len];
            // `MAX_RESAMPLE_KERNEL_LEN` (<= 2^12) products of 2^40 * 2^62 stay under 2^114.
            let (mut acc0, mut acc1, mut acc2, mut acc3) = (0_i128, 0_i128, 0_i128, 0_i128);
            for i in 0..len {
                let c = i128::from(taps[i]);
                acc0 += c * i128::from(s0[i]);
                acc1 += c * i128::from(s1[i]);
                acc2 += c * i128::from(s2[i]);
                acc3 += c * i128::from(s3[i]);
            }
            // Exact sum to f64 (one rounding), power-of-two scale (exact), then f32 (one rounding).
            out_quad[phase_idx] = (i128_to_f64_exact(acc0) * output_scale) as f32;
            out_quad[new_freq + phase_idx] = (i128_to_f64_exact(acc1) * output_scale) as f32;
            out_quad[2 * new_freq + phase_idx] = (i128_to_f64_exact(acc2) * output_scale) as f32;
            out_quad[3 * new_freq + phase_idx] = (i128_to_f64_exact(acc3) * output_scale) as f32;
        }
        b += 4;
    }

    while b < blocks {
        let base = b * orig_freq;
        let out_base = b * new_freq;
        for (phase_idx, span) in kernel.phases.iter().enumerate() {
            let idx = out_base + phase_idx;
            if idx >= out.len() {
                return;
            }
            let (ts, wo, len) = (
                span.tap_start as usize,
                span.window_offset as usize,
                span.unpacked_len(),
            );
            let taps = &kernel.taps[ts..ts + len];
            let s = &quantized[base + wo..base + wo + len];
            let mut acc = 0_i128;
            for (&c, &v) in taps.iter().zip(s) {
                acc += i128::from(c) * i128::from(v);
            }
            // Exact sum to f64 (one rounding), power-of-two scale (exact), then f32 (one rounding).
            out[idx] = (i128_to_f64_exact(acc) * output_scale) as f32;
        }
        b += 1;
    }
}

/// `e` with `2^(e-1) <= |value| < 2^e` (C's `frexp` exponent); 0 for zero.
fn frexp_exponent(value: f32) -> i32 {
    if value == 0.0 {
        return 0;
    }
    let bits = f64::from(value).to_bits();
    ((bits >> 52) & 0x7ff) as i32 - 1022
}

fn greatest_common_divisor(mut lhs: usize, mut rhs: usize) -> usize {
    while rhs != 0 {
        (lhs, rhs) = (rhs, lhs % rhs);
    }
    lhs
}

#[cfg(test)]
mod tests {
    use super::{
        bandlimited_resample, bandlimited_resample_exact, build_polyphase_kernel, frexp_exponent,
    };
    use crate::error::TransformError;

    #[test]
    fn a_refused_kernel_reservation_is_no_fault_of_the_clip() {
        let kernel = build_polyphase_kernel((1, usize::MAX), 1, 3, 0_i64, |_, _| 0);
        assert!(matches!(
            kernel,
            Err(TransformError::ReserveRefused(message))
                if message.starts_with("failed to allocate audio resample kernel: ")
        ));
    }

    #[test]
    fn a_resample_past_the_decoded_cap_is_refused_before_its_output() {
        let long = vec![0.0_f32; 4_200];
        for result in [
            bandlimited_resample(&long, 1, 16_000),
            bandlimited_resample_exact(&long, 1, 16_000),
        ] {
            let error = result.unwrap_err();
            assert!(
                matches!(error, TransformError::DecodedTooLarge { .. }),
                "{error}"
            );
            assert!(
                error
                    .to_string()
                    .starts_with("resampled audio payload is 268800000 bytes"),
                "{error}"
            );
        }
        let decoded = super::super::decode::ensure_decoded_byte_limit(12, 8).unwrap_err();
        assert_eq!(
            decoded.to_string(),
            "decoded audio payload is 12 bytes, exceeding SMG_AUDIO_MAX_DECODED_BYTES=8"
        );
        assert_eq!(
            bandlimited_resample(&[0.0; 3], 1, 16_000).unwrap().len(),
            48_000
        );
    }

    #[test]
    fn bandlimited_resample_matches_torchaudio_golden_vector() {
        let input = [0.0, 0.25, -0.5, 0.75, -1.0, 0.5, 0.125, -0.25];
        // torchaudio 2.11 functional.resample(input, 8000, 16000), using
        // the default Hann-windowed sinc kernel.
        let expected = [
            0.012_859_77,
            0.347_330_45,
            0.230_903_15,
            -0.388_803_3,
            -0.476_089_15,
            0.325_961_17,
            0.724_112_45,
            -0.117_642_37,
            -0.975_495_4,
            -0.540_876_27,
            0.479_874_4,
            0.698_470_23,
            0.138_904_54,
            -0.281_137_47,
            -0.257_479_25,
            -0.095_786_646,
        ];

        let actual = bandlimited_resample(&input, 8_000, 16_000).unwrap();

        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 2e-5,
                "resampled sample {index}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn bandlimited_resample_uses_torchaudio_output_length_formula() {
        for (input_len, source_rate, destination_rate) in [
            (17, 16_000, 8_000),
            (8, 8_000, 11_025),
            (161, 48_000, 44_100),
        ] {
            let input = vec![0.0; input_len];
            let output = bandlimited_resample(&input, source_rate, destination_rate).unwrap();
            let expected_len =
                (input_len as u128 * destination_rate as u128).div_ceil(source_rate as u128);

            assert_eq!(
                output.len(),
                expected_len as usize,
                "unexpected output length for {source_rate} Hz to {destination_rate} Hz"
            );
        }
    }

    #[test]
    fn bandlimited_resample_handles_empty_and_passthrough_inputs() {
        assert_eq!(
            bandlimited_resample(&[], 8_000, 16_000).unwrap(),
            Vec::<f32>::new()
        );

        let input = [0.25, -0.5, 1.0];
        assert_eq!(bandlimited_resample(&input, 16_000, 16_000).unwrap(), input);
    }

    #[test]
    fn bandlimited_resample_rejects_zero_rates() {
        for (source_rate, destination_rate) in [(0, 16_000), (16_000, 0)] {
            assert!(matches!(
                bandlimited_resample(&[0.0], source_rate, destination_rate),
                Err(TransformError::ShapeError(message))
                    if message == "audio resampling rates must be positive"
            ));
        }
    }

    #[test]
    fn a_rate_with_an_impractical_single_precision_kernel_is_refused_before_it_is_built() {
        let started = std::time::Instant::now();
        for rate in [2_147_491_648_usize, 44_056, 15_999] {
            let error = bandlimited_resample(&[0.25; 48], rate, 16_000).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("no resampling kernel of a practical size"),
                "{rate} Hz: {error}"
            );
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "the refusals took {elapsed:?}"
        );
        for rate in [
            4_000, 5_512, 8_000, 11_025, 12_000, 22_050, 24_000, 32_000, 37_800, 44_100, 47_952,
            48_000, 64_000, 88_200, 96_000, 176_400, 192_000, 384_000, 705_600, 768_000, 1_411_200,
            2_822_400,
        ] {
            bandlimited_resample(&[0.25; 48], rate, 16_000)
                .unwrap_or_else(|error| panic!("{rate} Hz: {error}"));
        }
    }

    #[test]
    fn a_rate_with_an_impractical_kernel_is_refused_before_it_is_built() {
        for rate in [23_999, 23_994, 44_056] {
            let error = bandlimited_resample_exact(&[0.25; 48], rate, 24_000).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("no resampling kernel of a practical size"),
                "{rate} Hz: {error}"
            );
        }
        for rate in [
            4_000, 5_512, 8_000, 11_025, 12_000, 16_000, 22_050, 32_000, 37_800, 44_100, 47_952,
            48_000, 64_000, 88_200, 96_000, 176_400, 192_000, 384_000, 705_600, 768_000, 1_411_200,
            2_822_400,
        ] {
            bandlimited_resample_exact(&[0.25; 48], rate, 24_000)
                .unwrap_or_else(|error| panic!("{rate} Hz: {error}"));
        }
    }

    #[test]
    fn exact_resample_matches_the_single_precision_kernel_closely() {
        let samples: Vec<f32> = (0..4_800)
            .map(|i| ((i * 73 + 977) % 65_536 - 32_768) as f32 / 32_768.0)
            .collect();
        for (src, dst) in [
            (16_000, 24_000),
            (44_100, 24_000),
            (8_000, 24_000),
            (48_000, 24_000),
        ] {
            let single = bandlimited_resample(&samples, src, dst).unwrap();
            let exact = bandlimited_resample_exact(&samples, src, dst).unwrap();
            assert_eq!(single.len(), exact.len(), "{src}->{dst}");
            let max_diff = single
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 2e-5, "{src}->{dst}: {max_diff}");
        }
        assert_eq!(
            bandlimited_resample_exact(&samples, 24_000, 24_000).unwrap(),
            samples
        );
        assert!(bandlimited_resample_exact(&samples, 0, 24_000).is_err());
        assert!(bandlimited_resample_exact(&[], 16_000, 24_000)
            .unwrap()
            .is_empty());
        let loud: Vec<f32> = samples.iter().map(|s| s * 1024.0).collect();
        let quiet: Vec<f32> = samples.iter().map(|s| s / 1024.0).collect();
        let base = bandlimited_resample_exact(&samples, 16_000, 24_000).unwrap();
        assert_eq!(
            bandlimited_resample_exact(&loud, 16_000, 24_000).unwrap(),
            base.iter().map(|v| v * 1024.0).collect::<Vec<_>>()
        );
        assert_eq!(
            bandlimited_resample_exact(&quiet, 16_000, 24_000).unwrap(),
            base.iter().map(|v| v / 1024.0).collect::<Vec<_>>()
        );
        assert_eq!(frexp_exponent(1.0), 1);
        assert_eq!(frexp_exponent(0.5), 0);
        assert_eq!(frexp_exponent(0.75), 0);
        assert_eq!(frexp_exponent(3.0), 2);
        assert_eq!(frexp_exponent(0.0), 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_rows_convolve_like_the_plain_loop() {
        use super::{build_polyphase_kernel, convolve_blocks, convolve_rows, RESAMPLE_ROW_BLOCKS};

        for (orig_freq, new_freq, width) in [(441, 160, 17), (3, 1, 19), (1, 2, 7), (2, 3, 7)] {
            let kernel_len = 2 * width + orig_freq;
            let kernel = build_polyphase_kernel(
                (orig_freq, new_freq),
                width,
                kernel_len,
                0.0_f32,
                |p, k| {
                    let shift = (p * orig_freq) / new_freq;
                    if k <= shift || k > shift + 2 * width {
                        0.0
                    } else {
                        (((p * kernel_len + k) * 37 + 11) % 251) as f32 / 251.0 - 0.5
                    }
                },
            )
            .unwrap();
            let row = RESAMPLE_ROW_BLOCKS * orig_freq;
            for len in [1, orig_freq + 1, row - 1, row + 1] {
                let samples: Vec<f32> = (0..len)
                    .map(|i| ((i * 73 + 977) % 65_536) as f32 / 32_768.0 - 1.0)
                    .collect();
                let target_len = (len * new_freq).div_ceil(orig_freq);
                let (mut rows, mut plain) = (Vec::new(), Vec::new());
                let by_rows =
                    convolve_rows(&mut rows, &samples, &kernel, orig_freq, width, target_len)
                        .unwrap();
                if !by_rows {
                    return;
                }
                convolve_blocks(&mut plain, &samples, &kernel, orig_freq, width, target_len)
                    .unwrap();
                assert!(
                    rows.iter()
                        .map(|value| value.to_bits())
                        .eq(plain.iter().map(|value| value.to_bits())),
                    "{orig_freq}:{new_freq}, {len} samples"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn convolve_rows_pins_tap_order_tile_boundaries_and_margin_zeros() {
        use super::{build_polyphase_kernel, convolve_blocks, convolve_rows};

        let make_signal = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let sign = if i % 3 == 0 { -1.0_f32 } else { 1.0_f32 };
                    let mag = 10.0_f32.powi((i % 5) as i32 - 2);
                    sign * (((i * 37 + 13) % 97) as f32 + 1.0) * mag
                })
                .collect()
        };

        for (orig_freq, new_freq, width, block_counts) in [
            (
                441_usize,
                160_usize,
                17_usize,
                &[1_usize, 7, 8, 9, 31, 32, 33, 63, 64, 65, 66, 97, 129][..],
            ),
            (
                3,
                1,
                19,
                &[1, 7, 8, 31, 32, 63, 64, 65, 127, 128, 129, 135, 193][..],
            ),
            (
                1,
                2,
                7,
                &[1, 7, 8, 31, 32, 63, 64, 65, 127, 128, 129, 193][..],
            ),
            (441, 320, 9, &[1, 33, 64, 65][..]),
            (1, 1, 140, &[1, 65, 129, 160][..]),
        ] {
            let kernel_len = 2 * width + orig_freq;
            let kernel = build_polyphase_kernel(
                (orig_freq, new_freq),
                width,
                kernel_len,
                0.0_f32,
                |p, k| {
                    let shift = (p * orig_freq) / new_freq;
                    if k <= shift || k > shift + 2 * width {
                        0.0
                    } else {
                        let v = (((p * kernel_len + k) * 41 + 17) % 251) as f32 / 251.0 - 0.5;
                        v * 10.0_f32.powi((k % 3) as i32 - 1)
                    }
                },
            )
            .unwrap();
            for &b in block_counts {
                for delta in [0_usize, 1, orig_freq - 1] {
                    let len = (b * orig_freq).saturating_sub(delta).max(1);
                    let samples = make_signal(len);
                    let target_len = (len * new_freq).div_ceil(orig_freq);
                    let mut rows = Vec::new();
                    rows.try_reserve_exact(target_len).unwrap();
                    let by_rows =
                        convolve_rows(&mut rows, &samples, &kernel, orig_freq, width, target_len)
                            .unwrap();
                    assert_eq!(
                        by_rows,
                        std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("fma"),
                        "AVX2+FMA dispatch mismatch"
                    );
                    if !by_rows {
                        return;
                    }
                    let mut plain = Vec::new();
                    convolve_blocks(&mut plain, &samples, &kernel, orig_freq, width, target_len)
                        .unwrap();
                    assert!(
                        rows.iter()
                            .map(|v| v.to_bits())
                            .eq(plain.iter().map(|v| v.to_bits())),
                        "ratio {orig_freq}:{new_freq} width={width} len={len}"
                    );
                }
            }
        }
    }

    #[test]
    fn bandlimited_resample_into_clears_prior_elements_and_reuses_capacity() {
        let mut out = vec![-999.25_f32; 512];
        let initial_ptr = out.as_ptr() as usize;
        assert!(super::bandlimited_resample_into(&[0.5; 16], 0, 16_000, &mut out).is_err());
        assert!(out.is_empty(), "zero-rate error must leave output cleared");

        out.resize(512, -999.25);
        super::bandlimited_resample_into(&[], 48_000, 16_000, &mut out).unwrap();
        assert!(out.is_empty(), "empty input must clear prior elements");

        out.resize(512, -999.25);
        let passthrough = [0.25_f32, -0.5, 0.75, 0.125];
        super::bandlimited_resample_into(&passthrough, 16_000, 16_000, &mut out).unwrap();
        assert_eq!(out.as_ptr() as usize, initial_ptr);
        assert_eq!(out, passthrough);

        for (src_rate, dst_rate, len) in [
            (48_000, 16_000, 300),
            (44_100, 16_000, 300),
            (8_000, 16_000, 150),
        ] {
            let input: Vec<f32> = (0..len).map(|i| (i as f32 * 0.03).sin() * 0.5).collect();
            let want = bandlimited_resample(&input, src_rate, dst_rate).unwrap();
            out.clear();
            out.resize(512, -999.25);
            super::bandlimited_resample_into(&input, src_rate, dst_rate, &mut out).unwrap();
            assert_eq!(
                out.as_ptr() as usize,
                initial_ptr,
                "{src_rate}->{dst_rate} must reuse existing capacity"
            );
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{src_rate}->{dst_rate} must match bandlimited_resample without prior elements"
            );
        }

        let input: Vec<f32> = (0..300).map(|i| (i as f32 * 0.05).cos() * 0.4).collect();
        let want = bandlimited_resample(&input, 48_000, 16_000).unwrap();
        let mut small = vec![-123.5_f32; 8];
        super::bandlimited_resample_into(&input, 48_000, 16_000, &mut small).unwrap();
        assert_eq!(
            small.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "growing from non-empty small capacity must clear prior elements"
        );
    }

    #[test]
    fn bandlimited_resample_reserves_exact_output_capacity() {
        for (src_rate, dst_rate, len) in [
            (48_000, 16_000, 1_003),
            (44_100, 16_000, 44_100),
            (22_050, 16_000, 10_003),
            (8_000, 16_000, 1_001),
        ] {
            let samples: Vec<f32> = (0..len).map(|i| ((i % 29) as f32 - 14.0) / 14.0).collect();
            let out = bandlimited_resample(&samples, src_rate, dst_rate).unwrap();
            assert_eq!(
                out.capacity(),
                out.len(),
                "src={src_rate} dst={dst_rate} len={len}"
            );
        }
    }

    #[test]
    fn convolve_rows_epoch_split_handles_hostile_rates_and_lengths() {
        let pairs = [
            (48_000_usize, 16_000_usize),
            (44_100, 16_000),
            (22_050, 16_000),
            (8_000, 16_000),
            (32_000, 16_000),
            (96_000, 16_000),
            (96_000, 32_000),
            (44_100, 22_050),
            (12_000, 24_000),
            (24_000, 16_000),
            (40_000, 16_000),
        ];
        for (src, dst) in pairs {
            assert!(bandlimited_resample(&[], src, dst).unwrap().is_empty());
            for len in [1_usize, 2, 3, 5, 19, 63, 64, 65, 192, 390, 900] {
                let signal: Vec<f32> = (0..len)
                    .map(|i| {
                        let sign = if i % 3 == 0 { -1.0_f32 } else { 1.0_f32 };
                        sign * (((i * 53 + 11) % 127) as f32 / 127.0)
                    })
                    .collect();
                let out = bandlimited_resample(&signal, src, dst).unwrap();
                let want_len = super::resampled_len(len, src, dst).unwrap();
                assert_eq!(out.len(), want_len, "{src}->{dst} len={len}");
                assert_eq!(out.capacity(), want_len, "{src}->{dst} len={len}");
                assert!(out.iter().all(|v| v.is_finite()), "{src}->{dst} len={len}");
            }
        }
        // `samples * dst_rate` overflows `u32` and exceeds the default byte cap, while the
        // resampled length still fits a 32-bit `usize`.
        let over_u32 = (1_usize << 25) + 7;
        assert!((over_u32 as u64) * 48_000 > u64::from(u32::MAX));
        let resampled = super::resampled_len(over_u32, 16_000, 48_000).unwrap();
        assert_eq!(resampled, over_u32 * 3);
        assert!(matches!(
            super::super::decode::ensure_audio_byte_limit(
                "resampled",
                resampled.saturating_mul(size_of::<f32>()),
                256 * 1024 * 1024,
            ),
            Err(TransformError::DecodedTooLarge { .. })
        ));

        // Direct bit-exact parity of `convolve_rows` against `convolve_blocks` on hostile
        // wrapping ratios (`orig_freq` = 1, 2, 3, 5, 6), partial final multi-phase blocks,
        // 3:1 interior rows (`>= 300` blocks), and a near-maximum-length kernel (`4,096` taps).
        #[cfg(target_arch = "x86_64")]
        {
            use super::{build_polyphase_kernel, convolve_blocks, convolve_rows};
            let make_sig = |n: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| {
                        let s = if i % 5 == 0 { -1.0_f32 } else { 1.0_f32 };
                        s * (((i * 29 + 7) % 101) as f32 + 1.0) * 10.0_f32.powi((i % 4) as i32 - 2)
                    })
                    .collect()
            };
            for (orig_freq, new_freq, width, lens) in [
                (1_usize, 3_usize, 13_usize, &[1_usize, 7, 64, 65, 130][..]),
                (2, 1, 15, &[1, 3, 127, 128, 129, 260][..]),
                (3, 1, 19, &[1, 2, 190, 192, 193, 384, 960, 1_100][..]),
                (3, 2, 19, &[1, 2, 7, 191, 194, 420][..]),
                (5, 3, 23, &[1, 4, 320, 326, 650][..]),
                (6, 1, 37, &[1, 5, 384, 775][..]),
                (3, 1, 2046, &[1, 10, 200][..]),
                (1, 2, 2047, &[1, 8, 70][..]),
            ] {
                let kernel_len = (2 * width + orig_freq).min(super::MAX_RESAMPLE_KERNEL_LEN);
                let kernel = build_polyphase_kernel(
                    (orig_freq, new_freq),
                    width,
                    kernel_len,
                    0.0_f32,
                    |p, k| {
                        let v = (((p * 131 + k * 43 + 19) % 257) as f32) / 257.0 - 0.5;
                        v * 10.0_f32.powi((k % 3) as i32 - 1)
                    },
                )
                .unwrap();
                for &len in lens {
                    let samples = make_sig(len);
                    let target_len = (len * new_freq).div_ceil(orig_freq);
                    let mut got = Vec::new();
                    got.try_reserve_exact(target_len).unwrap();
                    if !convolve_rows(&mut got, &samples, &kernel, orig_freq, width, target_len)
                        .unwrap()
                    {
                        return;
                    }
                    let mut want = Vec::new();
                    convolve_blocks(&mut want, &samples, &kernel, orig_freq, width, target_len)
                        .unwrap();
                    assert!(
                        got.iter()
                            .map(|v| v.to_bits())
                            .eq(want.iter().map(|v| v.to_bits())),
                        "hostile {orig_freq}:{new_freq} klen={kernel_len} len={len}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn convolve_rows_wide_polyphase_bounds_tails_and_parity() {
        use super::{
            build_polyphase_kernel, convolve_blocks, convolve_rows, convolve_rows_wide_polyphase,
            fill_strands, fill_strands_seq_8blk, uses_wide_polyphase_rows,
            RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ, WIDE_POLYPHASE_MIN_BLOCKS,
            WIDE_POLYPHASE_MIN_NEW_FREQ,
        };

        // Selection bounds observed directly on both sides without timing.
        let min_orig = RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ + 1;
        assert!(!uses_wide_polyphase_rows(
            RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ,
            WIDE_POLYPHASE_MIN_NEW_FREQ,
            WIDE_POLYPHASE_MIN_BLOCKS
        ));
        assert!(!uses_wide_polyphase_rows(
            min_orig,
            WIDE_POLYPHASE_MIN_NEW_FREQ - 1,
            WIDE_POLYPHASE_MIN_BLOCKS
        ));
        assert!(!uses_wide_polyphase_rows(
            min_orig,
            WIDE_POLYPHASE_MIN_NEW_FREQ,
            WIDE_POLYPHASE_MIN_BLOCKS - 1
        ));
        assert!(uses_wide_polyphase_rows(
            min_orig,
            WIDE_POLYPHASE_MIN_NEW_FREQ,
            WIDE_POLYPHASE_MIN_BLOCKS
        ));

        // Direct fill_strands_seq_8blk parity across non-multiple-of-8 strands and short tails.
        for orig_freq in [8_usize, 9, 13, 17, 441] {
            for strand_len in [1_usize, 7, 8, 9, 15, 64, 65, 67] {
                let width = orig_freq + 3;
                let first_block = 4_usize;
                let src_base = first_block * orig_freq - width;
                let total = src_base + strand_len * orig_freq + 5;
                let samples: Vec<f32> = (0..total)
                    .map(|i| ((i * 37 + 13) % 997) as f32 * 0.01 - 5.0)
                    .collect();
                let mut want = vec![f32::NAN; orig_freq * strand_len];
                fill_strands(
                    &mut want,
                    &samples,
                    orig_freq,
                    width,
                    strand_len,
                    first_block,
                );
                let mut got = vec![f32::NAN; orig_freq * strand_len];
                fill_strands_seq_8blk(
                    &mut got,
                    &samples[src_base..src_base + strand_len * orig_freq],
                    orig_freq,
                    strand_len,
                );
                assert!(
                    got.iter()
                        .map(|v| v.to_bits())
                        .eq(want.iter().map(|v| v.to_bits())),
                    "fill_strands_seq_8blk mismatch orig_freq={orig_freq} strand_len={strand_len}"
                );
            }
        }

        // Bit-exact parity against convolve_rows and convolve_blocks across odd ratios and tails.
        let make_sig = |n: usize, channels: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    let mut sum = 0.0_f32;
                    for ch in 0..channels {
                        let k = i * channels + ch;
                        let s = if k.is_multiple_of(5) {
                            -1.0_f32
                        } else {
                            1.0_f32
                        };
                        sum += s * (((k * 29 + 7) % 101) as f32 + 1.0) * 0.01;
                    }
                    sum / channels as f32
                })
                .collect()
        };
        let has_avx2_fma =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        let check_parity = |orig_freq: usize,
                            new_freq: usize,
                            width: usize,
                            len: usize,
                            channels: usize,
                            expect_seq: Option<usize>| {
            let kernel_len = 2 * width + orig_freq;
            let kernel = build_polyphase_kernel(
                (orig_freq, new_freq),
                width,
                kernel_len,
                0.0_f32,
                |p, k| (((p * 131 + k * 43 + 19) % 257) as f32) / 257.0 - 0.5,
            )
            .unwrap();
            let samples = make_sig(len, channels);
            let target_len = (len * new_freq).div_ceil(orig_freq);
            let mut got = Vec::new();
            got.try_reserve_exact(target_len).unwrap();
            let before_seq = super::WIDE_POLYPHASE_SEQ_ROWS.with(std::cell::Cell::get);
            let ran = convolve_rows_wide_polyphase(
                &mut got, &samples, &kernel, orig_freq, width, target_len,
            )
            .unwrap();
            let got_seq = super::WIDE_POLYPHASE_SEQ_ROWS.with(std::cell::Cell::get) - before_seq;
            assert_eq!(ran, has_avx2_fma, "dispatch must match host AVX2+FMA");
            if !ran {
                return;
            }
            if let Some(want_seq) = expect_seq {
                assert_eq!(
                    got_seq, want_seq,
                    "seq rows mismatch {orig_freq}:{new_freq} len={len}"
                );
            }
            let mut want_rows = Vec::new();
            want_rows.try_reserve_exact(target_len).unwrap();
            assert!(convolve_rows(
                &mut want_rows,
                &samples,
                &kernel,
                orig_freq,
                width,
                target_len
            )
            .unwrap());
            let mut want_blocks = Vec::new();
            convolve_blocks(
                &mut want_blocks,
                &samples,
                &kernel,
                orig_freq,
                width,
                target_len,
            )
            .unwrap();
            assert!(
                got.iter()
                    .map(|v| v.to_bits())
                    .eq(want_rows.iter().map(|v| v.to_bits())),
                "wide vs rows {orig_freq}:{new_freq} len={len} ch={channels}"
            );
            assert!(
                got.iter()
                    .map(|v| v.to_bits())
                    .eq(want_blocks.iter().map(|v| v.to_bits())),
                "wide vs blocks {orig_freq}:{new_freq} len={len} ch={channels}"
            );
        };

        for (orig_freq, new_freq, width, block_counts) in [
            (8_usize, 8_usize, 13_usize, &[128_usize, 129, 135, 193][..]),
            (9, 11, 17, &[128, 129, 133, 200][..]),
            (13, 17, 29, &[129, 131, 195][..]),
            (441, 160, 17, &[128, 129, 135, 193][..]),
        ] {
            for &bc in block_counts {
                for (channels, delta) in [(1_usize, 0_usize), (2, 1)] {
                    check_parity(
                        orig_freq,
                        new_freq,
                        width,
                        bc * orig_freq - delta,
                        channels,
                        None,
                    );
                }
            }
        }

        // Nonzero `tile_start` tails with partial final output blocks (mono and stereo).
        for (orig_freq, new_freq, width, len) in [
            (441_usize, 160_usize, 17_usize, 168 * 441 + 1),
            (441, 160, 17, 175 * 441 + 1),
            (13, 17, 29, 168 * 13 + 3),
        ] {
            for channels in [1_usize, 2] {
                check_parity(orig_freq, new_freq, width, len, channels, None);
            }
        }

        // Every orig_freq in 8..=17 at 128, 129, 256, 257 blocks matches convolve_rows/blocks.
        for (orig_freq, new_freq) in [
            (8_usize, 9_usize),
            (9, 8),
            (10, 9),
            (11, 8),
            (12, 11),
            (13, 16),
            (14, 9),
            (15, 16),
            (16, 9),
            (17, 8),
        ] {
            for bc in [128_usize, 129, 256, 257] {
                check_parity(orig_freq, new_freq, orig_freq + 3, bc * orig_freq, 1, None);
            }
        }

        // Exact one-sample interior window border for row `first_block = 64` at 441:160.
        let exact_end = 64 * 441 - 17 + 65 * 441;
        check_parity(441, 160, 17, exact_end, 1, Some(1));
        check_parity(441, 160, 17, exact_end - 1, 1, Some(0));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bandlimited_resample_dispatches_wide_polyphase_only_above_border() {
        use super::{
            greatest_common_divisor, resample_kernel_size, RESAMPLE_TILE_BLOCKS,
            RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ, WIDE_POLYPHASE_MIN_BLOCKS,
            WIDE_POLYPHASE_MIN_NEW_FREQ, WIDE_POLYPHASE_ROW_ENTRIES, WIDE_POLYPHASE_SEQ_ROWS,
        };

        let has_avx2_fma =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        let want_wide = usize::from(has_avx2_fma);
        let expected_seq_rows = |src_rate: usize, dst_rate: usize, len: usize| -> usize {
            let gcd = greatest_common_divisor(src_rate, dst_rate);
            let (orig_freq, new_freq) = (src_rate / gcd, dst_rate / gcd);
            let base_freq = orig_freq.min(new_freq) as f32 * 0.99;
            let width = (6.0 * orig_freq as f32 / base_freq).ceil() as usize;
            let (kernel_len, _) =
                resample_kernel_size(src_rate, dst_rate, orig_freq, new_freq, width).unwrap();
            let blocks = len.div_ceil(orig_freq);
            let strand_len = blocks.min(RESAMPLE_TILE_BLOCKS) + (kernel_len - 1) / orig_freq;
            (0..blocks)
                .step_by(RESAMPLE_TILE_BLOCKS)
                .filter(|&fb| {
                    fb.checked_mul(orig_freq)
                        .and_then(|start| start.checked_sub(width))
                        .and_then(|src_base| {
                            strand_len
                                .checked_mul(orig_freq)
                                .and_then(|n| src_base.checked_add(n))
                        })
                        .is_some_and(|end| end <= len)
                })
                .count()
        };
        let run = |src_rate: usize, dst_rate: usize, len: usize| -> (usize, usize, Vec<f32>) {
            let sig: Vec<f32> = (0..len)
                .map(|i| (((i * 17 + 3) % 61) as f32) / 61.0 - 0.5)
                .collect();
            let before_entries = WIDE_POLYPHASE_ROW_ENTRIES.with(std::cell::Cell::get);
            let before_seq = WIDE_POLYPHASE_SEQ_ROWS.with(std::cell::Cell::get);
            let out = bandlimited_resample(&sig, src_rate, dst_rate).unwrap();
            assert_eq!(
                out.len(),
                super::resampled_len(len, src_rate, dst_rate).unwrap()
            );
            (
                WIDE_POLYPHASE_ROW_ENTRIES.with(std::cell::Cell::get) - before_entries,
                WIDE_POLYPHASE_SEQ_ROWS.with(std::cell::Cell::get) - before_seq,
                out,
            )
        };

        let min_orig = RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ + 1;
        // Below each border (including 8:9 and 16:9): must stay on `convolve_rows` with (0, 0).
        for (src, dst, len, why) in [
            (
                44_100,
                16_000,
                (WIDE_POLYPHASE_MIN_BLOCKS - 1) * 441,
                "blocks below border",
            ),
            (
                RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ * 1_000,
                (WIDE_POLYPHASE_MIN_NEW_FREQ + 1) * 1_000,
                WIDE_POLYPHASE_MIN_BLOCKS * RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ,
                "orig_freq at RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ (16:9)",
            ),
            (8_000, 9_000, 200 * 8, "8:9 stays on convolve_rows"),
            (
                18_000,
                16_000,
                256 * 9,
                "18->16 kHz (9:8) stays on convolve_rows",
            ),
            (
                min_orig * 1_000,
                (WIDE_POLYPHASE_MIN_NEW_FREQ - 1) * 1_000,
                WIDE_POLYPHASE_MIN_BLOCKS * min_orig,
                "new_freq below border (17:7)",
            ),
            (48_000, 16_000, WIDE_POLYPHASE_MIN_BLOCKS * 3, "narrow 3:1"),
        ] {
            let (entries, seq_rows, _) = run(src, dst, len);
            assert_eq!((entries, seq_rows), (0, 0), "{why}");
        }

        // Smallest admitted ratio orig_freq = 17 (17:8) and 44.1->16 kHz: pin exact seq rows.
        let len_17_8_min = WIDE_POLYPHASE_MIN_BLOCKS * min_orig;
        let exp_17_8_min = expected_seq_rows(min_orig * 1_000, 8_000, len_17_8_min);
        let (e_17m, s_17m, _) = run(min_orig * 1_000, 8_000, len_17_8_min);
        assert_eq!((e_17m, s_17m), (want_wide, exp_17_8_min * want_wide));

        let len_17_8_long = 200 * min_orig;
        let exp_17_8_long = expected_seq_rows(min_orig * 1_000, 8_000, len_17_8_long);
        assert!(exp_17_8_long >= 2);
        let (e_17l, s_17l, _) = run(min_orig * 1_000, 8_000, len_17_8_long);
        assert_eq!((e_17l, s_17l), (want_wide, exp_17_8_long * want_wide));

        let len_441_min = WIDE_POLYPHASE_MIN_BLOCKS * 441;
        let exp_441_min = expected_seq_rows(44_100, 16_000, len_441_min);
        assert!(exp_441_min >= 1, "44.1->16k at min blocks has >=1 seq row");
        let (e_441, s_441, out_441) = run(44_100, 16_000, len_441_min);
        assert_eq!((e_441, s_441), (want_wide, exp_441_min * want_wide));

        let len_441_long = 320 * 441;
        let exp_441_long = expected_seq_rows(44_100, 16_000, len_441_long);
        assert!(exp_441_long >= 3);
        let (e_441l, s_441l, _) = run(44_100, 16_000, len_441_long);
        assert_eq!((e_441l, s_441l), (want_wide, exp_441_long * want_wide));

        // Verify dispatched 44.1->16 kHz output matches convolve_blocks bit-for-bit without
        // touching the process-wide SINGLE_KERNELS cache.
        let sig_min: Vec<f32> = (0..len_441_min)
            .map(|i| (((i * 17 + 3) % 61) as f32) / 61.0 - 0.5)
            .collect();
        let (orig_f, new_f) = (441.0_f32, 160.0_f32);
        let base_freq = new_f * 0.99;
        let width = (6.0 * orig_f / base_freq).ceil() as usize;
        let (klen, _) = resample_kernel_size(44_100, 16_000, 441, 160, width).unwrap();
        let scale = base_freq / orig_f;
        let kernel = build_polyphase_kernel((441, 160), width, klen, 0.0_f32, |phase, k| {
            let idx = (k as f32 - width as f32) / orig_f;
            let t = (idx - phase as f32 / new_f) * base_freq;
            if t.abs() < 6.0 {
                let window = (t * super::PI_F32 / 6.0 / 2.0).cos().powi(2);
                let radians = t * super::PI_F32;
                let sinc = if radians == 0.0 {
                    1.0
                } else {
                    radians.sin() / radians
                };
                sinc * window * scale
            } else {
                0.0
            }
        })
        .unwrap();
        let mut ref_out = Vec::new();
        super::convolve_blocks(&mut ref_out, &sig_min, &kernel, 441, width, out_441.len()).unwrap();
        assert!(out_441
            .iter()
            .map(|v| v.to_bits())
            .eq(ref_out.iter().map(|v| v.to_bits())));
    }

    fn exact_resample_scalar_ref(samples: &[f32], src: usize, dst: usize) -> Vec<f32> {
        use super::{
            frexp_exponent, greatest_common_divisor, EXACT_RESAMPLE_COEFFICIENT_BITS,
            EXACT_RESAMPLE_SAMPLE_BITS, PI,
        };

        if samples.is_empty() || src == dst {
            return samples.to_vec();
        }
        let gcd = greatest_common_divisor(src, dst);
        let (orig, new) = (src / gcd, dst / gcd);
        let out_len = ((samples.len() as u128 * new as u128).div_ceil(orig as u128)) as usize;
        let base = orig.min(new) as f64 * 0.99;
        let width = (6.0 * orig as f64 / base).ceil() as usize;
        let klen = 2 * width + orig;
        let exp = frexp_exponent(samples.iter().fold(0.0_f32, |p, &s| p.max(s.abs())));
        let s_scale = 2f64.powi(EXACT_RESAMPLE_SAMPLE_BITS - exp);
        let out_scale =
            2f64.powi(exp - EXACT_RESAMPLE_SAMPLE_BITS - EXACT_RESAMPLE_COEFFICIENT_BITS);
        let c_scale = 2f64.powi(EXACT_RESAMPLE_COEFFICIENT_BITS);
        let mut pad = vec![0_i64; samples.len() + klen];
        for (slot, &s) in pad[width..width + samples.len()].iter_mut().zip(samples) {
            *slot = (f64::from(s) * s_scale).round_ties_even() as i64;
        }
        let taps: Vec<Vec<i64>> = (0..new)
            .map(|phase| {
                (0..klen)
                    .map(|k| {
                        let t = (((k as f64 - width as f64) / orig as f64
                            - phase as f64 / new as f64)
                            * base)
                            .clamp(-6.0, 6.0);
                        let r = t * PI;
                        let sinc = if r == 0.0 { 1.0 } else { r.sin() / r };
                        let win = (t * PI / 6.0 / 2.0).cos().powi(2);
                        (sinc * win * (base / orig as f64) * c_scale).round_ties_even() as i64
                    })
                    .collect()
            })
            .collect();
        (0..out_len)
            .map(|i| {
                let (win, phase) = (&pad[(i / new) * orig..][..klen], i % new);
                let acc: i128 = win
                    .iter()
                    .zip(&taps[phase])
                    .map(|(&s, &c)| i128::from(c) * i128::from(s))
                    .sum();
                ((acc as f64) * out_scale) as f32
            })
            .collect()
    }

    #[test]
    fn compacted_resample_matches_full_block_rows_bit_for_bit() {
        use super::{greatest_common_divisor, PI_F32};

        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let pairs = [
            (1, 16_000),
            (11_025, 16_000),
            (44_100, 16_000),
            (47_952, 24_000),
            (768_000, 16_000),
        ];
        for (src, dst) in pairs {
            let gcd = greatest_common_divisor(src, dst);
            let (orig, new) = (src / gcd, dst / gcd);
            let sig: Vec<f32> = (0..orig + 2)
                .map(|i| (i as f32 * 0.37).sin() * 0.8 + (i as f32 * 1.13).cos() * 0.15)
                .collect();
            let out_len = ((sig.len() as u128 * new as u128).div_ceil(orig as u128)) as usize;

            let base32 = orig.min(new) as f32 * 0.99;
            let w32 = (6.0 * orig as f32 / base32).ceil() as usize;
            let len32 = 2 * w32 + orig;
            let mut pad32 = vec![0.0_f32; sig.len() + len32];
            pad32[w32..w32 + sig.len()].copy_from_slice(&sig);
            let ref32: Vec<f32> = (0..out_len)
                .map(|i| {
                    let (win, p) = (&pad32[(i / new) * orig..][..len32], (i % new) as f32);
                    win.iter().enumerate().fold(0.0_f32, |val, (k, &s)| {
                        let t = ((k as f32 - w32 as f32) / orig as f32 - p / new as f32) * base32;
                        let r = t * PI_F32;
                        let c = if t.abs() < 6.0 {
                            (if r == 0.0 { 1.0 } else { r.sin() / r })
                                * (t * PI_F32 / 6.0 / 2.0).cos().powi(2)
                                * (base32 / orig as f32)
                        } else {
                            0.0
                        };
                        s.mul_add(c, val)
                    })
                })
                .collect();
            assert_eq!(
                bits(&bandlimited_resample(&sig, src, dst).unwrap()),
                bits(&ref32),
                "{src}->{dst}"
            );
            assert_eq!(
                bits(&bandlimited_resample_exact(&sig, src, dst).unwrap()),
                bits(&exact_resample_scalar_ref(&sig, src, dst)),
                "{src}->{dst}"
            );
        }
    }

    #[test]
    fn kernel_cache_promotes_recent_hits_and_evicts_past_either_bound() {
        use std::sync::Arc;

        use super::{
            build_polyphase_kernel, KernelCache, MAX_CACHED_KERNELS, MAX_CACHED_KERNEL_BYTES,
        };

        let cache: KernelCache<i64> = KernelCache::new();
        let build = |o, n, w| {
            build_polyphase_kernel((o, n), w, 2 * w + o, 0_i64, |_, k| i64::from(k < 2 * w))
        };
        let get = |o, n, w| cache.get_or_build((o, n), || build(o, n, w)).unwrap();
        let hit = |o, n| cache.get_or_build((o, n), || panic!("miss")).unwrap();
        let hot = get(3, 1, 7);
        let cold = get(5, 2, 7);
        assert!(Arc::ptr_eq(&hot, &hit(3, 1)));

        for n in 1..MAX_CACHED_KERNELS {
            get(n * 2 + 7, 2, 7);
        }
        assert_eq!(cache.entries().len(), MAX_CACHED_KERNELS);
        assert!(Arc::ptr_eq(&hot, &hit(3, 1)));
        assert!(!Arc::ptr_eq(&cold, &get(5, 2, 7)));

        for n in 1..=4 {
            get(n, 4_000, 24);
        }
        let held: usize = cache.entries().iter().map(|k| k.byte_size()).sum();
        assert!(cache.entries().len() < 4 && held <= MAX_CACHED_KERNEL_BYTES);
        assert!(get(1, 8_000, 40).byte_size() > MAX_CACHED_KERNEL_BYTES);
    }

    /// Inlined `i128_to_f64_exact` matches `x as f64` bit-for-bit across all boundary widths,
    /// ties to even, carry-outs, both signs, and `i128::MIN`/`MAX`.
    #[test]
    fn exact_i128_to_f64_matches_cast_at_every_boundary() {
        let mut cases: Vec<i128> = vec![
            0,
            1,
            -1,
            2,
            -2,
            i128::MIN,
            i128::MIN + 1,
            i128::MAX,
            i128::MAX - 1,
            (1_i128 << 53) - 1,
            1_i128 << 53,
            (1_i128 << 53) + 1,
            i64::MAX as i128,
            i64::MIN as i128,
            (1_i128 << 64) - 1,
            -(u64::MAX as i128),
            1_i128 << 64,
            (1_i128 << 64) + 1,
        ];
        for bits in 53_u32..=127 {
            let shift = bits.saturating_sub(53);
            let half = if shift > 0 { 1_u128 << (shift - 1) } else { 0 };
            for mant in [
                1_u128 << 52,
                (1_u128 << 52) + 1,
                (1_u128 << 53) - 2,
                (1_u128 << 53) - 1,
            ] {
                let base = mant << shift;
                for mag in [
                    base,
                    base.saturating_add(half.saturating_sub(1)),
                    base.saturating_add(half),
                    base.saturating_add(half).saturating_add(1),
                ] {
                    if let Ok(v) = i128::try_from(mag) {
                        cases.push(v);
                        cases.push(-v);
                    }
                }
            }
        }
        let mut s = 0x2026_1217_CAFE_BABE_u128;
        for _ in 0..20_000 {
            s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            let shift = (s as u32) % 128;
            let v = ((s ^ (s >> 31)) >> shift) as i128;
            cases.push(if (s & 1) == 0 { v } else { v.wrapping_neg() });
        }
        for x in cases {
            assert_eq!(
                super::i128_to_f64_exact(x).to_bits(),
                (x as f64).to_bits(),
                "x={x}"
            );
        }
    }

    /// AVX2 `quantize_exact_strip` matches ties-to-even `round_ties_even` across halves, extremes,
    /// and subnormals; `peak_abs_if_finite` rejects NaN and infinities before quantizing.
    #[test]
    fn exact_quantize_strip_matches_round_ties_even_on_edges() {
        let mut src = vec![
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            -1.0,
        ];
        for k in 0..=32_i32 {
            let h = (k as f32 + 0.5) * 0.25;
            src.push(h);
            src.push(-h);
        }
        let scale = 2_f64.powi(2); // maps `h = (k + 0.5) * 0.25` to exact half-integers `k + 0.5`!
        let mut got = vec![0_i64; src.len()];
        super::quantize_exact_strip(&src, scale, &mut got);
        for (&v, &g) in src.iter().zip(&got) {
            let want = (f64::from(v) * scale).round_ties_even() as i64;
            assert_eq!(g, want, "v={v}");
        }
        let extremes = [f32::MAX, f32::MIN, f32::MIN_POSITIVE, -f32::MIN_POSITIVE];
        let e = frexp_exponent(super::peak_abs_if_finite(&extremes).unwrap());
        let sc = 2_f64.powi(super::EXACT_RESAMPLE_SAMPLE_BITS - e);
        let mut eg = [0_i64; 4];
        super::quantize_exact_strip(&extremes, sc, &mut eg);
        for (&v, &g) in extremes.iter().zip(&eg) {
            assert_eq!(g, (f64::from(v) * sc).round_ties_even() as i64);
        }
        assert!(super::peak_abs_if_finite(&[0.5, f32::NAN, 0.2]).is_none());
        assert!(super::peak_abs_if_finite(&[0.5, f32::INFINITY]).is_none());
        assert!(super::peak_abs_if_finite(&[0.5, f32::NEG_INFINITY]).is_none());
    }

    #[test]
    fn exact_quantize_strip_magic_bias_matches_scalar_edges_and_random() {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let quant_avx2_active = || -> bool { std::arch::is_x86_feature_detected!("avx2") };
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let quant_road_counts = || -> (usize, usize) {
            (
                super::EXACT_QUANT_MAGIC_CHUNKS.with(std::cell::Cell::get),
                super::EXACT_QUANT_FALLBACK_CHUNKS.with(std::cell::Cell::get),
            )
        };
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let quant_road_delta = |before: (usize, usize)| -> (usize, usize) {
            let now = quant_road_counts();
            (now.0 - before.0, now.1 - before.1)
        };

        let check_slice = |tag: &str, src: &[f32], scale: f64, expect_magic: bool| {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            let want_delta = if expect_magic {
                (src.len() / 4, 0)
            } else {
                (0, src.len() / 4)
            };
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            let _ = expect_magic;

            let mut plain = vec![0x5A5A_5A5A_5A5A_5A5A_i64; src.len() + 4];
            let mut scalar_plain = vec![0x5A5A_5A5A_5A5A_5A5A_i64; src.len() + 4];
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            let before_plain = quant_road_counts();
            super::quantize_exact_strip(src, scale, &mut plain);
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if quant_avx2_active() {
                assert_eq!(
                    quant_road_delta(before_plain),
                    want_delta,
                    "{tag} plain road mismatch"
                );
            }
            super::quantize_exact_strip_scalar::<false>(src, scale, &mut scalar_plain);
            for (i, &s) in src.iter().enumerate() {
                let want = (f64::from(s) * scale).round_ties_even() as i64;
                assert_eq!(plain[i], want, "{tag} plain[{i}] s={s:?} scale={scale}");
                assert_eq!(plain[i], scalar_plain[i], "{tag} plain!=scalar[{i}]");
            }
            assert!(
                plain[src.len()..]
                    .iter()
                    .all(|&g| g == 0x5A5A_5A5A_5A5A_5A5A),
                "{tag} plain wrote past dst tail"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let mut limbs = vec![0x5A5A_5A5A_5A5A_5A5A_i64; src.len() + 4];
                let mut scalar_limbs = vec![0x5A5A_5A5A_5A5A_5A5A_i64; src.len() + 4];
                #[cfg(not(target_feature = "avx2"))]
                let before_limbs = quant_road_counts();
                super::quantize_exact_strip_limbs(src, scale, &mut limbs);
                #[cfg(not(target_feature = "avx2"))]
                if quant_avx2_active() {
                    assert_eq!(
                        quant_road_delta(before_limbs),
                        want_delta,
                        "{tag} limbs road mismatch"
                    );
                }
                super::quantize_exact_strip_scalar::<true>(src, scale, &mut scalar_limbs);
                for (i, &s) in src.iter().enumerate() {
                    let q = (f64::from(s) * scale).round_ties_even() as i64;
                    let want = super::pack_sample_limbs(q);
                    assert_eq!(limbs[i], want, "{tag} limbs[{i}] s={s:?} scale={scale}");
                    assert_eq!(limbs[i], scalar_limbs[i], "{tag} limbs!=scalar[{i}]");
                }
                assert!(
                    limbs[src.len()..]
                        .iter()
                        .all(|&g| g == 0x5A5A_5A5A_5A5A_5A5A),
                    "{tag} limbs wrote past dst tail"
                );
            }
        };

        // Ties at ±0.5, ±1.5, ±2.5, ±(2^40 - 0.5), ±2^40, -0.0, subnormals, asymmetric lanes, tails 0..=7.
        let tie_vals = [
            0.0_f32,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for len in 0..=7 {
            check_slice(&format!("tail_{len}"), &tie_vals[..len], 1.0, true);
        }
        check_slice("ties_full", &tie_vals, 1.0, true);
        check_slice(
            "f64_subnormal_products",
            &[
                f32::from_bits(1),
                -f32::from_bits(1),
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
            ],
            2_f64.powi(-900),
            true,
        );
        for rot in 0..4 {
            let mut lane_src = [1.0_f32, -1.0, 0.5, -0.5];
            lane_src.rotate_left(rot);
            check_slice(
                &format!("2p40_half_rot{rot}"),
                &lane_src,
                (1_u64 << 40) as f64 - 0.5,
                true,
            );
            check_slice(
                &format!("2p40_exact_rot{rot}"),
                &lane_src,
                (1_u64 << 40) as f64,
                true,
            );
        }

        // Exact fallback boundary: ±(2^51 - 1) and the halfway tie 2^51 - 1.5 take magic;
        // +1 ULP (2^51 - 0.75), 2^51, 2^51 + 1, ±(2^51 + 2), and NaN/Inf take fallback.
        let bound_at = ((1_u64 << 51) - 1) as f64;
        let tie_near_bound = bound_at - 0.5;
        let bound_ulp_above = f64::from_bits(bound_at.to_bits() + 1);
        let bound_int_above = (1_u64 << 51) as f64;
        let bound_misround = (1_u64 << 51) as f64 + 1.0;
        let bound_above = (1_u64 << 51) as f64 + 2.0;
        check_slice("at_magic_limit", &[1.0, -1.0, 0.5, -0.5], bound_at, true);
        check_slice(
            "tie_near_magic_limit",
            &[1.0, -1.0, 0.5, -0.5],
            tie_near_bound,
            true,
        );
        check_slice(
            "ulp_above_magic_limit",
            &[1.0, -1.0, 0.5, -0.5],
            bound_ulp_above,
            false,
        );
        check_slice(
            "int_above_magic_limit",
            &[1.0, -1.0, 0.5, -0.5],
            bound_int_above,
            false,
        );
        check_slice(
            "misround_above_magic_limit",
            &[1.0, -1.0, 0.5, -0.5, 1.0],
            bound_misround,
            false,
        );
        check_slice(
            "above_magic_limit",
            &[1.0, -1.0, 0.5, -0.5, 1.0, -1.0, 0.5],
            bound_above,
            false,
        );
        check_slice(
            "neg_at_magic_limit",
            &[1.0, -1.0, 0.5, -0.5],
            -bound_at,
            true,
        );
        check_slice(
            "neg_above_magic_limit",
            &[1.0, -1.0, 0.5, -0.5, 1.0, -1.0],
            -bound_above,
            false,
        );
        check_slice(
            "nan_and_inf",
            &[
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1.0,
                f32::NAN,
                f32::INFINITY,
                -1.0,
            ],
            1.0,
            false,
        );
        for len in 1..=3 {
            check_slice(
                &format!("above_magic_tail_{len}"),
                &[1.0, -1.0, 0.5][..len],
                bound_above,
                false,
            );
            check_slice(
                &format!("nan_tail_{len}"),
                &[f32::NAN, f32::INFINITY, -1.0][..len],
                1.0,
                false,
            );
        }

        // Negative bounds (-inf, -(2^51 - 1), -1.0) fall back; -0.0 equals 0.0 and takes magic.
        for (tag, src, scale, bound, _expect_delta) in [
            (
                "neg_inf",
                [1.0_f32, -1.0, 0.5, -0.5],
                bound_above,
                f64::NEG_INFINITY,
                (0, 1),
            ),
            (
                "neg_limit",
                [1.0_f32, -1.0, 0.5, -0.5],
                bound_above,
                -bound_at,
                (0, 1),
            ),
            (
                "neg_one",
                [1.0_f32, -1.0, 0.5, -0.5],
                bound_above,
                -1.0,
                (0, 1),
            ),
            ("neg_zero", [0.0_f32, -0.0, 0.0, -0.0], 1.0, -0.0, (1, 0)),
        ] {
            let mut neg_plain = [0x5A5A_5A5A_5A5A_5A5A_i64; 8];
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            let before = quant_road_counts();
            super::quantize_exact_strip_bounded(&src, scale, bound, &mut neg_plain);
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if quant_avx2_active() {
                assert_eq!(
                    quant_road_delta(before),
                    _expect_delta,
                    "{tag} plain road mismatch"
                );
            }
            for (i, &s) in src.iter().enumerate() {
                assert_eq!(
                    neg_plain[i],
                    (f64::from(s) * scale).round_ties_even() as i64,
                    "{tag} plain[{i}]"
                );
            }
            assert!(
                neg_plain[4..].iter().all(|&g| g == 0x5A5A_5A5A_5A5A_5A5A),
                "{tag} plain wrote past dst"
            );
            #[cfg(target_arch = "x86_64")]
            {
                let mut neg_limbs = [0x5A5A_5A5A_5A5A_5A5A_i64; 8];
                #[cfg(not(target_feature = "avx2"))]
                let before_l = quant_road_counts();
                super::quantize_exact_strip_limbs_bounded(&src, scale, bound, &mut neg_limbs);
                #[cfg(not(target_feature = "avx2"))]
                if quant_avx2_active() {
                    assert_eq!(
                        quant_road_delta(before_l),
                        _expect_delta,
                        "{tag} limbs road mismatch"
                    );
                }
                for (i, &s) in src.iter().enumerate() {
                    let q = (f64::from(s) * scale).round_ties_even() as i64;
                    assert_eq!(
                        neg_limbs[i],
                        super::pack_sample_limbs(q),
                        "{tag} limbs[{i}]"
                    );
                }
                assert!(
                    neg_limbs[4..].iter().all(|&g| g == 0x5A5A_5A5A_5A5A_5A5A),
                    "{tag} limbs wrote past dst"
                );
            }
        }

        // Exact resampler (`bandlimited_resample_exact`) must hit the magic road, never fallback.
        {
            let prod_clip: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).sin() * 0.75).collect();
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            let before = quant_road_counts();
            let resampled = bandlimited_resample_exact(&prod_clip, 48_000, 24_000).unwrap();
            assert!(!resampled.is_empty());
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if quant_avx2_active() {
                let (m_delta, fb_delta) = quant_road_delta(before);
                assert!(
                    m_delta > 0 && fb_delta == 0,
                    "production resampler road mismatch: magic={m_delta} fallback={fb_delta}"
                );
            }
        }

        // 2,000,000 in-bound randoms (up to 1.75 * 2^50) + 200,000 straddling (100 in, 100 over).
        let mut rng = 0x736f_6d65_7073_6575_u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };
        let mut buf = [0.0_f32; 1024];
        let mut out_p = [0_i64; 1024];
        #[cfg(target_arch = "x86_64")]
        let mut out_l = [0_i64; 1024];
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let in_before = quant_road_counts();
        for batch in 0..2_000_usize {
            let scale = 2_f64.powi((batch % 51) as i32) * (1.0 + (batch % 7) as f64 * 0.125);
            for slot in &mut buf[..1000] {
                let raw = ((next() >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
                *slot = raw;
            }
            super::quantize_exact_strip(&buf[..1000], scale, &mut out_p[..1000]);
            #[cfg(target_arch = "x86_64")]
            super::quantize_exact_strip_limbs(&buf[..1000], scale, &mut out_l[..1000]);
            for i in 0..1000 {
                let want = (f64::from(buf[i]) * scale).round_ties_even() as i64;
                assert_eq!(out_p[i], want, "rand_in[{batch}][{i}]");
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    out_l[i],
                    super::pack_sample_limbs(want),
                    "rand_in_l[{batch}][{i}]"
                );
            }
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        if quant_avx2_active() {
            assert_eq!(
                quant_road_delta(in_before),
                (1_000_000, 0),
                "in-bound random road mismatch"
            );
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        let straddle_before = quant_road_counts();
        for batch in 0..200_usize {
            let over = batch % 2 == 1;
            let scale = if over {
                bound_above + (batch as f64) * 4.0
            } else {
                bound_at
            };
            for slot in &mut buf[..1000] {
                let raw = ((next() >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
                *slot = raw;
            }
            if over {
                buf[batch % 1000] = if batch % 4 == 1 { 1.0 } else { -1.0 };
            }
            super::quantize_exact_strip(&buf[..1000], scale, &mut out_p[..1000]);
            #[cfg(target_arch = "x86_64")]
            super::quantize_exact_strip_limbs(&buf[..1000], scale, &mut out_l[..1000]);
            for i in 0..1000 {
                let want = (f64::from(buf[i]) * scale).round_ties_even() as i64;
                assert_eq!(out_p[i], want, "rand_straddle[{batch}][{i}]");
                #[cfg(target_arch = "x86_64")]
                assert_eq!(
                    out_l[i],
                    super::pack_sample_limbs(want),
                    "rand_straddle_l[{batch}][{i}]"
                );
            }
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        if quant_avx2_active() {
            assert_eq!(
                quant_road_delta(straddle_before),
                (50_000, 50_000),
                "straddling random road mismatch"
            );
        }
    }

    /// Strip boundaries inside the kernel's reach match whole-clip quantization bit-for-bit,
    /// including short clips under four blocks.
    #[test]
    fn exact_strip_boundaries_equal_whole_clip_quantization() {
        for &(src_rate, dst_rate, n) in &[
            (48_000, 24_000, 2),
            (48_000, 24_000, 6),
            (48_000, 24_000, 600),
            (44_100, 24_000, 1_500),
            (16_000, 24_000, 400),
            (8_000, 24_000, 200),
        ] {
            let input: Vec<f32> = (0..n)
                .map(|i| (((i * 73 + 19) % 1024) as f32 - 512.0) / 512.0)
                .collect();
            let whole = super::bandlimited_resample_exact_with_strip(
                &input,
                src_rate,
                dst_rate,
                n + 10_000,
            )
            .unwrap();
            for strip_target in [1_usize, 4, 16, 150] {
                let striped = super::bandlimited_resample_exact_with_strip(
                    &input,
                    src_rate,
                    dst_rate,
                    strip_target,
                )
                .unwrap();
                let a: Vec<u32> = whole.iter().map(|v| v.to_bits()).collect();
                let b: Vec<u32> = striped.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    a, b,
                    "rate={src_rate}->{dst_rate} n={n} strip={strip_target}"
                );
            }
        }
    }

    /// Pins exact output capacity on `bandlimited_resample_exact` across rate pairs and lengths.
    #[test]
    fn exact_resample_reserves_exact_output_capacity() {
        for (src_rate, dst_rate, len) in [
            (48_000, 24_000, 1_003),
            (44_100, 24_000, 1_000),
            (16_000, 24_000, 777),
            (8_000, 24_000, 513),
        ] {
            let samples: Vec<f32> = (0..len).map(|i| ((i % 29) as f32 - 14.0) / 14.0).collect();
            let out = bandlimited_resample_exact(&samples, src_rate, dst_rate).unwrap();
            assert_eq!(
                out.capacity(),
                out.len(),
                "src={src_rate} dst={dst_rate} len={len}"
            );
        }
    }

    mod exact_limbs_tests {
        use std::sync::{Arc, Barrier};

        use super::super::{
            bandlimited_resample_exact, convolve_exact_strip, exact_limbs_supported,
            pack_exact_kernel_limbs, KernelCache, PhaseSpan, PolyphaseKernel, MAX_CACHED_KERNELS,
            MAX_CACHED_KERNEL_BYTES, MAX_RESAMPLE_KERNEL_LEN,
        };
        #[cfg(target_arch = "x86_64")]
        use super::super::{quantize_exact_strip, quantize_exact_strip_limbs};

        #[cfg(target_arch = "x86_64")]
        fn limb_entries() -> usize {
            super::super::EXACT_LIMBS_ENTRIES.with(std::cell::Cell::get)
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn general_road_counts() -> (usize, usize, usize) {
            (
                super::super::EXACT_LIMBS_GENERAL_4_FAST_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_GENERAL_4_FALLBACK_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_GENERAL_4_EMPTY_ENTRIES.with(std::cell::Cell::get),
            )
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn general_road_delta(
            before: (usize, usize, usize),
            after: (usize, usize, usize),
        ) -> (usize, usize, usize) {
            (after.0 - before.0, after.1 - before.1, after.2 - before.2)
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn road_counts() -> (usize, usize, usize, usize, usize, usize) {
            let (g_fast, g_fallback, g_empty) = general_road_counts();
            (
                super::super::EXACT_LIMBS_STRIDE1_8_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_STRIDE1_4_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_STRIDE2_8_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_STRIDE2_4_ENTRIES.with(std::cell::Cell::get),
                g_fast + g_fallback + g_empty,
                super::super::EXACT_LIMBS_REM_ENTRIES.with(std::cell::Cell::get),
            )
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn road_delta(
            before: (usize, usize, usize, usize, usize, usize),
            after: (usize, usize, usize, usize, usize, usize),
        ) -> (usize, usize, usize, usize, usize, usize) {
            (
                after.0 - before.0,
                after.1 - before.1,
                after.2 - before.2,
                after.3 - before.3,
                after.4 - before.4,
                after.5 - before.5,
            )
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn expected_phase_roads(
            orig_freq: usize,
            blocks: usize,
        ) -> (usize, usize, usize, usize, usize, usize) {
            if !exact_limbs_supported() {
                (0, 0, 0, 0, 0, 0)
            } else if orig_freq == 1 {
                (
                    blocks / 8,
                    (blocks % 8) / 4,
                    0,
                    0,
                    0,
                    usize::from(!blocks.is_multiple_of(4)),
                )
            } else if orig_freq == 2 {
                (
                    0,
                    0,
                    blocks / 8,
                    (blocks % 8) / 4,
                    0,
                    usize::from(!blocks.is_multiple_of(4)),
                )
            } else {
                (
                    0,
                    0,
                    0,
                    0,
                    blocks / 4,
                    usize::from(!blocks.is_multiple_of(4)),
                )
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn fast_f64_entries() -> usize {
            super::super::EXACT_LIMBS_FAST_F64_ENTRIES.with(std::cell::Cell::get)
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn cold_f64_entries() -> usize {
            super::super::EXACT_LIMBS_COLD_F64_ENTRIES.with(std::cell::Cell::get)
        }

        #[test]
        fn exact_limbs_extreme_magnitudes_and_4096_taps_match_scalar_i128() {
            let max_q = (1_i64 << 40) - (1_i64 << 16);
            let max_s = 1_i64 << 40;
            let c_hi = (1_i64 << 62) - 1;
            let c_lo = -(1_i64 << 62) + (1_i64 << 31);
            let c_alt = (1_i64 << 62) - (1_i64 << 31);
            let patterns: [(&str, i64, i64, bool); 6] = [
                ("max_pos_pos", c_hi, max_s, false),
                ("max_neg_pos", c_lo, max_s, false),
                ("max_neg_neg", c_lo, -max_s, false),
                ("max_pos_quant", c_hi, max_q, false),
                ("alternating_c62", c_alt, max_s, true),
                ("limb_edges", (1_i64 << 31) - 1, (1_i64 << 20) - 1, true),
            ];
            #[cfg(target_arch = "x86_64")]
            let before = limb_entries();
            let output_scale = 2f64.powi(-102);

            for len in [
                0_usize,
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                9,
                15,
                16,
                17,
                4095,
                MAX_RESAMPLE_KERNEL_LEN,
            ] {
                for orig_freq in [1_usize, 2, 3] {
                    if len > 17 && orig_freq > 1 {
                        continue;
                    }
                    for blocks in [1_usize, 2, 3, 4, 5, 7, 8, 9, 13] {
                        if len > 17 && blocks > 4 {
                            continue;
                        }
                        for (name, c_val, s_val, alt) in patterns {
                            let taps: Vec<i64> = (0..len)
                                .map(|i| if alt && (i & 1) == 1 { -c_val } else { c_val })
                                .collect();
                            let span = PhaseSpan::unpadded(0, 0, len as u16);
                            let poly = |t: Vec<i64>| PolyphaseKernel {
                                key: (orig_freq, 1),
                                kernel_len: len.max(1),
                                taps: t,
                                phases: vec![span],
                                limbs: false,
                            };
                            let k_scalar =
                                pack_exact_kernel_limbs(poly(taps.clone()), false).unwrap();
                            let k_limbs = pack_exact_kernel_limbs(
                                poly(taps.clone()),
                                exact_limbs_supported(),
                            )
                            .unwrap();
                            assert_eq!(
                                k_limbs.limbs,
                                exact_limbs_supported(),
                                "{name} of={orig_freq} len={len} blocks={blocks}"
                            );

                            let pad = if k_limbs.limbs { 3 } else { 0 };
                            let q_len = (blocks - 1) * orig_freq + len.max(1);
                            let mut raw_q: Vec<i64> = (0..q_len)
                                .map(|i| if alt && (i & 1) == 1 { -s_val } else { s_val })
                                .collect();
                            #[cfg(target_arch = "x86_64")]
                            let mut packed_q: Vec<i64> = if k_limbs.limbs {
                                raw_q
                                    .iter()
                                    .map(|&v| super::super::pack_sample_limbs(v))
                                    .collect()
                            } else {
                                raw_q.clone()
                            };
                            #[cfg(not(target_arch = "x86_64"))]
                            let mut packed_q = raw_q.clone();
                            raw_q.resize(q_len + pad, 0);
                            packed_q.resize(q_len + pad, 0);

                            let mut out_scalar = vec![0.0_f32; blocks];
                            let mut out_limbs = vec![0.0_f32; blocks];
                            convolve_exact_strip(
                                &raw_q,
                                &k_scalar,
                                orig_freq,
                                1,
                                blocks,
                                output_scale,
                                &mut out_scalar,
                            );
                            #[cfg(target_arch = "x86_64")]
                            let prev = limb_entries();
                            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                            let prev_roads = road_counts();
                            convolve_exact_strip(
                                &packed_q,
                                &k_limbs,
                                orig_freq,
                                1,
                                blocks,
                                output_scale,
                                &mut out_limbs,
                            );
                            #[cfg(target_arch = "x86_64")]
                            if exact_limbs_supported() {
                                assert!(
                                    limb_entries() > prev,
                                    "{name} of={orig_freq} len={len} blocks={blocks}"
                                );
                            }
                            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                            let after_roads = road_counts();
                            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                            assert_eq!(
                                road_delta(prev_roads, after_roads),
                                expected_phase_roads(orig_freq, blocks),
                                "road delta {name} of={orig_freq} len={len} blocks={blocks}"
                            );
                            let bits =
                                |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert_eq!(
                                bits(&out_limbs),
                                bits(&out_scalar),
                                "{name} of={orig_freq} len={len} blocks={blocks}"
                            );
                            #[cfg(target_arch = "x86_64")]
                            {
                                let k_port = pack_exact_kernel_limbs(poly(taps), true).unwrap();
                                assert!(
                                    k_port.limbs,
                                    "{name} of={orig_freq} len={len} blocks={blocks}"
                                );
                                let mut port_q: Vec<i64> = raw_q[..q_len]
                                    .iter()
                                    .map(|&v| super::super::pack_sample_limbs(v))
                                    .collect();
                                port_q.resize(q_len + 3, 0);
                                let mut out_port = vec![0.0_f32; blocks];
                                super::super::convolve_exact_strip_limbs_portable(
                                    &port_q,
                                    &k_port,
                                    orig_freq,
                                    1,
                                    blocks,
                                    output_scale,
                                    &mut out_port,
                                );
                                assert_eq!(
                                    bits(&out_port),
                                    bits(&out_scalar),
                                    "portable {name} of={orig_freq} len={len} blocks={blocks}"
                                );
                                #[cfg(not(target_feature = "avx2"))]
                                assert_eq!(
                                    road_counts(),
                                    after_roads,
                                    "portable moved road counter {name} of={orig_freq} len={len} blocks={blocks}"
                                );
                            }
                        }
                    }
                }
            }
            // Focused 4,095 & 4,096-tap bound checks across stride-1, stride-2, and general-stride loops.
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for len in [4095_usize, MAX_RESAMPLE_KERNEL_LEN] {
                for (orig_freq, blocks, wo) in
                    [(1_usize, 8_usize, 0_u16), (2, 12, 0), (2, 12, 1), (3, 4, 0)]
                {
                    for (name, c_val, s_val) in [
                        ("max_pos_pos", c_hi, max_s),
                        ("max_neg_pos", c_lo, max_s),
                        ("max_neg_neg", c_lo, -max_s),
                    ] {
                        let span = PhaseSpan::unpadded(0, wo, len as u16);
                        let kernel_len = usize::from(wo) + len;
                        let mk = |u| {
                            pack_exact_kernel_limbs(
                                PolyphaseKernel {
                                    key: (orig_freq, 1),
                                    kernel_len,
                                    taps: vec![c_val; len],
                                    phases: vec![span],
                                    limbs: false,
                                },
                                u,
                            )
                            .unwrap()
                        };
                        let k_scalar = mk(false);
                        let k_limbs = mk(exact_limbs_supported());
                        assert_eq!(
                            k_limbs.limbs,
                            exact_limbs_supported(),
                            "bound {name} of={orig_freq} wo={wo} len={len} blocks={blocks}"
                        );
                        let q_len = (blocks - 1) * orig_freq + kernel_len;
                        let mut raw_q = vec![s_val; q_len];
                        #[cfg(target_arch = "x86_64")]
                        let mut packed_q: Vec<i64> = if k_limbs.limbs {
                            raw_q
                                .iter()
                                .map(|&v| super::super::pack_sample_limbs(v))
                                .collect()
                        } else {
                            raw_q.clone()
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let mut packed_q = raw_q.clone();
                        raw_q.resize(q_len + 3, 0);
                        packed_q.resize(q_len + 3, 0);
                        let (mut out_s, mut out_l) = (vec![0.0_f32; blocks], vec![0.0_f32; blocks]);
                        convolve_exact_strip(
                            &raw_q,
                            &k_scalar,
                            orig_freq,
                            1,
                            blocks,
                            output_scale,
                            &mut out_s,
                        );
                        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                        let prev_r = road_counts();
                        convolve_exact_strip(
                            &packed_q,
                            &k_limbs,
                            orig_freq,
                            1,
                            blocks,
                            output_scale,
                            &mut out_l,
                        );
                        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                        assert_eq!(
                            road_delta(prev_r, road_counts()),
                            expected_phase_roads(orig_freq, blocks),
                            "bound road {name} of={orig_freq} len={len} blocks={blocks}"
                        );
                        assert_eq!(
                            bits(&out_l),
                            bits(&out_s),
                            "bound {name} of={orig_freq} len={len} blocks={blocks}"
                        );
                    }
                }
            }
            // Single maximal tap at edge indices (0, 1, 3, 4, 4095) into 4,096-tap kernel (8 outputs).
            for hit in [0_usize, 1, 3, 4, MAX_RESAMPLE_KERNEL_LEN - 1] {
                let mut taps = vec![0_i64; MAX_RESAMPLE_KERNEL_LEN];
                taps[hit] = c_lo;
                let span = PhaseSpan::unpadded(0, 0, MAX_RESAMPLE_KERNEL_LEN as u16);
                let mk = |u| {
                    pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (1, 1),
                            kernel_len: MAX_RESAMPLE_KERNEL_LEN,
                            taps: taps.clone(),
                            phases: vec![span],
                            limbs: false,
                        },
                        u,
                    )
                    .unwrap()
                };
                let blocks = 8_usize;
                let raw_q = vec![-max_s; MAX_RESAMPLE_KERNEL_LEN + blocks + 3];
                #[cfg(target_arch = "x86_64")]
                let packed_q: Vec<i64> = if exact_limbs_supported() {
                    raw_q
                        .iter()
                        .map(|&v| super::super::pack_sample_limbs(v))
                        .collect()
                } else {
                    raw_q.clone()
                };
                #[cfg(not(target_arch = "x86_64"))]
                let packed_q = raw_q.clone();
                let (mut a, mut b) = (vec![0.0_f32; blocks], vec![0.0_f32; blocks]);
                convolve_exact_strip(&raw_q, &mk(false), 1, 1, blocks, output_scale, &mut a);
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                let prev_r = road_counts();
                convolve_exact_strip(
                    &packed_q,
                    &mk(exact_limbs_supported()),
                    1,
                    1,
                    blocks,
                    output_scale,
                    &mut b,
                );
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                assert_eq!(
                    road_delta(prev_r, road_counts()),
                    expected_phase_roads(1, blocks),
                    "single tap road hit={hit}"
                );
                assert_eq!(bits(&a), bits(&b), "single tap hit={hit}");
            }
            // Out-of-range taps and tap_len > 4,096 stay unpacked (no limb road entered) and match scalar.
            let bad_taps: &[i64] = &[
                -(1_i64 << 62) + (1_i64 << 31) - 1,
                -(1_i64 << 62),
                1_i64 << 62,
                i64::MIN,
                i64::MAX,
            ];
            let oob_blocks = 8_usize;
            let oob_q = vec![max_s; oob_blocks + 8];
            for &bad in bad_taps {
                let mk_oob = |use_limbs| {
                    pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (1, 1),
                            kernel_len: 4,
                            taps: vec![bad, 0, 0, 0],
                            phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                            limbs: false,
                        },
                        use_limbs,
                    )
                    .unwrap()
                };
                let oob = mk_oob(true);
                let ref_k = mk_oob(false);
                assert!(!oob.limbs, "oob tap={bad}");
                let (mut got, mut want) = (vec![0.0_f32; oob_blocks], vec![0.0_f32; oob_blocks]);
                #[cfg(target_arch = "x86_64")]
                let prev_l = limb_entries();
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                let prev_r = road_counts();
                convolve_exact_strip(&oob_q, &oob, 1, 1, oob_blocks, output_scale, &mut got);
                #[cfg(target_arch = "x86_64")]
                assert_eq!(limb_entries(), prev_l, "oob tap={bad} entered limbs");
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                assert_eq!(road_counts(), prev_r, "oob tap={bad} entered 4-lane");
                convolve_exact_strip(&oob_q, &ref_k, 1, 1, oob_blocks, output_scale, &mut want);
                assert_eq!(bits(&got), bits(&want), "oob tap={bad}");
            }
            let over_len = 4_097_usize;
            let mk_over = |use_limbs| {
                pack_exact_kernel_limbs(
                    PolyphaseKernel {
                        key: (1, 1),
                        kernel_len: over_len,
                        taps: vec![c_hi; over_len],
                        phases: vec![PhaseSpan::unpadded(0, 0, over_len as u16)],
                        limbs: false,
                    },
                    use_limbs,
                )
                .unwrap()
            };
            let over_k = mk_over(true);
            let over_ref = mk_over(false);
            assert!(!over_k.limbs, "tap_len={over_len} must stay unpacked");
            let over_q = vec![max_s; over_len + oob_blocks + 3];
            let (mut got_over, mut want_over) =
                (vec![0.0_f32; oob_blocks], vec![0.0_f32; oob_blocks]);
            #[cfg(target_arch = "x86_64")]
            let prev_l = limb_entries();
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            let prev_r = road_counts();
            convolve_exact_strip(
                &over_q,
                &over_k,
                1,
                1,
                oob_blocks,
                output_scale,
                &mut got_over,
            );
            #[cfg(target_arch = "x86_64")]
            assert_eq!(limb_entries(), prev_l, "over_len entered limbs");
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            assert_eq!(road_counts(), prev_r, "over_len entered 4-lane");
            convolve_exact_strip(
                &over_q,
                &over_ref,
                1,
                1,
                oob_blocks,
                output_scale,
                &mut want_over,
            );
            assert_eq!(bits(&got_over), bits(&want_over), "over_len={over_len}");
            #[cfg(target_arch = "x86_64")]
            if exact_limbs_supported() {
                assert!(
                    limb_entries() > before,
                    "AVX2 limb path was not entered on an AVX2 host"
                );
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        fn eval_quad(
            p00: [i64; 4],
            p01: [i64; 4],
            p10: [i64; 4],
            p11: [i64; 4],
            sc: f64,
        ) -> ([u64; 4], [i64; 4], [f64; 4], [f32; 4]) {
            multiversion::target::match_target! {
                "x86_64+avx2" => {
                    let acc = [
                        bytemuck::must_cast(p00),
                        bytemuck::must_cast(p01),
                        bytemuck::must_cast(p10),
                        bytemuck::must_cast(p11),
                    ];
                    let (lo_v, hi_v) = super::super::recombine_limbs_4_vec_avx2(acc);
                    let f64s: [f64; 4] = bytemuck::must_cast(
                        super::super::limbs_to_f64x4_avx2(acc[0], acc[1], acc[2], acc[3]),
                    );
                    let f32s =
                        super::super::limbs_to_f32x4_avx2(acc[0], acc[1], acc[2], acc[3], sc);
                    (bytemuck::must_cast(lo_v), bytemuck::must_cast(hi_v), f64s, f32s)
                },
                _ => {
                    let _ = (p00, p01, p10, p11, sc);
                    panic!("AVX2 checked by caller")
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn assert_quad_matches_scalar(
            tag: &str,
            idx: isize,
            [p00, p01, p10, p11]: [[i64; 4]; 4],
            sc: f64,
        ) {
            let (lo, hi, got_f64, got_f32) = eval_quad(p00, p01, p10, p11, sc);
            for lane in 0..4 {
                let want = i128::from(p00[lane])
                    + (i128::from(p01[lane]) << super::super::EXACT_SAMPLE_BITS)
                    + (i128::from(p10[lane]) << super::super::EXACT_TAP_BITS)
                    + (i128::from(p11[lane])
                        << (super::super::EXACT_TAP_BITS + super::super::EXACT_SAMPLE_BITS));
                let got = (i128::from(hi[lane]) << 64) | i128::from(lo[lane]);
                let limbs = (p00[lane], p01[lane], p10[lane], p11[lane]);
                assert_eq!(got, want, "{tag}[{idx}] lane={lane} limbs={limbs:?} i128");
                let want_f64 = want as f64;
                assert_eq!(
                    got_f64[lane].to_bits(),
                    want_f64.to_bits(),
                    "{tag}[{idx}] lane={lane} limbs={limbs:?} f64 x={want:#x}"
                );
                let want_f32 = (want_f64 * sc) as f32;
                assert_eq!(
                    got_f32[lane].to_bits(),
                    want_f32.to_bits(),
                    "{tag}[{idx}] lane={lane} limbs={limbs:?} f32 x={want:#x}"
                );
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_vector_recombine_and_f64_sticky_match_scalar_edges() {
            if !exact_limbs_supported() {
                return;
            }
            let max_lane = (1_i64 << 63).wrapping_sub(1_i64 << 32);
            let mut quads: Vec<([[i64; 4]; 4], f64)> = Vec::new();
            let edges = [
                0_i64,
                1,
                -1,
                0x7fff_ffff,
                -0x7fff_ffff,
                0x000f_ffff,
                -0x000f_ffff,
                0x1fff,
                -0x1fff,
                max_lane,
                -max_lane,
            ];
            for (idx, &a) in edges.iter().enumerate() {
                let b = edges[(idx * 3 + 1) % edges.len()];
                let c = edges[(idx * 5 + 2) % edges.len()];
                let d = edges[(idx * 7 + 3) % edges.len()];
                quads.push((
                    [[a, -a, b, -b], [b, c, -c, d], [c, -d, d, a], [d, a, -b, c]],
                    2f64.powi(-102),
                ));
            }
            for hi in -6_i64..=6 {
                let p11 = hi << 13;
                for lo_low in [
                    0_i64, 1, 0x7ff, 0x800, 0xfff, 0x1000, 0x1001, 0x1fff, 0x2000,
                ] {
                    let t0 = lo_low;
                    let t1 = (1_i64 << 13) + lo_low;
                    let t2 = -(1_i64 << 13) + lo_low;
                    let t3 = (1_i64 << 52) + (1_i64 << 13) + lo_low;
                    quads.push(([[t0, t1, t2, t3], [0; 4], [0; 4], [p11; 4]], 2f64.powi(-66)));
                }
            }
            for exp in 66_u32..=104 {
                let base = 1_i128 << exp;
                let half = 1_i128 << (exp - 53);
                let ulp = 1_i128 << (exp - 52);
                let sc = 2f64.powi(-(exp as i32));
                for sign in [1_i128, -1] {
                    for xs in [
                        [
                            sign * (base + half - 1),
                            sign * (base + half),
                            sign * (base + half + 1),
                            sign * (base + ulp + half - 1),
                        ],
                        [
                            sign * (base + ulp + half),
                            sign * (base + ulp + half + 1),
                            sign * ((base << 1) - half),
                            sign * ((base << 1) - half + 1),
                        ],
                    ] {
                        let mut p00 = [0_i64; 4];
                        let mut p11 = [0_i64; 4];
                        for i in 0..4 {
                            p00[i] = (xs[i] & ((1_i128 << 51) - 1)) as i64;
                            p11[i] = (xs[i] >> 51) as i64;
                        }
                        quads.push(([p00, [0; 4], [0; 4], p11], sc));
                    }
                }
            }

            for (idx, (limbs, sc)) in quads.into_iter().enumerate() {
                assert_quad_matches_scalar("sticky_edges", idx as isize, limbs, sc);
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_two_stage_recombine_matches_scalar_edges_and_two_million_random() {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            assert!(
                exact_limbs_supported(),
                "AVX2 host must enable exact_limbs_supported"
            );
            let fast_before = fast_f64_entries();
            let cold_before = cold_f64_entries();

            let max_4096 = 4096_i64 * ((1_i64 << 31) - 1) * (1_i64 << 20);
            let vals = [
                0_i64,
                1,
                -1,
                0xffff_ffff,
                -0xffff_ffff,
                1_i64 << 32,
                -(1_i64 << 32),
                max_4096 - 1,
                max_4096,
                -(max_4096 - 1),
                -max_4096,
                i64::MAX - 1,
                i64::MAX,
                i64::MIN + 1,
                i64::MIN,
            ];
            for (i, &v0) in vals.iter().enumerate() {
                let v1 = vals[(i + 3) % vals.len()];
                let v2 = vals[(i + 7) % vals.len()];
                let v3 = vals[(i + 11) % vals.len()];
                assert_quad_matches_scalar(
                    "edge_asymmetric",
                    i as isize,
                    [
                        [v0, v1, v2, v3],
                        [v1, v2, v3, v0],
                        [v2, v3, v0, v1],
                        [v3, v0, v1, v2],
                    ],
                    2f64.powi(-102),
                );
            }
            assert_quad_matches_scalar(
                "zero_borrow_and_min",
                0,
                [
                    [0, (1_i64 << 20) - 1, i64::MIN + (1_i64 << 20) - 1, i64::MIN],
                    [0, -1, -1, i64::MIN],
                    [0, 0, 0, i64::MIN],
                    [0, 0, 0, i64::MIN],
                ],
                2f64.powi(-102),
            );
            // Lane 3 hits max lo32 (0x2_7fef_ffff, carry 2) and max hi32 (0x3_fff7_ffff, carry 3) at once.
            assert_quad_matches_scalar(
                "carry_and_borrow",
                0,
                [
                    [0xffff_ffff, -1, i64::MIN, 0x7fff_ffff_ffff_ffff],
                    [0x0fff, 0x0fff_ffff_ffff, -1, 0x0fff_ffff_ffff],
                    [1, -1, 1, -1],
                    [0, 1, 1, 0x1fff],
                ],
                2f64.powi(-102),
            );
            for hi_step in -10_i64..=10 {
                let p11 = hi_step << 13;
                assert_quad_matches_scalar(
                    "hi_fast_cold_sweep",
                    hi_step as isize,
                    [
                        [-1, 0, 1, (1_i64 << 62)],
                        [0, -1, 1, 0x1000],
                        [1, 0, -1, 1],
                        [p11, p11 + 1, p11 - 1, p11 + (1 << 13)],
                    ],
                    2f64.powi(-66),
                );
            }

            let mut rng = 0xd1b5_4a32_d192_ed03_u64;
            let mut next_u64 = || -> u64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
            };
            let sc = 2f64.powi(-102);
            for batch in 0..500_000_usize {
                let (mut p00, mut p01, mut p10, mut p11) =
                    ([0_i64; 4], [0_i64; 4], [0_i64; 4], [0_i64; 4]);
                for lane in 0..4 {
                    if batch % 8 == 0 {
                        p00[lane] = next_u64() as i64;
                        p01[lane] = (next_u64() as i64) >> 40;
                        p10[lane] = (next_u64() as i64) >> 50;
                        p11[lane] = (next_u64() % (13 << 13)) as i64 - (6 << 13);
                    } else {
                        p00[lane] = next_u64() as i64;
                        p01[lane] = next_u64() as i64;
                        p10[lane] = next_u64() as i64;
                        p11[lane] = next_u64() as i64;
                    }
                }
                assert_quad_matches_scalar("random_2m", batch as isize, [p00, p01, p10, p11], sc);
            }
            assert!(
                fast_f64_entries() > fast_before,
                "fast AVX2 f64 road must advance across the test"
            );
            assert!(
                cold_f64_entries() > cold_before,
                "cold i128 f64 road must advance across the test"
            );
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_fast_cold_f64_threshold_pins_both_roads_at_2p66() {
            if !exact_limbs_supported() {
                return;
            }
            // Exact c*s factorizations hit hi in {-9,-8,-5,-4,2,3,4,7,8} across stride-1, stride-2, and general-stride roads.
            let cases: [(&str, i64, i64, bool); 10] = [
                ("pos_2p65", 1_i64 << 33, 1_i64 << 32, false),
                (
                    "pos_2p66_minus_1",
                    (1_i64 << 33) + 1,
                    (1_i64 << 33) - 1,
                    false,
                ),
                ("pos_2p66", 1_i64 << 33, 1_i64 << 33, true),
                (
                    "pos_2p66_in_band",
                    (1_i64 << 33) + 1,
                    (1_i64 << 33) + 7,
                    true,
                ),
                ("pos_2p67_minus_1", 761_838_257_287, 193_707_721, true),
                ("pos_2p67", 1_i64 << 34, 1_i64 << 33, true),
                ("neg_2p66", -(1_i64 << 33), 1_i64 << 33, false),
                (
                    "neg_2p66_minus_1",
                    -((1_i64 << 44) - (1_i64 << 22) + 1),
                    (1_i64 << 22) + 1,
                    true,
                ),
                ("neg_2p67", -(1_i64 << 34), 1_i64 << 33, true),
                (
                    "neg_2p67_minus_1",
                    -(3 * 6_713_103_182_899),
                    7_327_657,
                    true,
                ),
            ];
            let output_scale = 2f64.powi(-66);
            for orig_freq in [1_usize, 2, 3] {
                for blocks in [4_usize, 8] {
                    let quads = blocks / 4;
                    let q_len = (blocks - 1) * orig_freq + 4;
                    for (name, c_val, s_val, expect_fast) in cases {
                        let mk = || PolyphaseKernel {
                            key: (orig_freq, 1),
                            kernel_len: 4,
                            taps: vec![c_val, 0, 0, 0],
                            phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                            limbs: false,
                        };
                        let k_scalar = pack_exact_kernel_limbs(mk(), false).unwrap();
                        let k_limbs = pack_exact_kernel_limbs(mk(), true).unwrap();
                        assert!(k_limbs.limbs, "{name} stride={orig_freq} blocks={blocks}");
                        let raw_q = vec![s_val; q_len + 3];
                        let packed_q: Vec<i64> = raw_q
                            .iter()
                            .map(|&v| super::super::pack_sample_limbs(v))
                            .collect();
                        let mut out_scalar = vec![0.0_f32; blocks];
                        let mut out_limbs = vec![0.0_f32; blocks];
                        convolve_exact_strip(
                            &raw_q,
                            &k_scalar,
                            orig_freq,
                            1,
                            blocks,
                            output_scale,
                            &mut out_scalar,
                        );
                        let (br, bf, bc) = (road_counts(), fast_f64_entries(), cold_f64_entries());
                        convolve_exact_strip(
                            &packed_q,
                            &k_limbs,
                            orig_freq,
                            1,
                            blocks,
                            output_scale,
                            &mut out_limbs,
                        );
                        assert_eq!(
                            road_delta(br, road_counts()),
                            expected_phase_roads(orig_freq, blocks),
                            "{name} stride={orig_freq} blocks={blocks}"
                        );
                        if expect_fast {
                            assert_eq!(
                                fast_f64_entries() - bf,
                                quads,
                                "{name} stride={orig_freq} blocks={blocks} fast"
                            );
                            assert_eq!(
                                cold_f64_entries() - bc,
                                0,
                                "{name} stride={orig_freq} blocks={blocks} cold"
                            );
                        } else {
                            assert_eq!(
                                fast_f64_entries() - bf,
                                0,
                                "{name} stride={orig_freq} blocks={blocks} fast"
                            );
                            assert_eq!(
                                cold_f64_entries() - bc,
                                quads,
                                "{name} stride={orig_freq} blocks={blocks} cold"
                            );
                        }
                        for i in 0..blocks {
                            assert_eq!(
                                out_limbs[i].to_bits(),
                                out_scalar[i].to_bits(),
                                "{name} stride={orig_freq} blocks={blocks} out[{i}]"
                            );
                        }
                        let mixed_cold_s = match name {
                            "pos_2p66" => Some((1_i64 << 33) - 1),
                            "neg_2p66_minus_1" => Some(1_i64 << 22),
                            _ => None,
                        };
                        if let Some(cold_s) = mixed_cold_s {
                            for cold_lane in 0..blocks {
                                let mut mix_raw = raw_q.clone();
                                let mut mix_packed = packed_q.clone();
                                mix_raw[cold_lane * orig_freq] = cold_s;
                                mix_packed[cold_lane * orig_freq] =
                                    super::super::pack_sample_limbs(cold_s);
                                convolve_exact_strip(
                                    &mix_raw,
                                    &k_scalar,
                                    orig_freq,
                                    1,
                                    blocks,
                                    output_scale,
                                    &mut out_scalar,
                                );
                                let (bf2, bc2) = (fast_f64_entries(), cold_f64_entries());
                                convolve_exact_strip(
                                    &mix_packed,
                                    &k_limbs,
                                    orig_freq,
                                    1,
                                    blocks,
                                    output_scale,
                                    &mut out_limbs,
                                );
                                assert_eq!(
                                    fast_f64_entries() - bf2,
                                    quads - 1,
                                    "{name} mixed lane={cold_lane} stride={orig_freq} blocks={blocks} fast"
                                );
                                assert_eq!(
                                    cold_f64_entries() - bc2,
                                    1,
                                    "{name} mixed lane={cold_lane} stride={orig_freq} blocks={blocks} cold"
                                );
                                for i in 0..blocks {
                                    assert_eq!(
                                        out_limbs[i].to_bits(),
                                        out_scalar[i].to_bits(),
                                        "{name} mixed lane={cold_lane} stride={orig_freq} blocks={blocks} out[{i}]"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_remainder_tails_keep_fast_f64_road_and_match_scalar() {
            if !exact_limbs_supported() {
                return;
            }
            let output_scale = (1.0_f64 / 2.0_f64.powi(62)) * (1.0_f64 / 2.0_f64.powi(40));
            let c_pos = 1_i64 << 33;
            let loud_lanes = [1_i64 << 34, -(1_i64 << 35), 3_i64 << 33];
            let quiet_s = 1_i64 << 22;
            let mk = || PolyphaseKernel {
                key: (1, 1),
                kernel_len: 4,
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                taps: vec![c_pos, 0, 0, 0],
                limbs: false,
            };
            let k_scalar = pack_exact_kernel_limbs(mk(), false).unwrap();
            let k_limbs = pack_exact_kernel_limbs(mk(), true).unwrap();
            for orig_freq in [1_usize, 3] {
                for prefix in [0_usize, if orig_freq == 1 { 8 } else { 4 }] {
                    for sign in [1_i64, -1] {
                        for rem in 1..=3_usize {
                            let blocks = prefix + rem;
                            let q_len = (blocks - 1) * orig_freq + 8;
                            let mut raw_q = vec![0_i64; q_len];
                            let mut packed_q = vec![0_i64; q_len];
                            for blk in 0..prefix {
                                raw_q[blk * orig_freq] = quiet_s;
                                packed_q[blk * orig_freq] =
                                    super::super::pack_sample_limbs(quiet_s);
                            }
                            for lane in 0..rem {
                                let v = sign * loud_lanes[lane];
                                raw_q[(prefix + lane) * orig_freq] = v;
                                packed_q[(prefix + lane) * orig_freq] =
                                    super::super::pack_sample_limbs(v);
                            }
                            let mut out_scalar = vec![0.0_f32; blocks];
                            let mut out_limbs = vec![f32::NAN; blocks];
                            convolve_exact_strip(
                                &raw_q,
                                &k_scalar,
                                orig_freq,
                                1,
                                blocks,
                                output_scale,
                                &mut out_scalar,
                            );
                            let (br, bf, bc) =
                                (road_counts(), fast_f64_entries(), cold_f64_entries());
                            convolve_exact_strip(
                                &packed_q,
                                &k_limbs,
                                orig_freq,
                                1,
                                blocks,
                                output_scale,
                                &mut out_limbs,
                            );
                            assert_eq!(
                                road_delta(br, road_counts()),
                                expected_phase_roads(orig_freq, blocks),
                                "loud rem={rem} prefix={prefix} sign={sign} stride={orig_freq} road"
                            );
                            assert_eq!(
                                fast_f64_entries() - bf,
                                1,
                                "loud rem={rem} prefix={prefix} sign={sign} stride={orig_freq} fast"
                            );
                            assert_eq!(
                                cold_f64_entries() - bc,
                                prefix / 4,
                                "loud rem={rem} prefix={prefix} sign={sign} stride={orig_freq} cold"
                            );
                            for i in 0..blocks {
                                assert_eq!(
                                    out_limbs[i].to_bits(),
                                    out_scalar[i].to_bits(),
                                    "loud rem={rem} prefix={prefix} sign={sign} stride={orig_freq} out[{i}]"
                                );
                            }
                            for cold_lane in 0..rem {
                                let (mut mix_raw, mut mix_packed) =
                                    (raw_q.clone(), packed_q.clone());
                                mix_raw[(prefix + cold_lane) * orig_freq] = quiet_s;
                                mix_packed[(prefix + cold_lane) * orig_freq] =
                                    super::super::pack_sample_limbs(quiet_s);
                                convolve_exact_strip(
                                    &mix_raw,
                                    &k_scalar,
                                    orig_freq,
                                    1,
                                    blocks,
                                    output_scale,
                                    &mut out_scalar,
                                );
                                out_limbs.fill(f32::NAN);
                                let (br2, bf2, bc2) =
                                    (road_counts(), fast_f64_entries(), cold_f64_entries());
                                convolve_exact_strip(
                                    &mix_packed,
                                    &k_limbs,
                                    orig_freq,
                                    1,
                                    blocks,
                                    output_scale,
                                    &mut out_limbs,
                                );
                                assert_eq!(
                                    road_delta(br2, road_counts()),
                                    expected_phase_roads(orig_freq, blocks),
                                    "cold rem={rem} prefix={prefix} sign={sign} lane={cold_lane} stride={orig_freq} road"
                                );
                                assert_eq!(
                                    fast_f64_entries() - bf2,
                                    0,
                                    "cold rem={rem} prefix={prefix} sign={sign} lane={cold_lane} stride={orig_freq} fast"
                                );
                                assert_eq!(
                                    cold_f64_entries() - bc2,
                                    prefix / 4 + 1,
                                    "cold rem={rem} prefix={prefix} sign={sign} lane={cold_lane} stride={orig_freq} cold"
                                );
                                for i in 0..blocks {
                                    assert_eq!(
                                        out_limbs[i].to_bits(),
                                        out_scalar[i].to_bits(),
                                        "cold rem={rem} prefix={prefix} sign={sign} lane={cold_lane} stride={orig_freq} out[{i}]"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn exact_limbs_pack_unpack_roundtrips_all_edges() {
            for c in [
                super::super::EXACT_LIMB_TAP_MIN,
                -(1_i64 << 31) - 1,
                -(1_i64 << 31),
                -1,
                0,
                1,
                (1_i64 << 31) - 1,
                1_i64 << 31,
                super::super::EXACT_LIMB_TAP_MAX,
            ] {
                let packed = super::super::pack_tap_limbs(c);
                assert_eq!(
                    super::super::unpack_limbs(packed, super::super::EXACT_TAP_BITS),
                    i128::from(c),
                    "tap={c}"
                );
            }
            for s in [
                -(1_i64 << 40),
                -((1_i64 << 40) - (1_i64 << 16)),
                -(1_i64 << 20) - 1,
                -(1_i64 << 20),
                -1,
                0,
                1,
                (1_i64 << 20) - 1,
                1_i64 << 20,
                (1_i64 << 40) - (1_i64 << 16),
                1_i64 << 40,
            ] {
                let packed = super::super::pack_sample_limbs(s);
                assert_eq!(
                    super::super::unpack_limbs(packed, super::super::EXACT_SAMPLE_BITS),
                    i128::from(s),
                    "s={s}"
                );
            }
        }

        #[test]
        fn exact_limbs_rates_and_boundary_lengths_match_scalar_bits() {
            #[cfg(target_arch = "x86_64")]
            let (mut pos_vec_low, mut neg_vec_low, mut pos_tail_low, mut neg_tail_low) =
                (false, false, false, false);
            let mk_input = |len: usize| -> Vec<f32> {
                // Alternating non-dyadic values keep low 20-bit sample limbs nonzero across signs and tails.
                (0..len)
                    .map(|i| {
                        let mag =
                            (((i * 61 + 13) % 1021) + 1) as f32 / (1003.0 * ((i % 7) + 1) as f32);
                        if i % 2 == 0 {
                            mag
                        } else {
                            -mag
                        }
                    })
                    .collect()
            };
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            for (src, dst) in [
                (48_000, 24_000),
                (44_100, 24_000),
                (22_050, 24_000),
                (16_000, 24_000),
                (8_000, 24_000),
                (32_000, 24_000),
                (96_000, 24_000),
                (11_025, 24_000),
                (44_100, 16_000),
                (25_000, 24_000),
                (37_800, 24_000),
            ] {
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                let orig = src / super::super::greatest_common_divisor(src, dst);
                for len in [0_usize, 1, 2, 3, 5, 7, 17, 171, 384, 1_800] {
                    let input = mk_input(len);
                    #[cfg(target_arch = "x86_64")]
                    let prev = limb_entries();
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let prev_r = road_counts();
                    let got = bandlimited_resample_exact(&input, src, dst).unwrap();
                    let want = super::exact_resample_scalar_ref(&input, src, dst);
                    assert_eq!(bits(&got), bits(&want), "{src}->{dst} len={len}");
                    if len == 0 {
                        continue;
                    }
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    if exact_limbs_supported() {
                        let (s1_8, s1_4, s2_8, s2_4, g4, rem) = road_delta(prev_r, road_counts());
                        let total_blocks = len.div_ceil(orig);
                        if total_blocks >= 4 && orig == 1 {
                            assert!(
                                s1_8 + s1_4 > 0 && s2_8 == 0 && s2_4 == 0 && g4 == 0,
                                "expected stride1 on {src}->{dst} len={len}, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            );
                        } else if total_blocks >= 4 && orig == 2 {
                            assert!(
                                s2_8 + s2_4 > 0 && s1_8 == 0 && s1_4 == 0 && g4 == 0,
                                "expected stride2 on {src}->{dst} len={len}, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            );
                        } else if total_blocks >= 4 {
                            assert!(
                                g4 > 0 && s1_8 == 0 && s1_4 == 0 && s2_8 == 0 && s2_4 == 0,
                                "expected general on {src}->{dst} len={len}, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            );
                        } else {
                            assert!(
                                s1_8 == 0 && s1_4 == 0 && s2_8 == 0 && s2_4 == 0 && g4 == 0 && rem > 0,
                                "expected rem-only on {src}->{dst} len={len}, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            );
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    if exact_limbs_supported() {
                        assert!(limb_entries() > prev, "{src}->{dst} len={len}");
                        let mut q_plain = vec![0_i64; len];
                        quantize_exact_strip(&input, 2f64.powi(40), &mut q_plain);
                        let mut q_packed = vec![0_i64; len];
                        quantize_exact_strip_limbs(&input, 2f64.powi(40), &mut q_packed);
                        let vec_end = len & !3;
                        for (idx, (&p, &r)) in q_packed.iter().zip(&q_plain).enumerate() {
                            assert_eq!(
                                super::super::unpack_limbs(p, super::super::EXACT_SAMPLE_BITS),
                                i128::from(r),
                                "{src}->{dst} len={len} idx={idx}"
                            );
                            if (p & super::super::EXACT_SAMPLE_MASK) != 0 {
                                if idx < vec_end {
                                    pos_vec_low |= r > 0;
                                    neg_vec_low |= r < 0;
                                } else {
                                    pos_tail_low |= r > 0;
                                    neg_tail_low |= r < 0;
                                }
                            }
                        }
                    }
                }
            }
            for (src, dst) in [(8_000, 24_000), (48_000, 24_000), (16_000, 24_000)] {
                for len in [32_767_usize, 32_768, 32_769] {
                    let input = mk_input(len);
                    #[cfg(target_arch = "x86_64")]
                    let prev = limb_entries();
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let prev_r = road_counts();
                    let got = bandlimited_resample_exact(&input, src, dst).unwrap();
                    let want = super::exact_resample_scalar_ref(&input, src, dst);
                    assert_eq!(bits(&got), bits(&want), "{src}->{dst} len={len}");
                    #[cfg(target_arch = "x86_64")]
                    if exact_limbs_supported() {
                        assert!(limb_entries() > prev, "{src}->{dst} len={len}");
                    }
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    if exact_limbs_supported() {
                        let (s1_8, s1_4, s2_8, s2_4, g4, _) = road_delta(prev_r, road_counts());
                        if src == 8_000 {
                            assert!(
                                s1_8 > 0 && s2_8 == 0 && s2_4 == 0 && g4 == 0,
                                "strip stride1 {src}->{dst} len={len}"
                            );
                        } else {
                            assert!(
                                s2_8 > 0 && s1_8 == 0 && s1_4 == 0 && g4 == 0,
                                "strip stride2 {src}->{dst} len={len}"
                            );
                        }
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            if exact_limbs_supported() {
                assert!(
                    pos_vec_low && neg_vec_low && pos_tail_low && neg_tail_low,
                    "packing test must cover nonzero low limbs for both signs in vectors and tails"
                );
            }
        }

        #[test]
        fn exact_limbs_stride2_deinterleaved_matches_general_and_edges() {
            const SENTINEL: i64 = 0x5A5A_5A5A_5A5A_5A5A;
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            // Short stride-2 clips (< 4 blocks) and non-stride-2 ratios reserve zero deinterleave scratch.
            assert_eq!(super::super::stride2_deint_scratch_len(2, true, 3, 25), 0);
            for orig_freq in [1_usize, 3, 4, 5, 6, 8, 9, 16, 147, 160] {
                assert_eq!(
                    super::super::stride2_deint_scratch_len(orig_freq, true, 16, 32_768),
                    0,
                    "non-stride-2 orig_freq={orig_freq} must reserve 0 deinterleave scratch"
                );
            }
            assert_eq!(
                super::super::stride2_deint_scratch_len(2, false, 16, 100),
                0
            );

            // Direct deinterleave parity and post-half sentinel across lengths 0..=25 (odd & even).
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if exact_limbs_supported() {
                #[multiversion::multiversion(targets("x86_64+avx2"))]
                fn call_deint(src: &[i64], even: &mut [i64], odd: &mut [i64]) {
                    multiversion::target::match_target! {
                        "x86_64+avx2" => super::super::deinterleave_stride2_avx2(src, even, odd),
                        _ => {
                            let _ = (src, even, odd);
                            panic!("AVX2 host asserted");
                        }
                    }
                }
                for len in 0..=25_usize {
                    let src: Vec<i64> = (0..len)
                        .map(|i| ((i as i64 + 1) * 1_000_003) * if i % 2 == 0 { 1 } else { -1 })
                        .collect();
                    let half = len.div_ceil(2);
                    let mut even = vec![SENTINEL; half + 4];
                    let mut odd = vec![SENTINEL; half + 4];
                    call_deint(&src, &mut even, &mut odd);
                    for j in 0..half {
                        assert_eq!(even[j], src[2 * j], "deint len={len} even[{j}]");
                        let want_odd = if 2 * j + 1 < len { src[2 * j + 1] } else { 0 };
                        assert_eq!(odd[j], want_odd, "deint len={len} odd[{j}]");
                    }
                    assert!(
                        even[half..].iter().all(|&v| v == SENTINEL)
                            && odd[half..].iter().all(|&v| v == SENTINEL),
                        "deint len={len} overwrote past half={half}"
                    );
                }
            }

            // Asymmetric taps and samples across even/odd window_offset (0..=3), block counts 1..=20,
            // and non-multiple-of-4 + multiple-of-4 tap lengths (zero odd-wo slack at tap_len % 4 == 1).
            let output_scale = 2f64.powi(-102);
            for tap_len in [1_usize, 2, 3, 4, 5, 8, 12, 16, 25, 28] {
                for wo in 0..=3_usize {
                    let taps: Vec<i64> = (0..tap_len)
                        .map(|t| {
                            let base = ((t as i64 + 1) * 98_765_432_101) << 17;
                            if t % 2 == 0 {
                                base
                            } else {
                                -(base / 3 + 17)
                            }
                        })
                        .collect();
                    let kernel_len = wo + tap_len;
                    for blocks in 1..=20_usize {
                        let span = PhaseSpan::unpadded(0, wo as u16, tap_len as u16);
                        let mk = |use_limbs: bool| {
                            pack_exact_kernel_limbs(
                                PolyphaseKernel {
                                    key: (2, 1),
                                    kernel_len,
                                    taps: taps.clone(),
                                    phases: vec![span],
                                    limbs: false,
                                },
                                use_limbs,
                            )
                            .unwrap()
                        };
                        let k_scalar = mk(false);
                        let k_limbs = mk(exact_limbs_supported());
                        let q_len = (blocks - 1) * 2 + kernel_len;
                        let mut raw_q: Vec<i64> = (0..q_len)
                            .map(|i| {
                                let v = ((i as i64 * 13_337 + 911) % (1 << 30)) + 1;
                                if i % 3 == 0 {
                                    -v
                                } else {
                                    v
                                }
                            })
                            .collect();
                        #[cfg(target_arch = "x86_64")]
                        let mut packed_q: Vec<i64> = if k_limbs.limbs {
                            raw_q
                                .iter()
                                .map(|&v| super::super::pack_sample_limbs(v))
                                .collect()
                        } else {
                            raw_q.clone()
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let mut packed_q = raw_q.clone();
                        let pad = if k_limbs.limbs { 3 } else { 0 };
                        raw_q.resize(q_len + pad, 0);
                        packed_q.resize(q_len + pad, 0);

                        let mut out_scalar = vec![0.0_f32; blocks];
                        let mut out_limbs = vec![0.0_f32; blocks];
                        convolve_exact_strip(
                            &raw_q,
                            &k_scalar,
                            2,
                            1,
                            blocks,
                            output_scale,
                            &mut out_scalar,
                        );
                        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                        let before = road_counts();
                        let need = super::super::stride2_deint_scratch_len(
                            2,
                            k_limbs.limbs,
                            blocks,
                            packed_q.len(),
                        );
                        let mut scratch = vec![SENTINEL; need + 4];
                        super::super::convolve_exact_strip_with_scratch(
                            &packed_q,
                            &k_limbs,
                            2,
                            1,
                            blocks,
                            output_scale,
                            &mut out_limbs,
                            &mut scratch,
                        );
                        assert!(
                            scratch[need..].iter().all(|&v| v == SENTINEL),
                            "stride2 scratch overran need={need} len={tap_len} wo={wo} blocks={blocks}"
                        );
                        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                        assert_eq!(
                            road_delta(before, road_counts()),
                            expected_phase_roads(2, blocks),
                            "stride2 road mismatch len={tap_len} wo={wo} blocks={blocks}"
                        );
                        assert_eq!(
                            bits(&out_limbs),
                            bits(&out_scalar),
                            "stride2 parity mismatch len={tap_len} wo={wo} blocks={blocks}"
                        );
                    }
                }
            }

            // Non-stride-2 ratios must never enter the stride-2 road.
            for orig_freq in [1_usize, 3, 4, 5] {
                let blocks = 12_usize;
                let taps = vec![1_i64 << 50, -(1_i64 << 49), 1_i64 << 48, -(1_i64 << 47)];
                let mk = |use_limbs: bool| {
                    pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (orig_freq, 1),
                            kernel_len: 4,
                            taps: taps.clone(),
                            phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                            limbs: false,
                        },
                        use_limbs,
                    )
                    .unwrap()
                };
                let k_scalar = mk(false);
                let k_limbs = mk(exact_limbs_supported());
                let q_len = (blocks - 1) * orig_freq + 4;
                let mut raw_q: Vec<i64> = (0..q_len).map(|i| (i as i64 + 1) * 1_000_000).collect();
                #[cfg(target_arch = "x86_64")]
                let mut packed_q: Vec<i64> = if k_limbs.limbs {
                    raw_q
                        .iter()
                        .map(|&v| super::super::pack_sample_limbs(v))
                        .collect()
                } else {
                    raw_q.clone()
                };
                #[cfg(not(target_arch = "x86_64"))]
                let mut packed_q = raw_q.clone();
                let pad = if k_limbs.limbs { 3 } else { 0 };
                raw_q.resize(q_len + pad, 0);
                packed_q.resize(q_len + pad, 0);
                let mut out_scalar = vec![0.0_f32; blocks];
                let mut out_limbs = vec![0.0_f32; blocks];
                convolve_exact_strip(
                    &raw_q,
                    &k_scalar,
                    orig_freq,
                    1,
                    blocks,
                    output_scale,
                    &mut out_scalar,
                );
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                let before = road_counts();
                convolve_exact_strip(
                    &packed_q,
                    &k_limbs,
                    orig_freq,
                    1,
                    blocks,
                    output_scale,
                    &mut out_limbs,
                );
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                {
                    let delta = road_delta(before, road_counts());
                    assert_eq!(
                        delta,
                        expected_phase_roads(orig_freq, blocks),
                        "non-stride2 road mismatch orig_freq={orig_freq}"
                    );
                    assert_eq!(delta.2, 0, "orig_freq={orig_freq} entered stride2_8");
                    assert_eq!(delta.3, 0, "orig_freq={orig_freq} entered stride2_4");
                }
                assert_eq!(
                    bits(&out_limbs),
                    bits(&out_scalar),
                    "non-stride2 parity mismatch orig_freq={orig_freq}"
                );
            }

            // Exact resampler (`bandlimited_resample_exact`) across silence, full scale,
            // alternating extremes, short (< 4 and 4..7 blocks), single-strip, and multi-strip
            // lengths (dirty scratch reuse on strip 2) for 48->24, 16->24, 44.1->24, and 8->24 kHz.
            for (src, dst, kind) in [
                (48_000_usize, 24_000_usize, "s2"),
                (16_000, 24_000, "s2"),
                (44_100, 24_000, "gen"),
                (8_000, 24_000, "s1"),
            ] {
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
                let _ = kind;
                for (pat, input) in [
                    ("short_rem", vec![0.25_f32; 5]),
                    (
                        "short_s2_4",
                        (0..11)
                            .map(|i| ((i * 37 + 7) % 19) as f32 / 19.0 - 0.5)
                            .collect(),
                    ),
                    ("silence", vec![0.0_f32; 64]),
                    ("full_scale", vec![1.0_f32; 64]),
                    (
                        "alt_extremes",
                        (0..67)
                            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                            .collect(),
                    ),
                    (
                        "multi_strip_dirty",
                        (0..32_785)
                            .map(|i| {
                                let v = (((i * 61 + 13) % 1021) + 1) as f32 / 1021.0;
                                if i % 2 == 0 {
                                    v
                                } else {
                                    -v
                                }
                            })
                            .collect(),
                    ),
                ] {
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let before = road_counts();
                    let got = bandlimited_resample_exact(&input, src, dst).unwrap();
                    let want = super::exact_resample_scalar_ref(&input, src, dst);
                    assert_eq!(bits(&got), bits(&want), "{src}->{dst} {pat}");
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    if exact_limbs_supported() {
                        let (s1_8, s1_4, s2_8, s2_4, g4, rem) = road_delta(before, road_counts());
                        match (kind, pat) {
                            ("s2", "short_rem") => assert!(
                                s2_8 == 0 && s2_4 == 0 && g4 == 0 && rem > 0,
                                "{src}->{dst} {pat} expected rem-only, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("s2", "short_s2_4") => assert!(
                                s2_4 > 0 && s2_8 == 0 && g4 == 0 && rem > 0,
                                "{src}->{dst} {pat} expected stride2_4+rem, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("s2", "multi_strip_dirty") => assert!(
                                s2_8 > 2_048 && g4 == 0 && rem > 0,
                                "{src}->{dst} {pat} expected multi-strip stride2_8+rem, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("s2", _) => assert!(
                                s2_8 > 0 && g4 == 0,
                                "{src}->{dst} {pat} expected stride2, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("s1", "short_rem") => assert!(
                                s1_4 > 0 && s2_8 == 0 && s2_4 == 0 && g4 == 0,
                                "{src}->{dst} {pat} expected stride1_4, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("s1", _) => assert!(
                                s1_8 > 0 && s2_8 == 0 && s2_4 == 0 && g4 == 0,
                                "{src}->{dst} {pat} expected stride1_8, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("gen", "multi_strip_dirty") => assert!(
                                g4 > 0 && s1_8 == 0 && s1_4 == 0 && s2_8 == 0 && s2_4 == 0,
                                "{src}->{dst} {pat} expected general_4, got ({s1_8},{s1_4},{s2_8},{s2_4},{g4},{rem})"
                            ),
                            ("gen", _) => assert_eq!(
                                (s2_8, s2_4),
                                (0, 0),
                                "{src}->{dst} {pat} must not enter stride2"
                            ),
                            _ => {}
                        }
                    }
                }
            }
        }

        #[test]
        fn exact_kernel_cache_byte_size_and_64_thread_admission_eviction() {
            fn mk_poly(key: (usize, usize), n: usize) -> PolyphaseKernel<i64> {
                PolyphaseKernel {
                    key,
                    kernel_len: 16,
                    taps: vec![1_i64; n],
                    phases: vec![PhaseSpan::unpadded(0, 0, n.min(u16::MAX as usize) as u16)],
                    limbs: false,
                }
            }
            fn mk_ten_phase(
                key: (usize, usize),
            ) -> Result<PolyphaseKernel<i64>, super::super::TransformError> {
                let mut p = mk_poly(key, 40_000);
                p.phases = (0..10)
                    .map(|i| PhaseSpan::unpadded((i * 4_000) as u32, 0, 4_000))
                    .collect();
                pack_exact_kernel_limbs(p, exact_limbs_supported())
            }
            let scalar = pack_exact_kernel_limbs(mk_poly((3, 2), 26), false).unwrap();
            let limbs =
                pack_exact_kernel_limbs(mk_poly((3, 2), 26), exact_limbs_supported()).unwrap();
            if exact_limbs_supported() {
                assert_eq!(scalar.byte_size(), 26 * 8 + 8);
                assert_eq!(limbs.byte_size(), 28 * 8 + 8);
            } else {
                assert_eq!(limbs.byte_size(), scalar.byte_size());
            }

            // Ten 4,000-tap phases = 320,080 B; 13 fit (4,161,040 B <= 4 MiB), 14th evicts by bytes.
            let seq_cache = KernelCache::<i64>::new();
            let k1 = (101, 201);
            for i in 0..13_usize {
                let built = seq_cache
                    .get_or_build((101 + i, 201 + i), || mk_ten_phase((101 + i, 201 + i)))
                    .unwrap();
                assert_eq!(built.limbs, exact_limbs_supported());
            }
            assert_eq!(seq_cache.entries().len(), 13);
            assert!(seq_cache.entries().iter().any(|k| k.key == k1));
            seq_cache
                .get_or_build((114, 214), || mk_ten_phase((114, 214)))
                .unwrap();
            let seq_entries = seq_cache.entries();
            let seq_held: usize = seq_entries.iter().map(|k| k.byte_size()).sum();
            assert_eq!(seq_entries.len(), 13);
            assert!(seq_entries.len() < MAX_CACHED_KERNELS);
            assert!(seq_held <= MAX_CACHED_KERNEL_BYTES);
            assert!(!seq_entries.iter().any(|k| k.key == k1));

            let cache = Arc::new(KernelCache::<i64>::new());
            let barrier = Arc::new(Barrier::new(64));
            let mut handles = Vec::with_capacity(64);
            for tid in 0..64_usize {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    barrier.wait();
                    for step in 0..4_usize {
                        let id = (tid + step * 7) % 24 + 1;
                        let key = (id * 3 + 1, id * 2 + 1);
                        let got = cache
                            .get_or_build(key, || {
                                if id == 24 {
                                    let mut p = mk_poly(key, 600_000);
                                    p.phases = (0..150)
                                        .map(|i| PhaseSpan::unpadded((i * 4_000) as u32, 0, 4_000))
                                        .collect();
                                    pack_exact_kernel_limbs(p, exact_limbs_supported())
                                } else {
                                    mk_ten_phase(key)
                                }
                            })
                            .unwrap();
                        assert_eq!(got.key, key);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            let entries = cache.entries();
            let held: usize = entries.iter().map(|k| k.byte_size()).sum();
            assert!(entries.len() <= 13 && entries.len() < MAX_CACHED_KERNELS);
            assert!(held <= MAX_CACHED_KERNEL_BYTES);
            assert!(entries
                .iter()
                .all(|k| k.byte_size() <= MAX_CACHED_KERNEL_BYTES));
        }

        #[test]
        fn exact_limbs_general_phase_hoisted_bounds_and_hostile_shapes() {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let output_scale = 2f64.powi(-102);

            // Asymmetric taps & samples across orig_freq in [3, 5, 147] and contiguous blocks 1..=13.
            for (orig_freq, new_freq, tap_len) in [
                (3_usize, 1_usize, 4_usize),
                (3, 5, 8),
                (5, 3, 16),
                (147, 80, 32),
            ] {
                let taps: Vec<i64> = (0..tap_len)
                    .map(|t| {
                        let v = ((t as i64 + 1) * 73_123_456_789) << 16;
                        if t % 2 == 0 {
                            v
                        } else {
                            -(v / 3 + 19)
                        }
                    })
                    .collect();
                let mk = |use_limbs: bool| {
                    pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (orig_freq, new_freq),
                            kernel_len: tap_len,
                            taps: taps.clone(),
                            phases: vec![PhaseSpan::unpadded(0, 0, tap_len as u16)],
                            limbs: false,
                        },
                        use_limbs,
                    )
                    .unwrap()
                };
                let k_ref = mk(false);
                let k_limbs = mk(exact_limbs_supported());
                for blocks in 1_usize..=13 {
                    let q_len = (blocks - 1) * orig_freq + tap_len;
                    let mut raw_q: Vec<i64> = (0..q_len)
                        .map(|i| {
                            let v = ((i as i64 * 17_389 + 503) % (1 << 30)) + 1;
                            if i % 3 == 0 {
                                -v
                            } else {
                                v
                            }
                        })
                        .collect();
                    #[cfg(target_arch = "x86_64")]
                    let mut packed_q: Vec<i64> = if k_limbs.limbs {
                        raw_q
                            .iter()
                            .map(|&v| super::super::pack_sample_limbs(v))
                            .collect()
                    } else {
                        raw_q.clone()
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let mut packed_q = raw_q.clone();
                    let pad = if k_limbs.limbs { 3 } else { 0 };
                    raw_q.resize(q_len + pad, 0);
                    packed_q.resize(q_len + pad, 0);

                    // Tight output buffer: exactly (blocks - 1) * new_freq + 1 elements.
                    let out_len = (blocks - 1) * new_freq + 1;
                    let sentinel = f32::from_bits(0x7fc0_1234);
                    let mut out_ref = vec![sentinel; out_len];
                    let mut out_got = vec![sentinel; out_len];
                    convolve_exact_strip(
                        &raw_q,
                        &k_ref,
                        orig_freq,
                        new_freq,
                        blocks,
                        output_scale,
                        &mut out_ref,
                    );
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let g_before = general_road_counts();
                    convolve_exact_strip(
                        &packed_q,
                        &k_limbs,
                        orig_freq,
                        new_freq,
                        blocks,
                        output_scale,
                        &mut out_got,
                    );
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    if exact_limbs_supported() {
                        let (fast, fallback, empty) =
                            general_road_delta(g_before, general_road_counts());
                        let quads = blocks / 4;
                        let exp_fast = if orig_freq >= tap_len {
                            quads
                                .min(packed_q.len() / (4 * orig_freq))
                                .min(out_len / (4 * new_freq))
                        } else {
                            0
                        };
                        assert_eq!(
                            (fast, fallback, empty),
                            (exp_fast, quads - exp_fast, 0),
                            "general loop counts mismatch of={orig_freq} nf={new_freq} tl={tap_len} blocks={blocks}"
                        );
                    }
                    assert_eq!(
                        bits(&out_got),
                        bits(&out_ref),
                        "parity mismatch of={orig_freq} nf={new_freq} tl={tap_len} blocks={blocks}"
                    );
                }
            }

            // Direct contract, per-loop road, empty-taps, and short-slice panic checks on default AVX2 host.
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if exact_limbs_supported() {
                fn assert_panics_short<F: FnOnce() + std::panic::UnwindSafe>(label: &str, f: F) {
                    let err = std::panic::catch_unwind(f)
                        .expect_err(&format!("{label}: expected entry-contract panic"));
                    let msg = err
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| err.downcast_ref::<&str>().copied())
                        .unwrap_or("");
                    assert!(
                        msg.contains("general phase slice too short"),
                        "{label}: unexpected panic message: {msg:?}"
                    );
                }

                // Empty-taps road: non-zero sentinel, new_freq > 1, first and last phase.
                for phase_idx in [0_usize, 2] {
                    let new_freq = 3_usize;
                    let blocks = 8_usize;
                    let exact_out_len = phase_idx + (blocks - 1) * new_freq + 1;
                    let sentinel = f32::from_bits(0x7fc0_9abc);
                    let mut out_empty = vec![sentinel; exact_out_len];
                    let q_empty = vec![1_i64; (blocks - 1) * 5];
                    let g0 = general_road_counts();
                    let done = call_general(
                        &q_empty,
                        &[],
                        blocks,
                        5,
                        new_freq,
                        phase_idx,
                        output_scale,
                        &mut out_empty,
                    );
                    assert_eq!(done, blocks, "empty taps done p={phase_idx}");
                    assert_eq!(
                        general_road_delta(g0, general_road_counts()),
                        (0, 0, blocks / 4),
                        "empty taps road delta p={phase_idx}"
                    );
                    for (idx, &val) in out_empty.iter().enumerate() {
                        let is_phase =
                            idx >= phase_idx && (idx - phase_idx).is_multiple_of(new_freq);
                        let want = if is_phase {
                            0.0_f32.to_bits()
                        } else {
                            sentinel.to_bits()
                        };
                        assert_eq!(
                            val.to_bits(),
                            want,
                            "empty taps slot idx={idx} p={phase_idx} nf={new_freq}"
                        );
                    }
                }

                // Shapes spanning orig_freq < tap_len, == tap_len, and > tap_len; first & last phase.
                for (orig_freq, tap_len) in [(5_usize, 8_usize), (8, 8), (12, 8)] {
                    let taps_raw: Vec<i64> = (0..tap_len)
                        .map(|t| {
                            ((t as i64 + 1) * 51_000_000_000) * if t % 2 == 0 { 1 } else { -1 }
                        })
                        .collect();
                    let k_ref = pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (orig_freq, 3),
                            kernel_len: tap_len,
                            taps: taps_raw.clone(),
                            phases: vec![PhaseSpan::unpadded(0, 0, tap_len as u16)],
                            limbs: false,
                        },
                        false,
                    )
                    .unwrap();
                    let k_limbs = pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (orig_freq, 3),
                            kernel_len: tap_len,
                            taps: taps_raw,
                            phases: vec![PhaseSpan::unpadded(0, 0, tap_len as u16)],
                            limbs: false,
                        },
                        true,
                    )
                    .unwrap();
                    for new_freq in [3_usize, 7] {
                        for phase_idx in [0_usize, new_freq - 1] {
                            for blocks in [4_usize, 8] {
                                let exact_q_len = (blocks - 1) * orig_freq + tap_len;
                                let raw_q: Vec<i64> = (0..exact_q_len)
                                    .map(|i| ((i as i64 * 9_973 + 101) % (1 << 29)) + 1)
                                    .collect();
                                let packed_q: Vec<i64> = raw_q
                                    .iter()
                                    .map(|&v| super::super::pack_sample_limbs(v))
                                    .collect();
                                let exact_out_len = phase_idx + (blocks - 1) * new_freq + 1;
                                let sentinel = f32::from_bits(0x7fc0_5678);

                                let mut ref_full = vec![sentinel; exact_out_len];
                                let mut raw_pad = raw_q.clone();
                                raw_pad.resize(exact_q_len + 3, 0);
                                let k_ref_nf = PolyphaseKernel {
                                    key: (orig_freq, new_freq),
                                    kernel_len: tap_len,
                                    taps: k_ref.taps.clone(),
                                    phases: (0..=phase_idx)
                                        .map(|_| PhaseSpan::unpadded(0, 0, tap_len as u16))
                                        .collect(),
                                    limbs: false,
                                };
                                convolve_exact_strip(
                                    &raw_pad,
                                    &k_ref_nf,
                                    orig_freq,
                                    new_freq,
                                    blocks,
                                    output_scale,
                                    &mut ref_full,
                                );

                                // (a) Tight output + tight q_phase AND (b) generous output + tight q_phase
                                // (the generous-output case pins `.min(q_phase.len() / q_step)` on orig_freq >= tap_len).
                                for extra_out in [0_usize, new_freq] {
                                    let out_len = exact_out_len + extra_out;
                                    let mut out_ok = vec![sentinel; out_len];
                                    let g0 = general_road_counts();
                                    let done = call_general(
                                        &packed_q,
                                        &k_limbs.taps,
                                        blocks,
                                        orig_freq,
                                        new_freq,
                                        phase_idx,
                                        output_scale,
                                        &mut out_ok,
                                    );
                                    assert_eq!(
                                        done, blocks,
                                        "done mismatch of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks} extra={extra_out}"
                                    );
                                    let quads = blocks / 4;
                                    let exp_fast = if orig_freq >= tap_len {
                                        quads
                                            .min(packed_q.len() / (4 * orig_freq))
                                            .min((out_len - phase_idx) / (4 * new_freq))
                                    } else {
                                        0
                                    };
                                    assert_eq!(
                                        general_road_delta(g0, general_road_counts()),
                                        (exp_fast, quads - exp_fast, 0),
                                        "road delta of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks} extra={extra_out}"
                                    );
                                    for (idx, &val) in out_ok.iter().enumerate() {
                                        let is_phase = idx >= phase_idx
                                            && idx < exact_out_len
                                            && (idx - phase_idx).is_multiple_of(new_freq);
                                        if is_phase {
                                            assert_eq!(
                                                val.to_bits(),
                                                ref_full[idx].to_bits(),
                                                "parity mismatch idx={idx} of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks} extra={extra_out}"
                                            );
                                        } else {
                                            assert_eq!(
                                                val.to_bits(),
                                                sentinel.to_bits(),
                                                "strided store wrote wrong slot idx={idx} of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks} extra={extra_out}"
                                            );
                                        }
                                    }
                                }

                                // Output one element short: must panic on entry contract without writing output.
                                let mut out_short = vec![sentinel; exact_out_len - 1];
                                assert_panics_short(
                                    &format!("short_out of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks}"),
                                    std::panic::AssertUnwindSafe(|| {
                                        let _ = call_general(
                                            &packed_q,
                                            &k_limbs.taps,
                                            blocks,
                                            orig_freq,
                                            new_freq,
                                            phase_idx,
                                            output_scale,
                                            &mut out_short,
                                        );
                                    }),
                                );
                                assert!(
                                    out_short.iter().all(|v| v.to_bits() == sentinel.to_bits()),
                                    "short_out mutated output of={orig_freq} nf={new_freq} p={phase_idx} b={blocks}"
                                );

                                // Phase slice one sample short: must panic on entry contract without writing output.
                                let mut out_qshort = vec![sentinel; exact_out_len];
                                assert_panics_short(
                                    &format!("short_q of={orig_freq} tl={tap_len} nf={new_freq} p={phase_idx} b={blocks}"),
                                    std::panic::AssertUnwindSafe(|| {
                                        let _ = call_general(
                                            &packed_q[..exact_q_len - 1],
                                            &k_limbs.taps,
                                            blocks,
                                            orig_freq,
                                            new_freq,
                                            phase_idx,
                                            output_scale,
                                            &mut out_qshort,
                                        );
                                    }),
                                );
                                assert!(
                                    out_qshort.iter().all(|v| v.to_bits() == sentinel.to_bits()),
                                    "short_q mutated output of={orig_freq} nf={new_freq} p={phase_idx} b={blocks}"
                                );
                            }
                        }
                    }
                }

                // Short q_phase through convolve_exact_strip (and tap_len > q_phase.len(), phase_idx >= out.len()):
                // must fail the entry contract, not a slice index deeper in the fallback loop.
                let k_short = pack_exact_kernel_limbs(
                    PolyphaseKernel {
                        key: (5, 3),
                        kernel_len: 8,
                        taps: vec![1_i64 << 20; 8],
                        phases: vec![PhaseSpan::unpadded(0, 0, 8)],
                        limbs: false,
                    },
                    true,
                )
                .unwrap();
                let mut out_strip = vec![0.0_f32; 7 * 3 + 1];
                let q_strip = vec![0_i64; 7 * 5 + 7];
                assert_panics_short(
                    "convolve_exact_strip short q_phase",
                    std::panic::AssertUnwindSafe(|| {
                        convolve_exact_strip(
                            &q_strip,
                            &k_short,
                            5,
                            3,
                            8,
                            output_scale,
                            &mut out_strip,
                        );
                    }),
                );
                let t_edge = vec![0_i64; 8];
                let q_edge = vec![0_i64; 7];
                let mut out_edge = vec![0.0_f32; 32];
                assert_panics_short(
                    "tap_len > q_phase.len()",
                    std::panic::AssertUnwindSafe(|| {
                        let _ =
                            call_general(&q_edge, &t_edge, 4, 5, 3, 0, output_scale, &mut out_edge);
                    }),
                );
                let t_edge2 = vec![0_i64; 8];
                let q_edge2 = vec![0_i64; 64];
                let mut out_edge2 = vec![0.0_f32; 1];
                assert_panics_short(
                    "phase_idx >= out.len()",
                    std::panic::AssertUnwindSafe(|| {
                        let _ = call_general(
                            &q_edge2,
                            &t_edge2,
                            4,
                            5,
                            3,
                            1,
                            output_scale,
                            &mut out_edge2,
                        );
                    }),
                );
            }

            // Multi-strip boundaries (including a partial final strip at 32,769) through
            // bandlimited_resample_exact:
            for (src, dst, kind) in [
                (36_000_usize, 24_000_usize, "gen_fallback"),
                (44_100, 24_000, "gen_fast"),
                (22_050, 24_000, "gen_fast"),
            ] {
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
                let _ = kind;
                for len in [64_usize, 32_769, 44_100] {
                    let input: Vec<f32> = (0..len)
                        .map(|i| {
                            (((i * 53 + 11) % 997) as f32 / 997.0)
                                * if i % 2 == 0 { 1.0 } else { -1.0 }
                        })
                        .collect();
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let (r0, g0) = (road_counts(), general_road_counts());
                    let got = bandlimited_resample_exact(&input, src, dst).unwrap();
                    let want = super::exact_resample_scalar_ref(&input, src, dst);
                    assert_eq!(bits(&got), bits(&want), "{src}->{dst} len={len}");
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    if exact_limbs_supported() && len >= 32_769 {
                        let (s1_8, s1_4, s2_8, s2_4, _, _) = road_delta(r0, road_counts());
                        let (g_fast, g_fallback, g_empty) =
                            general_road_delta(g0, general_road_counts());
                        let (s1, s2) = (s1_8 + s1_4, s2_8 + s2_4);
                        match kind {
                            "gen_fallback" => assert!(
                                g_fallback > 0 && g_fast == 0 && g_empty == 0 && s1 == 0 && s2 == 0,
                                "{src}->{dst} len={len}: ({g_fast}, {g_fallback}, {g_empty})"
                            ),
                            "gen_fast" => assert!(
                                g_fast > 0 && g_empty == 0 && s1 == 0 && s2 == 0,
                                "{src}->{dst} len={len}: ({g_fast}, {g_fallback}, {g_empty})"
                            ),
                            _ => {}
                        }
                    }
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_phase_remainder_blocks_accepts_zero_to_three() {
            for rem in 0_usize..=3 {
                assert_eq!(
                    super::super::exact_phase_remainder_blocks(rem, 0),
                    rem,
                    "done=0 rem={rem}"
                );
                assert_eq!(
                    super::super::exact_phase_remainder_blocks(4 + rem, 4),
                    rem,
                    "done=4 rem={rem}"
                );
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        #[should_panic(expected = "phase kernel left rem=4 blocks")]
        fn exact_phase_remainder_blocks_rejects_four_remaining() {
            let _ = super::super::exact_phase_remainder_blocks(8, 4);
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn general_chunk_road_counts() -> (usize, usize, usize, usize) {
            (
                super::super::EXACT_LIMBS_GENERAL_4_CHUNKS3_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_GENERAL_4_CHUNKS4_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_GENERAL_4_CHUNKS6_ENTRIES.with(std::cell::Cell::get),
                super::super::EXACT_LIMBS_GENERAL_4_GENERIC_ENTRIES.with(std::cell::Cell::get),
            )
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn general_chunk_road_delta(
            start: (usize, usize, usize, usize),
            end: (usize, usize, usize, usize),
        ) -> (usize, usize, usize, usize) {
            (
                end.0 - start.0,
                end.1 - start.1,
                end.2 - start.2,
                end.3 - start.3,
            )
        }

        /// Independent wide-integer reference sharing no limb or conversion helper with the kernel.
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn independent_i128_dot_f32(
            raw_taps: &[i64],
            raw_samples: &[i64],
            output_scale: f64,
        ) -> f32 {
            let sum: i128 = raw_taps
                .iter()
                .zip(raw_samples)
                .map(|(&c, &s)| i128::from(c) * i128::from(s))
                .sum();
            let negative = sum < 0;
            let mag = sum.unsigned_abs();
            let as_f64 = if mag == 0 {
                0.0
            } else {
                let bits = 128 - mag.leading_zeros();
                let rounded = if bits <= 53 {
                    mag as f64
                } else {
                    let shift = bits - 53;
                    let top = (mag >> shift) as u64;
                    let rem_mask = (1_u128 << shift) - 1;
                    let rem = mag & rem_mask;
                    let half = 1_u128 << (shift - 1);
                    let inc = rem > half || (rem == half && (top & 1) != 0);
                    let mant = top + u64::from(inc);
                    (mant as f64) * 2_f64.powi(shift as i32)
                };
                if negative {
                    -rounded
                } else {
                    rounded
                }
            };
            (as_f64 * output_scale) as f32
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        #[expect(clippy::too_many_arguments, reason = "direct AVX2 kernel wrapper")]
        fn call_general(
            q_phase: &[i64],
            phase_taps: &[i64],
            phase_blocks: usize,
            orig_freq: usize,
            new_freq: usize,
            phase_idx: usize,
            output_scale: f64,
            out: &mut [f32],
        ) -> usize {
            multiversion::target::match_target! {
                "x86_64+avx2" => super::super::convolve_exact_phase_general_avx2(
                    q_phase,
                    phase_taps,
                    phase_blocks,
                    orig_freq,
                    new_freq,
                    phase_idx,
                    output_scale,
                    out,
                ),
                _ => {
                    let _ = (
                        q_phase,
                        phase_taps,
                        phase_blocks,
                        orig_freq,
                        new_freq,
                        phase_idx,
                        output_scale,
                        out,
                    );
                    panic!("AVX2 host asserted");
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        fn call_generic_dot_4_avx2(
            tc: &[[i64; 4]],
            s0: &[[i64; 4]],
            s1: &[[i64; 4]],
            s2: &[[i64; 4]],
            s3: &[[i64; 4]],
            output_scale: f64,
        ) -> [f32; 4] {
            multiversion::target::match_target! {
                "x86_64+avx2" => {
                    let (r0, r1) = super::super::dot_pair_4tap_avx2(tc, s0, s1);
                    let (r2, r3) = super::super::dot_pair_4tap_avx2(tc, s2, s3);
                    let [p00, p01, p10, p11] = super::super::transpose_4x4_vecs(r0, r1, r2, r3);
                    super::super::limbs_to_f32x4_avx2(p00, p01, p10, p11, output_scale)
                }
                _ => {
                    let _ = (tc, s0, s1, s2, s3, output_scale);
                    panic!("AVX2 host asserted");
                }
            }
        }

        #[test]
        fn general_phase_const_chunk_dispatch_and_mixed_table() {
            use std::f32::consts::PI as F32_PI;

            // Mixed-rate exact resampling parity and literal road counts across all rate classes.
            for (src, dst, n, expected_roads) in [
                (
                    11_025_usize,
                    24_000_usize,
                    1_176_usize,
                    (281, 40, 0, 0, 319),
                ),
                (22_050, 24_000, 1_176, (141, 20, 0, 0, 159)),
                (32_000, 24_000, 320, (0, 0, 0, 0, 60)),
                (44_100, 24_000, 1_176, (0, 0, 81, 0, 79)),
                (88_200, 24_000, 1_176, (0, 0, 0, 41, 39)),
                (96_000, 24_000, 320, (0, 0, 0, 0, 20)),
            ] {
                let sig: Vec<f32> = (0..n)
                    .map(|i| {
                        let t = i as f32 / src as f32;
                        0.6 * (2.0 * F32_PI * 440.0 * t).sin()
                            - 0.35 * (2.0 * F32_PI * 1_700.0 * t).cos()
                    })
                    .collect();
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                let (c0, g0) = (general_chunk_road_counts(), general_road_counts());
                let got = bandlimited_resample_exact(&sig, src, dst).unwrap();
                let want = super::exact_resample_scalar_ref(&sig, src, dst);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "scalar parity mismatch for {src}->{dst} n={n}"
                );

                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                {
                    let (c3, c4, c6, cg) =
                        general_chunk_road_delta(c0, general_chunk_road_counts());
                    let (g_fast, g_fallback, g_empty) =
                        general_road_delta(g0, general_road_counts());
                    if exact_limbs_supported() {
                        assert_eq!(
                            (c3, c4, c6, cg, g_fallback),
                            expected_roads,
                            "road counts mismatch for {src}->{dst} n={n}"
                        );
                        assert_eq!(
                            g_fast,
                            c3 + c4 + c6 + cg,
                            "fast count sum mismatch for {src}->{dst} n={n}"
                        );
                        assert_eq!(g_empty, 0, "unexpected empty road for {src}->{dst} n={n}");
                    } else {
                        assert_eq!(
                            (c3, c4, c6, cg, g_fast, g_fallback, g_empty),
                            (0, 0, 0, 0, 0, 0, 0),
                            "non-AVX2 host must stay off AVX2 general roads for {src}->{dst} n={n}"
                        );
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
                let _ = expected_roads;
            }

            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if exact_limbs_supported() {
                let output_scale = 2_f64.powi(-102);
                let pack_tap = |c: i64| super::super::pack_tap_limbs(c);
                let pack_sample = |s: i64| super::super::pack_sample_limbs(s);

                // Every dispatch state with distinct non-zero limbs in every tap and sample.
                for (chunks, expected_arm) in [
                    (3_usize, (3, 0, 0, 0)),
                    (4, (0, 3, 0, 0)),
                    (6, (0, 0, 3, 0)),
                    (2, (0, 0, 0, 3)),
                    (5, (0, 0, 0, 3)),
                    (7, (0, 0, 0, 3)),
                ] {
                    let tap_len = chunks * 4;
                    let orig_freq = tap_len + 5;
                    let new_freq = 3_usize;
                    let phase_idx = 1_usize;
                    let blocks = 12_usize;
                    let raw_taps: Vec<i64> = (0..tap_len)
                        .map(|t| {
                            let sign = if (t % 3) == 0 { -1_i64 } else { 1 };
                            let hi = (t as i64 + 7) * 3_141_593;
                            let lo = (t as i64 + 13) * 17_321;
                            sign * ((hi << 31) | lo)
                        })
                        .collect();
                    let packed_taps: Vec<i64> = raw_taps.iter().copied().map(pack_tap).collect();
                    let raw_q: Vec<i64> = (0..blocks * orig_freq)
                        .map(|i| {
                            let sign = if (i % 5) < 2 { -1_i64 } else { 1 };
                            let hi = ((i as i64 * 131 + 19) % 524_287) + 1;
                            let lo = ((i as i64 * 97 + 11) % 524_287) + 1;
                            sign * ((hi << 20) | lo)
                        })
                        .collect();
                    let packed_q: Vec<i64> = raw_q.iter().copied().map(pack_sample).collect();
                    let mut out = vec![f32::from_bits(0x7fc0_1357); phase_idx + blocks * new_freq];

                    let c0 = general_chunk_road_counts();
                    let done = call_general(
                        &packed_q,
                        &packed_taps,
                        blocks,
                        orig_freq,
                        new_freq,
                        phase_idx,
                        output_scale,
                        &mut out,
                    );
                    assert_eq!(done, blocks, "chunks={chunks}");
                    assert_eq!(
                        general_chunk_road_delta(c0, general_chunk_road_counts()),
                        expected_arm,
                        "dispatch arm mismatch for chunks={chunks}"
                    );
                    let (tc, _) = packed_taps.as_chunks::<4>();
                    for q in 0..(blocks / 4) {
                        let base = q * 4 * orig_freq;
                        let s = |k: usize| {
                            packed_q[base + k * orig_freq..base + k * orig_freq + tap_len]
                                .as_chunks::<4>()
                                .0
                        };
                        let via_generic =
                            call_generic_dot_4_avx2(tc, s(0), s(1), s(2), s(3), output_scale);
                        for (k, &via_g) in via_generic.iter().enumerate() {
                            let b = q * 4 + k;
                            let got = out[phase_idx + b * new_freq];
                            let want_ref = independent_i128_dot_f32(
                                &raw_taps,
                                &raw_q[b * orig_freq..b * orig_freq + tap_len],
                                output_scale,
                            );
                            assert_eq!(
                                got.to_bits(),
                                want_ref.to_bits(),
                                "i128 ref mismatch chunks={chunks} b={b}"
                            );
                            assert_eq!(
                                got.to_bits(),
                                via_g.to_bits(),
                                "generic mismatch chunks={chunks} b={b}"
                            );
                        }
                    }
                }

                // Mixed phase table hitting all four dispatch states inside one strip call.
                let phase_chunks = [3_usize, 4, 6, 5, 2, 3, 4, 7];
                let orig_freq = 32_usize;
                let new_freq = phase_chunks.len();
                let blocks = 12_usize;
                let mut raw_all_taps = Vec::new();
                let mut phases = Vec::new();
                let mut raw_phase_slices = Vec::new();
                for (p_idx, &chunks) in phase_chunks.iter().enumerate() {
                    let start = raw_all_taps.len();
                    let len = chunks * 4;
                    let phase_raw: Vec<i64> = (0..len)
                        .map(|t| {
                            let sign = if ((t + p_idx) % 2) == 0 { 1_i64 } else { -1 };
                            sign * ((((t + p_idx + 3) as i64 * 1_999_993) << 31)
                                | ((t + p_idx + 5) as i64 * 31_337))
                        })
                        .collect();
                    raw_all_taps.extend_from_slice(&phase_raw);
                    raw_phase_slices.push(phase_raw);
                    phases.push(PhaseSpan::unpadded(start as u32, p_idx as u16, len as u16));
                }
                let kernel = pack_exact_kernel_limbs(
                    PolyphaseKernel {
                        key: (orig_freq, new_freq),
                        kernel_len: 36,
                        taps: raw_all_taps,
                        phases,
                        limbs: false,
                    },
                    true,
                )
                .unwrap();
                let raw_q: Vec<i64> = (0..(blocks * orig_freq + 40))
                    .map(|i| {
                        let sign = if (i % 3) == 0 { -1_i64 } else { 1 };
                        sign * (((((i as i64 * 73 + 5) % 400_000) + 1) << 20)
                            | (((i as i64 * 41 + 3) % 400_000) + 1))
                    })
                    .collect();
                let packed_q: Vec<i64> = raw_q.iter().copied().map(pack_sample).collect();
                let mut out = vec![0.0_f32; blocks * new_freq];
                let c0 = general_chunk_road_counts();
                convolve_exact_strip(
                    &packed_q,
                    &kernel,
                    orig_freq,
                    new_freq,
                    blocks,
                    output_scale,
                    &mut out,
                );
                assert_eq!(
                    general_chunk_road_delta(c0, general_chunk_road_counts()),
                    (5, 4, 2, 6),
                    "mixed 8-phase table must hit all four dispatch arms"
                );
                for (p_idx, raw_taps) in raw_phase_slices.iter().enumerate() {
                    for b in 0..blocks {
                        let wo = p_idx;
                        let start = wo + b * orig_freq;
                        let want = independent_i128_dot_f32(
                            raw_taps,
                            &raw_q[start..start + raw_taps.len()],
                            output_scale,
                        );
                        assert_eq!(
                            out[p_idx + b * new_freq].to_bits(),
                            want.to_bits(),
                            "mixed table mismatch phase={p_idx} b={b}"
                        );
                    }
                }
            }
        }

        #[test]
        fn general_phase_const_chunk_parity_sweep() {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            if exact_limbs_supported() {
                let pack_tap = |c: i64| super::super::pack_tap_limbs(c);
                let pack_sample = |s: i64| super::super::pack_sample_limbs(s);
                let mut state = 0x5eed_cafe_1234_5679_u64;
                let mut next_u64 = || {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    state
                };

                let boundary_raw_lens = [
                    4_usize, 8, 11, 12, 13, 15, 16, 17, 20, 23, 24, 25, 28, 32, 36, 40, 44, 48,
                ];
                let block_counts = [4_usize, 5, 7, 8, 9, 13];
                let mut total_cases = 0_usize;
                let mut i128_checked = 0_usize;
                let max_sample: i64 = 1_i64 << 40;
                let max_tap: i64 = (1_i64 << 62) - 1;

                for case_idx in 0..20_000_usize {
                    let raw_len = boundary_raw_lens[case_idx % boundary_raw_lens.len()];
                    let padded_len = raw_len.next_multiple_of(4);
                    let blocks =
                        block_counts[(case_idx / boundary_raw_lens.len()) % block_counts.len()];
                    let orig_freq = match case_idx % 5 {
                        0 => (padded_len / 2).max(3), // orig_freq < tap_len (fallback)
                        1 => padded_len,              // orig_freq == tap_len (fast boundary)
                        2 => padded_len + 1,          // odd stride > tap_len
                        3 => padded_len + 17,
                        _ => 147,
                    };
                    let new_freq = match (case_idx / 5) % 4 {
                        0 => 1,
                        1 => 3,
                        2 => 7,
                        _ => 19,
                    };
                    let phase_idx = (case_idx / 20) % new_freq;
                    let lead_zeros = (case_idx % 4).min(raw_len.saturating_sub(1));
                    let trail_zeros =
                        ((case_idx / 4) % 4).min(raw_len.saturating_sub(lead_zeros + 1));

                    let mut raw_taps = vec![0_i64; padded_len];
                    for (t, slot) in raw_taps.iter_mut().take(raw_len).enumerate() {
                        if t < lead_zeros || t >= raw_len - trail_zeros {
                            *slot = 0;
                        } else if case_idx % 37 == 0 {
                            *slot = if t % 2 == 0 {
                                max_tap
                            } else {
                                -max_tap + (1 << 31)
                            };
                        } else {
                            let r = (next_u64() as i64) >> 2;
                            *slot = r.clamp(-(1_i64 << 62) + (1 << 31), max_tap);
                        }
                    }
                    let packed_taps: Vec<i64> = raw_taps.iter().copied().map(pack_tap).collect();

                    let q_len = (blocks - 1) * orig_freq + padded_len + orig_freq;
                    let mut raw_q = vec![0_i64; q_len];
                    for (i, slot) in raw_q.iter_mut().enumerate() {
                        *slot = match case_idx % 29 {
                            0 => {
                                if i % 2 == 0 {
                                    max_sample
                                } else {
                                    -max_sample
                                }
                            }
                            1 => {
                                if i % 3 == 0 {
                                    1
                                } else {
                                    -1
                                }
                            }
                            2 => max_sample,
                            _ => {
                                let r = (next_u64() as i64) >> 23;
                                r.clamp(-max_sample, max_sample)
                            }
                        };
                    }
                    let packed_q: Vec<i64> = raw_q.iter().copied().map(pack_sample).collect();
                    let output_scale = 2_f64.powi(-102 + ((case_idx % 7) as i32 - 3));
                    let out_len = phase_idx + blocks * new_freq;
                    let mut out = vec![0.0_f32; out_len];

                    let done = call_general(
                        &packed_q,
                        &packed_taps,
                        blocks,
                        orig_freq,
                        new_freq,
                        phase_idx,
                        output_scale,
                        &mut out,
                    );
                    let quads = blocks / 4;
                    assert_eq!(done, quads * 4, "case={case_idx}");

                    let (tc, _) = packed_taps.as_chunks::<4>();
                    for q in 0..quads {
                        let base = q * 4 * orig_freq;
                        let s = |k: usize| {
                            packed_q[base + k * orig_freq..base + k * orig_freq + padded_len]
                                .as_chunks::<4>()
                                .0
                        };
                        let via_generic =
                            call_generic_dot_4_avx2(tc, s(0), s(1), s(2), s(3), output_scale);
                        for (k, &via_g) in via_generic.iter().enumerate() {
                            let b = q * 4 + k;
                            let got = out[phase_idx + b * new_freq];
                            assert_eq!(
                                got.to_bits(),
                                via_g.to_bits(),
                                "generic parity diff case={case_idx} raw={raw_len} orig={orig_freq} b={b}"
                            );
                            let want = independent_i128_dot_f32(
                                &raw_taps,
                                &raw_q[b * orig_freq..b * orig_freq + padded_len],
                                output_scale,
                            );
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "i128 parity diff case={case_idx} raw={raw_len} orig={orig_freq} b={b}"
                            );
                            i128_checked += 1;
                        }
                    }
                    total_cases += 1;
                }
                assert_eq!(total_cases, 20_000);
                assert_eq!(i128_checked, 133_280);
            }

            // Saturating full-scale and stereo-downmix scalar parity and road counts across rates.
            for (src, dst, expected_roads) in [
                (22_050_usize, 24_000_usize, (141, 20, 0, 0, 159)),
                (44_100, 24_000, (0, 0, 81, 0, 79)),
                (88_200, 24_000, (0, 0, 0, 41, 39)),
            ] {
                let sat_mono: Vec<f32> = (0..1_176)
                    .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let sat_stereo_mix: Vec<f32> = (0..1_176)
                    .map(|i| {
                        let l = if i % 3 == 0 { 1.0_f32 } else { -0.75 };
                        let r = if i % 5 == 0 { -1.0_f32 } else { 0.5 };
                        0.5 * (l + r)
                    })
                    .collect();
                for (label, sig) in [("mono", &sat_mono), ("stereo_mix", &sat_stereo_mix)] {
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    let (c0, g0) = (general_chunk_road_counts(), general_road_counts());
                    let got = bandlimited_resample_exact(sig, src, dst).unwrap();
                    let want = super::exact_resample_scalar_ref(sig, src, dst);
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "saturating scalar parity mismatch {src}->{dst} ({label})"
                    );
                    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                    {
                        let (c3, c4, c6, cg) =
                            general_chunk_road_delta(c0, general_chunk_road_counts());
                        let (g_fast, g_fallback, g_empty) =
                            general_road_delta(g0, general_road_counts());
                        if exact_limbs_supported() {
                            assert_eq!(
                                (c3, c4, c6, cg, g_fallback),
                                expected_roads,
                                "saturating road counts mismatch {src}->{dst} ({label})"
                            );
                            assert_eq!(
                                g_fast,
                                c3 + c4 + c6 + cg,
                                "saturating fast count sum mismatch {src}->{dst} ({label})"
                            );
                            assert_eq!(g_empty, 0, "unexpected empty road {src}->{dst} ({label})");
                        } else {
                            assert_eq!(
                                (c3, c4, c6, cg, g_fast, g_fallback, g_empty),
                                (0, 0, 0, 0, 0, 0, 0),
                                "non-AVX2 host must stay off AVX2 general roads {src}->{dst} ({label})"
                            );
                        }
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
                let _ = expected_roads;
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn general_phase_store_bounds_shortest_longest_and_short_panic() {
            use std::panic::{catch_unwind, AssertUnwindSafe};

            let sentinel = f32::from_bits(0x7fc0_2468);
            let vals = [1.25_f32, -2.5, 3.75, -4.0];
            for new_freq in [1_usize, 3, 80] {
                let min_len = 3 * new_freq + 1;
                let mut exact = vec![sentinel; min_len];
                super::super::store_quad_strided(&mut exact, new_freq, vals);
                for (i, &v) in exact.iter().enumerate() {
                    let expected = if i == 0 {
                        vals[0].to_bits()
                    } else if i == new_freq {
                        vals[1].to_bits()
                    } else if i == 2 * new_freq {
                        vals[2].to_bits()
                    } else if i == 3 * new_freq {
                        vals[3].to_bits()
                    } else {
                        sentinel.to_bits()
                    };
                    assert_eq!(v.to_bits(), expected, "slot i={i} nf={new_freq}");
                }
                let mut too_short = vec![sentinel; 3 * new_freq];
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    super::super::store_quad_strided(&mut too_short, new_freq, vals);
                }))
                .expect_err(&format!(
                    "store_quad_strided must panic at 3*nf (nf={new_freq})"
                ));
                assert!(
                    too_short.iter().all(|&v| v.to_bits() == sentinel.to_bits()),
                    "short store_quad_strided wrote slots before panicking (nf={new_freq})"
                );
            }

            if !exact_limbs_supported() {
                return;
            }
            let output_scale = 2_f64.powi(-102);
            let pack_tap = |c: i64| super::super::pack_tap_limbs(c);
            let pack_sample = |s: i64| super::super::pack_sample_limbs(s);

            for chunks in [3_usize, 4, 6, 5] {
                let tap_len = chunks * 4;
                let orig_freq = tap_len + 4;
                let raw_taps: Vec<i64> = (0..tap_len)
                    .map(|t| (((t as i64 + 5) * 987_654) << 31) | (t as i64 + 9))
                    .collect();
                let packed_taps: Vec<i64> = raw_taps.iter().copied().map(pack_tap).collect();

                for (blocks, new_freq, phase_idx, extra_tail) in [
                    (4_usize, 1_usize, 0_usize, 1_usize), // shortest fast (oc.len == 4*nf)
                    (4, 3, 2, 3),                         // shortest fast last phase
                    (4, 80, 79, 80),                      // shortest fast wav44k stride
                    (4, 3, 2, 1),                         // exact need_out (fallback only)
                    (64, 160, 159, 160),                  // long wav22k multi-quad output
                ] {
                    let q_len = blocks * orig_freq;
                    let raw_q: Vec<i64> = (0..q_len)
                        .map(|i| (((i as i64 + 3) % 100_000) << 20) | ((i as i64 + 7) % 100_000))
                        .collect();
                    let packed_q: Vec<i64> = raw_q.iter().copied().map(pack_sample).collect();
                    let need_out = phase_idx + (blocks - 1) * new_freq + 1;
                    let out_len = phase_idx + (blocks - 1) * new_freq + extra_tail;
                    assert!(
                        out_len >= need_out,
                        "out_len < need_out chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail}"
                    );

                    let mut out = vec![sentinel; out_len];
                    let done = call_general(
                        &packed_q,
                        &packed_taps,
                        blocks,
                        orig_freq,
                        new_freq,
                        phase_idx,
                        output_scale,
                        &mut out,
                    );
                    assert_eq!(
                        done, blocks,
                        "done mismatch chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail}"
                    );
                    for (idx, &v) in out.iter().enumerate() {
                        let is_phase = idx >= phase_idx
                            && (idx - phase_idx).is_multiple_of(new_freq)
                            && (idx - phase_idx) / new_freq < blocks;
                        if is_phase {
                            let b = (idx - phase_idx) / new_freq;
                            let want = independent_i128_dot_f32(
                                &raw_taps,
                                &raw_q[b * orig_freq..b * orig_freq + tap_len],
                                output_scale,
                            );
                            assert_eq!(
                                v.to_bits(),
                                want.to_bits(),
                                "output mismatch chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail} idx={idx}"
                            );
                        } else {
                            assert_eq!(
                                v.to_bits(),
                                sentinel.to_bits(),
                                "corrupted non-phase slot chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail} idx={idx}"
                            );
                        }
                    }

                    let q_clone = packed_q.clone();
                    let t_clone = packed_taps.clone();
                    let panic_err = catch_unwind(move || {
                        let mut short_out = vec![0.0_f32; need_out - 1];
                        let _ = call_general(
                            &q_clone,
                            &t_clone,
                            blocks,
                            orig_freq,
                            new_freq,
                            phase_idx,
                            output_scale,
                            &mut short_out,
                        );
                    })
                    .expect_err(&format!(
                        "expected entry-contract panic on need_out - 1 chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail}"
                    ));
                    let msg = panic_err
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic_err.downcast_ref::<&str>().copied())
                        .unwrap_or("");
                    assert!(
                        msg.contains("general phase slice too short"),
                        "unexpected panic message chunks={chunks} blocks={blocks} nf={new_freq} p={phase_idx} tail={extra_tail}: {msg:?}"
                    );
                }
            }
        }

        #[test]
        fn exact_limbs_symmetric_fold_and_trimmed_taps_match_scalar() {
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let output_scale = 2f64.powi(-102);
            let sym_counts = || -> (usize, usize) {
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                {
                    (
                        super::super::EXACT_LIMBS_STRIDE1_SYM_ENTRIES.with(std::cell::Cell::get),
                        super::super::EXACT_LIMBS_STRIDE2_SYM_ENTRIES.with(std::cell::Cell::get),
                    )
                }
                #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
                {
                    (0, 0)
                }
            };

            let make_sym_taps = |len: usize| -> Vec<i64> {
                let mut t = vec![0_i64; len];
                for k in 0..len.div_ceil(2) {
                    let v =
                        (((k as i64 + 1) * 91_234_567_891) << 15) * if k % 2 == 0 { 1 } else { -1 };
                    t[k] = v;
                    t[len - 1 - k] = v;
                }
                t
            };

            let run_case = |orig_freq: usize,
                            new_freq: usize,
                            taps: &[i64],
                            blocks: usize,
                            wo: u16,
                            tap_prefix: usize,
                            custom_q: Option<&[i64]>,
                            poison_pad: bool,
                            expect_sym: bool,
                            expect_lanes: Option<[i64; 4]>,
                            label: &str| {
                let raw_len = taps.len();
                let wo_usize = usize::from(wo);
                let mut all_taps = Vec::with_capacity(tap_prefix + raw_len);
                let mut phases = Vec::new();
                if tap_prefix > 0 {
                    for k in 0..tap_prefix {
                        all_taps.push(((k as i64 + 5) * 13_579) << 16);
                    }
                    phases.push(PhaseSpan::unpadded(0, 0, tap_prefix as u16));
                }
                let phase_idx = phases.len();
                let tap_start = all_taps.len() as u32;
                all_taps.extend_from_slice(taps);
                phases.push(PhaseSpan::unpadded(tap_start, wo, raw_len as u16));
                let eff_nf = new_freq.max(phase_idx + 1);
                let kernel_len = (wo_usize + raw_len).max(tap_prefix).max(1);
                let mk = |use_limbs: bool| {
                    pack_exact_kernel_limbs(
                        PolyphaseKernel {
                            key: (orig_freq, eff_nf),
                            kernel_len,
                            taps: all_taps.clone(),
                            phases: phases.clone(),
                            limbs: false,
                        },
                        use_limbs,
                    )
                    .unwrap()
                };
                let k_ref = mk(false);
                #[cfg(target_arch = "x86_64")]
                let mut k_limbs = {
                    let k = mk(true);
                    assert!(k.limbs, "{label}: expected packed kernel on x86_64");
                    k
                };
                #[cfg(not(target_arch = "x86_64"))]
                let k_limbs = mk(false);
                #[cfg(target_arch = "x86_64")]
                let poison_all_pads = |k: &mut PolyphaseKernel<i64>| {
                    for s in &k.phases {
                        let (ts, rl, pl) = (s.tap_start as usize, s.raw_len(), s.padded_len());
                        for slot in &mut k.taps[ts + rl..ts + pl] {
                            *slot = super::super::pack_tap_limbs(super::super::EXACT_LIMB_TAP_MAX);
                        }
                    }
                };
                #[cfg(target_arch = "x86_64")]
                let poison_before_avx2 = poison_pad && blocks.is_multiple_of(4) && orig_freq <= 2;
                #[cfg(target_arch = "x86_64")]
                {
                    let span = k_limbs.phases[phase_idx];
                    assert_eq!(span.raw_len(), raw_len, "{label}: raw_len mismatch");
                    assert_eq!(
                        span.padded_len(),
                        raw_len.next_multiple_of(4),
                        "{label}: padded_len mismatch"
                    );
                    assert_eq!(
                        span.is_symmetric(),
                        expect_sym,
                        "{label}: sym flag mismatch"
                    );
                    if tap_prefix > 0 {
                        assert!(span.tap_start > 0, "{label}: expected non-zero tap_start");
                    }
                    if poison_before_avx2 {
                        poison_all_pads(&mut k_limbs);
                    }
                }
                let _ = (poison_pad, expect_sym, expect_lanes);

                let q_len = (blocks - 1) * orig_freq + kernel_len;
                let mut raw_q: Vec<i64> = match custom_q {
                    Some(q) => {
                        let mut v = vec![0_i64; wo_usize];
                        v.extend_from_slice(q);
                        if v.len() < q_len {
                            v.resize(q_len, 0);
                        }
                        v
                    }
                    None => (0..q_len)
                        .map(|i| {
                            let v = ((i as i64 * 19_417 + 701) % (1 << 34)) + 1;
                            if i % 3 == 0 {
                                -v
                            } else {
                                v
                            }
                        })
                        .collect(),
                };
                #[cfg(target_arch = "x86_64")]
                let mut packed_q: Vec<i64> = raw_q
                    .iter()
                    .map(|&v| super::super::pack_sample_limbs(v))
                    .collect();
                #[cfg(not(target_arch = "x86_64"))]
                let mut packed_q = raw_q.clone();
                let pad = if k_limbs.limbs { 3 } else { 0 };
                raw_q.resize(raw_q.len() + pad, 0);
                packed_q.resize(packed_q.len() + pad, 0);

                let out_len = (blocks - 1) * eff_nf + phase_idx + 1;
                let mut out_ref = vec![0.0_f32; out_len];
                let mut out_got = vec![0.0_f32; out_len];
                convolve_exact_strip(
                    &raw_q,
                    &k_ref,
                    orig_freq,
                    eff_nf,
                    blocks,
                    output_scale,
                    &mut out_ref,
                );
                let (s1_0, s2_0) = sym_counts();
                convolve_exact_strip(
                    &packed_q,
                    &k_limbs,
                    orig_freq,
                    eff_nf,
                    blocks,
                    output_scale,
                    &mut out_got,
                );
                let (s1_1, s2_1) = sym_counts();
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                if exact_limbs_supported() {
                    let want_sym_iters = if orig_freq <= 2 && expect_sym && raw_len > 0 {
                        blocks / 8 + (blocks % 8) / 4
                    } else {
                        0
                    };
                    let want_pair = if orig_freq == 1 {
                        (want_sym_iters, 0)
                    } else if orig_freq == 2 {
                        (0, want_sym_iters)
                    } else {
                        (0, 0)
                    };
                    assert_eq!(
                        (s1_1 - s1_0, s2_1 - s2_0),
                        want_pair,
                        "{label}: exact sym road count mismatch"
                    );
                    if let Some(want_lanes) = expect_lanes {
                        let got_lanes =
                            super::super::EXACT_LIMBS_LAST_FOLDED_LANES.with(std::cell::Cell::get);
                        assert_eq!(
                            got_lanes, want_lanes,
                            "{label}: worst-case folded accumulator lanes mismatch"
                        );
                    }
                }
                let _ = (s1_0, s2_0, s1_1, s2_1);
                assert_eq!(bits(&out_got), bits(&out_ref), "{label}: parity mismatch");

                #[cfg(target_arch = "x86_64")]
                if poison_pad {
                    if !poison_before_avx2 {
                        poison_all_pads(&mut k_limbs);
                    }
                    let mut out_port = vec![0.0_f32; out_len];
                    super::super::convolve_exact_strip_limbs_portable(
                        &packed_q,
                        &k_limbs,
                        orig_freq,
                        eff_nf,
                        blocks,
                        output_scale,
                        &mut out_port,
                    );
                    assert_eq!(
                        bits(&out_port),
                        bits(&out_ref),
                        "{label}: portable trimmed parity mismatch"
                    );
                }
            };

            const TAP_MAX: i64 = (1_i64 << 62) - 1;
            const TAP_MIN: i64 = -(1_i64 << 62) + (1_i64 << 31);
            for orig_freq in [1_usize, 2] {
                run_case(
                    orig_freq,
                    3,
                    &[],
                    8,
                    0,
                    0,
                    None,
                    false,
                    false,
                    None,
                    &format!("empty of={orig_freq}"),
                );
                for raw_len in 1_usize..=32 {
                    let taps = make_sym_taps(raw_len);
                    for blocks in [4_usize, 8, 12] {
                        run_case(
                            orig_freq,
                            3,
                            &taps,
                            blocks,
                            0,
                            0,
                            None,
                            true,
                            true,
                            None,
                            &format!("sym of={orig_freq} len={raw_len} b={blocks}"),
                        );
                    }
                }
                for raw_len in [1_usize, 2, 3, 4, 6, 7, 12, 13, 25] {
                    let taps = make_sym_taps(raw_len);
                    for (wo, prefix) in [(0_u16, 0_usize), (1, 0), (0, 7), (1, 13)] {
                        for blocks in [12_usize, 13] {
                            run_case(
                                orig_freq,
                                3,
                                &taps,
                                blocks,
                                wo,
                                prefix,
                                None,
                                true,
                                true,
                                None,
                                &format!(
                                    "offset of={orig_freq} len={raw_len} b={blocks} wo={wo} pre={prefix}"
                                ),
                            );
                        }
                    }
                    for blocks in [1_usize, 5, 7, 9, 13] {
                        run_case(
                            orig_freq,
                            3,
                            &taps,
                            blocks,
                            0,
                            0,
                            None,
                            true,
                            true,
                            None,
                            &format!("sym_rem of={orig_freq} len={raw_len} b={blocks}"),
                        );
                    }
                }

                // Raw-asymmetric phase whose 4-tap zero-padded table [0, 16, 16, 0] is symmetric.
                run_case(
                    orig_freq,
                    3,
                    &[0_i64, 16, 16],
                    12,
                    0,
                    0,
                    None,
                    true,
                    false,
                    None,
                    &format!("asym_pad_sym of={orig_freq}"),
                );
                for raw_len in [4_usize, 7, 12, 13, 25] {
                    for pair_idx in [0_usize, raw_len / 2 - 1] {
                        let mut taps = make_sym_taps(raw_len);
                        taps[raw_len - 1 - pair_idx] += 1;
                        run_case(
                            orig_freq,
                            3,
                            &taps,
                            12,
                            0,
                            0,
                            None,
                            true,
                            false,
                            None,
                            &format!("asym of={orig_freq} len={raw_len} pair={pair_idx}"),
                        );
                        let mut small = vec![0_i64; raw_len];
                        for k in 0..raw_len.div_ceil(2) {
                            let v = (k as i64 + 1) * 16;
                            small[k] = v;
                            small[raw_len - 1 - k] = v;
                        }
                        small[raw_len - 1 - pair_idx] += 1;
                        run_case(
                            orig_freq,
                            3,
                            &small,
                            12,
                            0,
                            0,
                            None,
                            true,
                            false,
                            None,
                            &format!("asym_small of={orig_freq} len={raw_len} pair={pair_idx}"),
                        );
                    }
                }

                // Extreme 4,095/4,096-tap inputs hitting +/-(2^63 - 2^32) in 4- and 8-output lanes.
                for blocks in [4_usize, 8] {
                    for (raw_len, want_lanes) in [
                        (
                            4_096_usize,
                            [
                                9_223_363_236_466_790_400_i64,
                                -9_223_372_032_559_808_512,
                                9_223_363_236_466_790_400,
                                -9_223_372_032_559_808_512,
                            ],
                        ),
                        (
                            4_095_usize,
                            [
                                9_221_111_438_801_637_375_i64,
                                -9_221_120_232_747_171_840,
                                9_221_111_438_801_637_375,
                                -9_221_120_232_747_171_840,
                            ],
                        ),
                    ] {
                        let taps = vec![TAP_MAX; raw_len];
                        let q_len = (blocks - 1) * orig_freq + raw_len;
                        let q_const = vec![-(1_i64 << 40) + ((1_i64 << 20) - 1); q_len];
                        run_case(
                            orig_freq,
                            1,
                            &taps,
                            blocks,
                            0,
                            0,
                            Some(&q_const),
                            true,
                            true,
                            Some(want_lanes),
                            &format!("worst_const of={orig_freq} b={blocks} len={raw_len}"),
                        );
                    }
                    let mut alt_taps = vec![0_i64; 4_096];
                    for k in 0..2_048 {
                        let v = if k % 2 == 0 { TAP_MAX } else { TAP_MIN };
                        alt_taps[k] = v;
                        alt_taps[4_095 - k] = v;
                    }
                    let q_len = (blocks - 1) * orig_freq + 4_096;
                    let mut alt_q = vec![0_i64; q_len];
                    for (i, slot) in alt_q.iter_mut().enumerate() {
                        let mirror_i = i.min(4_095 - i.min(4_095));
                        *slot = if mirror_i % 2 == 0 {
                            1_i64 << 40
                        } else {
                            -(1_i64 << 40) + ((1_i64 << 20) - 1)
                        };
                    }
                    run_case(
                        orig_freq,
                        1,
                        &alt_taps,
                        blocks,
                        0,
                        0,
                        Some(&alt_q),
                        false,
                        true,
                        Some([
                            0_i64,
                            4_611_686_016_279_904_256,
                            -4_611_681_618_233_395_200,
                            9_223_372_032_559_808_512,
                        ]),
                        &format!("worst_alt of={orig_freq} b={blocks} len=4096"),
                    );
                }
            }

            // Symmetric general-ratio kernels keep SYM_BIT clear and trim portable pads.
            let sym13 = make_sym_taps(13);
            for blocks in [4_usize, 5] {
                run_case(
                    3,
                    2,
                    &sym13,
                    blocks,
                    0,
                    0,
                    None,
                    true,
                    false,
                    None,
                    &format!("unfolded_of=3 b={blocks}"),
                );
            }

            let over_len = MAX_RESAMPLE_KERNEL_LEN + 1;
            let over_kernel = pack_exact_kernel_limbs(
                PolyphaseKernel {
                    key: (2, 1),
                    kernel_len: over_len,
                    taps: vec![TAP_MAX; over_len],
                    phases: vec![PhaseSpan::unpadded(0, 0, over_len as u16)],
                    limbs: false,
                },
                true,
            )
            .unwrap();
            assert!(!over_kernel.limbs, "4,097-tap kernel must stay unpacked");
            assert_eq!(over_kernel.phases[0].unpacked_len(), over_len);
            assert_eq!(PhaseSpan::unpadded(0, 0, 10_000).unpacked_len(), 10_000);

            for (src, dst, want_s1_sym, want_s2_sym) in [
                (48_000_usize, 24_000_usize, 0_usize, 32_usize),
                (16_000, 24_000, 0, 32),
                (8_000, 24_000, 64, 0),
                (12_000, 24_000, 128, 0),
            ] {
                let wide = f32::from_bits(0x3f7f_ffff);
                let input: Vec<f32> = (0..515)
                    .map(|i| match i % 7 {
                        0 => wide,
                        1 => -wide,
                        _ => {
                            (((i * 37 + 13) % 997) as f32 / 997.0)
                                * if i % 2 == 0 { 1.0 } else { -1.0 }
                        }
                    })
                    .collect();
                let (s1_0, s2_0) = sym_counts();
                let got = bandlimited_resample_exact(&input, src, dst).unwrap();
                let (s1_1, s2_1) = sym_counts();
                let want = super::exact_resample_scalar_ref(&input, src, dst);
                assert_eq!(bits(&got), bits(&want), "shipped {src}->{dst}");
                #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
                if exact_limbs_supported() {
                    assert_eq!(
                        (s1_1 - s1_0, s2_1 - s2_0),
                        (want_s1_sym, want_s2_sym),
                        "exact sym counts {src}->{dst}"
                    );
                }
                let _ = (s1_0, s2_0, s1_1, s2_1, want_s1_sym, want_s2_sym);
            }
        }

        #[test]
        #[should_panic(expected = "exact kernel limbs already packed")]
        fn pack_exact_kernel_limbs_refuses_already_packed_kernel() {
            let kernel = PolyphaseKernel {
                key: (2, 1),
                kernel_len: 4,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                limbs: true,
            };
            let _ = pack_exact_kernel_limbs(kernel, true);
        }

        #[test]
        #[should_panic(expected = "scalar exact path requires unpacked PhaseSpan")]
        fn exact_scalar_strip_refuses_packed_kernel() {
            let kernel = PolyphaseKernel {
                key: (2, 1),
                kernel_len: 4,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                limbs: true,
            };
            let mut out = [0.0_f32; 4];
            super::super::convolve_exact_strip_scalar(
                &[0_i64; 16],
                &kernel,
                2,
                1,
                4,
                2f64.powi(-102),
                &mut out,
            );
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        #[should_panic(expected = "portable limb path requires packed exact kernel")]
        fn exact_limbs_portable_refuses_unpacked_kernel() {
            let kernel = PolyphaseKernel {
                key: (2, 1),
                kernel_len: 4,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                limbs: false,
            };
            let mut out = [0.0_f32; 4];
            super::super::convolve_exact_strip_limbs_portable(
                &[0_i64; 16],
                &kernel,
                2,
                1,
                4,
                2f64.powi(-102),
                &mut out,
            );
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        #[should_panic(expected = "limb phases are 4-tap zero-padded")]
        fn exact_limbs_strip_refuses_unpadded_phase_span() {
            let kernel = PolyphaseKernel {
                key: (2, 1),
                kernel_len: 3,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 3)],
                limbs: true,
            };
            let mut out = [0.0_f32; 4];
            convolve_exact_strip(&[0_i64; 16], &kernel, 2, 1, 4, 2f64.powi(-102), &mut out);
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        fn assert_avx2_panics_with(expected: &str, f: impl FnOnce() + std::panic::UnwindSafe) {
            if !exact_limbs_supported() {
                return;
            }
            let err = std::panic::catch_unwind(f).expect_err("expected panic on AVX2 host");
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| err.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(msg.contains(expected), "unexpected panic message: {msg:?}");
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[multiversion::multiversion(targets("x86_64+avx2"))]
        fn invoke_avx2_strip<const MODE: u8>(kernel: &PolyphaseKernel<i64>, orig_freq: usize) {
            let q = [0_i64; 16];
            let mut out = [0.0_f32; 4];
            let mut scratch = [0_i64; 32];
            multiversion::target::match_target! {
                "x86_64+avx2" => super::super::convolve_exact_strip_limbs_avx2::<MODE>(
                    &q,
                    kernel,
                    orig_freq,
                    1,
                    4,
                    2f64.powi(-102),
                    &mut out,
                    &mut scratch,
                ),
                _ => {
                    let _ = (&q, &mut out, &mut scratch, kernel, orig_freq);
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_avx2_strip_refuses_mismatched_mode() {
            let kernel = PolyphaseKernel {
                key: (1, 1),
                kernel_len: 4,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                limbs: true,
            };
            assert_avx2_panics_with(
                "exact AVX2 strip requires packed limbs matching MODE=2",
                || invoke_avx2_strip::<2>(&kernel, 1),
            );
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_avx2_strip_refuses_unpacked_kernel() {
            let kernel = PolyphaseKernel {
                key: (2, 1),
                kernel_len: 4,
                taps: vec![0_i64; 4],
                phases: vec![PhaseSpan::unpadded(0, 0, 4)],
                limbs: false,
            };
            assert_avx2_panics_with(
                "exact AVX2 strip requires packed limbs matching MODE=2",
                || invoke_avx2_strip::<2>(&kernel, 2),
            );
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_stride2_refuses_asymmetric_sym_bit() {
            let mut kernel = pack_exact_kernel_limbs(
                PolyphaseKernel {
                    key: (2, 1),
                    kernel_len: 3,
                    taps: vec![0_i64, 16, 16],
                    phases: vec![PhaseSpan::unpadded(0, 0, 3)],
                    limbs: false,
                },
                true,
            )
            .unwrap();
            kernel.phases[0].tap_len |= PhaseSpan::SYM_BIT;
            assert_avx2_panics_with(
                "symmetric stride-2 phase taps must be non-empty and trimmed to raw_len",
                || {
                    let mut out = [0.0_f32; 4];
                    convolve_exact_strip(&[0_i64; 16], &kernel, 2, 1, 4, 2f64.powi(-102), &mut out);
                },
            );
        }

        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[test]
        fn exact_limbs_stride1_refuses_asymmetric_sym_bit() {
            let mut kernel = pack_exact_kernel_limbs(
                PolyphaseKernel {
                    key: (1, 1),
                    kernel_len: 3,
                    taps: vec![0_i64, 16, 16],
                    phases: vec![PhaseSpan::unpadded(0, 0, 3)],
                    limbs: false,
                },
                true,
            )
            .unwrap();
            kernel.phases[0].tap_len |= PhaseSpan::SYM_BIT;
            assert_avx2_panics_with(
                "symmetric stride-1 phase taps must be non-empty and trimmed to raw_len",
                || {
                    let mut out = [0.0_f32; 4];
                    convolve_exact_strip(&[0_i64; 16], &kernel, 1, 1, 4, 2f64.powi(-102), &mut out);
                },
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn assert_strand_bounds_returns_max_shift_at_tight_boundary() {
        let strands = [0.0_f32; 24];
        // orig_freq=3, strand=2 (= orig_freq-1), shift=1, taps_len=10 -> max_shift=4, 4+4 == 8.
        assert_eq!(
            super::assert_strand_bounds((&strands, 8, 3), 10, (2, 1), 4),
            4
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "convolve strand bounds")]
    fn assert_strand_bounds_rejects_strand_at_orig_freq() {
        let strands = [0.0_f32; 24];
        // orig_freq=3, max_shift=1 (1+4 <= 8), len=24; only strand (3 < 3) fails.
        let _ = super::assert_strand_bounds((&strands, 8, 3), 1, (3, 0), 4);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "convolve strand bounds")]
    fn assert_strand_bounds_rejects_shift_plus_width_past_strand_len() {
        let strands = [0.0_f32; 24];
        // orig_freq=3, strand=2 < 3, len=24; only max_shift+width (5+4 <= 8) fails.
        let _ = super::assert_strand_bounds((&strands, 8, 3), 10, (2, 2), 4);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "convolve strand bounds")]
    fn assert_strand_bounds_rejects_strands_len_mismatch() {
        let strands = [0.0_f32; 23];
        // orig_freq=3, strand=2 < 3, max_shift+width=8 <= 8; only len (23 == 24) fails.
        let _ = super::assert_strand_bounds((&strands, 8, 3), 10, (2, 1), 4);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "caller peak must match samples")]
    fn bandlimited_resample_exact_with_peak_panics_on_wrong_peak_in_debug() {
        let _ = super::bandlimited_resample_exact_with_peak(
            &[0.25, -0.5, 0.125, 0.0],
            16_000,
            24_000,
            1.0,
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "caller peak must match samples")]
    fn bandlimited_resample_exact_into_shelf_panics_on_wrong_peak_in_debug() {
        let _ = super::bandlimited_resample_exact_into_shelf(
            &[0.25, -0.5, 0.125, 0.0],
            16_000,
            24_000,
            1.0,
            Some,
        );
    }
}
