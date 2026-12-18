//! Shared digital-signal-processing transforms for audio frontends.

use std::{
    f32::consts::PI as PI_F32,
    f64::consts::PI,
    mem::size_of,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use crate::{audio::reserve_refused, error::TransformError};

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

/// Per filter of `filters` (`n_mels` rows of `fft_bins` weights), the half-open bin range `[first,
/// last)` outside which its weight is zero. The band is read off the weights rather than assumed (a
/// filter is a triangle, so one band, and a bin carries weight in at most two filters); an all-zero
/// filter gets an empty one. A product over the band is the product over the row, bit for bit, when
/// every power is finite: a zero weight adds nothing to a finite value.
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

/// Build a Slaney-normalized mel filter bank.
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

/// The two bounds that keep a resampling kernel cheap, shared by the single-precision and the exact
/// resampler and applied before anything is built. Before each phase trims its zero taps, a rate
/// sharing little with the frontend's swells both `kernel_len` and `new_freq * kernel_len`, and a
/// corrupt header can name any rate: 2 147 491 648 Hz (8 kHz with one bit flipped) to 16 kHz
/// reduces to 33 554 557 : 250, a table of 8.8 G coefficients (minutes to build) for the two
/// samples it yields.
///
/// A kernel of up to 4 096 coefficients and a table of up to 2^22 (16 MiB of f32, 32 MiB of i64)
/// admit the rates audio is stored at and the odd ones real headers carry: to 16 kHz, 176.4 kHz is
/// the longest kernel among the common ones (575 coefficients) and 11.025 kHz the largest table
/// (291 200); 5 512 Hz (703 coefficients, a 1.4 M table), the 48 kHz NTSC pull-down (2 997 : 1 000,
/// 3 035 coefficients, a 3.0 M table) and DSD512 as the external decoder renders it (2 822 400 Hz,
/// 3 022 coefficients) fit. Past either bound a rate is refused, deliberately: 44 056 Hz (to
/// 16 kHz, 5 541 coefficients, an 11 M table), 23 994 Hz (to 24 kHz, a 16 M table) and 23 999 Hz
/// (24 013 coefficients, over half a billion) would each take seconds per clip.
///
/// The kernel bound also keeps the exact resampler's accumulator in range: `kernel_len` products of
/// 2^40 by 2^62 stay under 2^114 in i128.
const MAX_RESAMPLE_KERNEL_LEN: usize = 1 << 12;
const MAX_RESAMPLE_KERNEL_VALUES: usize = 1 << 22;

const _: () = assert!(MAX_RESAMPLE_KERNEL_LEN <= u16::MAX as usize);
const _: () = assert!(MAX_RESAMPLE_KERNEL_VALUES <= u32::MAX as usize);

const MAX_CACHED_KERNELS: usize = 16;
const MAX_CACHED_KERNEL_BYTES: usize = 4 << 20;

#[derive(Clone, Copy)]
struct PhaseSpan {
    tap_start: u32,
    window_offset: u16,
    tap_len: u16,
}

struct PolyphaseKernel<T> {
    key: (usize, usize),
    kernel_len: usize,
    taps: Vec<T>,
    phases: Vec<PhaseSpan>,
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
    })
}

/// The size of the band-limited sinc kernel from `src_sample_rate` to
/// `dst_sample_rate` over the reduced ratio `orig_freq : new_freq` with the
/// half width `width` in input samples: the coefficients per output and in
/// the whole table, refused past [`MAX_RESAMPLE_KERNEL_LEN`] or
/// [`MAX_RESAMPLE_KERNEL_VALUES`] before either is allocated.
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

/// [`ensure_resampled_within_cap`] against an explicit byte cap.
pub(super) fn ensure_resampled_within(
    samples: usize,
    src_sample_rate: usize,
    dst_sample_rate: usize,
    max_bytes: usize,
) -> Result<usize, TransformError> {
    let resampled = resampled_len(samples, src_sample_rate, dst_sample_rate)?;
    super::decode::ensure_audio_byte_limit(
        "resampled",
        resampled.saturating_mul(size_of::<f32>()),
        max_bytes,
    )?;
    Ok(resampled)
}

/// The length of a resample, refused where its output would hold more bytes
/// than the decoded clip may (`SMG_AUDIO_MAX_DECODED_BYTES`), ahead of its
/// kernel and its allocation: the resampled clip is held to the cap of the
/// decoded one, and the length that passed it is the one reserved.
pub(super) fn ensure_resampled_within_cap(
    samples: usize,
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<usize, TransformError> {
    ensure_resampled_within(
        samples,
        src_sample_rate,
        dst_sample_rate,
        super::decode::audio_max_decoded_bytes(),
    )
}

/// Match torchaudio's default `functional.resample`: band-limited sinc
/// interpolation with a Hann window, filter width 6, and rolloff 0.99.
pub(super) fn bandlimited_resample(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<Vec<f32>, TransformError> {
    const LOWPASS_FILTER_WIDTH: f32 = 6.0;
    const ROLLOFF: f32 = 0.99;

    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples.is_empty() || src_sample_rate == dst_sample_rate {
        return Ok(samples.to_vec());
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

    let mut output = Vec::new();
    output
        .try_reserve_exact(target_len)
        .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;

    #[cfg(target_arch = "x86_64")]
    if convolve_rows(&mut output, samples, &kernel, orig_freq, width, target_len)? {
        return Ok(output);
    }
    convolve_blocks(&mut output, samples, &kernel, orig_freq, width, target_len)?;
    Ok(output)
}

/// [`bandlimited_resample`]'s convolution one output sample after the other,
/// appended to `output`: the loop of a processor without AVX2 and FMA, and
/// the bits [`convolve_rows`] must give.
fn convolve_blocks(
    output: &mut Vec<f32>,
    samples: &[f32],
    kernel: &PolyphaseKernel<f32>,
    orig_freq: usize,
    width: usize,
    target_len: usize,
) -> Result<(), TransformError> {
    let kernel_len = kernel.kernel_len;
    // The convolution reads `width` samples before the signal and up to a kernel beyond its end,
    // where a tap whose index falls outside the input contributes nothing. Materialising those
    // zeros once makes the inner loop a flat dot product over two slices, with no bounds test per
    // tap, and equals skipping those taps bit for bit: `0.0f32.mul_add(coefficient, acc)` is `acc`
    // exactly for the finite coefficients this kernel holds, and the accumulator starts at `+0.0`,
    // so no signed-zero difference arises. The last block starts at most `orig_freq - 1` samples
    // before the input's end, so the last window ends before `len + kernel_len` of the padded
    // input.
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
                span.tap_len as usize,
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

/// Register-tile width in output blocks for [`convolve_rows`]: eight 8-lane
/// AVX2 accumulators stay live in `ymm` registers across every tap.
#[cfg(target_arch = "x86_64")]
const RESAMPLE_TILE_BLOCKS: usize = 64;

/// Maximum output blocks gathered per row when `orig_freq` is small enough for
/// the transposed input strands to fit in L1 cache.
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

/// `orig_freq` threshold for 128- vs 64-block rows: ratios `<= 16` (48/8 kHz)
/// keep strands within ~8 KiB (L1d), while `> 16` (44.1/22.05 kHz) halve them
/// from 222.2 KiB to 112.0 KiB so the table stays L2-resident.
#[cfg(target_arch = "x86_64")]
const RESAMPLE_WIDE_ROW_MAX_ORIG_FREQ: usize = 16;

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
    let mut row_off = strand * strand_len + shift;
    for &coefficient in taps {
        let row = &strands[row_off..row_off + VECS * 8];
        for (vec_idx, lane_acc) in acc.iter_mut().enumerate() {
            let chunk = &row[vec_idx * 8..vec_idx * 8 + 8];
            for k in 0..8 {
                lane_acc[k] = chunk[k].mul_add(coefficient, lane_acc[k]);
            }
        }
        strand += 1;
        row_off += strand_len;
        if strand == orig_freq {
            strand = 0;
            shift += 1;
            row_off = shift;
        }
    }
    acc
}

/// Convolves `len` (`1..8`) trailing output blocks for one phase in the exact
/// per-lane `mul_add` tap order of [`convolve_blocks`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn convolve_tail_8(
    taps: &[f32],
    strands: &[f32],
    strand_len: usize,
    orig_freq: usize,
    mut strand: usize,
    mut shift: usize,
    len: usize,
) -> [f32; 8] {
    let mut acc = [0.0_f32; 8];
    let out = &mut acc[..len];
    let mut row_off = strand * strand_len + shift;
    for &coefficient in taps {
        for (a, &s) in out.iter_mut().zip(&strands[row_off..row_off + len]) {
            *a = s.mul_add(coefficient, *a);
        }
        strand += 1;
        row_off += strand_len;
        if strand == orig_freq {
            strand = 0;
            shift += 1;
            row_off = shift;
        }
    }
    acc
}

/// Fills `strands` in place for the row starting at `first_block`, zeroing only
/// uncovered leading (`..lead`) and trailing (`lead + copied..`) slots.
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
                    for (slot, &sample) in dst
                        .iter_mut()
                        .zip(samples[src_start..].iter().step_by(orig_freq))
                    {
                        *slot = sample;
                    }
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

/// Runs all phases over one `VECS * 8`-block register tile starting at `tile_start`.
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
        let (ts, len) = (span.tap_start as usize, span.tap_len as usize);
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

/// Steps all phases of a row in 64-, 32-, and 8-lane register tiles plus any
/// trailing `1..7` blocks, passing each tile's outputs to `on_tile`.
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
            let (ts, len) = (span.tap_start as usize, span.tap_len as usize);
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

/// [`bandlimited_resample`]'s AVX2+FMA convolution: fills `output` and returns
/// `true`, or `false` so [`convolve_blocks`] runs. `strands[strand * strand_len + pos]`
/// holds input sample `(first_block + pos) * orig_freq + strand` with `width` zeros
/// in front and zeros behind; the `(kernel_len - 1) / orig_freq` slack keeps every tap
/// window inside its own strand across 64-lane register tiles.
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
                    let Some(tail) = row_out.get_mut(tile_start * new_freq + phase..) else {
                        return;
                    };
                    for (slot, &value) in tail.iter_mut().step_by(new_freq).zip(vals.iter()) {
                        *slot = value;
                    }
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

/// Fractional bits of the sample grid: samples sit on a grid of `2^-SAMPLE_GRID_BITS` of the clip's
/// peak magnitude bound, which keeps every `f32` sample within `2^-16` of the peak exact (all 16-
/// and 24-bit PCM, and float audio down to -96 dB of its own peak).
const EXACT_RESAMPLE_SAMPLE_BITS: i32 = 40;
/// Fractional bits of the filter coefficient grid (`|coefficient| <= 1`).
const EXACT_RESAMPLE_COEFFICIENT_BITS: i32 = 62;
const EXACT_FILTER_WIDTH: f64 = 6.0;
const EXACT_ROLLOFF: f64 = 0.99;

/// Quantized strip target size in `i64` samples (256 KiB), keeping each strip L2-resident.
const EXACT_RESAMPLE_STRIP_SAMPLES: usize = 32_768;

/// Validates the exact resampler's kernel bounds without allocating, returning
/// `(orig_freq, new_freq, base_freq, width, kernel_len)`.
pub(super) fn exact_resample_kernel_bounds(
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<(usize, usize, f64, usize, usize), TransformError> {
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    let gcd = greatest_common_divisor(src_sample_rate, dst_sample_rate);
    let orig_freq = src_sample_rate / gcd;
    let new_freq = dst_sample_rate / gcd;
    let base_freq = orig_freq.min(new_freq) as f64 * EXACT_ROLLOFF;
    let width = (EXACT_FILTER_WIDTH * orig_freq as f64 / base_freq).ceil() as usize;
    // The shared bounds refuse an impractical rate before anything is built;
    // the kernel bound (`MAX_RESAMPLE_KERNEL_LEN`) also keeps `i128` sums under 2^114.
    let (kernel_len, _) =
        resample_kernel_size(src_sample_rate, dst_sample_rate, orig_freq, new_freq, width)?;
    Ok((orig_freq, new_freq, base_freq, width, kernel_len))
}

/// Test wrapper over [`bandlimited_resample_exact_into`] returning an owned `Vec`.
#[cfg(test)]
pub(super) fn bandlimited_resample_exact(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
) -> Result<Vec<f32>, TransformError> {
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples.is_empty() || src_sample_rate == dst_sample_rate {
        return Ok(samples.to_vec());
    }
    let target_len = ensure_resampled_within_cap(samples.len(), src_sample_rate, dst_sample_rate)?;
    exact_resample_kernel_bounds(src_sample_rate, dst_sample_rate)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(target_len)
        .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
    bandlimited_resample_exact_into(samples, src_sample_rate, dst_sample_rate, &mut output)?;
    Ok(output)
}

/// [`bandlimited_resample`]'s Hann-windowed sinc filter (width 6, rolloff 0.99)
/// evaluated on fixed-point `i64` grids in exact `i128` arithmetic and appended
/// directly into `output`, rounding each output to `f32` once. Because the
/// convolution computes one exact rational per output, every target and strip
/// layout yields bit-identical `f32` samples regardless of summation order.
pub(super) fn bandlimited_resample_exact_into(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    output: &mut Vec<f32>,
) -> Result<usize, TransformError> {
    bandlimited_resample_exact_into_with_strip(
        samples,
        src_sample_rate,
        dst_sample_rate,
        EXACT_RESAMPLE_STRIP_SAMPLES,
        output,
    )
}

fn bandlimited_resample_exact_into_with_strip(
    samples: &[f32],
    src_sample_rate: usize,
    dst_sample_rate: usize,
    strip_target_samples: usize,
    output: &mut Vec<f32>,
) -> Result<usize, TransformError> {
    if src_sample_rate == 0 || dst_sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio resampling rates must be positive".to_string(),
        ));
    }
    if samples.is_empty() || src_sample_rate == dst_sample_rate {
        output
            .try_reserve(samples.len())
            .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
        output.extend_from_slice(samples);
        return Ok(samples.len());
    }
    let target_len = ensure_resampled_within_cap(samples.len(), src_sample_rate, dst_sample_rate)?;
    let (orig_freq, new_freq, base_freq, width, kernel_len) =
        exact_resample_kernel_bounds(src_sample_rate, dst_sample_rate)?;

    let kernel = EXACT_KERNELS.get_or_build((orig_freq, new_freq), || {
        let orig_freq_f64 = orig_freq as f64;
        let new_freq_f64 = new_freq as f64;
        let scale = base_freq / orig_freq_f64;
        let coefficient_scale = 2f64.powi(EXACT_RESAMPLE_COEFFICIENT_BITS);
        build_polyphase_kernel(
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
        )
    })?;

    // Samples sit on the 2^-40 grid of the peak bound 2^peak_exponent.
    let Some(peak) = peak_abs_if_finite(samples) else {
        return Err(TransformError::ShapeError(
            "audio samples must be finite".to_string(),
        ));
    };
    let peak_exponent = frexp_exponent(peak);
    let sample_scale = 2f64.powi(EXACT_RESAMPLE_SAMPLE_BITS - peak_exponent);
    let output_scale =
        2f64.powi(peak_exponent - EXACT_RESAMPLE_SAMPLE_BITS - EXACT_RESAMPLE_COEFFICIENT_BITS);

    let total_blocks = samples.len().div_ceil(orig_freq);
    let strip_blocks = (strip_target_samples / orig_freq.max(1))
        .max(4)
        .min(total_blocks)
        .max(1);
    let strip_samples = (strip_blocks - 1) * orig_freq + kernel_len;
    let mut quantized: Vec<i64> = Vec::new();
    quantized
        .try_reserve_exact(strip_samples)
        .map_err(|error| reserve_refused("failed to allocate resample input", error))?;
    quantized.resize(strip_samples, 0);

    let out_start = output.len();
    output
        .try_reserve(target_len)
        .map_err(|error| reserve_refused("failed to allocate resampled audio", error))?;
    output.resize(out_start + target_len, 0.0);
    let dst = &mut output[out_start..out_start + target_len];

    let mut block0 = 0_usize;
    while block0 < total_blocks {
        let count = (total_blocks - block0).min(strip_blocks);
        let q_len = (count - 1) * orig_freq + kernel_len;
        let v_start = block0 * orig_freq;
        let v_end = v_start + q_len;
        let lead = width.saturating_sub(v_start).min(q_len);
        quantized[..lead].fill(0);
        let s_start = (v_start + lead).saturating_sub(width);
        let s_end = v_end.saturating_sub(width).min(samples.len());
        let mid = s_end.saturating_sub(s_start);
        if mid > 0 {
            quantize_exact_strip(
                &samples[s_start..s_end],
                sample_scale,
                &mut quantized[lead..lead + mid],
            );
        }
        quantized[lead + mid..q_len].fill(0);

        let out_off = block0 * new_freq;
        let out_end = (out_off + count * new_freq).min(target_len);
        convolve_exact_strip(
            &quantized[..q_len],
            &kernel,
            orig_freq,
            new_freq,
            count,
            output_scale,
            &mut dst[out_off..out_end],
        );
        block0 += count;
    }

    Ok(target_len)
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

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn quantize_exact_strip_avx2(src: &[f32], scale: f64, dst: &mut [i64]) {
    use std::arch::x86_64::{
        _mm256_castpd256_pd128, _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_mul_pd,
        _mm256_round_pd, _mm256_set1_pd, _mm_cvtsd_f64, _mm_round_sd, _mm_set_sd, _mm_setr_ps,
        _mm_unpackhi_pd, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    };

    const NEAREST_EVEN: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    let sc = _mm256_set1_pd(scale);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<4>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<4>();
    for (&[a, b, c, d], out) in s_chunks.iter().zip(d_chunks) {
        let v = _mm256_mul_pd(_mm256_cvtps_pd(_mm_setr_ps(a, b, c, d)), sc);
        let r = _mm256_round_pd::<NEAREST_EVEN>(v);
        let lo = _mm256_castpd256_pd128(r);
        let hi = _mm256_extractf128_pd::<1>(r);
        out[0] = _mm_cvtsd_f64(lo) as i64;
        out[1] = _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)) as i64;
        out[2] = _mm_cvtsd_f64(hi) as i64;
        out[3] = _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi)) as i64;
    }
    for (slot, &sample) in d_rem.iter_mut().zip(s_rem) {
        let v = _mm_set_sd(f64::from(sample) * scale);
        *slot = _mm_cvtsd_f64(_mm_round_sd::<NEAREST_EVEN>(v, v)) as i64;
    }
}

/// Scales finite samples onto the `2^40` grid using explicit ties-to-even (`vroundpd $0x08`).
#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn quantize_exact_strip(src: &[f32], scale: f64, dst: &mut [i64]) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    multiversion::target::match_target! {
        "x86_64+avx2" => quantize_exact_strip_avx2(src, scale, dst),
        _ => {
            for (slot, &sample) in dst.iter_mut().zip(src) {
                *slot = (f64::from(sample) * scale).round_ties_even() as i64;
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    for (slot, &sample) in dst.iter_mut().zip(src) {
        *slot = (f64::from(sample) * scale).round_ties_even() as i64;
    }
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
    if hi != 0 {
        let exp = 127 - hi.leading_zeros();
        let shift = exp - 52;
        let (top, up) = if shift < 64 {
            let top = (hi << (64 - shift)) | (lo >> shift);
            let rem = lo & ((1_u64 << shift) - 1);
            let half = 1_u64 << (shift - 1);
            (top, rem > half || (rem == half && (top & 1) != 0))
        } else {
            let s = shift - 64;
            let top = hi >> s;
            let up = if s == 0 {
                let half = 1_u64 << 63;
                lo > half || (lo == half && (top & 1) != 0)
            } else {
                let hi_rem = hi & ((1_u64 << s) - 1);
                let hi_half = 1_u64 << (s - 1);
                hi_rem > hi_half || (hi_rem == hi_half && (lo != 0 || (top & 1) != 0))
            };
            (top, up)
        };
        let mant = top + u64::from(up);
        let carry = mant >> 53;
        let final_exp = u64::from(exp) + carry + 1023;
        f64::from_bits(sign | (final_exp << 52) | ((mant >> carry) & ((1_u64 << 52) - 1)))
    } else {
        f64::from_bits((lo as f64).to_bits() | sign)
    }
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn convolve_exact_strip(
    quantized: &[i64],
    kernel: &PolyphaseKernel<i64>,
    orig_freq: usize,
    new_freq: usize,
    blocks: usize,
    output_scale: f64,
    out: &mut [f32],
) {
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
                span.tap_len as usize,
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
                span.tap_len as usize,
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

    /// A tap budget past `isize::MAX` bytes is refused without asking the allocator.
    #[test]
    fn a_refused_kernel_reservation_is_no_fault_of_the_clip() {
        let kernel = build_polyphase_kernel((1, usize::MAX), 1, 3, 0_i64, |_, _| 0);
        assert!(matches!(
            kernel,
            Err(TransformError::ReserveRefused(message))
                if message.starts_with("failed to allocate audio resample kernel: ")
        ));
    }

    /// A resample whose output exceeds the decoded cap (`SMG_AUDIO_MAX_DECODED_BYTES`, 256 MiB by
    /// default) is refused before any output is built, by both resamplers: 4,200 samples at 1 Hz
    /// pass it at 16 kHz. A short clip at that rate still resamples.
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
            // The refusal names what it measured: the resampled payload.
            assert!(
                error
                    .to_string()
                    .starts_with("resampled audio payload is 268800000 bytes"),
                "{error}"
            );
        }
        // A decoded clip over the cap is refused in the words it had.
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

    /// A corrupt header rate sizes the single-precision kernel too: 2 147 491 648 Hz to 16 kHz
    /// reduces to 33 554 557 : 250 (35 M coefficients a phase). The bound refuses it before
    /// anything is built, as it does 44 056 Hz (5 507 : 2 000, 5 541 coefficients), which is
    /// refused for 24 kHz too, and 15 999 Hz (16 013 coefficients, a 256 M table).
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
        // The rates audio is stored at resample to the 16 kHz frontends; so do the odd ones real
        // headers carry: 47 952 Hz (the 48 kHz NTSC pull-down, 2 997 : 1 000) with the longest
        // kernel of them, 3 035 coefficients, and the hi-res rates up to DSD512 as the external
        // decoder renders it (705 600, 768 000, 1 411 200 and 2 822 400 Hz: 977, 630, 1 511 and 3
        // 022 coefficients).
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
        // 23 999 Hz shares no factor with 24 000 (24 013 coefficients, over half a billion in the
        // table); 23 994 Hz reduces to 3 999 : 4 000 (4 013 coefficients, a 16 M table); 44 056 Hz,
        // the 44.1 kHz NTSC pull-down, to 5 507 : 3 000 (5 531 coefficients, a 16.6 M table). All
        // three are refused before anything is built.
        for rate in [23_999, 23_994, 44_056] {
            let error = bandlimited_resample_exact(&[0.25; 48], rate, 24_000).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("no resampling kernel of a practical size"),
                "{rate} Hz: {error}"
            );
        }
        // The rates audio is stored at stay inside both bounds (the longest kernel among the common
        // ones is 176.4 kHz's, the largest table 11.025 kHz's), and so do 5 512 Hz (legacy 5.5
        // kHz), 47 952 Hz (the 48 kHz NTSC pull-down, 1 025 coefficients) and the hi-res rates up
        // to DSD512 as the external decoder renders it (505, 420, 1 008 and 2 014 coefficients).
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
            // The single-precision kernel's own rounding reaches 1e-5 on the
            // long 44.1 kHz kernel; the two agree to that.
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
        // Scaling the input scales the output exactly: the grid follows the peak.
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

    /// The rows of [`convolve_rows`] equal the plain loop bit for bit for the ratios and half
    /// widths of 44.1, 48 and 8 kHz to 16 kHz and of 16 to 24 kHz, at lengths around one block and
    /// one row. A processor without AVX2 and FMA runs the plain loop alone and has nothing to
    /// compare.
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

    /// Pins bit-exact tap order, tile/row boundaries, and leading/trailing strand
    /// zero fills in [`convolve_rows`] against [`convolve_blocks`].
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

    /// Pins exact output capacity on `bandlimited_resample` for `new_freq == 1`
    /// and multi-phase rate pairs.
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
    fn compacted_resample_matches_full_block_rows_bit_for_bit() {
        use super::{
            greatest_common_divisor, EXACT_RESAMPLE_COEFFICIENT_BITS, EXACT_RESAMPLE_SAMPLE_BITS,
            PI, PI_F32,
        };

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

            let base64 = orig.min(new) as f64 * 0.99;
            let w64 = (6.0 * orig as f64 / base64).ceil() as usize;
            let len64 = 2 * w64 + orig;
            let exp = frexp_exponent(sig.iter().fold(0.0f32, |p, &s| p.max(s.abs())));
            let s_scale = 2f64.powi(EXACT_RESAMPLE_SAMPLE_BITS - exp);
            let out_scale =
                2f64.powi(exp - EXACT_RESAMPLE_SAMPLE_BITS - EXACT_RESAMPLE_COEFFICIENT_BITS);
            let c_scale = 2f64.powi(EXACT_RESAMPLE_COEFFICIENT_BITS);
            let mut pad64 = vec![0_i64; sig.len() + len64];
            for (slot, &s) in pad64[w64..w64 + sig.len()].iter_mut().zip(&sig) {
                *slot = (f64::from(s) * s_scale).round_ties_even() as i64;
            }
            let ref64: Vec<f32> = (0..out_len)
                .map(|i| {
                    let (win, p) = (&pad64[(i / new) * orig..][..len64], (i % new) as f64);
                    let acc: i128 = win
                        .iter()
                        .enumerate()
                        .map(|(k, &s)| {
                            let t = (((k as f64 - w64 as f64) / orig as f64 - p / new as f64)
                                * base64)
                                .clamp(-6.0, 6.0);
                            let r = t * PI;
                            let sinc = if r == 0.0 { 1.0 } else { r.sin() / r };
                            let w = (t * PI / 6.0 / 2.0).cos().powi(2);
                            let c = (sinc * w * (base64 / orig as f64) * c_scale).round_ties_even();
                            i128::from(c as i64) * i128::from(s)
                        })
                        .sum();
                    ((acc as f64) * out_scale) as f32
                })
                .collect();
            assert_eq!(
                bits(&bandlimited_resample_exact(&sig, src, dst).unwrap()),
                bits(&ref64),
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
            (1_i128 << 64) - 1,
            1_i128 << 64,
            (1_i128 << 64) + 1,
        ];
        for bits in [
            53_u32, 54, 63, 64, 65, 105, 106, 107, 115, 116, 117, 126, 127,
        ] {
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
            let mut whole = Vec::new();
            super::bandlimited_resample_exact_into_with_strip(
                &input,
                src_rate,
                dst_rate,
                n + 10_000,
                &mut whole,
            )
            .unwrap();
            for strip_target in [1_usize, 4, 16, 150] {
                let mut striped = Vec::new();
                super::bandlimited_resample_exact_into_with_strip(
                    &input,
                    src_rate,
                    dst_rate,
                    strip_target,
                    &mut striped,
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

    /// Pins zero-rate refusal in `exact_resample_kernel_bounds` without panic.
    #[test]
    fn exact_resample_kernel_bounds_rejects_zero_rates() {
        for (src, dst) in [(0, 24_000), (24_000, 0), (0, 0)] {
            let err = super::exact_resample_kernel_bounds(src, dst).unwrap_err();
            assert!(
                matches!(err, TransformError::ShapeError(ref msg) if msg.contains("positive")),
                "({src}, {dst}): unexpected error {err}"
            );
        }
    }
}
