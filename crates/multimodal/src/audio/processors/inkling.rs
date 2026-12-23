//! Inkling audio preprocessing: decode, resample, raise quiet signals to the RMS floor, log-mel,
//! then quantize to dMel bin ids stored as f32.

use std::{
    borrow::Cow,
    fmt,
    sync::{Arc, OnceLock},
};

use ndarray::Array2;
use rustfft::{num_complex::Complex32, Fft, FftPlanner};

use crate::{
    audio::{
        transforms::{bandlimited_resample, hann_window, mel_bands, mel_basis},
        AudioPreProcessor, DecodedAudio,
    },
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    error::TransformError,
    types::AudioClip,
};

#[derive(Debug, Clone)]
pub struct InklingAudioEncoderParams {
    pub sample_rate: usize,
    pub window_size_multiplier: f64,
    pub n_fft: Option<usize>,
    pub n_mels: usize,
    pub num_dmel_bins: usize,
    pub dmel_min_value: f64,
    pub dmel_max_value: f64,
    pub audio_token_duration_s: f64,
    pub audio_rms_norm_floor: f64,
}

impl Default for InklingAudioEncoderParams {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            window_size_multiplier: 2.0,
            n_fft: None,
            n_mels: 80,
            num_dmel_bins: 16,
            dmel_min_value: -7.0,
            dmel_max_value: 2.0,
            audio_token_duration_s: 0.05,
            audio_rms_norm_floor: 0.01,
        }
    }
}

impl InklingAudioEncoderParams {
    pub(crate) fn from_model_config(config: &serde_json::Value) -> Self {
        let mut params = Self::default();
        let Some(audio_config) = config.get("audio_config") else {
            return params;
        };
        if let Some(v) = audio_config.get("n_mel_bins").and_then(|v| v.as_u64()) {
            params.n_mels = v as usize;
        }
        if let Some(v) = audio_config.get("mel_vocab_size").and_then(|v| v.as_u64()) {
            params.num_dmel_bins = v as usize;
        }
        if let Some(v) = audio_config.get("dmel_min_value").and_then(|v| v.as_f64()) {
            params.dmel_min_value = v;
        }
        if let Some(v) = audio_config.get("dmel_max_value").and_then(|v| v.as_f64()) {
            params.dmel_max_value = v;
        }
        if let Some(v) = audio_config
            .get("audio_rms_norm_floor")
            .and_then(|v| v.as_f64())
        {
            params.audio_rms_norm_floor = v;
        }
        params
    }

    fn hop_length(&self) -> Result<usize, TransformError> {
        exact_sample_count(
            self.audio_token_duration_s * self.sample_rate as f64,
            "audio_token_duration_s * sample_rate",
        )
    }

    fn window_size(&self) -> Result<usize, TransformError> {
        exact_sample_count(
            self.audio_token_duration_s * self.window_size_multiplier * self.sample_rate as f64,
            "audio_token_duration_s * window_size_multiplier * sample_rate",
        )
    }
}

const FRAMES_PER_CHUNK: usize = 32;
const FFT_BATCH_FRAMES: usize = 1;
const _: () = assert!(FFT_BATCH_FRAMES > 0 && FFT_BATCH_FRAMES <= FRAMES_PER_CHUNK);

/// Thirty-two frame lanes for one FFT bin, aligned to a cache line for AVX2.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct ChunkFrames([f32; FRAMES_PER_CHUNK]);

#[derive(Clone, Copy)]
struct DmelQuant {
    active: bool,
    min_value: f64,
    max_value: f64,
    span: f64,
    max_bin: f64,
}

impl DmelQuant {
    fn from_params(params: &InklingAudioEncoderParams) -> Self {
        let span = params.dmel_max_value - params.dmel_min_value;
        Self {
            active: params.num_dmel_bins > 1 && (span > 0.0 || span.is_nan()),
            min_value: params.dmel_min_value,
            max_value: params.dmel_max_value,
            span,
            max_bin: params.num_dmel_bins.saturating_sub(1) as f64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InklingAudioProcessor {
    params: InklingAudioEncoderParams,
    frontend: OnceLock<Arc<DmelFrontend>>,
}

impl Default for InklingAudioProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl InklingAudioProcessor {
    pub fn new() -> Self {
        Self::with_params(InklingAudioEncoderParams::default())
    }

    fn with_params(params: InklingAudioEncoderParams) -> Self {
        Self {
            params,
            frontend: OnceLock::new(),
        }
    }

    pub(crate) fn from_model_config(config: &serde_json::Value) -> Self {
        Self::with_params(InklingAudioEncoderParams::from_model_config(config))
    }

    /// The dMel bin ids of a batch of decoded clips, `[tokens, n_mels]` over the clips in order.
    pub fn preprocess_decoded_clips(
        &self,
        clips: &[&DecodedAudio],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(clips)?;
        let frontend = self.frontend()?;
        let mut waveforms: Vec<Cow<'_, [f32]>> = Vec::with_capacity(clips.len());
        for clip in clips {
            waveforms.push(self.at_frontend_rate(clip)?);
        }
        let n_mels = self.params.n_mels;
        let frame_counts: Vec<usize> = waveforms
            .iter()
            .map(|waveform| frontend.frame_count(waveform.len()))
            .collect();
        let total_tokens = frame_counts
            .iter()
            .try_fold(0_usize, |sum, frames| sum.checked_add(*frames))
            .ok_or_else(|| {
                TransformError::ShapeError("Inkling dMel token count overflow".to_string())
            })?;
        let values = total_tokens.checked_mul(n_mels).ok_or_else(|| {
            TransformError::ShapeError("Inkling dMel bin count overflow".to_string())
        })?;
        validate_rms_floor(self.params.audio_rms_norm_floor)?;
        let mut scratch = DmelScratch::new(frontend);
        let mut all_bins = vec![0.0_f32; values];
        let mut token_counts = Vec::with_capacity(clips.len());
        let mut item_sizes = Vec::with_capacity(clips.len());
        let mut tokens_per_item = Vec::with_capacity(clips.len());
        let mut written = 0;
        for (waveform, &frames) in waveforms.iter().zip(&frame_counts) {
            let out = &mut all_bins[written..written + frames * n_mels];
            frontend.dmel_bins_into(waveform, &self.params, &mut scratch, out)?;
            written += frames * n_mels;
            token_counts.push(frames);
            tokens_per_item.push(frames as i64);
            item_sizes.push((n_mels as u32, frames as u32));
        }

        let encoder_input =
            Array2::from_shape_vec((total_tokens, n_mels), all_bins).map_err(|e| {
                TransformError::ShapeError(format!(
                    "failed to create Inkling audio encoder input [{total_tokens}, {n_mels}]: {e}"
                ))
            })?;

        Ok(
            PreprocessedEncoderInputs::new(encoder_input, token_counts, item_sizes).with_extra(
                "tokens_per_item",
                ModelSpecificValue::int_1d(tokens_per_item),
            ),
        )
    }

    #[cfg(test)]
    fn preprocess_decoded(&self, decoded: &DecodedAudio) -> Result<Array2<f32>, TransformError> {
        let frontend = self.frontend()?;
        let waveform = self.at_frontend_rate(decoded)?;
        let frames = frontend.frame_count(waveform.len());
        let n_mels = self.params.n_mels;
        let mut scratch = DmelScratch::new(frontend);
        let mut bins = vec![0.0_f32; frames * n_mels];
        frontend.dmel_bins_into(&waveform, &self.params, &mut scratch, &mut bins)?;
        Array2::from_shape_vec((frames, n_mels), bins).map_err(|e| {
            TransformError::ShapeError(format!(
                "failed to create Inkling dMel bins [{frames}, {n_mels}]: {e}"
            ))
        })
    }

    fn at_frontend_rate<'a>(
        &self,
        decoded: &'a DecodedAudio,
    ) -> Result<Cow<'a, [f32]>, TransformError> {
        if decoded.sample_rate == 0 {
            return Err(TransformError::ShapeError(
                "decoded audio sample rate must be positive".to_string(),
            ));
        }
        if decoded.samples.is_empty() {
            return Err(TransformError::ShapeError(
                "decoded audio contains no samples".to_string(),
            ));
        }
        if decoded.sample_rate == self.params.sample_rate {
            Ok(Cow::Borrowed(decoded.samples.as_slice()))
        } else {
            Ok(Cow::Owned(bandlimited_resample(
                &decoded.samples,
                decoded.sample_rate,
                self.params.sample_rate,
            )?))
        }
    }

    fn frontend(&self) -> Result<&Arc<DmelFrontend>, TransformError> {
        if let Some(frontend) = self.frontend.get() {
            return Ok(frontend);
        }
        let built = Arc::new(DmelFrontend::build(&self.params)?);
        Ok(self.frontend.get_or_init(|| built))
    }
}

impl AudioPreProcessor for InklingAudioProcessor {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let decoded: Vec<&DecodedAudio> = clips.iter().map(|clip| clip.decoded()).collect();
        self.preprocess_decoded_clips(&decoded)
    }
}

fn exact_sample_count(value: f64, name: &str) -> Result<usize, TransformError> {
    let rounded = value.round();
    if (value - rounded).abs() > 1e-6 {
        return Err(TransformError::ShapeError(format!(
            "{name} must resolve to an integer sample count, got {value}"
        )));
    }
    if rounded <= 0.0 {
        return Err(TransformError::ShapeError(format!(
            "{name} must be positive, got {rounded}"
        )));
    }
    Ok(rounded as usize)
}

fn validate_rms_floor(floor: f64) -> Result<(), TransformError> {
    if !floor.is_finite() || floor < 0.0 {
        return Err(TransformError::ShapeError(format!(
            "audio_rms_norm_floor must be finite and non-negative, got {floor}"
        )));
    }
    Ok(())
}

fn rms_norm_scale(samples: &[f32], floor: f64) -> Result<Option<f64>, TransformError> {
    validate_rms_floor(floor)?;
    if floor == 0.0 {
        return Ok(None);
    }
    let mean_square = samples
        .iter()
        .map(|&sample| {
            let sample = f64::from(sample);
            sample * sample
        })
        .sum::<f64>()
        / samples.len() as f64;
    let rms = mean_square.sqrt();
    if rms > 0.0 && rms < floor {
        Ok(Some(floor / rms))
    } else {
        Ok(None)
    }
}

struct DmelFrontend {
    hop_length: usize,
    window_size: usize,
    n_fft: usize,
    fft_bins: usize,
    window: Vec<f32>,
    filters: Vec<f32>,
    /// Per filter, the half-open bin range outside which its weight is zero.
    bands: Vec<(usize, usize)>,
    fft: Arc<dyn Fft<f32>>,
}

impl fmt::Debug for DmelFrontend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DmelFrontend")
            .field("hop_length", &self.hop_length)
            .field("window_size", &self.window_size)
            .field("n_fft", &self.n_fft)
            .field("filters", &self.bands.len())
            .finish()
    }
}

struct DmelScratch {
    frames: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    mag_cols: Vec<ChunkFrames>,
}

impl DmelScratch {
    fn new(frontend: &DmelFrontend) -> Self {
        Self {
            frames: vec![Complex32::new(0.0, 0.0); FFT_BATCH_FRAMES * frontend.n_fft],
            fft_scratch: vec![Complex32::new(0.0, 0.0); frontend.fft.get_inplace_scratch_len()],
            mag_cols: vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); frontend.fft_bins],
        }
    }
}

impl DmelFrontend {
    fn build(params: &InklingAudioEncoderParams) -> Result<Self, TransformError> {
        if params.n_mels == 0 || params.num_dmel_bins == 0 {
            return Err(TransformError::ShapeError(
                "n_mels and num_dmel_bins must be positive".to_string(),
            ));
        }
        let hop_length = params.hop_length()?;
        let window_size = params.window_size()?;
        let n_fft = params.n_fft.unwrap_or(window_size);
        if n_fft < window_size {
            return Err(TransformError::ShapeError(format!(
                "n_fft ({n_fft}) must be greater than or equal to window_size ({window_size})"
            )));
        }
        if hop_length == 0 || window_size == 0 {
            return Err(TransformError::ShapeError(
                "hop length and window size must be positive".to_string(),
            ));
        }
        let fft_bins = n_fft / 2 + 1;
        let filters = mel_basis(params.sample_rate, n_fft, params.n_mels);
        let bands = mel_bands(&filters, params.n_mels, fft_bins);
        Ok(Self {
            hop_length,
            window_size,
            n_fft,
            fft_bins,
            window: hann_window(window_size),
            filters,
            bands,
            fft: FftPlanner::<f32>::new().plan_fft_forward(n_fft),
        })
    }

    fn padding(&self, samples: usize) -> (usize, usize) {
        let right_pad = samples.div_ceil(self.hop_length) * self.hop_length - samples;
        let left_pad = self.n_fft.saturating_sub(self.hop_length);
        (left_pad, left_pad + samples + right_pad)
    }

    fn frame_count(&self, samples: usize) -> usize {
        let (_, padded_len) = self.padding(samples);
        (padded_len - self.n_fft) / self.hop_length + 1
    }

    /// Must match the frame-by-frame computation bit for bit: the same window, FFT, magnitude term,
    /// product in the same bin order and quantization.
    fn dmel_bins_into(
        &self,
        samples: &[f32],
        params: &InklingAudioEncoderParams,
        scratch: &mut DmelScratch,
        out: &mut [f32],
    ) -> Result<(), TransformError> {
        let rms_scale = rms_norm_scale(samples, params.audio_rms_norm_floor)?;
        let (left_pad, padded_len) = self.padding(samples.len());
        let n_fft = self.n_fft;
        let fft_bins = self.fft_bins;
        let n_mels = params.n_mels;
        let frame_count = (padded_len - n_fft) / self.hop_length + 1;
        if out.len() != frame_count * n_mels {
            return Err(TransformError::ShapeError(format!(
                "Inkling dMel output holds {} values, {} needed",
                out.len(),
                frame_count * n_mels
            )));
        }
        let quant = DmelQuant::from_params(params);
        if params.dmel_min_value <= params.dmel_max_value && !quant.active {
            out.fill(0.0);
            return Ok(());
        }
        let mut frame = 0;
        while frame < frame_count {
            let count = FRAMES_PER_CHUNK.min(frame_count - frame);
            let mut chunk_finite = true;
            let mag_cols = &mut scratch.mag_cols[..fft_bins];
            let mut k = 0;
            while k < count {
                let take = FFT_BATCH_FRAMES.min(count - k);
                let sub_frames = &mut scratch.frames[..take * n_fft];
                window_chunk(
                    samples,
                    left_pad,
                    rms_scale,
                    self.hop_length,
                    &self.window,
                    n_fft,
                    frame + k,
                    sub_frames,
                );
                self.fft
                    .process_with_scratch(sub_frames, &mut scratch.fft_scratch);
                chunk_finite &= fill_mag_cols_sub(sub_frames, mag_cols, k, n_fft, fft_bins);
                k += take;
            }
            dmel_from_mag_cols(
                mag_cols,
                count,
                chunk_finite,
                &self.filters,
                &self.bands,
                fft_bins,
                quant,
                &mut out[frame * n_mels..(frame + count) * n_mels],
            );
            frame += count;
        }
        Ok(())
    }
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
#[expect(
    clippy::too_many_arguments,
    reason = "window geometry and output slice are passed flat to keep the AVX2 clone self-contained"
)]
fn window_chunk(
    samples: &[f32],
    left_pad: usize,
    rms_scale: Option<f64>,
    hop_length: usize,
    window: &[f32],
    n_fft: usize,
    frame_start: usize,
    frames_out: &mut [Complex32],
) {
    let window_size = window.len();
    for (k, frame_dst) in frames_out.chunks_exact_mut(n_fft).enumerate() {
        let start = (frame_start + k) * hop_length;
        let (windowed, rest) = frame_dst.split_at_mut(window_size);
        if let Some(src) = start
            .checked_sub(left_pad)
            .and_then(|offset| samples.get(offset..offset.checked_add(window_size)?))
        {
            if let Some(scale) = rms_scale {
                for (slot, (&sample, &weight)) in windowed.iter_mut().zip(src.iter().zip(window)) {
                    let scaled = (f64::from(sample) * scale) as f32;
                    *slot = Complex32::new(scaled * weight, 0.0);
                }
            } else {
                for (slot, (&sample, &weight)) in windowed.iter_mut().zip(src.iter().zip(window)) {
                    *slot = Complex32::new(sample * weight, 0.0);
                }
            }
        } else {
            let lead = left_pad.saturating_sub(start).min(window_size);
            windowed[..lead].fill(Complex32::new(0.0, 0.0));
            if lead < window_size {
                let sample_start = (start + lead) - left_pad;
                let avail = samples
                    .len()
                    .saturating_sub(sample_start)
                    .min(window_size - lead);
                let src = &samples[sample_start..sample_start + avail];
                let win = &window[lead..lead + avail];
                let dst = &mut windowed[lead..lead + avail];
                if let Some(scale) = rms_scale {
                    for (slot, (&sample, &weight)) in dst.iter_mut().zip(src.iter().zip(win)) {
                        let scaled = (f64::from(sample) * scale) as f32;
                        *slot = Complex32::new(scaled * weight, 0.0);
                    }
                } else {
                    for (slot, (&sample, &weight)) in dst.iter_mut().zip(src.iter().zip(win)) {
                        *slot = Complex32::new(sample * weight, 0.0);
                    }
                }
                windowed[lead + avail..].fill(Complex32::new(0.0, 0.0));
            }
        }
        if !rest.is_empty() {
            rest.fill(Complex32::new(0.0, 0.0));
        }
    }
}

fn dmel_chunk_shapes_ok(
    mag_cols_len: usize,
    fft_bins: usize,
    count: usize,
    n_mels: usize,
    out_len: usize,
) -> bool {
    n_mels > 0 && mag_cols_len >= fft_bins && count <= FRAMES_PER_CHUNK && out_len == count * n_mels
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
fn fill_mag_cols_sub(
    frames: &[Complex32],
    mag_cols: &mut [ChunkFrames],
    k_start: usize,
    n_fft: usize,
    fft_bins: usize,
) -> bool {
    let sub_count = frames.len() / n_fft;
    assert!(
        fft_bins <= n_fft
            && frames.len().is_multiple_of(n_fft)
            && k_start
                .checked_add(sub_count)
                .is_some_and(|end| end <= FRAMES_PER_CHUNK),
        "fill_mag_cols_sub shape mismatch"
    );
    let mag_cols = &mut mag_cols[..fft_bins];
    let mut sub_finite = true;
    for j in 0..sub_count {
        let k = k_start + j;
        let bins = &frames[j * n_fft..j * n_fft + fft_bins];
        for b in 0..fft_bins {
            let bin = bins[b];
            let m = bin.re.mul_add(bin.re, bin.im * bin.im).max(1e-10).sqrt();
            mag_cols[b].0[k] = m;
            sub_finite &= m.is_finite();
        }
    }
    sub_finite
}

/// Caller must have written `mag_cols[..fft_bins].0[..count]` for this chunk and
/// pass `chunk_finite == true` only when all of those lanes are finite.
#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
#[expect(
    clippy::too_many_arguments,
    reason = "scratch slices, filter bank, and quantization bounds stay flat for the AVX2+FMA clone"
)]
fn dmel_from_mag_cols(
    mag_cols: &mut [ChunkFrames],
    count: usize,
    chunk_finite: bool,
    filters: &[f32],
    bands: &[(usize, usize)],
    fft_bins: usize,
    quant: DmelQuant,
    out_chunk: &mut [f32],
) {
    let n_mels = bands.len();
    let shapes_ok = dmel_chunk_shapes_ok(mag_cols.len(), fft_bins, count, n_mels, out_chunk.len());
    debug_assert!(shapes_ok);
    let Some(mag_cols) = mag_cols.get_mut(..fft_bins).filter(|_| shapes_ok) else {
        return;
    };
    if count < FRAMES_PER_CHUNK {
        for col in mag_cols.iter_mut() {
            col.0[count..].fill(0.0);
        }
    }

    let (min_v, max_v, span, max_bin) =
        (quant.min_value, quant.max_value, quant.span, quant.max_bin);
    for (mel, &band) in bands.iter().enumerate() {
        // Full-row fallback keeps `0.0 * inf = NaN` without changing finite lanes.
        let (first, last) = if chunk_finite { band } else { (0, fft_bins) };
        let (Some(weights), Some(cols)) = (
            filters.get(mel * fft_bins + first..mel * fft_bins + last),
            mag_cols.get(first..last),
        ) else {
            continue;
        };
        let mut acc = ChunkFrames([0.0_f32; FRAMES_PER_CHUNK]);
        let len = weights.len().min(cols.len());
        let weights = &weights[..len];
        let cols = &cols[..len];
        for i in 0..len {
            let weight = weights[i];
            let col = &cols[i].0;
            for lane in 0..FRAMES_PER_CHUNK {
                acc.0[lane] += weight * col[lane];
            }
        }
        let mut logs = [0.0_f64; FRAMES_PER_CHUNK];
        for lane in 0..count {
            logs[lane] = f64::from(acc.0[lane].max(1e-10).log10()).clamp(min_v, max_v);
        }
        let mut quantized = [0.0_f32; FRAMES_PER_CHUNK];
        if quant.active {
            if min_v.is_finite() && max_v.is_finite() && span.is_finite() && max_bin <= 16_777_216.0
            {
                for lane in 0..FRAMES_PER_CHUNK {
                    let scaled = (logs[lane] - min_v) / span * max_bin;
                    quantized[lane] = ((scaled - 0.5).ceil().clamp(0.0, max_bin) + 0.0) as f32;
                }
            } else {
                for lane in 0..FRAMES_PER_CHUNK {
                    let scaled = (logs[lane] - min_v) / span * max_bin;
                    quantized[lane] = (scaled - 0.5).ceil().clamp(0.0, max_bin) as usize as f32;
                }
            }
        }
        for lane in 0..count {
            out_chunk[lane * n_mels + mel] = quantized[lane];
        }
    }
}

#[cfg(test)]
fn mag_and_dmel_chunk(
    frames: &[Complex32],
    mag_cols: &mut [ChunkFrames],
    filters: &[f32],
    bands: &[(usize, usize)],
    n_fft: usize,
    quant: DmelQuant,
    out_chunk: &mut [f32],
) {
    let fft_bins = n_fft / 2 + 1;
    let count = (frames.len() / n_fft).min(FRAMES_PER_CHUNK);
    let mut chunk_finite = true;
    let mut sub = 0;
    while sub < count {
        let step = FFT_BATCH_FRAMES.min(count - sub);
        chunk_finite &= fill_mag_cols_sub(
            &frames[sub * n_fft..(sub + step) * n_fft],
            mag_cols,
            sub,
            n_fft,
            fft_bins,
        );
        sub += step;
    }
    dmel_from_mag_cols(
        mag_cols,
        count,
        chunk_finite,
        filters,
        bands,
        fft_bins,
        quant,
        out_chunk,
    );
}

#[cfg(test)]
fn normalize_audio_rms(samples: &mut [f32], floor: f64) -> Result<(), TransformError> {
    if let Some(scale) = rms_norm_scale(samples, floor)? {
        for sample in samples {
            *sample = (f64::from(*sample) * scale) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
fn quantize_dmel(value: f64, params: &InklingAudioEncoderParams) -> usize {
    if params.num_dmel_bins <= 1 {
        return 0;
    }
    let span = params.dmel_max_value - params.dmel_min_value;
    if span <= 0.0 {
        return 0;
    }
    let scaled = (value - params.dmel_min_value) / span * (params.num_dmel_bins - 1) as f64;
    // Nearest-bin selection keeps the lower bin on an exact tie.
    (scaled - 0.5)
        .ceil()
        .clamp(0.0, (params.num_dmel_bins - 1) as f64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support;

    #[test]
    fn rejects_empty_or_invalid_rate_audio() {
        let processor = InklingAudioProcessor::new();
        assert!(matches!(
            processor.preprocess_decoded_clips(&[]),
            Err(TransformError::EmptyBatch)
        ));
        let empty = DecodedAudio {
            samples: Vec::new(),
            sample_rate: 16_000,
        };
        assert!(matches!(
            processor.preprocess_decoded_clips(&[&empty]),
            Err(TransformError::ShapeError(msg)) if msg == "decoded audio contains no samples"
        ));
        let zero_rate = DecodedAudio {
            samples: vec![0.0],
            sample_rate: 0,
        };
        assert!(matches!(
            processor.preprocess_decoded_clips(&[&zero_rate]),
            Err(TransformError::ShapeError(msg)) if msg == "decoded audio sample rate must be positive"
        ));
    }

    #[test]
    fn model_config_overrides_audio_shape_params() {
        let config = serde_json::json!({
            "audio_config": {
                "n_mel_bins": 8,
                "mel_vocab_size": 4,
                "dmel_min_value": -5.0,
                "dmel_max_value": 1.0,
                "audio_rms_norm_floor": 0.02
            }
        });
        let processor = InklingAudioProcessor::from_model_config(&config);
        assert_eq!(processor.params.n_mels, 8);
        assert_eq!(processor.params.num_dmel_bins, 4);
        assert_eq!(processor.params.dmel_min_value, -5.0);
        assert_eq!(processor.params.dmel_max_value, 1.0);
        assert_eq!(processor.params.audio_rms_norm_floor, 0.02);
    }

    fn seeded_signal(scale: f32) -> Vec<f32> {
        (0..1600)
            .map(|i| {
                let raw = (i * 73 + 17 * 977) % 65_536 - 32_768;
                raw as f32 / 32_768.0 * scale
            })
            .collect()
    }

    #[test]
    fn quiet_nonzero_audio_is_normalized_to_rms_floor() {
        let processor = InklingAudioProcessor::new();
        let very_quiet = processor
            .preprocess_decoded(&DecodedAudio {
                samples: seeded_signal(0.001),
                sample_rate: 16_000,
            })
            .unwrap();
        let less_quiet = processor
            .preprocess_decoded(&DecodedAudio {
                samples: seeded_signal(0.004),
                sample_rate: 16_000,
            })
            .unwrap();

        assert_eq!(very_quiet, less_quiet);
    }

    #[test]
    fn rms_floor_leaves_silence_and_loud_audio_unchanged() {
        let processor = InklingAudioProcessor::new();
        let mut without_floor = processor.clone();
        without_floor.params.audio_rms_norm_floor = 0.0;

        for samples in [vec![0.0; 1600], seeded_signal(1.0)] {
            let with_floor = processor
                .preprocess_decoded(&DecodedAudio {
                    samples: samples.clone(),
                    sample_rate: 16_000,
                })
                .unwrap();
            let without_floor = without_floor
                .preprocess_decoded(&DecodedAudio {
                    samples,
                    sample_rate: 16_000,
                })
                .unwrap();
            assert_eq!(with_floor, without_floor);
        }
    }

    #[test]
    fn rejects_invalid_rms_floor() {
        let mut processor = InklingAudioProcessor::new();
        processor.params.audio_rms_norm_floor = -0.01;
        let clip = DecodedAudio {
            samples: vec![0.1; 800],
            sample_rate: 16_000,
        };
        assert!(matches!(
            processor.preprocess_decoded_clips(&[&clip]),
            Err(TransformError::ShapeError(msg))
                if msg == "audio_rms_norm_floor must be finite and non-negative, got -0.01"
        ));
    }

    fn frame_by_frame_reference(
        processor: &InklingAudioProcessor,
        decoded: &DecodedAudio,
    ) -> Result<Array2<f32>, TransformError> {
        let mut samples = if decoded.sample_rate == processor.params.sample_rate {
            decoded.samples.clone()
        } else {
            bandlimited_resample(
                &decoded.samples,
                decoded.sample_rate,
                processor.params.sample_rate,
            )?
        };
        normalize_audio_rms(&mut samples, processor.params.audio_rms_norm_floor)?;
        frame_by_frame_dmel_bins(&samples, &processor.params)
    }

    fn frame_by_frame_dmel_bins(
        samples: &[f32],
        params: &InklingAudioEncoderParams,
    ) -> Result<Array2<f32>, TransformError> {
        if params.n_mels == 0 || params.num_dmel_bins == 0 {
            return Err(TransformError::ShapeError(
                "n_mels and num_dmel_bins must be positive".to_string(),
            ));
        }

        let hop_length = params.hop_length()?;
        let window_size = params.window_size()?;
        let n_fft = params.n_fft.unwrap_or(window_size);
        if n_fft < window_size {
            return Err(TransformError::ShapeError(format!(
                "n_fft ({n_fft}) must be greater than or equal to window_size ({window_size})"
            )));
        }
        if samples.is_empty() {
            return Err(TransformError::ShapeError(
                "audio preprocessing requires at least one sample".to_string(),
            ));
        }

        let right_pad = samples.len().div_ceil(hop_length) * hop_length - samples.len();
        let left_pad = n_fft.saturating_sub(hop_length);
        let padded_len = left_pad + samples.len() + right_pad;
        let mut padded = vec![0.0_f32; padded_len];
        padded[left_pad..left_pad + samples.len()].copy_from_slice(samples);

        let frame_count = (padded_len - n_fft) / hop_length + 1;
        let fft_bins = n_fft / 2 + 1;
        let window = hann_window(window_size);
        let mel_basis = mel_basis(params.sample_rate, n_fft, params.n_mels);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut buffer = vec![Complex32::new(0.0, 0.0); n_fft];
        let mut magnitudes = vec![0.0_f32; fft_bins * frame_count];

        for frame in 0..frame_count {
            buffer.fill(Complex32::new(0.0, 0.0));
            let start = frame * hop_length;
            for i in 0..window_size {
                buffer[i].re = padded[start + i] * window[i];
            }
            fft.process(&mut buffer);
            for bin in 0..fft_bins {
                let value = buffer[bin];
                magnitudes[bin * frame_count + frame] =
                    (value.re.mul_add(value.re, value.im * value.im))
                        .max(1e-10)
                        .sqrt();
            }
        }

        let mut output = Vec::with_capacity(frame_count * params.n_mels);
        for frame in 0..frame_count {
            for mel in 0..params.n_mels {
                let basis_row = &mel_basis[mel * fft_bins..(mel + 1) * fft_bins];
                let mut value = 0.0_f32;
                for bin in 0..fft_bins {
                    value += basis_row[bin] * magnitudes[bin * frame_count + frame];
                }
                let log_mel = f64::from(value.max(1e-10).log10())
                    .clamp(params.dmel_min_value, params.dmel_max_value);
                output.push(quantize_dmel(log_mel, params) as f32);
            }
        }

        Array2::from_shape_vec((frame_count, params.n_mels), output).map_err(|e| {
            TransformError::ShapeError(format!(
                "failed to create Inkling dMel bins [{frame_count}, {}]: {e}",
                params.n_mels
            ))
        })
    }

    fn waveform_corpus() -> Vec<(String, DecodedAudio)> {
        test_support::waveform_corpus(&[
            1, 799, 800, 801, 1600, 16_000, 24_800, 25_600, 25_601, 26_400, 480_000,
        ])
    }

    fn assert_same_bits(name: &str, actual: &Array2<f32>, expected: &Array2<f32>) {
        assert_eq!(actual.shape(), expected.shape(), "{name}: shape");
        for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                a.to_bits() == e.to_bits(),
                "{name}: value {index} is {a} ({:#x}), the frame-by-frame computation gives {e} ({:#x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    #[test]
    fn the_batched_frontend_equals_the_frame_by_frame_computation_bit_for_bit() {
        let processor = InklingAudioProcessor::new();
        for (name, decoded) in waveform_corpus() {
            let actual = processor.preprocess_decoded(&decoded).expect(&name);
            let expected = frame_by_frame_reference(&processor, &decoded).expect(&name);
            assert_same_bits(&name, &actual, &expected);
        }
    }

    #[test]
    fn a_batch_equals_each_clip_alone_in_order() {
        let processor = InklingAudioProcessor::new();
        let corpus = waveform_corpus();
        let batch: Vec<&DecodedAudio> = corpus.iter().map(|(_, clip)| clip).collect();
        let inputs = processor.preprocess_decoded_clips(&batch).expect("batch");
        let values = inputs.encoder_input.as_f32();
        let rows = values.as_slice().expect("contiguous");
        let mut offset = 0;
        for ((name, clip), &tokens) in corpus.iter().zip(&inputs.feature_token_counts) {
            let alone = processor.preprocess_decoded(clip).expect(name);
            assert_eq!(alone.shape()[0], tokens, "{name}: tokens");
            let alone = alone.as_slice().expect("contiguous");
            assert_eq!(&rows[offset..offset + alone.len()], alone, "{name}: rows");
            offset += alone.len();
        }
        assert_eq!(offset, rows.len());
    }

    #[test]
    fn a_spectrum_that_overflows_takes_the_full_product_and_keeps_its_bits() {
        let processor = InklingAudioProcessor::new();
        let decoded = DecodedAudio {
            samples: (0..4_000)
                .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
                .collect(),
            sample_rate: 16_000,
        };
        let actual = processor
            .preprocess_decoded(&decoded)
            .expect("overflowing clip");
        let expected = frame_by_frame_reference(&processor, &decoded).expect("reference");
        assert_same_bits("overflowing clip", &actual, &expected);
    }

    #[test]
    fn a_processor_clone_shares_the_built_frontend() {
        let processor = InklingAudioProcessor::new();
        let clip = DecodedAudio {
            samples: seeded_signal(0.5),
            sample_rate: 16_000,
        };
        processor.preprocess_decoded(&clip).expect("first clip");
        let clone = processor.clone();
        assert!(Arc::ptr_eq(
            processor.frontend.get().expect("built"),
            clone.frontend.get().expect("shared")
        ));
    }

    #[inline(never)]
    fn baseline_fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    #[cfg_attr(
        target_arch = "x86_64",
        multiversion::multiversion(targets("x86_64+avx2+fma"))
    )]
    #[inline(never)]
    fn avx2_fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }

    #[test]
    fn window_chunk_matches_padded_reference_across_boundaries_and_rms_scale() {
        for (window_size, n_fft, hop_length) in [
            (1600usize, 1600usize, 800usize),
            (1600, 2048, 800),
            (1600, 4000, 800),
        ] {
            let window = hann_window(window_size);
            let left_pad = n_fft.saturating_sub(hop_length);
            for &len in &[1usize, 2, 799, 800, 801, 1599, 1600, 1601, 12_800, 12_801] {
                for &scale_amp in &[0.5_f32, 0.002_f32, 0.0_f32] {
                    let mut samples: Vec<f32> = (0..len)
                        .map(|i| {
                            if scale_amp == 0.0 {
                                if i % 2 == 0 {
                                    -0.0
                                } else {
                                    0.0
                                }
                            } else {
                                let raw = ((i * 73 + 17 * 977) % 65_536) as i32 - 32_768;
                                raw as f32 / 32_768.0 * scale_amp
                            }
                        })
                        .collect();
                    let right_pad = len.div_ceil(hop_length) * hop_length - len;
                    let padded_len = left_pad + len + right_pad;
                    let frame_count = (padded_len - n_fft) / hop_length + 1;
                    let rms_scale = rms_norm_scale(&samples, 0.01).unwrap();

                    let mut padded = vec![0.0_f32; padded_len];
                    padded[left_pad..left_pad + len].copy_from_slice(&samples);
                    normalize_audio_rms(&mut padded[left_pad..left_pad + len], 0.01).unwrap();

                    let mut got = vec![Complex32::new(1.0, 1.0); FRAMES_PER_CHUNK * n_fft];
                    let mut frame = 0;
                    while frame < frame_count {
                        let count = FRAMES_PER_CHUNK.min(frame_count - frame);
                        let slice = &mut got[..count * n_fft];
                        window_chunk(
                            &samples, left_pad, rms_scale, hop_length, &window, n_fft, frame, slice,
                        );
                        for k in 0..count {
                            let start = (frame + k) * hop_length;
                            let row = &slice[k * n_fft..(k + 1) * n_fft];
                            for i in 0..window_size {
                                let want = Complex32::new(padded[start + i] * window[i], 0.0);
                                assert_eq!(
                                    row[i].re.to_bits(),
                                    want.re.to_bits(),
                                    "re mismatch n_fft={n_fft} len={len} amp={scale_amp} f={} i={i}",
                                    frame + k
                                );
                                assert_eq!(row[i].im.to_bits(), want.im.to_bits());
                            }
                            for &z in &row[window_size..n_fft] {
                                assert_eq!(z.re.to_bits(), 0);
                                assert_eq!(z.im.to_bits(), 0);
                            }
                        }
                        frame += count;
                    }
                    samples.clear();
                }
            }
        }
    }

    #[test]
    fn mag_and_dmel_chunk_matches_scalar_reference_on_fma_ceil_and_nonfinite_edges() {
        let edges: &[f32] = &[
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            1e-20,
            1.000_000_1,
            -1.000_000_1,
            1e20,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xffc0_5678),
            f32::from_bits(0x7f80_0001),
        ];
        for &re in edges {
            for &im in edges {
                let b = baseline_fma(re, re, im * im);
                let h = avx2_fma(re, re, im * im);
                if b.is_nan() {
                    assert!(h.is_nan(), "NaN mismatch on re={re:?} im={im:?}");
                } else {
                    assert_eq!(
                        h.to_bits(),
                        b.to_bits(),
                        "fma bits differ on re={re:?} ({:#x}) im={im:?} ({:#x})",
                        re.to_bits(),
                        im.to_bits()
                    );
                }
                assert_eq!(
                    h.max(1e-10).sqrt().to_bits(),
                    b.max(1e-10).sqrt().to_bits(),
                    "mag bits differ on re={re:?} im={im:?}"
                );
            }
        }
        for &a in &[
            0.0_f32,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(1),
        ] {
            for &b in &[
                0.0_f32,
                -0.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
            ] {
                for &c in &[
                    0.0_f32,
                    -0.0,
                    1.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                ] {
                    let base_v = baseline_fma(a, b, c);
                    let head_v = avx2_fma(a, b, c);
                    if base_v.is_nan() {
                        assert!(head_v.is_nan(), "0*inf/NaN mismatch {a:?}*{b:?}+{c:?}");
                    } else {
                        assert_eq!(head_v.to_bits(), base_v.to_bits());
                    }
                }
            }
        }

        let params = InklingAudioEncoderParams::default();
        let frontend = DmelFrontend::build(&params).unwrap();
        let quant = DmelQuant::from_params(&params);
        let n_fft = frontend.n_fft;
        let fft_bins = frontend.fft_bins;
        let n_mels = params.n_mels;
        let c = FRAMES_PER_CHUNK;
        for &count in &[1usize, c / 4, c / 2 - 1, c / 2, c / 2 + 1, c - 1, c] {
            let mut frames = vec![Complex32::new(0.0, 0.0); count * n_fft];
            for k in 0..count {
                for b in 0..fft_bins {
                    let v = if k == 0 && b == 0 {
                        Complex32::new(f32::from_bits(0x3f80_0330), f32::from_bits(0x3e00_05d0))
                    } else if k == count - 1 && count >= 8 && b == 5 {
                        Complex32::new(1e30, -1e30)
                    } else {
                        let s = ((k * 131 + b * 37) % 1009) as f32 * 0.01 - 5.0;
                        Complex32::new(s, s * 0.37 - 0.13)
                    };
                    frames[k * n_fft + b] = v;
                }
            }
            let mut mag_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); fft_bins];
            let mut got = vec![-1.0_f32; count * n_mels];
            mag_and_dmel_chunk(
                &frames,
                &mut mag_cols,
                &frontend.filters,
                &frontend.bands,
                n_fft,
                quant,
                &mut got,
            );
            let mut want = vec![0.0_f32; count * n_mels];
            for k in 0..count {
                let spec = &frames[k * n_fft..k * n_fft + fft_bins];
                let mags: Vec<f32> = spec
                    .iter()
                    .map(|bin| {
                        baseline_fma(bin.re, bin.re, bin.im * bin.im)
                            .max(1e-10)
                            .sqrt()
                    })
                    .collect();
                for (b, &m) in mags.iter().enumerate() {
                    assert_eq!(
                        mag_cols[b].0[k].to_bits(),
                        m.to_bits(),
                        "mag bits count={count} k={k} b={b}"
                    );
                }
                let finite = mags.iter().all(|m| m.is_finite());
                for mel in 0..n_mels {
                    let (first, last) = if finite {
                        frontend.bands[mel]
                    } else {
                        (0, fft_bins)
                    };
                    let w = &frontend.filters[mel * fft_bins + first..mel * fft_bins + last];
                    let mut acc = 0.0_f32;
                    for (&wt, &m) in w.iter().zip(&mags[first..last]) {
                        acc += wt * m;
                    }
                    let lm = f64::from(acc.max(1e-10).log10())
                        .clamp(params.dmel_min_value, params.dmel_max_value);
                    want[k * n_mels + mel] = quantize_dmel(lm, &params) as f32;
                }
            }
            for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "count={count} idx={idx}");
            }
        }

        let tie_n_fft = 16usize;
        let tie_bins = tie_n_fft / 2 + 1;
        let mut tie_filters = vec![0.0_f32; tie_bins];
        tie_filters[0] = 1.0;
        let tie_bands = [(0usize, 1usize)];
        let mut tie_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); tie_bins];

        let mut tie_cases: Vec<(usize, f64, f64, f32)> = vec![
            // Unit mag & weight -> log10(1) = 0 -> scaled = 7.5 -> lower bin 7.
            (16, -1.0, 1.0, 7.0),
            // scaled = 0.25 -> ceil(-0.25) = -0.0 -> normalized to +0.0.
            (17, -1.0, 63.0, 0.0),
            // Wide max_bin > 2^24 takes the usize fallback with scaled = 2^23 + 0.5,
            // where both 2^23 and 2^23 + 1 are exact in f32 so upward ties show.
            ((1 << 24) + 2, -1.0, 1.0, 8_388_608.0),
            // Non-finite bounds make scaled NaN: fallback gives 0.0, fast path gives NaN.
            (16, f64::NEG_INFINITY, f64::INFINITY, 0.0),
        ];
        for k in 0..16usize {
            let min_v = -((2 * k + 1) as f64);
            let max_v = (31 - 2 * k) as f64;
            tie_cases.push((17, min_v, max_v, k as f32));
        }
        for &(num_bins, min_v, max_v, want_bin) in &tie_cases {
            let tie_params = InklingAudioEncoderParams {
                n_mels: 1,
                num_dmel_bins: num_bins,
                dmel_min_value: min_v,
                dmel_max_value: max_v,
                ..Default::default()
            };
            let tie_quant = DmelQuant::from_params(&tie_params);
            assert_eq!(
                (quantize_dmel(0.0, &tie_params) as f32).to_bits(),
                want_bin.to_bits()
            );
            for &count in &[1usize, FRAMES_PER_CHUNK] {
                let mut tie_frames = vec![Complex32::new(0.0, 0.0); count * tie_n_fft];
                for frame_idx in 0..count {
                    tie_frames[frame_idx * tie_n_fft] = Complex32::new(1.0, 0.0);
                }
                let mut tie_out = vec![-1.0_f32; count];
                mag_and_dmel_chunk(
                    &tie_frames,
                    &mut tie_cols,
                    &tie_filters,
                    &tie_bands,
                    tie_n_fft,
                    tie_quant,
                    &mut tie_out,
                );
                for (frame_idx, &got_bin) in tie_out.iter().enumerate() {
                    assert_eq!(
                        got_bin.to_bits(),
                        want_bin.to_bits(),
                        "tie mismatch bins={num_bins} [{min_v},{max_v}] count={count} k={frame_idx}"
                    );
                }
            }
        }

        let inf_proc = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
            dmel_min_value: f64::NEG_INFINITY,
            dmel_max_value: f64::INFINITY,
            ..Default::default()
        });
        let inf_clip = DecodedAudio {
            samples: seeded_signal(0.4),
            sample_rate: 16_000,
        };
        let inf_want = frame_by_frame_reference(&inf_proc, &inf_clip).unwrap();
        let inf_got = inf_proc
            .preprocess_decoded_clips(&[&inf_clip])
            .unwrap()
            .encoder_input
            .into_f32()
            .into_dimensionality::<ndarray::Ix2>()
            .unwrap();
        assert_same_bits("nonfinite_bounds_fallback", &inf_got, &inf_want);
    }

    #[test]
    fn chunk_boundaries_custom_nfft_and_inactive_quant_match_reference() {
        let proc_custom = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
            n_fft: Some(2048),
            ..Default::default()
        });
        for &len in &[1usize, 800, 12_000, 12_800, 12_801, 25_600, 26_400] {
            let decoded = DecodedAudio {
                samples: (0..len)
                    .map(|i| (((i * 97 + 13) % 4096) as f32 / 2048.0 - 1.0) * 0.003)
                    .collect(),
                sample_rate: 16_000,
            };
            let got = proc_custom.preprocess_decoded(&decoded).unwrap();
            let want = frame_by_frame_reference(&proc_custom, &decoded).unwrap();
            assert_same_bits(&format!("custom_nfft_{len}"), &got, &want);
        }

        for (bins, min_v, max_v) in [(1, -7.0, 2.0), (16, 2.0, 2.0)] {
            let proc = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
                num_dmel_bins: bins,
                dmel_min_value: min_v,
                dmel_max_value: max_v,
                ..Default::default()
            });
            let decoded = DecodedAudio {
                samples: seeded_signal(0.4),
                sample_rate: 16_000,
            };
            let got = proc.preprocess_decoded(&decoded).unwrap();
            let want = frame_by_frame_reference(&proc, &decoded).unwrap();
            assert_same_bits(&format!("inactive_{bins}_{min_v}_{max_v}"), &got, &want);
        }
    }

    #[test]
    fn partial_chunk_mel_sum_keeps_scalar_order_across_every_remainder() {
        let n_fft = 512usize;
        let fft_bins = n_fft / 2 + 1;
        let filters = vec![1.0_f32; fft_bins];
        let bands = [(0usize, fft_bins)];
        let params = InklingAudioEncoderParams {
            n_mels: 1,
            num_dmel_bins: 16,
            dmel_min_value: 7.224_719,
            dmel_max_value: 7.224_729,
            ..Default::default()
        };
        let quant = DmelQuant::from_params(&params);

        let mut frame_mags = vec![1.0_f32; fft_bins];
        frame_mags[0] = 16_777_216.0;
        let fwd_sum: f32 = frame_mags.iter().copied().fold(0.0_f32, |a, m| a + m);
        let rev_sum: f32 = frame_mags.iter().rev().copied().fold(0.0_f32, |a, m| a + m);
        let q = |s: f32| {
            let lm =
                f64::from(s.max(1e-10).log10()).clamp(params.dmel_min_value, params.dmel_max_value);
            quantize_dmel(lm, &params) as f32
        };
        let want_bin = q(fwd_sum);
        assert_ne!(
            want_bin.to_bits(),
            q(rev_sum).to_bits(),
            "fixture must separate forward and reversed mel sums"
        );

        let mut mag_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); fft_bins];
        for count in 1..=FRAMES_PER_CHUNK {
            let mut frames = vec![Complex32::new(1.0, 0.0); count * n_fft];
            for k in 0..count {
                frames[k * n_fft] = Complex32::new(16_777_216.0, 0.0);
            }
            let mut got = vec![-1.0_f32; count];
            mag_and_dmel_chunk(
                &frames,
                &mut mag_cols,
                &filters,
                &bands,
                n_fft,
                quant,
                &mut got,
            );
            for (k, &bin) in got.iter().enumerate() {
                assert_eq!(
                    bin.to_bits(),
                    want_bin.to_bits(),
                    "reversed mel sum on count={count} frame={k}"
                );
            }
        }
    }

    #[test]
    fn inkling_chunk32_boundaries_tails_guard_and_scratch_reuse_match_reference() {
        let processor = InklingAudioProcessor::new();
        let frontend = processor.frontend().unwrap();
        let n_mels = processor.params.n_mels;
        let quant = DmelQuant::from_params(&processor.params);
        let c = FRAMES_PER_CHUNK;

        let one_frame_clip = DecodedAudio {
            samples: (0..100).map(|i| (i as f32 * 0.13).sin() * 0.35).collect(),
            sample_rate: 16_000,
        };
        let want_one = frame_by_frame_reference(&processor, &one_frame_clip).unwrap();
        assert_eq!(want_one.nrows(), 1);
        let got_one = processor.preprocess_decoded(&one_frame_clip).unwrap();
        assert_same_bits("1_frame_active", &got_one, &want_one);

        let inactive_proc = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
            num_dmel_bins: 1,
            ..Default::default()
        });
        let got_inactive = inactive_proc.preprocess_decoded(&one_frame_clip).unwrap();
        assert_eq!(got_inactive.shape(), &[1, n_mels]);
        assert!(got_inactive
            .iter()
            .all(|&v| v.to_bits() == 0.0_f32.to_bits()));

        for frames in [
            1_usize,
            c / 2 - 1,
            c / 2,
            c / 2 + 1,
            c - 1,
            c,
            c + 1,
            2 * c - 1,
            2 * c,
            2 * c + 1,
        ] {
            let len = (frames - 1) * frontend.hop_length + 1;
            let clip = DecodedAudio {
                samples: (0..len)
                    .map(|i| (i as f32 * 0.021).sin() * 0.4 + (i as f32 * 0.057).cos() * 0.2)
                    .collect(),
                sample_rate: 16_000,
            };
            let want = frame_by_frame_reference(&processor, &clip).unwrap();
            assert_eq!(want.nrows(), frames, "frame count for frames={frames}");
            let got = processor.preprocess_decoded(&clip).unwrap();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "frames={frames}: non-finite output"
            );
            assert_same_bits(&format!("frames={frames}"), &got, &want);
        }

        let tail_frames = 3_usize;
        for (tag, cols_len, bins, count, mels, out_len) in [
            (
                "oversized",
                frontend.fft_bins,
                frontend.fft_bins,
                tail_frames,
                n_mels,
                (tail_frames + 2) * n_mels,
            ),
            (
                "undersized",
                frontend.fft_bins,
                frontend.fft_bins,
                tail_frames,
                n_mels,
                (tail_frames - 1) * n_mels,
            ),
            (
                "short_by_one",
                frontend.fft_bins,
                frontend.fft_bins,
                tail_frames,
                n_mels,
                tail_frames * n_mels - 1,
            ),
            (
                "over_chunk",
                frontend.fft_bins,
                frontend.fft_bins,
                c + 1,
                n_mels,
                (c + 1) * n_mels,
            ),
            (
                "short_cols",
                frontend.fft_bins - 1,
                frontend.fft_bins,
                tail_frames,
                n_mels,
                tail_frames * n_mels,
            ),
            (
                "zero_mels",
                frontend.fft_bins,
                frontend.fft_bins,
                tail_frames,
                0,
                0,
            ),
        ] {
            assert!(
                !dmel_chunk_shapes_ok(cols_len, bins, count, mels, out_len),
                "{tag} must be refused by dmel_chunk_shapes_ok"
            );
        }
        for count in [0_usize, 1, tail_frames, c] {
            assert!(
                dmel_chunk_shapes_ok(
                    frontend.fft_bins,
                    frontend.fft_bins,
                    count,
                    n_mels,
                    count * n_mels,
                ),
                "valid boundary count={count} must be accepted"
            );
        }

        let mut mag_cols = vec![ChunkFrames([1.0; FRAMES_PER_CHUNK]); frontend.fft_bins];
        for (tag, bad_count, bad_len) in [
            ("oversized", tail_frames, (tail_frames + 2) * n_mels),
            ("undersized", tail_frames, (tail_frames - 1) * n_mels),
            ("over_chunk", c + 1, (c + 1) * n_mels),
        ] {
            let mut bad_out = vec![0.25_f32; bad_len];
            if cfg!(debug_assertions) {
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        dmel_from_mag_cols(
                            &mut mag_cols,
                            bad_count,
                            true,
                            &frontend.filters,
                            &frontend.bands,
                            frontend.fft_bins,
                            quant,
                            &mut bad_out,
                        );
                    }))
                    .is_err(),
                    "{tag} must panic in debug builds"
                );
            } else {
                dmel_from_mag_cols(
                    &mut mag_cols,
                    bad_count,
                    true,
                    &frontend.filters,
                    &frontend.bands,
                    frontend.fft_bins,
                    quant,
                    &mut bad_out,
                );
                assert!(
                    bad_out.iter().all(|&v| v.to_bits() == 0.25_f32.to_bits()),
                    "{tag} out_chunk must not be written"
                );
            }
        }

        let one_fft = vec![Complex32::new(0.25, -0.5); frontend.n_fft];
        let mut full_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); frontend.fft_bins];
        assert!(
            fill_mag_cols_sub(
                &one_fft,
                &mut full_cols,
                0,
                frontend.n_fft,
                frontend.fft_bins
            ),
            "finite frame must return true to select banded path"
        );
        for (tag, bad_bin) in [("first_bin", 0_usize), ("last_bin", frontend.fft_bins - 1)] {
            let mut bad_fft = one_fft.clone();
            bad_fft[bad_bin] = Complex32::new(f32::INFINITY, 0.0);
            assert!(
                !fill_mag_cols_sub(
                    &bad_fft,
                    &mut full_cols,
                    0,
                    frontend.n_fft,
                    frontend.fft_bins
                ),
                "{tag} non-finite magnitude must return false"
            );
        }
        let mut short_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); frontend.fft_bins - 1];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fill_mag_cols_sub(
                    &one_fft,
                    &mut short_cols,
                    0,
                    frontend.n_fft,
                    frontend.fft_bins,
                );
            }))
            .is_err(),
            "short mag_cols must panic in fill_mag_cols_sub"
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fill_mag_cols_sub(
                    &one_fft,
                    &mut full_cols,
                    c,
                    frontend.n_fft,
                    frontend.fft_bins,
                );
            }))
            .is_err(),
            "out-of-range k_start must panic in fill_mag_cols_sub"
        );

        let mut valid_tail_out = vec![0.0_f32; tail_frames * n_mels];
        dmel_from_mag_cols(
            &mut mag_cols,
            tail_frames,
            true,
            &frontend.filters,
            &frontend.bands,
            frontend.fft_bins,
            quant,
            &mut valid_tail_out,
        );
        assert!(
            mag_cols[0].0[tail_frames..]
                .iter()
                .all(|&v| v.to_bits() == 0.0_f32.to_bits()),
            "dmel_from_mag_cols must zero padding lanes on tail chunk"
        );

        // Full 2*c loud clip fills all FRAMES_PER_CHUNK DmelScratch::mag_cols lanes before
        // shorter clips in the same batch reuse DmelScratch.
        let long_loud = DecodedAudio {
            samples: (0..2 * c * frontend.hop_length)
                .map(|i| (i as f32 * 0.037).sin() * 0.95)
                .collect(),
            sample_rate: 16_000,
        };
        let alone_long = processor.preprocess_decoded(&long_loud).unwrap();
        assert_eq!(alone_long.nrows(), 2 * c);
        for short_frames in [1_usize, c / 2 - 1, c / 2 + 1, c - 1] {
            let short_quiet = DecodedAudio {
                samples: (0..short_frames * frontend.hop_length)
                    .map(|i| (i as f32 * 0.019).cos() * 0.005)
                    .collect(),
                sample_rate: 16_000,
            };
            let alone_short = processor.preprocess_decoded(&short_quiet).unwrap();
            assert_eq!(alone_short.nrows(), short_frames);
            for (tag, clips, first_want, second_want) in [
                (
                    "long_then_short",
                    [&long_loud, &short_quiet],
                    &alone_long,
                    &alone_short,
                ),
                (
                    "short_then_long",
                    [&short_quiet, &long_loud],
                    &alone_short,
                    &alone_long,
                ),
            ] {
                let batch = processor.preprocess_decoded_clips(&clips).unwrap();
                let all = batch.encoder_input.as_f32();
                let n0 = first_want.nrows();
                let g0 = all
                    .slice(ndarray::s![..n0, ..])
                    .into_dimensionality::<ndarray::Ix2>()
                    .unwrap()
                    .to_owned();
                let g1 = all
                    .slice(ndarray::s![n0.., ..])
                    .into_dimensionality::<ndarray::Ix2>()
                    .unwrap()
                    .to_owned();
                assert_same_bits(&format!("{tag}_{short_frames}_0"), &g0, first_want);
                assert_same_bits(&format!("{tag}_{short_frames}_1"), &g1, second_want);
            }
        }

        let bad_mels = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
            n_mels: 0,
            ..Default::default()
        });
        assert!(matches!(
            bad_mels.preprocess_decoded_clips(&[&one_frame_clip]),
            Err(TransformError::ShapeError(msg)) if msg == "n_mels and num_dmel_bins must be positive"
        ));
        let bad_fft = InklingAudioProcessor::with_params(InklingAudioEncoderParams {
            n_fft: Some(16),
            ..Default::default()
        });
        assert!(matches!(
            bad_fft.preprocess_decoded_clips(&[&one_frame_clip]),
            Err(TransformError::ShapeError(msg))
                if msg == "n_fft (16) must be greater than or equal to window_size (1600)"
        ));
    }

    #[test]
    fn inkling_non_finite_every_chunk_quarter_and_tail_matches_reference() {
        let processor = InklingAudioProcessor::new();
        let frontend = processor.frontend().unwrap();
        let hop = frontend.hop_length;
        let n_mels = processor.params.n_mels;
        let quant = DmelQuant::from_params(&processor.params);
        let c = FRAMES_PER_CHUNK;
        let q1 = c / 4 + 2;
        let q2 = c / 2 + 2;
        let q3 = 3 * c / 4 + 2;
        let short_n = (c / 4).max(2);

        let cases: &[(&str, usize, usize)] = &[
            ("q1_frame0", c + 3, 0),
            ("q2_mid", c, q1),
            ("q3_mid", c, q2),
            ("q4_mid", c, q3),
            ("q4_last", c, c - 1),
            ("chunk1_start", c + 3, c),
            ("tail_last", c + 3, c + 2),
            ("short_first", short_n, 0),
            ("short_last", short_n, short_n - 1),
        ];
        for &(label, frames, bad_frame) in cases {
            let len = frames * hop;
            let bad_sample = bad_frame * hop;
            for &(kind, bad) in &[
                ("nan", f32::NAN),
                ("pos_inf", f32::INFINITY),
                ("neg_inf", f32::NEG_INFINITY),
                ("nyquist_overflow", 1e18_f32),
                ("overflow", 1e30_f32),
            ] {
                let mut samples: Vec<f32> =
                    (0..len).map(|i| (i as f32 * 0.023).sin() * 0.3).collect();
                if kind == "overflow" || kind == "nyquist_overflow" {
                    for (j, slot) in samples[bad_sample..bad_sample + hop].iter_mut().enumerate() {
                        *slot = if j.is_multiple_of(2) { bad } else { -bad };
                    }
                } else {
                    samples[bad_sample] = bad;
                }
                let clip = DecodedAudio {
                    samples,
                    sample_rate: 16_000,
                };
                let want = frame_by_frame_reference(&processor, &clip).unwrap();
                let got = processor.preprocess_decoded(&clip).unwrap();
                assert!(
                    got.iter().all(|v| v.is_finite()),
                    "{label}/{kind}: non-finite output"
                );
                assert_same_bits(&format!("{label}/{kind}"), &got, &want);
            }
        }

        for &(count, bad_lane) in &[(c, 0_usize), (c, q1), (c, q2), (c, q3), (3, 2)] {
            for bad_bin in [frontend.fft_bins - 5, frontend.fft_bins - 1] {
                let mut frames = vec![Complex32::new(0.0, 0.0); count * frontend.n_fft];
                for k in 0..count {
                    frames[k * frontend.n_fft + 2] = Complex32::new(10.0, 0.0);
                }
                frames[bad_lane * frontend.n_fft + bad_bin] = Complex32::new(f32::INFINITY, 0.0);
                let mut mag_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); frontend.fft_bins];
                let mut got = vec![-1.0_f32; count * n_mels];
                mag_and_dmel_chunk(
                    &frames,
                    &mut mag_cols,
                    &frontend.filters,
                    &frontend.bands,
                    frontend.n_fft,
                    quant,
                    &mut got,
                );
                assert_eq!(
                    got[bad_lane * n_mels].to_bits(),
                    0.0_f32.to_bits(),
                    "count={count} bad_lane={bad_lane} bad_bin={bad_bin}: 0*inf must clamp mel 0 to bin 0"
                );
                let clean_lane = usize::from(bad_lane == 0);
                assert!(
                    got[clean_lane * n_mels] > 0.0,
                    "count={count} clean_lane={clean_lane} bad_bin={bad_bin}: finite lane must stay non-zero"
                );
            }
        }
    }

    #[test]
    fn nan_magnitude_clamps_to_floor_and_matches_scalar_bits() {
        let processor = InklingAudioProcessor::new();
        let nan_clip = DecodedAudio {
            samples: vec![f32::NAN, 0.25, -0.5, 0.125],
            sample_rate: 16_000,
        };
        let finite_clip = DecodedAudio {
            samples: seeded_signal(0.4),
            sample_rate: 16_000,
        };
        let want_nan = frame_by_frame_reference(&processor, &nan_clip).unwrap();
        let want_finite = frame_by_frame_reference(&processor, &finite_clip).unwrap();
        let batch_out = processor
            .preprocess_decoded_clips(&[&nan_clip, &finite_clip])
            .unwrap();
        let (nan_rows, finite_rows) = (want_nan.nrows(), want_finite.nrows());
        assert_eq!(batch_out.feature_token_counts, vec![nan_rows, finite_rows]);
        let all = batch_out.encoder_input.as_f32();
        let got_nan = all
            .slice(ndarray::s![..nan_rows, ..])
            .into_dimensionality::<ndarray::Ix2>()
            .unwrap()
            .to_owned();
        let got_finite = all
            .slice(ndarray::s![nan_rows.., ..])
            .into_dimensionality::<ndarray::Ix2>()
            .unwrap()
            .to_owned();
        assert_same_bits("public_batch_nan_clip", &got_nan, &want_nan);
        assert_same_bits("public_batch_finite_successor", &got_finite, &want_finite);

        let n_fft = 16usize;
        let fft_bins = n_fft / 2 + 1;
        let mut filters = vec![0.0_f32; fft_bins];
        filters[0] = 1.0;
        let bands = [(0usize, 1usize)];
        let params = InklingAudioEncoderParams {
            n_mels: 1,
            ..Default::default()
        };
        let quant = DmelQuant::from_params(&params);
        let floor_mag = (1e-10_f32).sqrt();
        let c = FRAMES_PER_CHUNK;
        for &count in &[1usize, 5.min(c), c / 2, c] {
            let mut frames = vec![Complex32::new(0.0, 0.0); count * n_fft];
            for k in 0..count {
                frames[k * n_fft] = Complex32::new(10.0, 0.0);
                frames[k * n_fft + 3] = Complex32::new(f32::NAN, 0.0);
                frames[k * n_fft + 4] = Complex32::new(f32::from_bits(0xffc0_5678), f32::NAN);
            }
            let mut mag_cols = vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); fft_bins];
            let mut got = vec![-1.0_f32; count];
            mag_and_dmel_chunk(
                &frames,
                &mut mag_cols,
                &filters,
                &bands,
                n_fft,
                quant,
                &mut got,
            );
            let want_lm = f64::from((10.0_f32).max(1e-10).log10())
                .clamp(params.dmel_min_value, params.dmel_max_value);
            let want_bin = quantize_dmel(want_lm, &params) as f32;
            for (k, &bin) in got.iter().enumerate() {
                assert_eq!(mag_cols[3].0[k].to_bits(), floor_mag.to_bits());
                assert_eq!(mag_cols[4].0[k].to_bits(), floor_mag.to_bits());
                assert_eq!(
                    bin.to_bits(),
                    want_bin.to_bits(),
                    "nan magnitude leaked into chunk_finite/mel count={count} k={k}"
                );
            }
        }
    }
}
