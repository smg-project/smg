use std::{
    borrow::Cow,
    cell::RefCell,
    fmt,
    sync::{Arc, OnceLock},
};

use ndarray::{Array2, Array3};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use serde_json::Value;

use crate::{
    audio::{
        decode::audio_max_decoded_bytes,
        finite, reserve_refused,
        transforms::{
            bandlimited_resample, ensure_resampled_within_cap, hann_window, mel_bands, mel_basis,
        },
        AudioPreProcessor, DecodedAudio,
    },
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    error::TransformError,
    types::AudioClip,
    vision::{scratch, PreProcessorConfig},
};

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3AudioParams {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_window: usize,
    pub padding_value: f32,
    pub max_samples: Option<usize>,
    /// A shorter clip is zero-padded to this many samples, and the mask counts the padding as real
    /// frames; 0 pads nothing.
    pub min_length: usize,
}

impl Default for Qwen3AudioParams {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_mels: 128,
            n_fft: 400,
            hop_length: 160,
            n_window: 50,
            padding_value: 0.0,
            max_samples: None,
            min_length: 0,
        }
    }
}

impl Qwen3AudioParams {
    pub(crate) fn from_configs(
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> Self {
        let mut params = Self::default();

        if let Some(value) = preprocessor_config.get_extra::<usize>("sampling_rate") {
            params.sample_rate = value;
        }
        if let Some(value) = preprocessor_config.get_extra::<usize>("feature_size") {
            params.n_mels = value;
        } else if let Some(value) = find_model_usize(
            model_config,
            &[
                &["thinker_config", "audio_config", "num_mel_bins"],
                &["audio_config", "num_mel_bins"],
            ],
        ) {
            params.n_mels = value;
        }
        if let Some(value) = preprocessor_config.get_extra::<usize>("n_fft") {
            params.n_fft = value;
        }
        if let Some(value) = preprocessor_config.get_extra::<usize>("hop_length") {
            params.hop_length = value;
        }
        if let Some(value) = preprocessor_config
            .get_extra::<usize>("n_window")
            .or_else(|| {
                find_model_usize(
                    model_config,
                    &[
                        &["thinker_config", "audio_config", "n_window"],
                        &["audio_config", "n_window"],
                    ],
                )
            })
        {
            params.n_window = value;
        }
        if let Some(value) = preprocessor_config.get_extra::<f32>("padding_value") {
            params.padding_value = value;
        }
        // Qwen processors set `padding=true, truncation=false`: n_samples is the default padding
        // target, not an input limit, honored only when truncation is explicitly enabled.
        params.max_samples = preprocessor_config
            .get_extra::<usize>("max_samples")
            .or_else(|| {
                preprocessor_config
                    .get_extra::<bool>("truncation")
                    .filter(|enabled| *enabled)
                    .and_then(|_| {
                        preprocessor_config
                            .get_extra::<usize>("n_samples")
                            .or_else(|| {
                                preprocessor_config
                                    .get_extra::<usize>("chunk_length")
                                    .and_then(|seconds| seconds.checked_mul(params.sample_rate))
                            })
                    })
            });
        if let Ok(Some(value)) = preprocessor_config.extra_usize("min_length") {
            params.min_length = value;
        }

        params
    }
}

fn find_model_usize(config: &Value, paths: &[&[&str]]) -> Option<usize> {
    paths.iter().find_map(|path| {
        let mut value = config;
        for key in *path {
            value = value.get(*key)?;
        }
        value.as_u64().and_then(|value| usize::try_from(value).ok())
    })
}

#[derive(Debug, Clone)]
pub struct Qwen3AudioProcessor {
    params: Qwen3AudioParams,
    /// A config `min_length` that is no sample count, kept so validation refuses it: a silent 0
    /// would serve every short clip unpadded.
    invalid_min_length: Option<Value>,
    /// Pads each clip with zeros to a whole hop, so a clip reads `ceil(samples / hop)` frames; off,
    /// it reads `floor(samples / hop)`.
    whole_hop_pad: bool,
    frontend: OnceLock<Arc<MelFrontend>>,
}

impl Default for Qwen3AudioProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen3AudioProcessor {
    pub fn new() -> Self {
        Self::with_params(Qwen3AudioParams::default())
    }

    pub(crate) fn with_params(params: Qwen3AudioParams) -> Self {
        Self {
            params,
            invalid_min_length: None,
            whole_hop_pad: false,
            frontend: OnceLock::new(),
        }
    }

    /// The reference for this family pads every clip with zeros to a whole hop before its one
    /// feature call, so a clip of 16001 samples reads 101 frames, not 100.
    pub(crate) fn with_whole_hop_pad(self) -> Self {
        Self {
            whole_hop_pad: true,
            ..self
        }
    }

    pub fn from_configs(model_config: &Value, preprocessor_config: &PreProcessorConfig) -> Self {
        Self {
            invalid_min_length: preprocessor_config.extra_usize("min_length").err().cloned(),
            ..Self::with_params(Qwen3AudioParams::from_configs(
                model_config,
                preprocessor_config,
            ))
        }
    }

    pub fn params(&self) -> &Qwen3AudioParams {
        &self.params
    }

    /// A batch whose padded features would take more bytes than `SMG_AUDIO_MAX_DECODED_BYTES` is
    /// refused before any clip is resampled or its features allocated.
    pub fn preprocess_decoded_clips(
        &self,
        clips: &[&DecodedAudio],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_decoded_clips_within(clips, audio_max_decoded_bytes())
    }

    fn preprocess_decoded_clips_within(
        &self,
        clips: &[&DecodedAudio],
        max_feature_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.validate_params()?;
        TransformError::if_empty(clips)?;

        // The reference pads ahead of its cut, so the pad stops at max_samples.
        let pad_to = match self.params.max_samples {
            Some(max_samples) => self.params.min_length.min(max_samples),
            None => self.params.min_length,
        };
        let mut widest = 0;
        for clip in clips {
            if clip.sample_rate == 0 {
                return Err(TransformError::ShapeError(
                    "decoded audio sample rate must be positive".to_string(),
                ));
            }
            if clip.samples.is_empty() {
                return Err(TransformError::ShapeError(
                    "decoded audio contains no samples".to_string(),
                ));
            }
            if !finite::all_finite_f32(&clip.samples) {
                return Err(TransformError::ShapeError(
                    "decoded audio contains a non-finite sample".to_string(),
                ));
            }
            let mut len = if clip.sample_rate == self.params.sample_rate {
                clip.samples.len()
            } else {
                ensure_resampled_within_cap(
                    clip.samples.len(),
                    clip.sample_rate,
                    self.params.sample_rate,
                )?
            };
            if let Some(max_samples) = self.params.max_samples {
                len = len.min(max_samples);
            }
            widest = widest.max(self.padded_len(len.max(pad_to)));
        }
        ensure_padded_features_within(
            clips.len(),
            self.params.n_mels,
            widest / self.params.hop_length,
            max_feature_bytes,
        )?;

        let mut waveforms: Vec<Cow<'_, [f32]>> = Vec::with_capacity(clips.len());
        for (clip_index, clip) in clips.iter().enumerate() {
            let mut samples: Cow<'_, [f32]> = if clip.sample_rate == self.params.sample_rate {
                Cow::Borrowed(clip.samples.as_slice())
            } else {
                Cow::Owned(bandlimited_resample(
                    &clip.samples,
                    clip.sample_rate,
                    self.params.sample_rate,
                )?)
            };
            if let Some(max_samples) = self.params.max_samples {
                if samples.len() > max_samples {
                    samples = match samples {
                        Cow::Borrowed(borrowed) => Cow::Borrowed(&borrowed[..max_samples]),
                        Cow::Owned(mut owned) => {
                            owned.truncate(max_samples);
                            Cow::Owned(owned)
                        }
                    };
                }
            }
            if samples.is_empty() {
                return Err(TransformError::ShapeError(
                    "decoded audio contains no samples after truncation".to_string(),
                ));
            }
            samples = pad_with_zeros(samples, pad_to)?;
            if samples.len() < self.params.hop_length {
                return Err(TransformError::ShapeError(format!(
                    "Qwen3 audio clip at batch index {clip_index} has {} samples after resampling and truncation; at least {} are required",
                    samples.len(),
                    self.params.hop_length
                )));
            }
            let padded_len = self.padded_len(samples.len());
            samples = pad_with_zeros(samples, padded_len)?;
            waveforms.push(samples);
        }

        let max_samples = waveforms
            .iter()
            .map(|samples| samples.len())
            .max()
            .unwrap_or(0);
        // Whisper's centered STFT yields floor(samples / hop) + 1 frames and then drops the final
        // frame.
        let max_frames = max_samples / self.params.hop_length;
        if max_frames == 0 {
            return Err(TransformError::ShapeError(format!(
                "Qwen3 audio requires at least {} samples after resampling",
                self.params.hop_length
            )));
        }

        let batch_size = waveforms.len();
        u32::try_from(max_frames).map_err(|_| {
            TransformError::ShapeError("Qwen3 audio frame count exceeds u32".to_string())
        })?;
        let clip_values = self.params.n_mels.checked_mul(max_frames).ok_or_else(|| {
            TransformError::ShapeError("Qwen3 audio feature size overflow".to_string())
        })?;
        let feature_values = batch_size.checked_mul(clip_values).ok_or_else(|| {
            TransformError::ShapeError("Qwen3 audio feature size overflow".to_string())
        })?;
        // The encoder input gives the features' storage back to the thread's scratch pool when it
        // is written out.
        let mut all_features = scratch::try_take_f32_cap(feature_values)
            .map_err(|error| reserve_refused("failed to allocate Qwen3 audio features", error))?;
        all_features.resize(feature_values, 0.0);
        let frontend = self
            .frontend
            .get_or_init(|| Arc::new(MelFrontend::build(&self.params)));
        let mut attention_mask = Vec::with_capacity(batch_size * max_frames);
        let mut feature_lengths = Vec::with_capacity(batch_size);
        let mut token_counts = Vec::with_capacity(batch_size);
        let mut item_sizes = Vec::with_capacity(batch_size);

        frontend.with_scratch(&self.params, |scratch| {
            for (features, waveform) in all_features.chunks_exact_mut(clip_values).zip(&waveforms) {
                let feature_length = (waveform.len() / self.params.hop_length).min(max_frames);
                frontend.log_mel(
                    waveform,
                    feature_length,
                    max_frames,
                    &self.params,
                    scratch,
                    features,
                );

                attention_mask
                    .extend((0..max_frames).map(|frame| i64::from(frame < feature_length)));
                feature_lengths.push(feature_length as i64);
                token_counts.push(qwen3_audio_output_length(
                    feature_length,
                    self.params.n_window,
                ));
                item_sizes.push((self.params.n_mels as u32, feature_length as u32));
            }
        });

        let encoder_input =
            Array3::from_shape_vec((batch_size, self.params.n_mels, max_frames), all_features)
                .map_err(|error| {
                    TransformError::ShapeError(format!(
                "failed to create Qwen3 audio input [{batch_size}, {}, {max_frames}]: {error}",
                self.params.n_mels
            ))
                })?;

        Ok(
            PreprocessedEncoderInputs::new(encoder_input, token_counts, item_sizes)
                .with_extra(
                    "feature_attention_mask",
                    ModelSpecificValue::int_2d(attention_mask, batch_size, max_frames),
                )
                .with_extra(
                    "audio_feature_lengths",
                    ModelSpecificValue::int_1d(feature_lengths),
                ),
        )
    }

    pub fn preprocess_decoded(&self, decoded: DecodedAudio) -> Result<Array2<f32>, TransformError> {
        let output = self.preprocess_decoded_clips(&[&decoded])?;
        output
            .encoder_input
            .into_f32()
            .into_dimensionality::<ndarray::Ix3>()
            .map_err(|error| TransformError::ShapeError(error.to_string()))?
            .index_axis_move(ndarray::Axis(0), 0)
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|error| TransformError::ShapeError(error.to_string()))
    }

    fn padded_len(&self, samples: usize) -> usize {
        if self.whole_hop_pad {
            samples
                .next_multiple_of(self.params.hop_length)
                .min(self.params.max_samples.unwrap_or(usize::MAX))
        } else {
            samples
        }
    }

    fn validate_params(&self) -> Result<(), TransformError> {
        if self.params.sample_rate == 0
            || self.params.n_mels == 0
            || self.params.n_fft == 0
            || self.params.hop_length == 0
            || self.params.n_window == 0
        {
            return Err(TransformError::ShapeError(
                "Qwen3 audio sample rate, mel bins, FFT size, hop length, and window size must be positive"
                    .to_string(),
            ));
        }
        if self.params.n_fft < self.params.hop_length {
            return Err(TransformError::ShapeError(format!(
                "Qwen3 audio n_fft ({}) must be at least hop_length ({})",
                self.params.n_fft, self.params.hop_length
            )));
        }
        if !self.params.padding_value.is_finite() {
            return Err(TransformError::ShapeError(
                "Qwen3 audio padding_value must be finite".to_string(),
            ));
        }
        if self.params.max_samples == Some(0) {
            return Err(TransformError::ShapeError(
                "Qwen3 audio max_samples must be positive".to_string(),
            ));
        }
        if let Some(value) = &self.invalid_min_length {
            return Err(TransformError::ShapeError(format!(
                "Qwen3 audio min_length must be a non-negative integer, got {value}"
            )));
        }
        if self.params.n_fft > MAX_N_FFT
            || self.params.n_mels > MAX_N_MELS
            || self.params.min_length > MAX_MIN_LENGTH
            || self.params.n_window.checked_mul(2).is_none()
        {
            return Err(TransformError::ShapeError(
                "Qwen3 audio parameter exceeds supported bounds".to_string(),
            ));
        }
        Ok(())
    }
}

impl AudioPreProcessor for Qwen3AudioProcessor {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let decoded: Vec<&DecodedAudio> = clips.iter().map(|clip| clip.decoded()).collect();
        self.preprocess_decoded_clips(&decoded)
    }
}

const MAX_N_FFT: usize = 1 << 16;
const MAX_N_MELS: usize = 1 << 12;
const MAX_MIN_LENGTH: usize = 1 << 24;

fn pad_with_zeros(samples: Cow<'_, [f32]>, len: usize) -> Result<Cow<'_, [f32]>, TransformError> {
    if samples.len() >= len {
        return Ok(samples);
    }
    let pad_error = |error| reserve_refused("failed to allocate the Qwen3 audio pad", error);
    let mut padded = match samples {
        Cow::Borrowed(borrowed) => {
            let mut padded = Vec::new();
            padded.try_reserve_exact(len).map_err(pad_error)?;
            padded.extend_from_slice(borrowed);
            padded
        }
        Cow::Owned(mut owned) => {
            owned
                .try_reserve_exact(len - owned.len())
                .map_err(pad_error)?;
            owned
        }
    };
    padded.resize(len, 0.0);
    Ok(Cow::Owned(padded))
}

fn ensure_padded_features_within(
    batch_size: usize,
    n_mels: usize,
    frames: usize,
    max_bytes: usize,
) -> Result<(), TransformError> {
    let bytes = batch_size
        .checked_mul(n_mels)
        .and_then(|values| values.checked_mul(frames))
        .and_then(|values| values.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            TransformError::ShapeError("Qwen3 audio feature size overflow".to_string())
        })?;
    if bytes > max_bytes {
        return Err(TransformError::ShapeError(format!(
            "padded Qwen3 audio features require {bytes} bytes, exceeding the {max_bytes}-byte output limit"
        )));
    }
    Ok(())
}

fn qwen_audio_cnn_output_length(mut input_length: usize) -> usize {
    for _ in 0..3 {
        input_length = input_length.div_ceil(2);
    }
    input_length
}

fn qwen3_audio_output_length(input_length: usize, n_window: usize) -> usize {
    debug_assert!(n_window > 0);
    let chunk_size = 2 * n_window;
    let full_windows = input_length / chunk_size;
    let remainder = input_length % chunk_size;
    full_windows * qwen_audio_cnn_output_length(chunk_size)
        + qwen_audio_cnn_output_length(remainder)
}

const FRAMES_PER_CHUNK: usize = 32;
const FFT_BATCH_FRAMES: usize = 8;
const _: () = assert!(FFT_BATCH_FRAMES > 0 && FFT_BATCH_FRAMES <= FRAMES_PER_CHUNK);

const POWER_FLOOR: f32 = 1e-10;

#[derive(Clone, Copy)]
#[repr(align(64))]
struct ChunkFrames([f32; FRAMES_PER_CHUNK]);

struct MelFrontend {
    window: Vec<f32>,
    filters: Vec<f32>,
    /// Per filter, the half-open bin range `[first, last)` outside which its weight is zero.
    bands: Vec<(usize, usize)>,
    fft: Arc<dyn Fft<f32>>,
}

impl fmt::Debug for MelFrontend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MelFrontend")
            .field("window", &self.window.len())
            .field("filters", &self.bands.len())
            .field("fft", &self.fft.len())
            .finish()
    }
}

struct MelScratch {
    frames: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    power_cols: Vec<ChunkFrames>,
}

impl MelScratch {
    fn new(fft_len: usize, params: &Qwen3AudioParams) -> Self {
        let fft_bins = params.n_fft / 2 + 1;
        Self {
            frames: vec![Complex32::new(0.0, 0.0); FFT_BATCH_FRAMES * params.n_fft],
            fft_scratch: vec![Complex32::new(0.0, 0.0); fft_len],
            power_cols: vec![ChunkFrames([0.0; FRAMES_PER_CHUNK]); fft_bins],
        }
    }
}

const MAX_KEPT_FRAMES: usize = FFT_BATCH_FRAMES * 2048;
const MAX_KEPT_FFT_SCRATCH: usize = 65_536;
const MAX_KEPT_POWER_COLS: usize = 1025;

thread_local! {
    static MEL_SCRATCH: RefCell<Option<MelScratch>> = const { RefCell::new(None) };
}

impl MelFrontend {
    fn build(params: &Qwen3AudioParams) -> Self {
        let fft_bins = params.n_fft / 2 + 1;
        let filters = mel_basis(params.sample_rate, params.n_fft, params.n_mels);
        let bands = mel_bands(&filters, params.n_mels, fft_bins);
        Self {
            window: hann_window(params.n_fft),
            filters,
            bands,
            fft: FftPlanner::<f32>::new().plan_fft_forward(params.n_fft),
        }
    }

    fn with_scratch<R>(
        &self,
        params: &Qwen3AudioParams,
        f: impl FnOnce(&mut MelScratch) -> R,
    ) -> R {
        let frames_len = FFT_BATCH_FRAMES * params.n_fft;
        let fft_len = self.fft.get_inplace_scratch_len();
        let fft_bins = params.n_fft / 2 + 1;
        let kept = MEL_SCRATCH
            .try_with(|slot| slot.borrow_mut().take())
            .ok()
            .flatten();
        let mut scratch = match kept {
            Some(mut s) => {
                if s.frames.len() < frames_len {
                    s.frames.reserve_exact(frames_len - s.frames.len());
                    s.frames.resize(frames_len, Complex32::new(0.0, 0.0));
                }
                if s.fft_scratch.len() < fft_len {
                    s.fft_scratch.reserve_exact(fft_len - s.fft_scratch.len());
                    s.fft_scratch.resize(fft_len, Complex32::new(0.0, 0.0));
                }
                if s.power_cols.len() < fft_bins {
                    s.power_cols.reserve_exact(fft_bins - s.power_cols.len());
                }
                s.power_cols
                    .resize(fft_bins, ChunkFrames([0.0; FRAMES_PER_CHUNK]));
                s
            }
            None => MelScratch::new(fft_len, params),
        };
        let out = f(&mut scratch);
        if scratch.frames.capacity() <= MAX_KEPT_FRAMES
            && scratch.fft_scratch.capacity() <= MAX_KEPT_FFT_SCRATCH
            && scratch.power_cols.capacity() <= MAX_KEPT_POWER_COLS
        {
            let _ = MEL_SCRATCH.try_with(|slot| {
                let mut guard = slot.borrow_mut();
                if guard.is_none() {
                    *guard = Some(scratch);
                }
            });
        }
        out
    }

    /// Centre reflection sees the clip's own end, so a clip reads the same in any batch; the values
    /// past `frame_count` read as silence.
    fn log_mel(
        &self,
        samples: &[f32],
        frame_count: usize,
        stride: usize,
        params: &Qwen3AudioParams,
        scratch: &mut MelScratch,
        out: &mut [f32],
    ) {
        debug_assert!(frame_count <= stride);
        debug_assert_eq!(out.len(), self.bands.len() * stride);
        let n_fft = params.n_fft;

        let mut peak = f32::NEG_INFINITY;
        let mut frame = 0;
        while frame < frame_count {
            let count = FRAMES_PER_CHUNK.min(frame_count - frame);
            let mut all_finite = true;
            let mut sub = 0;
            while sub < count {
                let step = FFT_BATCH_FRAMES.min(count - sub);
                let buf = &mut scratch.frames[..step * n_fft];
                window_chunk(
                    samples,
                    samples.len(),
                    params.padding_value,
                    params.hop_length,
                    &self.window,
                    frame + sub,
                    buf,
                );
                self.fft.process_with_scratch(buf, &mut scratch.fft_scratch);
                all_finite &= fill_power_cols(buf, &mut scratch.power_cols, n_fft, sub);
                sub += step;
            }

            let chunk_peak = mel_rows_from_power(
                &mut scratch.power_cols,
                all_finite,
                &self.filters,
                &self.bands,
                n_fft,
                (frame, count, stride),
                out,
            );
            peak = peak.max(chunk_peak);
            frame += count;
        }

        if frame_count < stride {
            let silence = POWER_FLOOR.log10();
            for row in out.chunks_exact_mut(stride) {
                row[frame_count..].fill(silence);
            }
        }
        clamp_and_scale(out, peak - 8.0);
    }
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
fn window_chunk(
    samples: &[f32],
    padded_len: usize,
    padding_value: f32,
    hop_length: usize,
    window: &[f32],
    frame_start: usize,
    frames_out: &mut [Complex32],
) {
    let n_fft = window.len();
    if n_fft == 0 {
        return;
    }
    let pad = n_fft / 2;
    for (k, dst) in frames_out.chunks_exact_mut(n_fft).enumerate() {
        let start = (frame_start + k) * hop_length;
        if let Some(src) = start
            .checked_sub(pad)
            .and_then(|offset| samples.get(offset..offset.checked_add(n_fft)?))
        {
            for (slot, (&sample, &weight)) in dst.iter_mut().zip(src.iter().zip(window)) {
                *slot = Complex32::new(sample * weight, 0.0);
            }
        } else {
            for (idx, (slot, &weight)) in dst.iter_mut().zip(window).enumerate() {
                let sample = reflected_sample(samples, padded_len, padding_value, pad, start + idx);
                *slot = Complex32::new(sample * weight, 0.0);
            }
        }
    }
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
fn fill_power_cols(
    frames: &[Complex32],
    power_cols: &mut [ChunkFrames],
    n_fft: usize,
    at_offset: usize,
) -> bool {
    if n_fft == 0 {
        return true;
    }
    let fft_bins = n_fft / 2 + 1;
    let count = (frames.len() / n_fft)
        .min(FFT_BATCH_FRAMES)
        .min(FRAMES_PER_CHUNK.saturating_sub(at_offset));
    debug_assert!(count > 0 && frames.len() == count * n_fft && power_cols.len() >= fft_bins);
    let Some(power_cols) = power_cols.get_mut(..fft_bins) else {
        return true;
    };
    // `mul_add`, as the product reads it, not `re * re + im * im`, which rounds twice and differs
    // on real spectra; do not copy the sibling frontends' unfused form.
    let mut all_finite = true;
    for (k, frame_bins) in frames.chunks_exact(n_fft).take(count).enumerate() {
        let at = at_offset + k;
        for (col, bin) in power_cols.iter_mut().zip(frame_bins) {
            let p = bin.re.mul_add(bin.re, bin.im * bin.im);
            col.0[at] = p;
            all_finite &= p.is_finite();
        }
    }
    all_finite
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2+fma"))
)]
fn mel_rows_from_power(
    power_cols: &mut [ChunkFrames],
    all_finite: bool,
    filters: &[f32],
    bands: &[(usize, usize)],
    n_fft: usize,
    span: (usize, usize, usize),
    out: &mut [f32],
) -> f32 {
    if n_fft == 0 {
        return f32::NEG_INFINITY;
    }
    let (frame, count, stride) = span;
    let count = count.min(FRAMES_PER_CHUNK);
    let fft_bins = n_fft / 2 + 1;
    debug_assert!(count > 0 && power_cols.len() >= fft_bins);
    let Some(power_cols) = power_cols.get_mut(..fft_bins) else {
        return f32::NEG_INFINITY;
    };

    if count < FRAMES_PER_CHUNK {
        for col in power_cols.iter_mut() {
            col.0[count..].fill(0.0);
        }
    }

    let mut peaks = [f32::NEG_INFINITY; FRAMES_PER_CHUNK];
    for (mel, &band) in bands.iter().enumerate() {
        // Full-row fallback keeps `0.0 * inf = NaN` without changing finite lanes.
        let (first, last) = if all_finite { band } else { (0, fft_bins) };
        let (Some(weights), Some(cols), Some(dst)) = (
            filters.get(mel * fft_bins + first..mel * fft_bins + last),
            power_cols.get(first..last),
            out.get_mut(mel * stride + frame..mel * stride + frame + count),
        ) else {
            continue;
        };
        let mut acc = [0.0_f32; FRAMES_PER_CHUNK];
        for (&weight, col) in weights.iter().zip(cols) {
            for (sum, &p) in acc.iter_mut().zip(&col.0) {
                *sum = weight.mul_add(p, *sum);
            }
        }
        for (slot, &value) in dst.iter_mut().zip(&acc) {
            *slot = value.max(POWER_FLOOR).log10();
        }
        for (peak, &logged) in peaks[..count].iter_mut().zip(&*dst) {
            *peak = peak.max(logged);
        }
    }
    peaks[..count]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn clamp_and_scale(out: &mut [f32], floor: f32) {
    for value in out {
        *value = (value.max(floor) + 4.0) * 0.25;
    }
}

/// Element `offset` of `samples` extended to `len`, then `numpy` `"reflect"`-padded by `padding`.
#[inline]
fn reflected_sample(
    samples: &[f32],
    len: usize,
    padding_value: f32,
    padding: usize,
    offset: usize,
) -> f32 {
    let value_at = |index: usize| samples.get(index).copied().unwrap_or(padding_value);
    let Some(last) = len.checked_sub(1).filter(|_| padding > 0) else {
        return value_at(offset);
    };
    let Some(period) = last.checked_mul(2).and_then(std::num::NonZeroUsize::new) else {
        return value_at(0);
    };
    let r = offset.abs_diff(padding) % period;
    value_at(if r > last { period.get() - r } else { r })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder_inputs::EncoderInput;

    fn decoded(samples: usize) -> DecodedAudio {
        DecodedAudio {
            samples: vec![0.0; samples],
            sample_rate: 16_000,
        }
    }

    #[test]
    fn silence_matches_whisper_normalization() {
        let features = Qwen3AudioProcessor::new()
            .preprocess_decoded(decoded(1600))
            .unwrap();
        assert_eq!(features.shape(), &[128, 10]);
        assert!(features.iter().all(|value| (*value + 1.5).abs() < 1e-6));
    }

    #[test]
    fn the_features_take_their_storage_from_the_scratch_pool() {
        std::thread::spawn(|| {
            let processor = Qwen3AudioProcessor::new();
            let clip = DecodedAudio {
                samples: (0..4_000)
                    .map(|index| ((index % 37) as f32 - 18.0) / 64.0)
                    .collect(),
                sample_rate: 16_000,
            };
            let first = processor.preprocess_decoded_clips(&[&clip]).unwrap();
            let EncoderInput::F32(first) = &first.encoder_input else {
                panic!("the features are f32");
            };
            let mut kept = scratch::take_f32(first.len());
            kept.fill(f32::NAN);
            let ptr = kept.as_ptr();
            scratch::give_f32(kept);
            let second = processor.preprocess_decoded_clips(&[&clip]).unwrap();
            let EncoderInput::F32(second) = &second.encoder_input else {
                panic!("the features are f32");
            };
            assert_eq!(second.as_ptr(), ptr, "the kept buffer holds the features");
            assert!(first
                .iter()
                .zip(second.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn log_mel_matches_numpy_whisper_reference() {
        let samples = (0..1000)
            .map(|index| ((index % 23) as f32 - 11.0) / 32.0)
            .collect();
        let features = Qwen3AudioProcessor::new()
            .preprocess_decoded(DecodedAudio {
                samples,
                sample_rate: 16_000,
            })
            .unwrap();
        assert_eq!(features.shape(), &[128, 6]);

        for ((mel, frame), expected) in [
            ((0, 0), 0.71467185),
            ((10, 0), 0.735_666_9),
            ((20, 1), 0.36943567),
            ((32, 3), 0.79836977),
            ((64, 5), -0.582_248_9),
            ((100, 5), 0.60166824),
            ((127, 5), 0.52557164),
        ] {
            assert!(
                (features[[mel, frame]] - expected).abs() < 2e-4,
                "log-mel mismatch at ({mel}, {frame}): {} vs {expected}",
                features[[mel, frame]]
            );
        }
        let sum: f64 = features.iter().map(|&value| f64::from(value)).sum();
        assert!((sum - 125.08224487).abs() < 0.02, "feature sum {sum}");
    }

    #[test]
    fn log_mel_boundary_matches_hf_whisper_reference() {
        let samples = (0..1600)
            .map(|index| ((index % 23) as f32 - 11.0) / 32.0)
            .collect();
        let features = Qwen3AudioProcessor::new()
            .preprocess_decoded(DecodedAudio {
                samples,
                sample_rate: 16_000,
            })
            .unwrap();

        assert_eq!(features.shape(), &[128, 10]);
        for (mel, expected) in [(64, 0.017_234_564), (100, 0.601_944_7), (127, 0.525_99)] {
            assert!(
                (features[[mel, 9]] - expected).abs() < 2e-4,
                "last-frame log-mel mismatch at ({mel}, 9): {} vs {expected}",
                features[[mel, 9]]
            );
        }
    }

    #[test]
    fn batches_variable_lengths_with_feature_mask() {
        let output = Qwen3AudioProcessor::new()
            .preprocess_decoded_clips(&[&decoded(1000), &decoded(801)])
            .unwrap();

        assert_eq!(output.encoder_input.shape(), &[2, 128, 6]);
        assert_eq!(output.feature_token_counts, vec![1, 1]);
        assert_eq!(output.item_sizes, vec![(128, 6), (128, 5)]);
        assert!(matches!(
            output.model_specific.get("audio_feature_lengths"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data == &vec![6, 5] && shape == &vec![2]
        ));
        assert!(matches!(
            output.model_specific.get("feature_attention_mask"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data == &vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
                    && shape == &vec![2, 6]
        ));
    }

    #[test]
    fn clip_beside_a_longer_clip_reads_as_alone() {
        let tone = |samples: usize| DecodedAudio {
            samples: (0..samples)
                .map(|index| {
                    (index as f32 * 0.07).sin() * 0.5 + ((index % 23) as f32 - 11.0) / 64.0
                })
                .collect(),
            sample_rate: 16_000,
        };
        let processor = Qwen3AudioProcessor::new();
        let long = tone(32_000);
        let short = tone(11_680);
        let batch = processor
            .preprocess_decoded_clips(&[&long, &short])
            .unwrap()
            .encoder_input;
        let batch = batch.as_f32();
        for (index, clip) in [&long, &short].into_iter().enumerate() {
            let alone = processor
                .preprocess_decoded_clips(&[clip])
                .unwrap()
                .encoder_input;
            let alone = alone.as_f32();
            let frames = alone.shape()[2];
            let beside = batch.slice(ndarray::s![index, .., ..frames]);
            let differing = beside
                .iter()
                .zip(alone.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differing, 0, "clip {index} differs from itself alone");
            let past = batch.slice(ndarray::s![index, .., frames..]);
            let fill = past.iter().next().map(|value| value.to_bits());
            assert!(
                past.iter().all(|value| Some(value.to_bits()) == fill),
                "clip {index} reads more than padding past its frames"
            );
        }
    }

    #[test]
    fn whole_hop_pad_reads_the_clip_padded_with_zeros() {
        let tone = |samples: usize| DecodedAudio {
            samples: (0..samples)
                .map(|index| {
                    (index as f32 * 0.07).sin() * 0.5 + ((index % 23) as f32 - 11.0) / 64.0
                })
                .collect(),
            sample_rate: 16_000,
        };
        let clips = [tone(16_001), tone(9_000), tone(1_360)];
        let padded = Qwen3AudioProcessor::new().with_whole_hop_pad();
        let mut expected = Vec::new();
        for clip in &clips {
            let mut zero_padded = clip.clone();
            zero_padded
                .samples
                .resize(clip.samples.len().next_multiple_of(160), 0.0);
            let alone = Qwen3AudioProcessor::new()
                .preprocess_decoded(zero_padded)
                .unwrap();
            let features = padded.preprocess_decoded(clip.clone()).unwrap();
            assert_eq!(features.shape(), alone.shape());
            assert!(
                features
                    .iter()
                    .zip(&alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{} samples differ from the clip padded with zeros",
                clip.samples.len()
            );
            expected.push(alone);
        }

        let output = padded
            .preprocess_decoded_clips(&[&clips[0], &clips[1], &clips[2]])
            .unwrap();
        assert_eq!(output.item_sizes, vec![(128, 101), (128, 57), (128, 9)]);
        assert_eq!(output.feature_token_counts, vec![14, 8, 2]);
        let batch = output.encoder_input.as_f32();
        for (index, alone) in expected.iter().enumerate() {
            let beside = batch.slice(ndarray::s![index, .., ..alone.shape()[1]]);
            assert!(
                beside
                    .iter()
                    .zip(alone)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "clip {index} differs in the batch"
            );
        }

        let unpadded = Qwen3AudioProcessor::new()
            .preprocess_decoded_clips(&[&clips[0], &clips[1], &clips[2]])
            .unwrap();
        assert_eq!(unpadded.item_sizes, vec![(128, 100), (128, 56), (128, 8)]);
        assert_eq!(unpadded.feature_token_counts, vec![13, 7, 1]);
    }

    #[test]
    fn past_its_frames_a_short_clip_reads_as_silence() {
        let tone = |samples: usize, amplitude: f32| DecodedAudio {
            samples: (0..samples)
                .map(|index| (index as f32 * 0.07).sin() * amplitude)
                .collect(),
            sample_rate: 16_000,
        };
        let processor = Qwen3AudioProcessor::new();
        let short = tone(11_680, 0.05);
        let batch = processor
            .preprocess_decoded_clips(&[&tone(32_000, 0.5), &short])
            .unwrap()
            .encoder_input;
        let batch = batch.as_f32();
        let alone = processor
            .preprocess_decoded_clips(&[&short])
            .unwrap()
            .encoder_input;
        let alone = alone.as_f32();
        let silence = alone.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 2.0;
        let past = batch.slice(ndarray::s![1, .., alone.shape()[2]..]);
        assert!(!past.is_empty());
        for value in past {
            assert!(
                (value - silence).abs() < 1e-5,
                "past its frames the clip reads {value}, its silence {silence}"
            );
        }
    }

    #[test]
    fn rejects_sub_hop_clip_in_mixed_batch() {
        let error = Qwen3AudioProcessor::new()
            .preprocess_decoded_clips(&[&decoded(320), &decoded(159)])
            .unwrap_err();

        match error {
            TransformError::ShapeError(message) => assert_eq!(
                message,
                "Qwen3 audio clip at batch index 1 has 159 samples after resampling and truncation; at least 160 are required"
            ),
            other => panic!("expected a shape error, got {other}"),
        }
    }

    #[test]
    fn accepts_per_clip_hop_length_boundary() {
        let processor = Qwen3AudioProcessor::new();
        let expected_token_counts = vec![
            qwen3_audio_output_length(
                320 / processor.params().hop_length,
                processor.params().n_window,
            ),
            qwen3_audio_output_length(
                160 / processor.params().hop_length,
                processor.params().n_window,
            ),
        ];
        assert_eq!(expected_token_counts, vec![1, 1]);

        let output = processor
            .preprocess_decoded_clips(&[&decoded(320), &decoded(160)])
            .unwrap();

        assert_eq!(output.encoder_input.shape(), &[2, 128, 2]);
        assert_eq!(output.feature_token_counts, expected_token_counts);
        assert_eq!(output.item_sizes, vec![(128, 2), (128, 1)]);
    }

    #[test]
    fn reads_preprocessor_and_nested_model_config() {
        let preprocessor = PreProcessorConfig::from_json(
            r#"{"sampling_rate": 16000, "feature_size": 64, "n_fft": 320, "hop_length": 80, "n_samples": 4800000, "padding_value": 0.25}"#,
        )
        .unwrap();
        let params = Qwen3AudioParams::from_configs(
            &serde_json::json!({
                "thinker_config": {"audio_config": {"num_mel_bins": 96, "n_window": 64}}
            }),
            &preprocessor,
        );
        assert_eq!(params.sample_rate, 16_000);
        assert_eq!(params.n_mels, 64);
        assert_eq!(params.n_fft, 320);
        assert_eq!(params.hop_length, 80);
        assert_eq!(params.n_window, 64);
        assert_eq!(params.padding_value, 0.25);
        assert_eq!(params.max_samples, None);

        let truncating_preprocessor = PreProcessorConfig::from_json(
            r#"{"sampling_rate": 16000, "n_samples": 4800000, "truncation": true}"#,
        )
        .unwrap();
        let params =
            Qwen3AudioParams::from_configs(&serde_json::json!({}), &truncating_preprocessor);
        assert_eq!(params.max_samples, Some(4_800_000));

        let chunked_preprocessor = PreProcessorConfig::from_json(
            r#"{"sampling_rate": 16000, "chunk_length": 30, "truncation": true}"#,
        )
        .unwrap();
        let params = Qwen3AudioParams::from_configs(&serde_json::json!({}), &chunked_preprocessor);
        assert_eq!(params.max_samples, Some(480_000));

        let params = Qwen3AudioParams::from_configs(
            &serde_json::json!({
                "thinker_config": {"audio_config": {"num_mel_bins": 96}}
            }),
            &PreProcessorConfig::default(),
        );
        assert_eq!(params.n_mels, 96);
        assert_eq!(params.max_samples, None);
    }

    #[test]
    fn n_samples_is_padding_target_not_implicit_truncation() {
        let preprocessor = PreProcessorConfig::from_json(r#"{"n_samples": 320}"#).unwrap();
        let processor = Qwen3AudioProcessor::from_configs(&serde_json::json!({}), &preprocessor);
        let output = processor
            .preprocess_decoded_clips(&[&decoded(800)])
            .unwrap();

        assert_eq!(output.encoder_input.shape(), &[1, 128, 5]);
        assert_eq!(output.item_sizes, vec![(128, 5)]);
    }

    #[test]
    fn truncates_to_explicit_audio_limit() {
        let processor = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
            max_samples: Some(320),
            ..Default::default()
        });
        let output = processor
            .preprocess_decoded_clips(&[&decoded(800)])
            .unwrap();

        assert_eq!(output.encoder_input.shape(), &[1, 128, 2]);
        assert_eq!(output.feature_token_counts, vec![1]);
        assert_eq!(output.item_sizes, vec![(128, 2)]);
    }

    #[test]
    fn qwen_chunked_encoder_output_lengths_match_reference_formula() {
        assert_eq!(qwen3_audio_output_length(0, 50), 0);
        assert_eq!(qwen3_audio_output_length(1, 50), 1);
        assert_eq!(qwen3_audio_output_length(8, 50), 1);
        assert_eq!(qwen3_audio_output_length(9, 50), 2);
        assert_eq!(qwen3_audio_output_length(99, 50), 13);
        assert_eq!(qwen3_audio_output_length(100, 50), 13);
        assert_eq!(qwen3_audio_output_length(101, 50), 14);
        assert_eq!(qwen3_audio_output_length(3000, 50), 390);
        assert_eq!(qwen3_audio_output_length(17, 4), 3);
    }

    #[test]
    fn reflect_padding_matches_numpy_convention() {
        let pad = |s: &[f32], len, p| -> Vec<f32> {
            (0..len + 2 * p)
                .map(|i| reflected_sample(s, len, 0.0, p, i))
                .collect()
        };
        assert_eq!(
            pad(&[1.0, 2.0, 3.0], 3, 2),
            [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0]
        );
        assert_eq!(pad(&[2.0], 1, 2), [2.0; 5]);
        assert_eq!(
            pad(&[1.0, 2.0], 4, 2),
            [0.0, 2.0, 1.0, 2.0, 0.0, 0.0, 0.0, 2.0]
        );
        assert_eq!(pad(&[1.0, 2.0], 3, 0), [1.0, 2.0, 0.0]);
    }

    fn frame_by_frame_reference(
        samples: &[f32],
        padded_len: usize,
        frame_count: usize,
        params: &Qwen3AudioParams,
    ) -> Vec<f32> {
        let mut waveform = samples.to_vec();
        waveform.resize(padded_len, params.padding_value);
        let pad = params.n_fft / 2;
        let padded: Vec<f32> = (-(pad as isize)..(padded_len + pad) as isize)
            .map(|mut i| {
                let last = padded_len as isize - 1;
                while last > 0 && (i < 0 || i > last) {
                    i = if i < 0 { -i } else { 2 * last - i };
                }
                waveform[if last == 0 { 0 } else { i as usize }]
            })
            .collect();
        let fft_bins = params.n_fft / 2 + 1;
        let window = hann_window(params.n_fft);
        let mel_filters = mel_basis(params.sample_rate, params.n_fft, params.n_mels);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(params.n_fft);
        let mut buffer = vec![Complex32::new(0.0, 0.0); params.n_fft];
        let mut output = vec![0.0_f32; params.n_mels * frame_count];
        for frame in 0..frame_count {
            let start = frame * params.hop_length;
            for index in 0..params.n_fft {
                buffer[index] = Complex32::new(padded[start + index] * window[index], 0.0);
            }
            fft.process(&mut buffer);
            for mel in 0..params.n_mels {
                let filter = &mel_filters[mel * fft_bins..(mel + 1) * fft_bins];
                let mut value = 0.0_f32;
                for bin in 0..fft_bins {
                    let fft_value = buffer[bin];
                    let power = fft_value
                        .re
                        .mul_add(fft_value.re, fft_value.im * fft_value.im);
                    value = filter[bin].mul_add(power, value);
                }
                output[mel * frame_count + frame] = value.max(1e-10).log10();
            }
        }
        let peak = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = peak - 8.0;
        for value in &mut output {
            *value = (value.max(floor) + 4.0) / 4.0;
        }
        output
    }

    fn waveform_corpus() -> Vec<(String, Vec<f32>)> {
        let mut state = 0x243f_6a88_u32;
        let mut noise = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let mut corpus: Vec<(String, Vec<f32>)> = vec![
            (
                "tone".into(),
                (0..16_000)
                    .map(|i| (i as f32 * 0.001).sin() * 0.5)
                    .collect(),
            ),
            ("noise".into(), (0..16_000).map(|_| noise()).collect()),
            ("silence".into(), vec![0.0; 8_000]),
            ("impulse".into(), {
                let mut v = vec![0.0_f32; 8_000];
                v[7] = 1.0;
                v
            }),
            (
                "loud".into(),
                (0..8_000)
                    .map(|i| {
                        if (i / 37) % 2 == 0 {
                            30_000.0
                        } else {
                            -30_000.0
                        }
                    })
                    .collect(),
            ),
            (
                "quiet".into(),
                (0..8_000)
                    .map(|i| (i as f32 * 0.01).sin() * 1e-30)
                    .collect(),
            ),
        ];
        for frames in [1, 15, 16, 17, 31, 32, 33, 65] {
            let count = frames * 160 + 7;
            corpus.push((
                format!("{frames}_frames"),
                (0..count)
                    .map(|i| (i as f32 * 0.003).sin() * 0.3 + noise() * 0.05)
                    .collect(),
            ));
        }
        corpus
    }

    fn log_mel_of(processor: &Qwen3AudioProcessor, samples: &[f32]) -> Vec<f32> {
        processor
            .preprocess_decoded(DecodedAudio {
                samples: samples.to_vec(),
                sample_rate: 16_000,
            })
            .expect("log-mel")
            .into_raw_vec_and_offset()
            .0
    }

    fn assert_same_bits(name: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{name}: value count");
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.to_bits() == e.to_bits(),
                "{name}: value {index} is {a:?}, the frame-by-frame computation gives {e:?}"
            );
        }
    }

    #[test]
    fn the_batched_frontend_equals_the_frame_by_frame_computation_bit_for_bit() {
        let processor = Qwen3AudioProcessor::new();
        let params = processor.params().clone();
        for (name, samples) in waveform_corpus() {
            let frames = samples.len() / params.hop_length;
            assert_same_bits(
                &name,
                &log_mel_of(&processor, &samples),
                &frame_by_frame_reference(&samples, samples.len(), frames, &params),
            );
        }
    }

    #[test]
    fn chunk32_boundaries_and_tail_match_frame_by_frame_reference() {
        let processor = Qwen3AudioProcessor::new();
        let params = processor.params().clone();
        let make_signal = |len: usize| -> Vec<f32> {
            let mut state = 0x9e37_79b9_u32 ^ (len as u32);
            (0..len)
                .map(|i| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let n = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
                    (i as f32 * 0.017).sin() * 0.35 + (i as f32 * 0.113).cos() * 0.2 + n * 0.15
                })
                .collect()
        };
        // Sweep 1 frame, FFT batch (7/8/9), 16, chunk-32 (31/32/33), and multi-chunk tails.
        for frames in [1_usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 63, 64, 65] {
            let samples = make_signal(frames * params.hop_length + 37);
            let actual = log_mel_of(&processor, &samples);
            let expected = frame_by_frame_reference(&samples, samples.len(), frames, &params);
            for mel in 0..params.n_mels {
                for f in 0..frames {
                    let idx = mel * frames + f;
                    assert_eq!(
                        actual[idx].to_bits(),
                        expected[idx].to_bits(),
                        "frames={frames} mel={mel} frame={f}: got {:?} vs ref {:?}",
                        actual[idx],
                        expected[idx]
                    );
                }
            }
        }
        // Dirty-pool reuse at >= 256 KiB class (512 frames * 128 mels * 4 B = 256 KiB).
        std::thread::spawn(move || {
            let proc = Qwen3AudioProcessor::new();
            let samples = make_signal(512 * 160);
            let expected = frame_by_frame_reference(&samples, samples.len(), 512, proc.params());
            let clip = DecodedAudio {
                samples,
                sample_rate: 16_000,
            };
            let mut kept = scratch::take_f32(128 * 512);
            kept.fill(f32::NAN);
            let ptr = kept.as_ptr();
            scratch::give_f32(kept);
            let out = proc.preprocess_decoded_clips(&[&clip]).unwrap();
            let EncoderInput::F32(arr) = &out.encoder_input else {
                panic!("expected f32 features");
            };
            assert_eq!(arr.as_ptr(), ptr, "expected 256 KiB dirty scratch reuse");
            assert_same_bits("dirty_pool_512f", arr.as_slice().unwrap(), &expected);
        })
        .join()
        .unwrap();
        // Zero-frame clip (< hop_length samples) stays refused.
        assert!(processor.preprocess_decoded(decoded(159)).is_err());
    }

    #[test]
    fn a_batch_of_unequal_clips_equals_each_clip_alone() {
        let processor = Qwen3AudioProcessor::new();
        let params = processor.params().clone();
        let corpus = waveform_corpus();
        let clips: Vec<DecodedAudio> = corpus
            .iter()
            .map(|(_, samples)| DecodedAudio {
                samples: samples.clone(),
                sample_rate: 16_000,
            })
            .collect();
        let refs: Vec<&DecodedAudio> = clips.iter().collect();
        let output = processor.preprocess_decoded_clips(&refs).expect("batch");
        let longest = corpus.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
        let frames = longest / params.hop_length;
        assert_eq!(output.encoder_input.shape(), &[corpus.len(), 128, frames]);
        let values = output.encoder_input.as_f32();
        let values = values.as_slice_memory_order().expect("contiguous");
        for (index, (name, samples)) in corpus.iter().enumerate() {
            let own = samples.len() / params.hop_length;
            let alone = frame_by_frame_reference(samples, samples.len(), own, &params);
            let rows =
                values[index * 128 * frames..(index + 1) * 128 * frames].chunks_exact(frames);
            for (row, expected) in rows.zip(alone.chunks_exact(own)) {
                assert_same_bits(name, &row[..own], expected);
            }
        }
    }

    #[test]
    fn a_spectrum_that_overflows_takes_the_full_product_and_keeps_its_bits() {
        // f32 squares overflow above about 1.8e19, so every power term here is infinite.
        let processor = Qwen3AudioProcessor::new();
        let params = processor.params().clone();
        let overflowing: Vec<f32> = (0..4_000)
            .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
            .collect();
        assert!(
            a_power_term_overflows(&overflowing, &params),
            "the overflow fixture no longer overflows; the full-product path is untested"
        );
        let frames = overflowing.len() / params.hop_length;
        let expected = frame_by_frame_reference(&overflowing, overflowing.len(), frames, &params);
        assert!(
            expected.iter().all(|value| *value == -1.5),
            "the reference is the floor"
        );
        assert_same_bits("overflow", &log_mel_of(&processor, &overflowing), &expected);

        let mut mixed: Vec<f32> = (0..4_000).map(|i| (i as f32 * 0.03).sin() * 0.25).collect();
        mixed[800..960].copy_from_slice(&overflowing[..160]);
        let mixed_expected = frame_by_frame_reference(&mixed, mixed.len(), frames, &params);
        assert_same_bits(
            "mixed_chunk",
            &log_mel_of(&processor, &mixed),
            &mixed_expected,
        );

        let (_, ordinary) = waveform_corpus().swap_remove(1);
        assert!(
            !a_power_term_overflows(&ordinary, &params),
            "an ordinary clip should take the band product"
        );
    }

    #[test]
    fn overflow_in_chunk_and_tail_sub_batch_takes_full_product() {
        let processor = Qwen3AudioProcessor::new();
        let params = processor.params().clone();
        let burst: Vec<f32> = (0..160)
            .map(|i| if i % 2 == 0 { 1e30 } else { -1e30 })
            .collect();
        // First batch, frame 31, 1-frame tail (32/33), 8-frame tail (39/40), and sub-chunk (4/5).
        for (frames, spike_frame) in [(33_usize, 0_usize), (33, 31), (33, 32), (40, 39), (5, 4)] {
            let mut samples: Vec<f32> = (0..frames * params.hop_length)
                .map(|i| (i as f32 * 0.031).sin() * 0.25)
                .collect();
            let start = spike_frame * params.hop_length;
            samples[start..start + params.hop_length].copy_from_slice(&burst);
            assert!(
                a_power_term_overflows(&samples, &params),
                "frames={frames} spike={spike_frame}: expected power overflow"
            );
            let actual = log_mel_of(&processor, &samples);
            let expected = frame_by_frame_reference(&samples, samples.len(), frames, &params);
            assert_same_bits(
                &format!("overflow_f{frames}_s{spike_frame}"),
                &actual,
                &expected,
            );
        }
    }

    #[test]
    fn non_default_geometries_and_reflection_edges_keep_their_bits() {
        for (n_fft, hop_length, n_mels, padding_value, len) in [
            (320, 80, 64, 0.0, 2_573),
            (257, 64, 48, -0.125, 1_900),
            (400, 160, 128, 0.25, 160),
            (400, 160, 128, -0.5, 300),
            (8, 1, 4, 0.0, 1),
            (1, 1, 4, 0.0, 19),
        ] {
            let params = Qwen3AudioParams {
                n_mels,
                n_fft,
                hop_length,
                padding_value,
                ..Qwen3AudioParams::default()
            };
            let samples: Vec<f32> = (0..len).map(|i| (i as f32 * 0.07).cos() * 0.4).collect();
            let actual = log_mel_of(&Qwen3AudioProcessor::with_params(params.clone()), &samples);
            let expected = frame_by_frame_reference(&samples, len, len / hop_length, &params);
            assert_same_bits(&format!("{n_fft}/{hop_length}/{len}"), &actual, &expected);
        }
        for (n_fft, n_mels, n_window) in [
            (MAX_N_FFT + 1, 128, 50),
            (400, MAX_N_MELS + 1, 50),
            (400, 128, usize::MAX),
        ] {
            let bad = Qwen3AudioParams {
                n_mels,
                n_fft,
                n_window,
                ..Qwen3AudioParams::default()
            };
            let err = Qwen3AudioProcessor::with_params(bad).preprocess_decoded(decoded(320));
            assert!(err.is_err());
        }
    }

    #[test]
    fn mel_filter_bands_are_contiguous_and_sparse() {
        let params = Qwen3AudioParams::default();
        let fft_bins = params.n_fft / 2 + 1;
        let frontend = MelFrontend::build(&params);
        let mut non_zero = 0;
        for (mel, &(first, last)) in frontend.bands.iter().enumerate() {
            let row = &frontend.filters[mel * fft_bins..(mel + 1) * fft_bins];
            assert!(
                row[..first].iter().chain(&row[last..]).all(|w| *w == 0.0),
                "mel row {mel} carries weight outside [{first}, {last}); the band product \
                 would drop it"
            );
            non_zero += row.iter().filter(|w| **w != 0.0).count();
        }
        assert!(
            non_zero * 50 < params.n_mels * fft_bins,
            "the filter bank is {non_zero}/{} non-zero, denser than the band product assumes",
            params.n_mels * fft_bins
        );
    }

    #[test]
    fn the_fused_and_unfused_power_terms_really_do_differ() {
        let params = Qwen3AudioParams::default();
        let (_, samples) = waveform_corpus().swap_remove(1);
        let window = hann_window(params.n_fft);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(params.n_fft);
        let mut buffer = vec![Complex32::new(0.0, 0.0); params.n_fft];
        let (mut differing, mut total) = (0_usize, 0_usize);
        for frame in 0..40 {
            let start = frame * params.hop_length;
            for index in 0..params.n_fft {
                buffer[index] = Complex32::new(samples[start + index] * window[index], 0.0);
            }
            fft.process(&mut buffer);
            for bin in &buffer[..params.n_fft / 2 + 1] {
                let fused = bin.re.mul_add(bin.re, bin.im * bin.im);
                let unfused = bin.re * bin.re + bin.im * bin.im;
                total += 1;
                differing += usize::from(fused.to_bits() != unfused.to_bits());
            }
        }
        assert!(
            differing > 0,
            "the two power formulations agreed on all {total} bins"
        );
    }

    fn a_power_term_overflows(samples: &[f32], params: &Qwen3AudioParams) -> bool {
        let window = hann_window(params.n_fft);
        let fft = FftPlanner::<f32>::new().plan_fft_forward(params.n_fft);
        let mut buffer = vec![Complex32::new(0.0, 0.0); params.n_fft];
        (0..samples.len() / params.hop_length).any(|frame| {
            let start = frame * params.hop_length;
            for index in 0..params.n_fft {
                let sample = samples.get(start + index).copied().unwrap_or(0.0);
                buffer[index] = Complex32::new(sample * window[index], 0.0);
            }
            fft.process(&mut buffer);
            buffer[..params.n_fft / 2 + 1]
                .iter()
                .any(|bin| !bin.re.mul_add(bin.re, bin.im * bin.im).is_finite())
        })
    }

    #[test]
    fn a_processor_clone_shares_the_built_frontend_and_computes_the_same_bits() {
        let processor = Qwen3AudioProcessor::new();
        let (_, samples) = waveform_corpus().swap_remove(1);
        let before = log_mel_of(&processor, &samples);
        let clone = processor.clone();
        assert_same_bits("clone", &log_mel_of(&clone, &samples), &before);
        assert!(
            Arc::ptr_eq(
                processor.frontend.get().expect("built"),
                clone.frontend.get().expect("built")
            ),
            "a clone after the first clip carries the same tables"
        );
    }

    fn padding_processor(min_length: usize) -> Qwen3AudioProcessor {
        Qwen3AudioProcessor::with_params(Qwen3AudioParams {
            min_length,
            ..Qwen3AudioParams::default()
        })
    }

    #[test]
    fn pads_a_clip_under_min_length_with_real_frames() {
        let output = padding_processor(8000)
            .preprocess_decoded_clips(&[&decoded(1600), &decoded(8001)])
            .unwrap();

        assert_eq!(output.encoder_input.shape(), &[2, 128, 50]);
        assert_eq!(output.feature_token_counts, vec![7, 7]);
        assert_eq!(output.item_sizes, vec![(128, 50), (128, 50)]);
    }

    #[test]
    fn serves_a_sub_hop_clip_padded_to_min_length() {
        let output = padding_processor(8000)
            .preprocess_decoded_clips(&[&decoded(100)])
            .unwrap();

        assert_eq!(output.feature_token_counts, vec![7]);
        assert!(matches!(
            output.model_specific.get("audio_feature_lengths"),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &vec![50]
        ));
    }

    fn processor_of(preprocessor_json: &str) -> Qwen3AudioProcessor {
        let preprocessor = PreProcessorConfig::from_json(preprocessor_json).unwrap();
        Qwen3AudioProcessor::from_configs(&serde_json::json!({}), &preprocessor)
    }

    #[test]
    fn reads_min_length_from_the_config() {
        let min_length = |json: &str| processor_of(json).params().min_length;
        assert_eq!(min_length(r#"{"min_length": 8000}"#), 8000);
        assert_eq!(min_length(r#"{"min_length": 8000.0}"#), 8000);
        assert_eq!(min_length("{}"), 0);
    }

    #[test]
    fn refuses_every_clip_of_a_min_length_that_is_no_sample_count() {
        for value in [r#""8000""#, "-1", "0.5"] {
            let error = processor_of(&format!(r#"{{"min_length": {value}}}"#))
                .preprocess_decoded_clips(&[&decoded(8001)])
                .unwrap_err();

            match error {
                TransformError::ShapeError(message) => assert_eq!(
                    message,
                    format!("Qwen3 audio min_length must be a non-negative integer, got {value}")
                ),
                other => panic!("expected a shape error, got {other}"),
            }
        }
    }

    #[test]
    fn refuses_non_finite_samples_across_positions_and_preserves_refusal_order() {
        let processor = Qwen3AudioProcessor::new();
        let make = |samples: Vec<f32>, sample_rate: usize| DecodedAudio {
            samples,
            sample_rate,
        };
        let expect_non_finite = |clips: &[&DecodedAudio], label: &str| {
            let err = processor.preprocess_decoded_clips(clips).expect_err(label);
            match err {
                TransformError::ShapeError(msg) => {
                    assert_eq!(msg, "decoded audio contains a non-finite sample", "{label}");
                }
                other => panic!("{label}: expected ShapeError, got {other}"),
            }
        };

        // First, last, partial vector tail (len 255 & 259), and every 257th position.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (len, pos) in [
                (160usize, 0usize),
                (160, 159),
                (255, 252),
                (259, 257),
                (1025, 0),
                (1025, 257),
                (1025, 514),
                (1025, 771),
                (1025, 1024),
            ] {
                let mut s = vec![0.25_f32; len];
                s[pos] = bad;
                let clip = make(s, 16_000);
                expect_non_finite(&[&clip], &format!("bad={bad} len={len} pos={pos}"));
            }
        }

        let finite_edge = make([f32::MIN_POSITIVE * 0.5, -0.0_f32].repeat(128), 16_000);
        assert!(processor.preprocess_decoded_clips(&[&finite_edge]).is_ok());

        let good = make(vec![0.1_f32; 256], 16_000);
        let mut bad_tail = vec![0.1_f32; 255];
        bad_tail[253] = f32::NAN;
        let bad_clip = make(bad_tail, 16_000);
        expect_non_finite(&[&good, &bad_clip], "second clip tail NaN");

        let bad_rate = make(vec![f32::NAN; 160], 0);
        assert_eq!(
            processor
                .preprocess_decoded_clips(&[&bad_rate])
                .unwrap_err()
                .to_string(),
            "Shape error: decoded audio sample rate must be positive"
        );
        let empty = make(Vec::new(), 16_000);
        assert_eq!(
            processor
                .preprocess_decoded_clips(&[&empty, &bad_clip])
                .unwrap_err()
                .to_string(),
            "Shape error: decoded audio contains no samples"
        );
        let err = processor
            .preprocess_decoded_clips_within(&[&bad_clip], 1)
            .expect_err("finiteness must run ahead of feature byte cap");
        assert_eq!(
            err.to_string(),
            "Shape error: decoded audio contains a non-finite sample"
        );
    }

    #[test]
    fn non_finite_sample_at_chunk32_positions_raises_same_error() {
        let processor = Qwen3AudioProcessor::new();
        // First frame, frame 31, tail chunk (32/33), sub-chunk clip (5 frames), and 1-sample clip.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (len, pos) in [
                (33 * 160_usize, 0_usize),
                (33 * 160, 31 * 160 + 80),
                (33 * 160, 32 * 160 + 159),
                (5 * 160, 4 * 160 + 159),
                (160, 0),
                (1, 0),
            ] {
                let mut samples = vec![0.125_f32; len];
                samples[pos] = bad;
                let clip = DecodedAudio {
                    samples,
                    sample_rate: 16_000,
                };
                let err = processor
                    .preprocess_decoded_clips(&[&clip])
                    .expect_err(&format!("bad={bad} len={len} pos={pos}"));
                assert_eq!(
                    err.to_string(),
                    "Shape error: decoded audio contains a non-finite sample",
                    "bad={bad} len={len} pos={pos}"
                );
            }
        }
    }

    #[test]
    fn bounds_min_length_like_the_other_sizes() {
        assert!(padding_processor(1 << 24).validate_params().is_ok());
        assert!(padding_processor((1 << 24) + 1).validate_params().is_err());
    }

    #[test]
    fn the_pad_stops_at_max_samples() {
        let output = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
            min_length: 8000,
            max_samples: Some(320),
            ..Qwen3AudioParams::default()
        })
        .preprocess_decoded_clips(&[&decoded(100)])
        .unwrap();

        assert_eq!(output.encoder_input.shape(), &[1, 128, 2]);
        assert_eq!(output.item_sizes, vec![(128, 2)]);
    }

    #[test]
    fn the_whole_hop_pad_stops_at_max_samples() {
        let output = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
            max_samples: Some(330),
            ..Qwen3AudioParams::default()
        })
        .with_whole_hop_pad()
        .preprocess_decoded_clips(&[&decoded(1000)])
        .unwrap();

        assert_eq!(output.encoder_input.shape(), &[1, 128, 2]);
        assert_eq!(output.item_sizes, vec![(128, 2)]);
    }

    #[test]
    fn the_padded_batch_is_held_to_its_bound() {
        let processor = Qwen3AudioProcessor::new();
        let (long, short) = (decoded(1600), decoded(160));
        let bound = 2 * 128 * 10 * size_of::<f32>();

        let output = processor
            .preprocess_decoded_clips_within(&[&long, &short], bound)
            .unwrap();
        assert_eq!(output.encoder_input.shape(), &[2, 128, 10]);

        let error = processor
            .preprocess_decoded_clips_within(&[&long, &short], bound - 1)
            .unwrap_err();
        assert!(matches!(error, TransformError::ShapeError(_)), "{error}");
        assert!(error.to_string().contains("10240 bytes"), "{error}");

        let error = processor
            .preprocess_decoded_clips_within(
                &[&long, &short, &decoded(100)],
                3 * 128 * 10 * size_of::<f32>() - 1,
            )
            .unwrap_err();
        assert!(error.to_string().contains("output limit"), "{error}");
    }
    #[test]
    fn a_mel_scratch_above_its_bound_is_not_kept() {
        std::thread::spawn(|| {
            let wide = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 4096,
                ..Qwen3AudioParams::default()
            });
            let clip = DecodedAudio {
                samples: vec![0.1; 16_000],
                sample_rate: 16_000,
            };
            wide.preprocess_decoded_clips(&[&clip]).unwrap();
            MEL_SCRATCH.with(|slot| {
                assert!(
                    slot.borrow().is_none(),
                    "oversized scratch must not be kept"
                );
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn mel_scratch_reuse_matches_fresh_across_lengths_and_n_fft() {
        std::thread::spawn(|| {
            let p_def = Qwen3AudioProcessor::default();
            let p_wide = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 1024,
                ..Qwen3AudioParams::default()
            });
            let c1 = DecodedAudio {
                samples: (0..16_000)
                    .map(|i| (i as f32 * 0.013).sin() * 0.3)
                    .collect(),
                sample_rate: 16_000,
            };
            let c2 = DecodedAudio {
                samples: (0..4_123).map(|i| (i as f32 * 0.029).cos() * 0.5).collect(),
                sample_rate: 16_000,
            };
            let want1: Vec<u32> = p_def
                .preprocess_decoded_clips(&[&c1])
                .unwrap()
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let _ = p_wide.preprocess_decoded_clips(&[&c1]).unwrap();
            let got2: Vec<u32> = p_def
                .preprocess_decoded_clips(&[&c2])
                .unwrap()
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let got1: Vec<u32> = p_def
                .preprocess_decoded_clips(&[&c1])
                .unwrap()
                .encoder_input
                .as_f32()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got1, want1);
            let want2: Vec<u32> = std::thread::spawn(move || {
                Qwen3AudioProcessor::default()
                    .preprocess_decoded_clips(&[&c2])
                    .unwrap()
                    .encoder_input
                    .as_f32()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .join()
            .unwrap();
            assert_eq!(got2, want2);
        })
        .join()
        .unwrap();
    }
    #[test]
    fn mel_scratch_survives_in_bound_n_fft_alternation() {
        std::thread::spawn(|| {
            let p1024 = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 1024,
                ..Qwen3AudioParams::default()
            });
            let p2048 = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 2048,
                ..Qwen3AudioParams::default()
            });
            let p4096 = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 4096,
                ..Qwen3AudioParams::default()
            });
            let clip = DecodedAudio {
                samples: vec![0.1; 16_000],
                sample_rate: 16_000,
            };
            p1024.preprocess_decoded_clips(&[&clip]).unwrap();
            p2048.preprocess_decoded_clips(&[&clip]).unwrap();
            let ptr_2048 = MEL_SCRATCH.with(|slot| {
                let guard = slot.borrow();
                let s = guard.as_ref().expect("1024 -> 2048 must stay kept");
                assert_eq!(s.power_cols.capacity(), MAX_KEPT_POWER_COLS);
                assert_eq!(s.frames.capacity(), MAX_KEPT_FRAMES);
                s.power_cols.as_ptr() as usize
            });
            p1024.preprocess_decoded_clips(&[&clip]).unwrap();
            p2048.preprocess_decoded_clips(&[&clip]).unwrap();
            MEL_SCRATCH.with(|slot| {
                let guard = slot.borrow();
                let s = guard.as_ref().expect("2048 -> 1024 -> 2048 must stay kept");
                assert_eq!(s.power_cols.capacity(), MAX_KEPT_POWER_COLS);
                assert_eq!(s.power_cols.as_ptr() as usize, ptr_2048);
            });
            p4096.preprocess_decoded_clips(&[&clip]).unwrap();
            MEL_SCRATCH.with(|slot| {
                assert!(
                    slot.borrow().is_none(),
                    "out-of-bound n_fft must still drop scratch"
                );
            });
            let p1536 = Qwen3AudioProcessor::with_params(Qwen3AudioParams {
                n_fft: 1536,
                ..Qwen3AudioParams::default()
            });
            p1536.preprocess_decoded_clips(&[&clip]).unwrap();
            p2048.preprocess_decoded_clips(&[&clip]).unwrap();
            MEL_SCRATCH.with(|slot| {
                let guard = slot.borrow();
                let s = guard.as_ref().expect("1536 -> 2048 must stay kept");
                assert_eq!(s.frames.capacity(), MAX_KEPT_FRAMES);
                assert_eq!(s.power_cols.capacity(), MAX_KEPT_POWER_COLS);
                assert_eq!(s.fft_scratch.capacity(), s.fft_scratch.len());
            });
        })
        .join()
        .unwrap();
    }
}
