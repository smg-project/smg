use std::sync::Arc;

use ndarray::Array2;
use serde_json::Value;
use thiserror::Error;

use crate::{
    audio::{
        finite::all_finite_f32,
        reserve_refused,
        transforms::{bandlimited_resample, bandlimited_resample_into},
        AudioPreProcessor, DecodedAudio,
    },
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    error::TransformError,
    types::AudioClip,
    vision::scratch,
};

#[cfg(test)]
thread_local! {
    static DIRECT_RESAMPLE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_direct_resample_calls() -> usize {
    DIRECT_RESAMPLE_CALLS.with(|c| c.replace(0))
}

pub const NEMOTRON_AUDIO_LENGTH_KEY: &str = "audio_signal_length";

/// Limit on the padded output batch (256 MiB), independent of the decoder's per-clip byte limit;
/// decoded inputs and resampling scratch are additional memory.
pub const NEMOTRON_MAX_PADDED_AUDIO_BYTES: usize = 256 * 1024 * 1024;

/// A required geometry field is absent, or a supplied value is invalid.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NemotronTranscribeConfigError {
    #[error("missing {field}")]
    Missing { field: String },
    #[error("invalid {field}: {reason}")]
    Invalid { field: String, reason: String },
}

/// Geometry consumed by vLLM's native audio tower, resolved from either its normalized config or
/// the published NeMo checkpoint's perception config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemotronTranscribeAudioParams {
    pub sample_rate: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub subsampling_factor: usize,
}

impl NemotronTranscribeAudioParams {
    pub fn from_config(config: &Value) -> Result<Self, NemotronTranscribeConfigError> {
        let invalid = |field: &str, reason: &str| NemotronTranscribeConfigError::Invalid {
            field: field.to_string(),
            reason: reason.to_string(),
        };
        let positive = |value: Option<&Value>, field: &str| {
            let value = value.ok_or_else(|| NemotronTranscribeConfigError::Missing {
                field: field.to_string(),
            })?;
            value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or_else(|| invalid(field, "expected a positive integer"))
        };
        // vLLM re-resolves perception when present, even if audio_config exists.
        let (sample_rate, hop_length, n_fft, factor) = if config
            .get("perception")
            .is_some_and(|p| !p.is_null() && p.as_object().is_none_or(|p| !p.is_empty()))
        {
            let pre = &config["perception"]["preprocessor"];
            let default_rate = Value::from(16_000);
            let sample_rate = positive(
                pre.get("sample_rate").or(Some(&default_rate)),
                "perception.preprocessor.sample_rate",
            )?;
            let stride = pre
                .get("window_stride")
                .map_or(Some(0.01), Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| {
                    invalid(
                        "perception.preprocessor.window_stride",
                        "expected positive seconds",
                    )
                })?;
            let hop = stride * sample_rate as f64;
            if hop < 1.0 || hop >= usize::MAX as f64 {
                return Err(invalid(
                    "perception.preprocessor.window_stride",
                    "hop length is out of range",
                ));
            }
            let n_fft = if pre
                .get("n_fft")
                .is_none_or(|v| v.is_null() || v.as_u64() == Some(0))
            {
                let window = pre
                    .get("window_size")
                    .map_or(Some(0.02), Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| {
                        invalid(
                            "perception.preprocessor.window_size",
                            "expected positive seconds",
                        )
                    })?;
                let samples = window * sample_rate as f64;
                if samples < 1.0 || samples >= usize::MAX as f64 {
                    return Err(invalid(
                        "perception.preprocessor.window_size",
                        "window is out of range",
                    ));
                }
                (samples as usize)
                    .checked_next_power_of_two()
                    .ok_or_else(|| {
                        invalid("perception.preprocessor.window_size", "FFT size overflows")
                    })?
            } else {
                positive(pre.get("n_fft"), "perception.preprocessor.n_fft")?
            };
            let default_factor = Value::from(4);
            let factor = positive(
                config
                    .pointer("/pe_encoder_config/asr_encoder_cfg/subsampling_factor")
                    .or(Some(&default_factor)),
                "pe_encoder_config.asr_encoder_cfg.subsampling_factor",
            )?;
            (sample_rate, hop as usize, n_fft, factor)
        } else {
            let pre = &config["audio_config"]["preprocessor"];
            (
                positive(
                    pre.get("sample_rate"),
                    "audio_config.preprocessor.sample_rate",
                )?,
                positive(
                    pre.get("hop_length"),
                    "audio_config.preprocessor.hop_length",
                )?,
                positive(pre.get("n_fft"), "audio_config.preprocessor.n_fft")?,
                positive(
                    config.pointer("/audio_config/asr_encoder/subsampling_factor"),
                    "audio_config.asr_encoder.subsampling_factor",
                )?,
            )
        };
        // Refuse other rates instead of silently treating an unrelated SpeechLM as this model.
        if sample_rate != 16_000 {
            return Err(invalid(
                "sample_rate",
                "Nemotron Transcribe requires 16000 Hz",
            ));
        }
        if n_fft % 2 != 0 {
            return Err(invalid("n_fft", "expected an even FFT size"));
        }
        Ok(Self {
            sample_rate,
            hop_length,
            n_fft,
            subsampling_factor: factor,
        })
    }

    /// Native `_num_audio_embeddings`: STFT frame floor followed by the feature-stacking ceiling.
    pub fn token_count(&self, samples: usize) -> usize {
        (samples.max(self.hop_length) / self.hop_length).div_ceil(self.subsampling_factor)
    }
}

#[derive(Debug, Clone)]
pub struct NemotronTranscribeAudioProcessor {
    params: NemotronTranscribeAudioParams,
}

impl NemotronTranscribeAudioProcessor {
    pub fn from_config(config: &Value) -> Result<Self, NemotronTranscribeConfigError> {
        Ok(Self {
            params: NemotronTranscribeAudioParams::from_config(config)?,
        })
    }

    pub fn params(&self) -> &NemotronTranscribeAudioParams {
        &self.params
    }

    /// Resamples each clip to the model's rate and right-pads the batch to its longest clip.
    pub fn preprocess_decoded(
        &self,
        clips: &[DecodedAudio],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_refs(clips.iter())
    }

    fn preprocess_refs<'a>(
        &self,
        clips: impl ExactSizeIterator<Item = &'a DecodedAudio> + Clone,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_refs_with_budget(clips, NEMOTRON_MAX_PADDED_AUDIO_BYTES)
    }

    fn preprocess_refs_with_budget<'a>(
        &self,
        clips: impl ExactSizeIterator<Item = &'a DecodedAudio> + Clone,
        max_bytes: usize,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let batch_size = clips.len();
        if batch_size == 0 {
            return Err(TransformError::EmptyBatch);
        }
        // Inspect the entire batch before allocating or resampling: a short clip beside a long one
        // still consumes a full padded row.
        let mut width = 0;
        for (index, clip) in clips.clone().enumerate() {
            if clip.sample_rate == 0 || clip.samples.is_empty() || !all_finite_f32(&clip.samples) {
                return Err(TransformError::ShapeError(format!("invalid audio clip at batch index {index}: expected finite samples and a positive sample rate")));
            }
            let length = resampled_length(
                clip.samples.len(),
                clip.sample_rate,
                self.params.sample_rate,
            )?
            .max(self.params.hop_length);
            u32::try_from(length)
                .map_err(|_| TransformError::ShapeError("audio length exceeds u32".to_string()))?;
            width = width.max(length);
        }
        let elements = padded_batch_elements(batch_size, width, max_bytes)?;
        let mut samples_lease = scratch::try_take_f32_from_shelf_lease(elements)
            .map_err(|error| reserve_refused("failed to allocate padded audio batch", error))?;
        let mut lengths = reserved_vec(batch_size, "audio lengths")?;
        let mut counts = reserved_vec(batch_size, "audio token counts")?;
        let mut sizes = reserved_vec(batch_size, "audio item sizes")?;
        let samples = samples_lease.as_mut();
        samples.clear();
        for clip in clips {
            let expected_resampled = resampled_length(
                clip.samples.len(),
                clip.sample_rate,
                self.params.sample_rate,
            )?;
            let row_start = samples.len();
            if clip.sample_rate == self.params.sample_rate {
                samples.extend_from_slice(&clip.samples);
            } else if batch_size == 1 {
                #[cfg(test)]
                DIRECT_RESAMPLE_CALLS.with(|c| c.set(c.get() + 1));
                bandlimited_resample_into(
                    &clip.samples,
                    clip.sample_rate,
                    self.params.sample_rate,
                    samples,
                )?;
            } else {
                let resampled =
                    bandlimited_resample(&clip.samples, clip.sample_rate, self.params.sample_rate)?;
                samples.extend_from_slice(&resampled);
            }
            let waveform_len = samples.len() - row_start;
            if waveform_len != expected_resampled {
                return Err(TransformError::ShapeError(
                    "resampled audio length does not match preflight length".to_string(),
                ));
            }
            let length = waveform_len.max(self.params.hop_length);
            let size = u32::try_from(length)
                .map_err(|_| TransformError::ShapeError("audio length exceeds u32".to_string()))?;
            if waveform_len > width {
                return Err(TransformError::ShapeError(
                    "resampled audio exceeds preflight width".to_string(),
                ));
            }
            let row_end = row_start + width;
            if samples.len() < row_end {
                samples.resize(row_end, 0.0);
            }
            lengths.push(i64::from(size));
            sizes.push((size, 1));
            counts.push(self.params.token_count(length));
        }
        if samples_lease.as_mut().len() != elements {
            return Err(TransformError::ShapeError(
                "padded audio batch element count mismatch".to_string(),
            ));
        }
        let samples = samples_lease.into_vec();
        let batch = Array2::from_shape_vec((batch_size, width), samples)
            .map_err(|error| TransformError::ShapeError(error.to_string()))?;
        Ok(
            PreprocessedEncoderInputs::new(batch, counts, sizes).with_extra(
                NEMOTRON_AUDIO_LENGTH_KEY,
                ModelSpecificValue::int_1d(lengths),
            ),
        )
    }
}

fn resampled_length(
    samples: usize,
    source_rate: usize,
    target_rate: usize,
) -> Result<usize, TransformError> {
    let length = (samples as u128 * target_rate as u128).div_ceil(source_rate as u128);
    usize::try_from(length)
        .map_err(|_| TransformError::ShapeError("resampled audio length exceeds usize".to_string()))
}

fn padded_batch_elements(
    batch_size: usize,
    width: usize,
    max_bytes: usize,
) -> Result<usize, TransformError> {
    let elements = batch_size.checked_mul(width).ok_or_else(|| {
        TransformError::ShapeError("padded audio batch element count overflow".to_string())
    })?;
    let bytes = elements.checked_mul(size_of::<f32>()).ok_or_else(|| {
        TransformError::ShapeError("padded audio batch byte count overflow".to_string())
    })?;
    if bytes > max_bytes {
        return Err(TransformError::ShapeError(format!(
            "padded audio batch requires {bytes} bytes, exceeding the {max_bytes}-byte output limit"
        )));
    }
    Ok(elements)
}

fn reserved_vec<T>(capacity: usize, label: &str) -> Result<Vec<T>, TransformError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|error| reserve_refused(format_args!("failed to allocate {label}"), error))?;
    Ok(values)
}

impl AudioPreProcessor for NemotronTranscribeAudioProcessor {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_refs(clips.iter().map(|clip| clip.decoded()))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_refused_buffer_reservation_is_no_fault_of_the_clip() {
        // A capacity past isize::MAX bytes is refused without asking the allocator.
        assert!(matches!(
            reserved_vec::<f32>(usize::MAX, "the audio batch"),
            Err(TransformError::ReserveRefused(message))
                if message.starts_with("failed to allocate the audio batch: ")
        ));
    }

    fn config() -> Value {
        json!({"audio_config": {"preprocessor": {"sample_rate":16000,"hop_length":160,"n_fft":512},"asr_encoder":{"subsampling_factor":8}}})
    }
    fn clip(samples: usize, rate: usize) -> DecodedAudio {
        DecodedAudio {
            samples: vec![0.25; samples],
            sample_rate: rate,
        }
    }

    #[test]
    fn native_frame_and_subsampling_boundaries() {
        let params = NemotronTranscribeAudioParams::from_config(&config()).unwrap();
        for (samples, expected) in [
            (0, 1),
            (1, 1),
            (159, 1),
            (160, 1),
            (319, 1),
            (1279, 1),
            (1280, 1),
            (1439, 1),
            (1440, 2),
            (15999, 13),
            (16000, 13),
            (480000, 375),
        ] {
            assert_eq!(params.token_count(samples), expected, "samples={samples}");
        }
        let mut varied = config();
        varied["audio_config"]["preprocessor"]["n_fft"] = json!(400);
        assert_eq!(
            NemotronTranscribeAudioParams::from_config(&varied)
                .unwrap()
                .token_count(1440),
            2
        );
    }

    #[test]
    fn public_salm_config_takes_precedence_over_legacy_audio_config() {
        let config = json!({"audio_config": {"model_type":"nemotron3_5_transcribe_audio"},"perception":{"preprocessor":{"sample_rate":16000,"window_stride":0.01,"window_size":0.025,"n_fft":512}},"pe_encoder_config":{"asr_encoder_cfg":{"subsampling_factor":8}}});
        assert_eq!(
            NemotronTranscribeAudioParams::from_config(&config).unwrap(),
            NemotronTranscribeAudioParams {
                sample_rate: 16000,
                hop_length: 160,
                n_fft: 512,
                subsampling_factor: 8
            }
        );
        let mut fallback = config;
        fallback["perception"]["preprocessor"]["n_fft"] = Value::Null;
        assert_eq!(
            NemotronTranscribeAudioParams::from_config(&fallback)
                .unwrap()
                .n_fft,
            512
        );
        fallback["perception"]["preprocessor"]
            .as_object_mut()
            .unwrap()
            .remove("sample_rate");
        fallback["pe_encoder_config"]["asr_encoder_cfg"]
            .as_object_mut()
            .unwrap()
            .remove("subsampling_factor");
        let defaults = NemotronTranscribeAudioParams::from_config(&fallback).unwrap();
        assert_eq!(defaults.sample_rate, 16_000);
        assert_eq!(defaults.subsampling_factor, 4);
    }

    #[test]
    fn batch_padding_preserves_true_lengths_samples_and_counts() {
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let output = processor
            .preprocess_decoded(&[clip(1, 16000), clip(1440, 16000)])
            .unwrap();
        assert_eq!(output.encoder_input.shape(), &[2, 1440]);
        assert_eq!(output.feature_token_counts, [1, 2]);
        assert_eq!(output.item_sizes, [(160, 1), (1440, 1)]);
        match &output.model_specific[NEMOTRON_AUDIO_LENGTH_KEY] {
            ModelSpecificValue::IntTensor { data, shape } => {
                assert_eq!(data, &[160, 1440]);
                assert_eq!(shape, &[2]);
            }
            _ => panic!("expected int64 lengths"),
        }
        let values = output.encoder_input.as_f32();
        assert_eq!(values[[0, 0]], 0.25);
        assert!(values
            .index_axis(ndarray::Axis(0), 0)
            .iter()
            .skip(1)
            .all(|v| *v == 0.0));
        assert!(values
            .index_axis(ndarray::Axis(0), 1)
            .iter()
            .all(|v| *v == 0.25));
    }

    #[test]
    fn padded_batch_budget_counts_padding_and_accepts_exact_limit() {
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let clips = [clip(1, 16000), clip(161, 16000)];
        let required_bytes = 2 * 161 * size_of::<f32>();
        assert!(processor
            .preprocess_refs_with_budget(clips.iter(), required_bytes)
            .is_ok());
        let error = processor
            .preprocess_refs_with_budget(clips.iter(), required_bytes - 1)
            .unwrap_err();
        assert!(error.to_string().contains("output limit"), "{error}");
        // One low-rate sample expands to 16,000 output samples. Budgeting
        // must use the resampled length, before invoking the resampler.
        let clips = [clip(1, 1)];
        let error = processor
            .preprocess_refs_with_budget(clips.iter(), 640)
            .unwrap_err();
        assert!(error.to_string().contains("64000 bytes"), "{error}");
    }

    #[test]
    fn padded_batch_sizing_rejects_overflow_without_allocating() {
        assert!(padded_batch_elements(usize::MAX, 2, usize::MAX).is_err());
        assert!(padded_batch_elements(1, usize::MAX, usize::MAX).is_err());
        assert!(resampled_length(usize::MAX, 1, 16000).is_err());
        assert_eq!(resampled_length(161, 48000, 16000).unwrap(), 54);
        assert_eq!(padded_batch_elements(2, 160, 1280).unwrap(), 320);
    }

    #[test]
    fn equal_length_rows_preserve_distinct_samples() {
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let clips = [
            clip(160, 16000),
            DecodedAudio {
                samples: (0..160).map(|sample| sample as f32 / 160.0).collect(),
                sample_rate: 16000,
            },
        ];
        let output = processor.preprocess_decoded(&clips).unwrap();
        assert_eq!(output.encoder_input.shape(), &[2, 160]);
        for (row, clip) in output.encoder_input.as_f32().outer_iter().zip(&clips) {
            assert_eq!(row.as_slice().unwrap(), clip.samples);
        }
    }

    #[test]
    fn distinguishes_missing_fields_from_invalid_values() {
        for field in ["sample_rate", "hop_length", "n_fft"] {
            let mut config = config();
            config["audio_config"]["preprocessor"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            let path = format!("audio_config.preprocessor.{field}");
            assert_eq!(
                NemotronTranscribeAudioParams::from_config(&config),
                Err(NemotronTranscribeConfigError::Missing {
                    field: path.clone()
                })
            );
            for value in [Value::Null, json!(0), json!("invalid")] {
                config["audio_config"]["preprocessor"][field] = value;
                assert!(matches!(
                    NemotronTranscribeAudioParams::from_config(&config),
                    Err(NemotronTranscribeConfigError::Invalid { field, .. }) if field == path
                ));
            }
        }
        let mut config = config();
        config["audio_config"]["asr_encoder"]
            .as_object_mut()
            .unwrap()
            .remove("subsampling_factor");
        assert_eq!(
            NemotronTranscribeAudioParams::from_config(&config),
            Err(NemotronTranscribeConfigError::Missing {
                field: "audio_config.asr_encoder.subsampling_factor".to_string()
            })
        );
    }

    #[test]
    fn resamples_before_counting_and_rejects_invalid_audio() {
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let output = processor
            .preprocess_decoded(&[clip(8000, 8000), clip(48000, 48000)])
            .unwrap();
        assert_eq!(output.feature_token_counts, [13, 13]);
        match &output.model_specific[NEMOTRON_AUDIO_LENGTH_KEY] {
            ModelSpecificValue::IntTensor { data, shape } => {
                assert_eq!(data, &[16000, 16000]);
                assert_eq!(shape, &[2]);
            }
            _ => panic!("expected int64 lengths"),
        }
        assert!(processor.preprocess_decoded(&[]).is_err());
        for bad in [
            clip(0, 16000),
            clip(4, 0),
            DecodedAudio {
                samples: vec![f32::NAN],
                sample_rate: 16000,
            },
            DecodedAudio {
                samples: vec![f32::INFINITY],
                sample_rate: 16000,
            },
        ] {
            assert!(processor.preprocess_decoded(&[bad]).is_err());
        }
    }

    /// Pins per-clip refusal order and batch index text across `[valid, NaN]`,
    /// `[NaN, over-cap]`, and `[empty, NaN]` batches.
    #[test]
    fn batch_refusal_order_names_the_first_invalid_clip() {
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let valid = clip(100, 16_000);
        let mut nan_clip = clip(100, 16_000);
        nan_clip.samples[73] = f32::NAN;
        let mut tail_inf = clip(37, 16_000);
        tail_inf.samples[36] = f32::NEG_INFINITY;
        let over_cap = clip(512, 16_000);
        let empty = clip(0, 16_000);

        let check_err = |err: TransformError, expected: &str| {
            assert!(
                matches!(&err, TransformError::ShapeError(msg) if msg == expected),
                "expected ShapeError({expected:?}), got {err:?}"
            );
        };
        let msg = |idx: usize| {
            format!(
                "invalid audio clip at batch index {idx}: expected finite samples and a positive sample rate"
            )
        };
        check_err(
            processor
                .preprocess_decoded(&[valid.clone(), nan_clip.clone()])
                .unwrap_err(),
            &msg(1),
        );
        check_err(
            processor
                .preprocess_decoded(&[valid, tail_inf])
                .unwrap_err(),
            &msg(1),
        );
        check_err(
            processor
                .preprocess_refs_with_budget([&nan_clip, &over_cap].into_iter(), 64)
                .unwrap_err(),
            &msg(0),
        );
        check_err(
            processor
                .preprocess_decoded(&[empty, nan_clip])
                .unwrap_err(),
            &msg(0),
        );
    }

    #[test]
    fn rejects_malformed_geometry() {
        for (path, value) in [
            ("/audio_config/preprocessor/sample_rate", json!(0)),
            ("/audio_config/preprocessor/sample_rate", json!(24000)),
            ("/audio_config/preprocessor/hop_length", json!(0)),
            ("/audio_config/preprocessor/n_fft", json!(511)),
            ("/audio_config/asr_encoder/subsampling_factor", json!(-1)),
            ("/audio_config/asr_encoder/subsampling_factor", json!("8")),
        ] {
            let mut config = config();
            *config.pointer_mut(path).unwrap() = value;
            assert!(
                NemotronTranscribeAudioParams::from_config(&config).is_err(),
                "{path}"
            );
        }
        assert!(NemotronTranscribeAudioParams::from_config(&json!({})).is_err());
    }

    #[tokio::test]
    async fn decoder_downmixes_stereo_before_waveform_preparation() {
        let frames = 160usize;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&64000u32.to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
        for _ in 0..frames {
            wav.extend_from_slice(&8192i16.to_le_bytes());
            wav.extend_from_slice(&(-8192i16).to_le_bytes());
        }
        let decoded = crate::audio::decode_audio_mono_f32(wav.into())
            .await
            .unwrap();
        assert_eq!(decoded.samples.len(), frames);
        let output = NemotronTranscribeAudioProcessor::from_config(&config())
            .unwrap()
            .preprocess_decoded(&[decoded])
            .unwrap();
        assert!(output.encoder_input.as_f32().iter().all(|s| s.abs() < 1e-6));
    }

    #[test]
    fn single_resampled_clip_keeps_shelf_level_and_matches_bandlimited_bits() {
        use crate::encoder_inputs::EncoderDtype;
        static SHELF: scratch::Shelf<f32> = scratch::Shelf::new();
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();

        std::thread::spawn(move || {
            scratch::with_f32_shelf(&SHELF, || {
                // Covers both `new_freq == 1` (48 kHz) and `new_freq > 1` scatter (8/22.05/44.1 kHz).
                for rate in [8_000_usize, 22_050, 44_100, 48_000] {
                    let input = DecodedAudio {
                        samples: (0..rate * 20)
                            .map(|i| (i as f32 * 0.013).sin() * 0.6)
                            .collect(),
                        sample_rate: rate,
                    };
                    let expected = bandlimited_resample(&input.samples, rate, 16_000).unwrap();
                    let expected_len = expected.len();
                    let shelf_cap = expected_len + 4_096;

                    let _ = scratch::trim_shelf_if_quiet();
                    let _ = scratch::trim_shelf_if_quiet();
                    let poison = vec![-999.25_f32; shelf_cap];
                    let expected_ptr = poison.as_ptr() as usize;
                    scratch::give_f32_to_shelf(poison);
                    let before_held = SHELF.held();
                    assert_eq!(before_held, shelf_cap * size_of::<f32>(), "rate={rate}");

                    for req in 0..4 {
                        let _ = take_direct_resample_calls();
                        let _ = scratch::take_f32_shelf_counts();
                        let out = processor
                            .preprocess_decoded(std::slice::from_ref(&input))
                            .unwrap();
                        assert_eq!(
                            take_direct_resample_calls(),
                            1,
                            "rate={rate} req={req} direct road"
                        );
                        let got = out.encoder_input.as_f32();
                        let slice = got.as_slice().unwrap();
                        assert_eq!(
                            slice.as_ptr() as usize,
                            expected_ptr,
                            "rate={rate} req={req} must resample directly into shelf buffer"
                        );
                        assert_eq!(
                            slice.len(),
                            expected_len,
                            "rate={rate} req={req} must trim to resampled length, not shelf cap"
                        );
                        assert_eq!(
                            slice.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "rate={rate} req={req} samples must match bandlimited_resample bit for bit"
                        );
                        assert!(
                            slice[20] < slice[21] && slice[21] < slice[22],
                            "rate={rate} req={req}: rising sine must stay monotonic across phases"
                        );
                        let wire = out
                            .encoder_input
                            .into_wire_bytes_as(EncoderDtype::Float32)
                            .unwrap();
                        drop(wire);
                        assert_eq!(
                            scratch::take_f32_shelf_counts(),
                            (1, 1),
                            "rate={rate} req={req} must balance one take and one return"
                        );
                        assert_eq!(
                            SHELF.held(),
                            before_held,
                            "rate={rate} req={req} shelf held bytes must stay level"
                        );
                    }
                }
                let _ = scratch::trim_shelf_if_quiet();
                let _ = scratch::trim_shelf_if_quiet();
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn single_short_resampled_clip_zero_pads_over_poisoned_shelf() {
        use crate::encoder_inputs::EncoderDtype;
        static SHORT_SHELF: scratch::Shelf<f32> = scratch::Shelf::new();
        let hop = 262_144_usize;
        let cfg = json!({
            "audio_config": {
                "preprocessor": {"sample_rate": 16000, "hop_length": hop, "n_fft": 512},
                "asr_encoder": {"subsampling_factor": 8}
            }
        });
        let processor = NemotronTranscribeAudioProcessor::from_config(&cfg).unwrap();
        let input = DecodedAudio {
            samples: (0..300).map(|i| (i as f32 * 0.07).cos() * 0.5).collect(),
            sample_rate: 48_000,
        };
        let expected = bandlimited_resample(&input.samples, 48_000, 16_000).unwrap();
        assert_eq!(expected.len(), 100);

        std::thread::spawn(move || {
            scratch::with_f32_shelf(&SHORT_SHELF, || {
                let poison = vec![-777.5_f32; hop + 64];
                let expected_ptr = poison.as_ptr() as usize;
                scratch::give_f32_to_shelf(poison);
                let before_held = SHORT_SHELF.held();
                let _ = take_direct_resample_calls();
                let _ = scratch::take_f32_shelf_counts();

                let out = processor
                    .preprocess_decoded(std::slice::from_ref(&input))
                    .unwrap();
                assert_eq!(take_direct_resample_calls(), 1);
                let got = out.encoder_input.as_f32();
                let slice = got.as_slice().unwrap();
                assert_eq!(slice.as_ptr() as usize, expected_ptr);
                assert_eq!(slice.len(), hop);
                assert_eq!(
                    slice[..100].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert!(
                    slice[100..]
                        .iter()
                        .all(|v| v.to_bits() == 0.0_f32.to_bits()),
                    "short clip tail must be zero-padded over poisoned shelf"
                );
                let wire = out
                    .encoder_input
                    .into_wire_bytes_as(EncoderDtype::Float32)
                    .unwrap();
                drop(wire);
                assert_eq!(scratch::take_f32_shelf_counts(), (1, 1));
                assert_eq!(SHORT_SHELF.held(), before_held);
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn single_resampled_clip_returns_shelf_buffer_on_error_and_budget_refusal() {
        static ERR_SHELF: scratch::Shelf<f32> = scratch::Shelf::new();
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        // Coprime source rate exceeds MAX_RESAMPLE_KERNEL_VALUES without overflowing 32-bit usize.
        let bad_rate_clip = clip(257 * 17, 257);
        let expected_width = resampled_length(
            bad_rate_clip.samples.len(),
            bad_rate_clip.sample_rate,
            16_000,
        )
        .unwrap()
        .max(160);
        assert!(expected_width * size_of::<f32>() >= (1 << 20));
        let valid_clip = clip(48_000 * 10, 48_000);

        std::thread::spawn(move || {
            scratch::with_f32_shelf(&ERR_SHELF, || {
                // Cold-shelf miss on error must drop the fresh buffer without parking it on shelf.
                let _ = scratch::take_f32_shelf_counts();
                let err = processor
                    .preprocess_decoded(std::slice::from_ref(&bad_rate_clip))
                    .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
                    "cold error expected kernel size error, got {err:?}"
                );
                assert_eq!(
                    scratch::take_f32_shelf_counts(),
                    (0, 0),
                    "cold-shelf miss error must neither take nor park fresh buffer"
                );
                assert_eq!(ERR_SHELF.held(), 0, "cold error must leave shelf empty");

                scratch::give_f32_to_shelf(vec![0.0_f32; expected_width]);
                let before_held = ERR_SHELF.held();
                let _ = scratch::take_f32_shelf_counts();

                let err = processor
                    .preprocess_decoded(std::slice::from_ref(&bad_rate_clip))
                    .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
                    "warm single error expected kernel size error, got {err:?}"
                );
                assert_eq!(
                    scratch::take_f32_shelf_counts(),
                    (1, 1),
                    "resample error must return taken shelf buffer"
                );
                assert_eq!(
                    ERR_SHELF.held(),
                    before_held,
                    "shelf held bytes must match after resample error"
                );

                // After one trim moves the buffer to `aside` (leaving `came_back` at capacity 0),
                // a failing take from `aside` must reserve a slot and keep `held` exact.
                assert_eq!(scratch::trim_shelf_if_quiet(), 0);
                assert_eq!(ERR_SHELF.held(), before_held);
                let _ = scratch::take_f32_shelf_counts();
                let err = processor
                    .preprocess_decoded(std::slice::from_ref(&bad_rate_clip))
                    .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
                    "post-trim aside error expected kernel size error, got {err:?}"
                );
                assert_eq!(scratch::take_f32_shelf_counts(), (1, 1));
                assert_eq!(ERR_SHELF.held(), before_held);
                assert_eq!(scratch::trim_shelf_if_quiet(), 0);
                assert_eq!(scratch::trim_shelf_if_quiet(), before_held);
                assert_eq!(ERR_SHELF.held(), 0);

                // Multi-clip batch error must also return the warm taken shelf buffer.
                let batch_elems = 2 * expected_width;
                let _ = scratch::trim_shelf_if_quiet();
                let _ = scratch::trim_shelf_if_quiet();
                scratch::give_f32_to_shelf(vec![0.0_f32; batch_elems]);
                let batch_held = ERR_SHELF.held();
                let _ = scratch::take_f32_shelf_counts();
                let err = processor
                    .preprocess_decoded(&[valid_clip, bad_rate_clip])
                    .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("no resampling kernel")),
                    "multi-clip error expected kernel size error, got {err:?}"
                );
                assert_eq!(
                    scratch::take_f32_shelf_counts(),
                    (1, 1),
                    "multi-clip resample error must return taken shelf buffer"
                );
                assert_eq!(ERR_SHELF.held(), batch_held);

                let over_budget = clip(48_000 * 20, 48_000);
                let _ = scratch::take_f32_shelf_counts();
                let err = processor
                    .preprocess_refs_with_budget(std::iter::once(&over_budget), 1024)
                    .unwrap_err();
                assert!(
                    matches!(&err, TransformError::ShapeError(m) if m.contains("output limit")),
                    "budget refusal expected output limit error, got {err:?}"
                );
                assert_eq!(scratch::take_f32_shelf_counts(), (0, 0));
                assert_eq!(ERR_SHELF.held(), batch_held);
                let _ = scratch::trim_shelf_if_quiet();
                let _ = scratch::trim_shelf_if_quiet();
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn native_rate_and_multi_clip_batches_skip_direct_resample() {
        use crate::encoder_inputs::EncoderDtype;
        static SKIP_SHELF: scratch::Shelf<f32> = scratch::Shelf::new();
        let processor = NemotronTranscribeAudioProcessor::from_config(&config()).unwrap();
        let native = DecodedAudio {
            samples: (0..16_000 * 20)
                .map(|i| (i as f32 * 0.011).sin() * 0.5)
                .collect(),
            sample_rate: 16_000,
        };
        let r48 = DecodedAudio {
            samples: (0..48_000 * 10)
                .map(|i| (i as f32 * 0.019).cos() * 0.4)
                .collect(),
            sample_rate: 48_000,
        };
        std::thread::spawn(move || {
            scratch::with_f32_shelf(&SKIP_SHELF, || {
                scratch::give_f32_to_shelf(vec![0.0_f32; 16_000 * 20]);
                let before = SKIP_SHELF.held();
                let _ = take_direct_resample_calls();
                let _ = scratch::take_f32_shelf_counts();
                let out = processor
                    .preprocess_decoded(std::slice::from_ref(&native))
                    .unwrap();
                assert_eq!(take_direct_resample_calls(), 0);
                drop(
                    out.encoder_input
                        .into_wire_bytes_as(EncoderDtype::Float32)
                        .unwrap(),
                );
                assert_eq!(scratch::take_f32_shelf_counts(), (1, 1));
                assert_eq!(SKIP_SHELF.held(), before);

                let _ = take_direct_resample_calls();
                let _ = scratch::take_f32_shelf_counts();
                let out = processor.preprocess_decoded(&[r48.clone(), r48]).unwrap();
                assert_eq!(take_direct_resample_calls(), 0);
                drop(
                    out.encoder_input
                        .into_wire_bytes_as(EncoderDtype::Float32)
                        .unwrap(),
                );
                assert_eq!(scratch::take_f32_shelf_counts(), (1, 1));
                assert_eq!(SKIP_SHELF.held(), before);
            });
        })
        .join()
        .unwrap();
    }
}
