//! Muse Spark's audio tower consumes mono samples at one fixed rate directly, so preprocessing only
//! resamples and right-pads each clip to whole tokens.

use std::{borrow::Borrow, sync::Arc};

use ndarray::Array2;
use serde_json::Value;
use thiserror::Error;

use crate::{
    audio::{
        finite::all_finite_f32,
        transforms::{
            bandlimited_resample_exact_into_shelf, bandlimited_resample_exact_with_peak,
            peak_abs_if_finite,
        },
        AudioPreProcessor, DecodedAudio,
    },
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    error::TransformError,
    types::AudioClip,
    vision::{scratch::F32ShelfLease, PreProcessorConfig},
};

/// Default sample rate, in Hz, that the Muse Spark audio tower expects.
pub const MUSE_SPARK_AUDIO_SAMPLE_RATE: usize = 24_000;
/// The product of the tower's `audio_config.patch_sizes`.
pub const MUSE_SPARK_AUDIO_SAMPLES_PER_TOKEN: usize = 1_920;
/// Key of the side tensor holding each clip's row count in the flat batch.
pub const MUSE_SPARK_SAMPLES_PER_AUDIO_KEY: &str = "samples_per_audio";

/// A Muse Spark audio configuration the processor cannot serve.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MuseSparkAudioConfigError {
    #[error("config field '{field}' is present but unusable: {reason}")]
    Invalid { field: String, reason: String },
}

/// The extractor parameters: the rate the tower expects, the samples per token and the value
/// padding is written with.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseSparkAudioParams {
    pub sample_rate: usize,
    pub samples_per_token: usize,
    pub padding_value: f32,
}

impl Default for MuseSparkAudioParams {
    fn default() -> Self {
        Self {
            sample_rate: MUSE_SPARK_AUDIO_SAMPLE_RATE,
            samples_per_token: MUSE_SPARK_AUDIO_SAMPLES_PER_TOKEN,
            padding_value: 0.0,
        }
    }
}

impl MuseSparkAudioParams {
    pub(crate) fn from_configs(
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> Result<Self, MuseSparkAudioConfigError> {
        let mut params = Self::default();

        if let Some(value) = preprocessor_config.extra.get("sampling_rate") {
            params.sample_rate = positive_usize(value, "sampling_rate")?;
        }
        if let Some(value) = preprocessor_config.extra.get("padding_value") {
            params.padding_value = value
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
                .ok_or_else(|| MuseSparkAudioConfigError::Invalid {
                    field: "padding_value".to_string(),
                    reason: "expected a finite f32 number".to_string(),
                })?;
        }

        let declared = preprocessor_config
            .extra
            .get("samples_per_token")
            .map(|value| positive_usize(value, "samples_per_token"))
            .transpose()?;
        let folded = Self::tower_samples_per_token(model_config)?;
        params.samples_per_token = match (declared, folded) {
            (Some(declared), Some(folded)) if declared != folded => {
                return Err(MuseSparkAudioConfigError::Invalid {
                    field: "samples_per_token".to_string(),
                    reason: format!(
                        "{declared} differs from the {folded} samples audio_config.patch_sizes fold into one token"
                    ),
                });
            }
            (Some(declared), _) => declared,
            (None, Some(folded)) => folded,
            (None, None) => MUSE_SPARK_AUDIO_SAMPLES_PER_TOKEN,
        };

        Ok(params)
    }

    fn tower_samples_per_token(
        model_config: &Value,
    ) -> Result<Option<usize>, MuseSparkAudioConfigError> {
        let Some(patch_sizes) = model_config
            .get("audio_config")
            .and_then(|audio| audio.get("patch_sizes"))
        else {
            return Ok(None);
        };
        let invalid = |reason: &str| MuseSparkAudioConfigError::Invalid {
            field: "audio_config.patch_sizes".to_string(),
            reason: reason.to_string(),
        };
        let sizes = patch_sizes
            .as_array()
            .ok_or_else(|| invalid("expected a list of positive integers"))?;
        if sizes.is_empty() {
            return Err(invalid("expected at least one patch size"));
        }
        let mut product = 1usize;
        for size in sizes {
            let size = positive_usize(size, "audio_config.patch_sizes")?;
            product = product
                .checked_mul(size)
                .ok_or_else(|| invalid("product overflows"))?;
        }
        Ok(Some(product))
    }
}

fn positive_usize(value: &Value, field: &str) -> Result<usize, MuseSparkAudioConfigError> {
    value
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|v| *v > 0)
        .ok_or_else(|| MuseSparkAudioConfigError::Invalid {
            field: field.to_string(),
            reason: "expected a positive integer".to_string(),
        })
}

/// Resample each clip to the tower's rate, pad it to whole tokens and count its tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseSparkAudioProcessor {
    params: MuseSparkAudioParams,
}

impl Default for MuseSparkAudioProcessor {
    fn default() -> Self {
        Self::new(MuseSparkAudioParams::default())
    }
}

impl MuseSparkAudioProcessor {
    pub(crate) fn new(params: MuseSparkAudioParams) -> Self {
        Self { params }
    }

    pub(crate) fn from_configs(
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> Result<Self, MuseSparkAudioConfigError> {
        MuseSparkAudioParams::from_configs(model_config, preprocessor_config).map(Self::new)
    }

    pub fn params(&self) -> &MuseSparkAudioParams {
        &self.params
    }

    pub(crate) fn token_count(&self, samples: usize) -> usize {
        samples.div_ceil(self.params.samples_per_token)
    }

    pub fn preprocess_decoded(
        &self,
        clips: &[DecodedAudio],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_clips(clips)
    }

    fn shelf_capacity_for_first_clip(&self, target_len: usize) -> Option<usize> {
        self.token_count(target_len)
            .checked_mul(self.params.samples_per_token)
            .filter(|&padded| u32::try_from(padded).is_ok())
    }

    fn preprocess_clips<D: Borrow<DecodedAudio>>(
        &self,
        clips: &[D],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        TransformError::if_empty(clips)?;
        let samples_per_token = self.params.samples_per_token;
        let mut samples_lease: Option<F32ShelfLease> = None;
        let mut samples: Vec<f32> = Vec::new();
        let mut token_counts = Vec::with_capacity(clips.len());
        let mut item_sizes = Vec::with_capacity(clips.len());
        let mut row_counts = Vec::with_capacity(clips.len());
        for (clip_index, clip) in clips.iter().enumerate() {
            let clip = clip.borrow();
            if clip.sample_rate == 0 {
                return Err(TransformError::ShapeError(format!(
                    "audio clip at batch index {clip_index} has no sample rate"
                )));
            }
            if clip.samples.is_empty() {
                return Err(TransformError::ShapeError(format!(
                    "audio clip at batch index {clip_index} contains no samples"
                )));
            }
            let start = samples_lease
                .as_mut()
                .map_or(samples.len(), |lease| lease.as_mut().len());
            if clip.sample_rate == self.params.sample_rate {
                if !all_finite_f32(&clip.samples) {
                    return Err(TransformError::ShapeError(format!(
                        "audio clip at batch index {clip_index} contains a non-finite sample"
                    )));
                }
                samples_lease
                    .as_mut()
                    .map_or(&mut samples, F32ShelfLease::as_mut)
                    .extend_from_slice(&clip.samples);
            } else {
                let Some(peak) = peak_abs_if_finite(&clip.samples) else {
                    return Err(TransformError::ShapeError(format!(
                        "audio clip at batch index {clip_index} contains a non-finite sample"
                    )));
                };
                if start == 0 {
                    let lease = bandlimited_resample_exact_into_shelf(
                        &clip.samples,
                        clip.sample_rate,
                        self.params.sample_rate,
                        peak,
                        |target_len| self.shelf_capacity_for_first_clip(target_len),
                    )?;
                    samples_lease = Some(lease);
                } else {
                    let resampled_clip = bandlimited_resample_exact_with_peak(
                        &clip.samples,
                        clip.sample_rate,
                        self.params.sample_rate,
                        peak,
                    )?;
                    samples_lease
                        .as_mut()
                        .map_or(&mut samples, F32ShelfLease::as_mut)
                        .extend_from_slice(&resampled_clip);
                }
            }
            let buf = samples_lease
                .as_mut()
                .map_or(&mut samples, F32ShelfLease::as_mut);
            let resampled = buf.len() - start;
            if resampled == 0 {
                return Err(TransformError::ShapeError(format!(
                    "audio clip at batch index {clip_index} is empty after resampling"
                )));
            }
            let tokens = self.token_count(resampled);
            let padded = tokens * samples_per_token;
            buf.resize(start + padded, self.params.padding_value);
            let rows = u32::try_from(padded).map_err(|_| {
                TransformError::ShapeError(format!(
                    "audio clip at batch index {clip_index} has too many samples ({padded})"
                ))
            })?;
            token_counts.push(tokens);
            item_sizes.push((rows, 1));
            row_counts.push(padded as i64);
        }
        let samples = samples_lease.map_or(samples, F32ShelfLease::into_vec);
        let rows = samples.len();
        let encoder_input = Array2::from_shape_vec((rows, 1), samples).map_err(|error| {
            TransformError::ShapeError(format!("invalid audio sample buffer: {error}"))
        })?;
        Ok(
            PreprocessedEncoderInputs::new(encoder_input, token_counts, item_sizes).with_extra(
                MUSE_SPARK_SAMPLES_PER_AUDIO_KEY,
                ModelSpecificValue::int_1d(row_counts),
            ),
        )
    }
}

impl AudioPreProcessor for MuseSparkAudioProcessor {
    fn preprocess(
        &self,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let decoded: Vec<&DecodedAudio> = clips.iter().map(|clip| clip.decoded()).collect();
        self.preprocess_clips(&decoded)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::audio::transforms::bandlimited_resample_exact;

    fn decoded(samples: usize, sample_rate: usize) -> DecodedAudio {
        DecodedAudio {
            samples: (0..samples).map(|i| ((i % 7) as f32 - 3.0) / 8.0).collect(),
            sample_rate,
        }
    }

    fn rows(output: &PreprocessedEncoderInputs) -> Vec<i64> {
        match output.model_specific.get(MUSE_SPARK_SAMPLES_PER_AUDIO_KEY) {
            Some(ModelSpecificValue::IntTensor { data, shape }) => {
                assert_eq!(shape, &vec![data.len()]);
                data.clone()
            }
            other => panic!("unexpected samples_per_audio: {other:?}"),
        }
    }

    #[test]
    fn native_rate_clips_pass_through_padded_to_whole_tokens() {
        let output = MuseSparkAudioProcessor::default()
            .preprocess_decoded(&[decoded(1_920 * 3 + 5, 24_000), decoded(1_920, 24_000)])
            .unwrap();
        assert_eq!(output.feature_token_counts, vec![4, 1]);
        assert_eq!(output.encoder_input.shape(), &[1_920 * 5, 1]);
        assert_eq!(output.item_sizes, vec![(1_920 * 4, 1), (1_920, 1)]);
        assert_eq!(rows(&output), vec![1_920 * 4, 1_920]);
        let flat = output.encoder_input.flat_f32();
        let first = decoded(1_920 * 3 + 5, 24_000).samples;
        assert_eq!(&flat[..first.len()], &first[..]);
        assert!(flat[first.len()..1_920 * 4].iter().all(|&s| s == 0.0));
        let second = decoded(1_920, 24_000).samples;
        assert_eq!(&flat[1_920 * 4..], &second[..]);
    }

    #[test]
    fn one_sample_is_one_token_of_silence_after_it() {
        let output = MuseSparkAudioProcessor::default()
            .preprocess_decoded(&[DecodedAudio {
                samples: vec![0.25],
                sample_rate: 24_000,
            }])
            .unwrap();
        assert_eq!(output.feature_token_counts, vec![1]);
        let flat = output.encoder_input.flat_f32();
        assert_eq!(flat.len(), 1_920);
        assert_eq!(flat[0], 0.25);
        assert!(flat[1..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn other_rates_are_resampled_before_counting_tokens() {
        let output = MuseSparkAudioProcessor::default()
            .preprocess_decoded(&[decoded(16_000, 16_000)])
            .unwrap();
        // 24,000 samples after resampling: 12.5 tokens, padded to 13.
        assert_eq!(output.feature_token_counts, vec![13]);
        assert_eq!(output.encoder_input.shape(), &[13 * 1_920, 1]);
        assert_eq!(rows(&output), vec![13 * 1_920]);
    }

    #[test]
    fn shared_clips_preprocess_as_their_decoded_audio() {
        use bytes::Bytes;

        use crate::types::AudioSource;

        let audios = [decoded(1_920 * 2 + 7, 24_000), decoded(16_001, 16_000)];
        let clips: Vec<Arc<AudioClip>> = audios
            .iter()
            .map(|audio| {
                Arc::new(AudioClip::new(
                    Bytes::from_static(b"audio"),
                    audio.clone(),
                    AudioSource::InlineBytes,
                    "audio-hash".to_string(),
                ))
            })
            .collect();
        let processor = MuseSparkAudioProcessor::default();
        let shared = processor.preprocess(&clips).unwrap();
        let owned = processor.preprocess_decoded(&audios).unwrap();
        let bits = |output: &PreprocessedEncoderInputs| -> Vec<u32> {
            output
                .encoder_input
                .flat_f32()
                .iter()
                .map(|sample| sample.to_bits())
                .collect()
        };
        assert_eq!(bits(&shared), bits(&owned));
        assert_eq!(shared.feature_token_counts, owned.feature_token_counts);
        assert_eq!(shared.item_sizes, owned.item_sizes);
        assert_eq!(rows(&shared), rows(&owned));
    }

    #[test]
    fn empty_and_non_finite_clips_are_rejected() {
        let processor = MuseSparkAudioProcessor::default();
        assert!(matches!(
            processor.preprocess_decoded(&[]),
            Err(TransformError::EmptyBatch)
        ));
        assert!(processor.preprocess_decoded(&[decoded(0, 24_000)]).is_err());
        assert!(processor.preprocess_decoded(&[decoded(10, 0)]).is_err());
        let mut clip = decoded(100, 24_000);
        clip.samples[5] = f32::NAN;
        assert!(processor.preprocess_decoded(&[clip]).is_err());
    }

    /// Pins per-clip refusal order and batch index text across `[valid, NaN]`,
    /// `[NaN, over-cap]`, and `[empty, NaN]` batches.
    #[test]
    fn batch_refusal_order_names_the_first_invalid_clip() {
        let processor = MuseSparkAudioProcessor::default();
        let valid = decoded(100, 24_000);
        let mut nan_clip = decoded(100, 24_000);
        nan_clip.samples[73] = f32::NAN;
        let mut tail_inf = decoded(37, 24_000);
        tail_inf.samples[36] = f32::INFINITY;
        let over_cap = decoded(100_000, 1);
        let empty = decoded(0, 24_000);

        let check_err = |err: TransformError, expected: &str| {
            assert!(
                matches!(&err, TransformError::ShapeError(msg) if msg == expected),
                "expected ShapeError({expected:?}), got {err:?}"
            );
        };
        check_err(
            processor
                .preprocess_decoded(&[valid.clone(), nan_clip.clone()])
                .unwrap_err(),
            "audio clip at batch index 1 contains a non-finite sample",
        );
        check_err(
            processor
                .preprocess_decoded(&[valid, tail_inf])
                .unwrap_err(),
            "audio clip at batch index 1 contains a non-finite sample",
        );
        check_err(
            processor
                .preprocess_decoded(&[nan_clip.clone(), over_cap])
                .unwrap_err(),
            "audio clip at batch index 0 contains a non-finite sample",
        );
        check_err(
            processor
                .preprocess_decoded(&[empty, nan_clip])
                .unwrap_err(),
            "audio clip at batch index 0 contains no samples",
        );
    }

    #[test]
    fn first_resampled_clip_move_preserves_exact_samples_batches_and_error_order() {
        let processor = MuseSparkAudioProcessor::default();
        let clip_16k = decoded(16_000, 16_000);
        let clip_48k = decoded(7_680, 48_000);
        let clip_native = decoded(1_920, 24_000);

        let expected_16k = bandlimited_resample_exact(&clip_16k.samples, 16_000, 24_000).unwrap();
        let expected_48k = bandlimited_resample_exact(&clip_48k.samples, 48_000, 24_000).unwrap();
        assert_eq!(expected_16k.len(), 24_000);
        assert_eq!(expected_48k.len(), 3_840);
        assert_ne!(
            expected_16k[..16]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            clip_16k.samples[..16]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "resampler must transform 16 kHz input"
        );

        let bits = |slice: &[f32]| -> Vec<u32> { slice.iter().map(|v| v.to_bits()).collect() };

        let single = processor
            .preprocess_decoded(std::slice::from_ref(&clip_16k))
            .unwrap();
        assert_eq!(single.feature_token_counts, vec![13]);
        assert_eq!(rows(&single), vec![24_960]);
        let single_flat = single.encoder_input.flat_f32();
        assert_eq!(bits(&single_flat[..24_000]), bits(&expected_16k));
        assert!(single_flat[24_000..].iter().all(|&s| s.to_bits() == 0));

        let resampled_then_native = processor
            .preprocess_decoded(&[clip_16k.clone(), clip_native.clone()])
            .unwrap();
        assert_eq!(resampled_then_native.feature_token_counts, vec![13, 1]);
        assert_eq!(rows(&resampled_then_native), vec![24_960, 1_920]);
        let rtn_flat = resampled_then_native.encoder_input.flat_f32();
        assert_eq!(bits(&rtn_flat[..24_000]), bits(&expected_16k));
        assert!(rtn_flat[24_000..24_960].iter().all(|&s| s.to_bits() == 0));
        assert_eq!(bits(&rtn_flat[24_960..]), bits(&clip_native.samples));

        let native_then_resampled = processor
            .preprocess_decoded(&[clip_native.clone(), clip_48k.clone()])
            .unwrap();
        assert_eq!(native_then_resampled.feature_token_counts, vec![1, 2]);
        assert_eq!(rows(&native_then_resampled), vec![1_920, 3_840]);
        let ntr_flat = native_then_resampled.encoder_input.flat_f32();
        assert_eq!(bits(&ntr_flat[..1_920]), bits(&clip_native.samples));
        assert_eq!(bits(&ntr_flat[1_920..]), bits(&expected_48k));

        let both_resampled = processor
            .preprocess_decoded(&[clip_16k.clone(), clip_48k])
            .unwrap();
        assert_eq!(both_resampled.feature_token_counts, vec![13, 2]);
        assert_eq!(rows(&both_resampled), vec![24_960, 3_840]);
        let br_flat = both_resampled.encoder_input.flat_f32();
        assert_eq!(bits(&br_flat[..24_000]), bits(&expected_16k));
        assert!(br_flat[24_000..24_960].iter().all(|&s| s.to_bits() == 0));
        assert_eq!(bits(&br_flat[24_960..]), bits(&expected_48k));

        let mut nan_clip = decoded(100, 24_000);
        nan_clip.samples[11] = f32::NAN;
        let err = processor
            .preprocess_decoded(&[clip_16k, nan_clip])
            .unwrap_err();
        assert!(
            matches!(
                &err,
                TransformError::ShapeError(msg)
                    if msg == "audio clip at batch index 1 contains a non-finite sample"
            ),
            "unexpected error after resampled clip 0: {err:?}"
        );
    }

    #[test]
    fn params_come_from_the_extractor_section_and_the_tower_geometry() {
        let model = json!({"audio_config": {"patch_sizes": [16, 6, 5, 4]}});
        let extractor = PreProcessorConfig::from_json(
            r#"{"feature_extractor_type": "MuseSparkFeatureExtractor", "feature_size": 1,
                "padding_side": "right", "padding_value": 0.0, "return_attention_mask": true,
                "samples_per_token": 1920, "sampling_rate": 24000}"#,
        )
        .unwrap();
        assert_eq!(
            MuseSparkAudioParams::from_configs(&model, &extractor).unwrap(),
            MuseSparkAudioParams::default()
        );

        let from_tower =
            MuseSparkAudioParams::from_configs(&model, &PreProcessorConfig::default()).unwrap();
        assert_eq!(from_tower.samples_per_token, 1_920);
        assert_eq!(from_tower.sample_rate, 24_000);

        let other = json!({"audio_config": {"patch_sizes": [8, 5, 4]}});
        let processor =
            MuseSparkAudioProcessor::from_configs(&other, &PreProcessorConfig::default()).unwrap();
        assert_eq!(processor.params().samples_per_token, 160);
        assert_eq!(processor.token_count(161), 2);

        assert_eq!(
            MuseSparkAudioParams::from_configs(&json!({}), &PreProcessorConfig::default()).unwrap(),
            MuseSparkAudioParams::default()
        );
    }

    #[test]
    fn disagreeing_or_unusable_geometry_is_an_error_naming_the_field() {
        let model = json!({"audio_config": {"patch_sizes": [16, 6, 5, 4]}});
        let extractor = PreProcessorConfig::from_json(r#"{"samples_per_token": 1600}"#).unwrap();
        assert_eq!(
            MuseSparkAudioParams::from_configs(&model, &extractor).unwrap_err(),
            MuseSparkAudioConfigError::Invalid {
                field: "samples_per_token".to_string(),
                reason: "1600 differs from the 1920 samples audio_config.patch_sizes fold into one token"
                    .to_string(),
            }
        );
        let zero_rate = PreProcessorConfig::from_json(r#"{"sampling_rate": 0}"#).unwrap();
        assert!(matches!(
            MuseSparkAudioParams::from_configs(&model, &zero_rate),
            Err(MuseSparkAudioConfigError::Invalid { field, .. }) if field == "sampling_rate"
        ));
        let bad_sizes = json!({"audio_config": {"patch_sizes": [16, 0]}});
        assert!(matches!(
            MuseSparkAudioParams::from_configs(&bad_sizes, &PreProcessorConfig::default()),
            Err(MuseSparkAudioConfigError::Invalid { field, .. }) if field == "audio_config.patch_sizes"
        ));
        let empty_sizes = json!({"audio_config": {"patch_sizes": []}});
        assert!(
            MuseSparkAudioParams::from_configs(&empty_sizes, &PreProcessorConfig::default())
                .is_err()
        );
    }

    #[test]
    fn padding_value_rejects_f32_overflow_and_non_numbers_and_preserves_finite_f32() {
        let model = json!({});
        for raw in [
            r#"{"padding_value": 1e40}"#,
            r#"{"padding_value": -1e40}"#,
            r#"{"padding_value": 3.4028236e38}"#,
            r#"{"padding_value": -3.4028236e38}"#,
            r#"{"padding_value": "0.0"}"#,
            r#"{"padding_value": null}"#,
        ] {
            let extractor = PreProcessorConfig::from_json(raw).unwrap();
            let err = MuseSparkAudioParams::from_configs(&model, &extractor)
                .expect_err(&format!("must reject {raw}"));
            assert!(
                matches!(err, MuseSparkAudioConfigError::Invalid { ref field, .. } if field == "padding_value"),
                "unexpected error for {raw}: {err:?}"
            );
            assert!(
                MuseSparkAudioProcessor::from_configs(&model, &extractor).is_err(),
                "processor constructor must also reject {raw}"
            );
        }

        for (raw, expected) in [
            (r#"{"padding_value": 0.0}"#, 0.0_f32),
            (r#"{"padding_value": -0.5}"#, -0.5_f32),
            (r#"{"padding_value": 3.4028234e38}"#, 3.4028234e38_f32),
            (r#"{"padding_value": -3.4028234e38}"#, -3.4028234e38_f32),
        ] {
            let extractor = PreProcessorConfig::from_json(raw).unwrap();
            let params = MuseSparkAudioParams::from_configs(&model, &extractor).unwrap();
            assert_eq!(params.padding_value, expected, "{raw}");
            assert!(params.padding_value.is_finite(), "{raw}");
        }
    }

    fn wav_f32(sample_rate: u32, channels: u16, interleaved: &[f32]) -> Vec<u8> {
        let block_align = channels * 4;
        let byte_rate = sample_rate * u32::from(block_align);
        let data_bytes = (interleaved.len() * 4) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&32_u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &sample in interleaved {
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    #[test]
    fn non_finite_and_faulty_clips_preserve_exact_errors_and_precedence() {
        use bytes::Bytes;

        use crate::audio::decode::decode_audio_mono_f32_symphonia;

        let processor = MuseSparkAudioProcessor::default();
        let assert_shape_eq = |err: TransformError, expected: &str, ctx: &str| match err {
            TransformError::ShapeError(msg) => assert_eq!(msg, expected, "{ctx}"),
            other => panic!("{ctx}: expected ShapeError({expected:?}), got {other:?}"),
        };

        for rate in [16_000_usize, 24_000, 48_000] {
            for (bad_label, bad_val) in [
                ("nan", f32::NAN),
                ("pos_inf", f32::INFINITY),
                ("neg_inf", f32::NEG_INFINITY),
            ] {
                for (pos_label, pos) in [("first", 0_usize), ("middle", 64), ("last", 127)] {
                    let mut clip = decoded(128, rate);
                    clip.samples[pos] = bad_val;
                    let err = processor
                        .preprocess_decoded(std::slice::from_ref(&clip))
                        .unwrap_err();
                    assert_shape_eq(
                        err,
                        "audio clip at batch index 0 contains a non-finite sample",
                        &format!("rate={rate} {bad_label} {pos_label}"),
                    );
                }
            }
        }

        // Stereo IEEE-float WAV: non-finite sample on channel 0 or channel 1 at first/middle/last
        // frame, plus finite per-channel (f32::MAX, f32::MAX) that overflows to +inf on downmix.
        for (bad_label, bad_val) in [
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
        ] {
            for ch in [0_usize, 1] {
                for (pos_label, frame) in [("first", 0_usize), ("middle", 16), ("last", 31)] {
                    let mut interleaved = vec![0.125_f32; 32 * 2];
                    interleaved[frame * 2 + ch] = bad_val;
                    let wav = wav_f32(16_000, 2, &interleaved);
                    let dec = decode_audio_mono_f32_symphonia(Bytes::from(wav)).unwrap();
                    let err = processor
                        .preprocess_decoded(std::slice::from_ref(&dec))
                        .unwrap_err();
                    assert_shape_eq(
                        err,
                        "audio clip at batch index 0 contains a non-finite sample",
                        &format!("stereo ch={ch} {bad_label} {pos_label}"),
                    );
                }
            }
        }
        let mut overflow_stereo = vec![0.125_f32; 32 * 2];
        overflow_stereo[10 * 2] = f32::MAX;
        overflow_stereo[10 * 2 + 1] = f32::MAX;
        let dec_overflow =
            decode_audio_mono_f32_symphonia(Bytes::from(wav_f32(16_000, 2, &overflow_stereo)))
                .unwrap();
        assert_shape_eq(
            processor
                .preprocess_decoded(std::slice::from_ref(&dec_overflow))
                .unwrap_err(),
            "audio clip at batch index 0 contains a non-finite sample",
            "post-downmix stereo overflow",
        );

        assert_shape_eq(
            processor
                .preprocess_decoded(&[DecodedAudio {
                    samples: Vec::new(),
                    sample_rate: 16_000,
                }])
                .unwrap_err(),
            "audio clip at batch index 0 contains no samples",
            "empty clip",
        );
        assert_shape_eq(
            processor
                .preprocess_decoded(&[DecodedAudio {
                    samples: Vec::new(),
                    sample_rate: 0,
                }])
                .unwrap_err(),
            "audio clip at batch index 0 has no sample rate",
            "zero rate precedes empty",
        );

        let mut bad_ratio_nan = decoded(1_610, 161);
        bad_ratio_nan.samples[1_609] = f32::NAN;
        assert_shape_eq(
            processor
                .preprocess_decoded(std::slice::from_ref(&bad_ratio_nan))
                .unwrap_err(),
            "audio clip at batch index 0 contains a non-finite sample",
            "non-finite precedes impractical kernel size",
        );
    }

    #[test]
    fn over_cap_refusal_and_non_finite_precedence_hold_under_pinned_limit() {
        use std::process::Command;

        const CHILD: &str = "SMG_MUSE_SPARK_OVER_CAP_CHILD";
        const PINNED_CAP_BYTES: usize = 1024 * 1024;
        let Some(completed) = std::env::var_os(CHILD) else {
            // Pin SMG_AUDIO_MAX_DECODED_BYTES in a child process so host env values cannot
            // make the over-cap fixture admissible or hide its refusal.
            let dir = tempfile::tempdir().expect("completion directory");
            let completed = dir.path().join("completed");
            let output = Command::new(std::env::current_exe().expect("test binary"))
                .args([
                    "--exact",
                    "audio::processors::muse_spark::tests::over_cap_refusal_and_non_finite_precedence_hold_under_pinned_limit",
                    "--nocapture",
                ])
                .env(CHILD, &completed)
                .env("SMG_AUDIO_MAX_DECODED_BYTES", PINNED_CAP_BYTES.to_string())
                .output()
                .expect("run muse_spark over-cap child");
            assert!(
                output.status.success(),
                "muse_spark over-cap child failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            assert!(completed.is_file(), "muse_spark over-cap child did not run");
            return;
        };

        let processor = MuseSparkAudioProcessor::default();
        // 40,000 @ 1 kHz -> 960,000 f32s = 3,840,000 B (> 1 MiB pinned cap, fits u32).
        let mut over_cap_nan = DecodedAudio {
            samples: vec![0.0_f32; 40_000],
            sample_rate: 1_000,
        };
        over_cap_nan.samples[0] = f32::INFINITY;
        match processor
            .preprocess_decoded(std::slice::from_ref(&over_cap_nan))
            .unwrap_err()
        {
            TransformError::ShapeError(msg) => assert_eq!(
                msg,
                "audio clip at batch index 0 contains a non-finite sample"
            ),
            other => panic!("expected non-finite ShapeError before cap, got {other:?}"),
        }
        let over_cap_clean = DecodedAudio {
            samples: vec![0.0_f32; 40_000],
            sample_rate: 1_000,
        };
        match processor
            .preprocess_decoded(std::slice::from_ref(&over_cap_clean))
            .unwrap_err()
        {
            TransformError::DecodedTooLarge {
                stage,
                bytes,
                limit,
                knob,
            } => {
                assert_eq!(stage, "resampled");
                assert_eq!(bytes, 3_840_000);
                assert_eq!(limit, PINNED_CAP_BYTES);
                assert_eq!(knob, "SMG_AUDIO_MAX_DECODED_BYTES");
            }
            other => panic!("expected over-cap DecodedTooLarge, got {other:?}"),
        }
        std::fs::write(completed, b"ok").expect("record child completion");
    }

    #[test]
    fn shelf_lease_reuses_poisoned_buffer_skips_below_floor_and_returns_on_error() {
        use crate::vision::scratch::{
            give_f32_to_shelf, take_f32_shelf_counts, take_f32_shelf_lease_attempts,
            trim_shelf_if_quiet, with_f32_shelf, Shelf,
        };

        static ISOLATED_SHELF: Shelf<f32> = Shelf::new();

        let processor = MuseSparkAudioProcessor::default();
        // 350,000 samples at 16 kHz -> 525,000 resampled -> 526,080 padded (2,104,320 B >= 1 MiB,
        // with 1,080 trailing padding samples so every tail element must overwrite poison).
        let clip_above_floor = decoded(350_000, 16_000);
        let reference =
            bandlimited_resample_exact(&clip_above_floor.samples, 16_000, 24_000).unwrap();
        assert_eq!(reference.len(), 525_000);

        with_f32_shelf(&ISOLATED_SHELF, || {
            let _ = trim_shelf_if_quiet();
            let _ = trim_shelf_if_quiet();
            let _ = take_f32_shelf_counts();

            // Plant a poisoned 720,000-float lease (longer than 526,080 and within 2x fit).
            let poison_bits = 0x7fc0_1234_u32;
            let poisoned = vec![f32::from_bits(poison_bits); 720_000];
            let poison_ptr = poisoned.as_ptr() as usize;
            give_f32_to_shelf(poisoned);
            let _ = take_f32_shelf_counts();
            let _ = take_f32_shelf_lease_attempts();

            let out = processor
                .preprocess_decoded(std::slice::from_ref(&clip_above_floor))
                .unwrap();
            let (takes, returns) = take_f32_shelf_counts();
            assert_eq!(
                (takes, returns),
                (1, 0),
                "clip above SHELF_FLOOR must take one shelf lease"
            );
            assert_eq!(
                take_f32_shelf_lease_attempts(),
                1,
                "clip above SHELF_FLOOR must record one shelf lease attempt"
            );
            let flat = out.encoder_input.flat_f32();
            assert_eq!(
                flat.as_ptr() as usize,
                poison_ptr,
                "output must reuse the exact poisoned shelf allocation"
            );
            assert_eq!(flat.len(), 526_080);
            assert!(
                flat[..525_000]
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "resampled body must match reference bit-for-bit with zero poison"
            );
            assert!(
                flat[525_000..].iter().all(|v| v.to_bits() == 0),
                "right-padding tail must overwrite all poisoned elements"
            );

            // Shorter warm poisoned lease (`0 < len < target_len`): grow path must overwrite
            // every grown sample and right-padding tail without leaking poison.
            let mut short_poisoned = Vec::with_capacity(720_000);
            short_poisoned.resize(400_000, f32::from_bits(poison_bits));
            let short_poison_ptr = short_poisoned.as_ptr() as usize;
            give_f32_to_shelf(short_poisoned);
            let _ = take_f32_shelf_counts();

            let grown = processor
                .preprocess_decoded(std::slice::from_ref(&clip_above_floor))
                .unwrap();
            assert_eq!(
                take_f32_shelf_counts(),
                (1, 0),
                "shorter warm lease must be taken from shelf"
            );
            let grown_flat = grown.encoder_input.flat_f32();
            assert_eq!(
                grown_flat.as_ptr() as usize,
                short_poison_ptr,
                "grow path must reuse the exact shorter poisoned shelf lease"
            );
            assert_eq!(grown_flat.len(), 526_080);
            assert!(
                grown_flat[..525_000]
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "shorter poisoned lease grow tail must match reference bit-for-bit"
            );
            assert!(
                grown_flat[525_000..].iter().all(|v| v.to_bits() == 0),
                "shorter poisoned lease right-padding tail must be zero"
            );

            // Two live shelf-taking requests must receive distinct poisoned leases without aliasing.
            let clip_b = DecodedAudio {
                samples: (0..350_000)
                    .map(|i| ((i % 13) as f32 - 6.0) / 16.0)
                    .collect(),
                sample_rate: 16_000,
            };
            let ref_b = bandlimited_resample_exact(&clip_b.samples, 16_000, 24_000).unwrap();
            let poison_a = vec![f32::from_bits(poison_bits); 720_000];
            let poison_b = vec![f32::from_bits(0x7fc0_5678); 720_000];
            let ptr_a = poison_a.as_ptr() as usize;
            let ptr_b = poison_b.as_ptr() as usize;
            give_f32_to_shelf(poison_a);
            give_f32_to_shelf(poison_b);
            let _ = take_f32_shelf_counts();

            let live_a = processor
                .preprocess_decoded(std::slice::from_ref(&clip_above_floor))
                .unwrap();
            let live_b = processor
                .preprocess_decoded(std::slice::from_ref(&clip_b))
                .unwrap();
            assert_eq!(
                take_f32_shelf_counts(),
                (2, 0),
                "two live requests must take two distinct shelf leases"
            );
            let flat_a = live_a.encoder_input.flat_f32();
            let flat_b = live_b.encoder_input.flat_f32();
            let got_ptr_a = flat_a.as_ptr() as usize;
            let got_ptr_b = flat_b.as_ptr() as usize;
            assert_ne!(
                got_ptr_a, got_ptr_b,
                "second live request must not alias first request's shelf lease"
            );
            assert!(
                (got_ptr_a == ptr_a && got_ptr_b == ptr_b)
                    || (got_ptr_a == ptr_b && got_ptr_b == ptr_a),
                "both live requests must use the planted poisoned shelf allocations"
            );
            assert!(
                flat_a[..525_000]
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "first live lease output must remain intact after second request"
            );
            assert!(
                flat_b[..525_000]
                    .iter()
                    .zip(&ref_b)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "second live lease output must match clip B without seeing clip A"
            );

            // Valid two-clip batch where clip 0 holds a poisoned shelf lease and clip 1 appends.
            let clip_48k = decoded(7_680, 48_000);
            let ref_48k = bandlimited_resample_exact(&clip_48k.samples, 48_000, 24_000).unwrap();
            let batch_poison = vec![f32::from_bits(poison_bits); 720_000];
            let batch_ptr = batch_poison.as_ptr() as usize;
            give_f32_to_shelf(batch_poison);
            let _ = take_f32_shelf_counts();

            let two_clip = processor
                .preprocess_decoded(&[clip_above_floor.clone(), clip_48k])
                .unwrap();
            assert_eq!(take_f32_shelf_counts(), (1, 0));
            let two_flat = two_clip.encoder_input.flat_f32();
            assert_eq!(
                two_flat.as_ptr() as usize,
                batch_ptr,
                "two-clip batch must keep clip 0's poisoned shelf buffer"
            );
            assert_eq!(two_flat.len(), 526_080 + 3_840);
            assert!(
                two_flat[..525_000]
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "two-clip batch clip 0 must match reference bit-for-bit"
            );
            assert!(
                two_flat[525_000..526_080].iter().all(|v| v.to_bits() == 0),
                "two-clip batch clip 0 padding tail must be zero"
            );
            assert!(
                two_flat[526_080..]
                    .iter()
                    .zip(&ref_48k)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "two-clip batch clip 1 must match reference without seeing clip 0"
            );

            let shelf_bait = vec![f32::from_bits(poison_bits); 262_144];
            let bait_ptr = shelf_bait.as_ptr() as usize;
            give_f32_to_shelf(shelf_bait);
            let _ = take_f32_shelf_counts();

            let clip_below_floor = decoded(160_000, 16_000);
            let short_out = processor
                .preprocess_decoded(std::slice::from_ref(&clip_below_floor))
                .unwrap();
            assert_eq!(
                take_f32_shelf_counts(),
                (0, 0),
                "clip below SHELF_FLOOR must not take from shelf"
            );
            assert_ne!(
                short_out.encoder_input.flat_f32().as_ptr() as usize,
                bait_ptr
            );
            let _ = trim_shelf_if_quiet();
            let _ = trim_shelf_if_quiet();

            let lease_buf = vec![f32::from_bits(poison_bits); 720_000];
            let lease_bytes = lease_buf.capacity() * size_of::<f32>();
            give_f32_to_shelf(lease_buf);
            let _ = take_f32_shelf_counts();

            let mut nan_clip = decoded(64, 16_000);
            nan_clip.samples[3] = f32::NAN;
            let err = processor
                .preprocess_decoded(&[clip_above_floor, nan_clip])
                .unwrap_err();
            assert!(matches!(
                err,
                TransformError::ShapeError(ref msg)
                    if msg == "audio clip at batch index 1 contains a non-finite sample"
            ));
            assert_eq!(
                take_f32_shelf_counts(),
                (1, 1),
                "failed batch must return clip 0's shelf lease on drop"
            );
            assert_eq!(trim_shelf_if_quiet(), 0);
            assert_eq!(
                trim_shelf_if_quiet(),
                lease_bytes,
                "returned lease must remain parked on shelf until quiet trim"
            );
            assert_eq!(trim_shelf_if_quiet(), 0);

            // Hostile config (`samples_per_token > u32::MAX`) must bypass the shelf on an
            // admissible 30 s clip without issuing a hostile shelf reservation.
            #[cfg(target_pointer_width = "64")]
            {
                let hostile = MuseSparkAudioProcessor::from_configs(
                    &json!({"audio_config": {"patch_sizes": [65_536, 65_536]}}),
                    &PreProcessorConfig::default(),
                )
                .unwrap();
                assert_eq!(hostile.shelf_capacity_for_first_clip(1), None);
                let half = MuseSparkAudioProcessor::from_configs(
                    &json!({"audio_config": {"patch_sizes": [65_536, 32_768]}}),
                    &PreProcessorConfig::default(),
                )
                .unwrap();
                assert_eq!(half.shelf_capacity_for_first_clip(1), Some(1_usize << 31));
                assert_eq!(
                    half.shelf_capacity_for_first_clip((1_usize << 31) + 1),
                    None
                );

                let admissible_30s = decoded(480_000, 16_000);
                let admissible_10s = decoded(160_000, 16_000);
                let admissible_miss = decoded(200_000, 16_000);
                for clip in [&admissible_30s, &admissible_10s, &admissible_miss] {
                    assert!(
                        processor
                            .preprocess_decoded(std::slice::from_ref(clip))
                            .is_ok(),
                        "fixture clip must pass kernel and resample checks under default config"
                    );
                }
                let _ = trim_shelf_if_quiet();
                let _ = trim_shelf_if_quiet();

                let overflow_cfg = MuseSparkAudioProcessor::from_configs(
                    &json!({"audio_config": {"patch_sizes": [1_u64 << 31, 1_u64 << 30]}}),
                    &PreProcessorConfig::default(),
                )
                .unwrap();
                assert_eq!(overflow_cfg.shelf_capacity_for_first_clip(1), None);
                let shelf_bait = vec![f32::from_bits(poison_bits); 720_000];
                give_f32_to_shelf(shelf_bait);
                let _ = take_f32_shelf_counts();
                let _ = take_f32_shelf_lease_attempts();

                // Both inside (720,000 f32s) and outside (240,000 f32s) the bait's fit window,
                // hostile samples_per_token must bypass the shelf without attempting a lease.
                for (label, clip) in [
                    ("inside_bait_window", &admissible_30s),
                    ("outside_bait_window", &admissible_10s),
                ] {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        overflow_cfg.preprocess_decoded(std::slice::from_ref(clip))
                    }));
                    match outcome {
                        Ok(Ok(_)) => panic!("{label}: hostile samples_per_token must not succeed"),
                        Ok(Err(TransformError::ReserveRefused(msg))) => {
                            panic!("{label}: hostile config must not hit shelf reservation: {msg}")
                        }
                        Ok(Err(_)) | Err(_) => {}
                    }
                    assert_eq!(
                        take_f32_shelf_lease_attempts(),
                        0,
                        "{label}: hostile samples_per_token must not attempt a shelf lease"
                    );
                    assert_eq!(
                        take_f32_shelf_counts(),
                        (0, 0),
                        "{label}: hostile samples_per_token must not take or touch the shelf"
                    );
                }

                // Positive controls on the same bait: an ordinary request records 1 lease attempt
                // both on an above-floor miss (300,000 < 360,000 bait window) and on a hit.
                let _ = take_f32_shelf_lease_attempts();
                let _ = take_f32_shelf_counts();
                let _ = processor
                    .preprocess_decoded(std::slice::from_ref(&admissible_miss))
                    .unwrap();
                assert_eq!(
                    take_f32_shelf_lease_attempts(),
                    1,
                    "ordinary above-floor miss must record one shelf lease attempt"
                );
                assert_eq!(
                    take_f32_shelf_counts(),
                    (0, 0),
                    "ordinary above-floor miss outside bait window must not take the bait"
                );

                let _ = take_f32_shelf_lease_attempts();
                let _ = take_f32_shelf_counts();
                let _ = processor
                    .preprocess_decoded(std::slice::from_ref(&admissible_30s))
                    .unwrap();
                assert_eq!(
                    take_f32_shelf_lease_attempts(),
                    1,
                    "ordinary hit must record one shelf lease attempt"
                );
                assert_eq!(
                    take_f32_shelf_counts(),
                    (1, 0),
                    "ordinary hit must take the planted shelf bait"
                );
                assert_eq!(trim_shelf_if_quiet(), 0);
                assert_eq!(trim_shelf_if_quiet(), 0);
            }
        });
    }
}
