//! Base64 validation, single-step streaming resampling, and chunking for Realtime PCM16.

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use bytes::Bytes;
use llm_multimodal::audio::StreamingPolyphaseResampler;
use smg_grpc_client::realtime::samples_to_ms;
use smg_worker::realtime::RealtimeSessionLimits;

/// Default OpenAI Realtime client PCM16 sample rate in Hz.
pub const DEFAULT_CLIENT_SAMPLE_RATE_HZ: u32 = 24_000;
/// Explicit engine-native PCM16 sample rate accepted when advertised by the worker.
pub const EXPLICIT_NATIVE_SAMPLE_RATE_HZ: u32 = 16_000;
/// Conservative upper bound on protobuf framing bytes around `AudioAppend.pcm`.
pub const CLIENT_FRAME_OVERHEAD_BYTES: u32 = 64;
const PCM16_SCALE_IN: f32 = 1.0 / 32_768.0;
const PCM16_SCALE_OUT: f32 = 32_768.0;
const PCM16_BYTES_PER_SAMPLE: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioError {
    pub code: &'static str,
    pub message: String,
}

impl AudioError {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: "invalid_audio_data",
            message: message.into(),
        }
    }
}

/// Output chunk paired with its sample frame count at the worker's sample rate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmChunk {
    pub bytes: Bytes,
    pub samples: u64,
}

enum ConversionMode {
    PassThrough { total_samples: usize },
    Resample(StreamingPolyphaseResampler),
}

/// Decodes client base64 PCM16 once and converts once to the worker's negotiated sample rate.
pub struct AudioPipeline {
    client_rate_hz: u32,
    worker_rate_hz: u32,
    effective_chunk_bytes: usize,
    limits: RealtimeSessionLimits,
    mode: ConversionMode,
    max_single_append_pcm_bytes: usize,
    f32_in: Vec<f32>,
    f32_out: Vec<f32>,
}

impl AudioPipeline {
    pub fn new(
        client_rate_hz: u32,
        worker_rate_hz: u32,
        limits: RealtimeSessionLimits,
        max_single_append_pcm_bytes: usize,
    ) -> Result<Self, AudioError> {
        let effective_chunk_bytes = effective_audio_chunk_bytes(limits).ok_or_else(|| {
            AudioError::invalid("worker frame limits cannot carry one PCM16 sample")
        })?;
        let mode = if client_rate_hz == worker_rate_hz {
            ConversionMode::PassThrough { total_samples: 0 }
        } else {
            let resampler =
                StreamingPolyphaseResampler::new(client_rate_hz as usize, worker_rate_hz as usize)
                    .map_err(|err| {
                        AudioError::invalid(format!("unsupported sample rate conversion: {err}"))
                    })?;
            ConversionMode::Resample(resampler)
        };
        Ok(Self {
            client_rate_hz,
            worker_rate_hz,
            effective_chunk_bytes,
            limits,
            mode,
            max_single_append_pcm_bytes,
            f32_in: Vec::new(),
            f32_out: Vec::new(),
        })
    }

    #[must_use]
    pub fn client_rate_hz(&self) -> u32 {
        self.client_rate_hz
    }

    #[must_use]
    pub fn worker_rate_hz(&self) -> u32 {
        self.worker_rate_hz
    }

    #[must_use]
    pub fn has_buffered(&self) -> bool {
        match &self.mode {
            ConversionMode::PassThrough { total_samples } => *total_samples > 0,
            ConversionMode::Resample(resampler) => resampler.has_buffered(),
        }
    }

    pub fn reset(&mut self) {
        match &mut self.mode {
            ConversionMode::PassThrough { total_samples } => *total_samples = 0,
            ConversionMode::Resample(resampler) => resampler.reset(),
        }
    }

    #[must_use]
    pub fn emitted_worker_bytes(&self) -> usize {
        let samples = match &self.mode {
            ConversionMode::PassThrough { total_samples } => *total_samples,
            ConversionMode::Resample(resampler) => resampler.emitted_output_samples(),
        };
        samples.saturating_mul(PCM16_BYTES_PER_SAMPLE)
    }

    /// Projected worker-format PCM16 bytes added by `additional_in_samples`, including flush tail.
    pub fn projected_additional_worker_bytes(
        &self,
        additional_in_samples: usize,
    ) -> Result<usize, AudioError> {
        let projected_samples = self.projected_worker_samples(additional_in_samples)?;
        self.additional_worker_bytes(projected_samples)
    }

    pub fn append_base64(&mut self, encoded: &str) -> Result<Vec<PcmChunk>, AudioError> {
        self.append_base64_inner(encoded, None)
    }

    /// Decode and convert `encoded`, refusing before mutation if added worker bytes exceed `limit`.
    pub fn append_base64_within(
        &mut self,
        encoded: &str,
        limit: usize,
    ) -> Result<Vec<PcmChunk>, AudioError> {
        self.append_base64_inner(encoded, Some(limit))
    }

    fn append_base64_inner(
        &mut self,
        encoded: &str,
        max_additional_worker_bytes: Option<usize>,
    ) -> Result<Vec<PcmChunk>, AudioError> {
        let decoded = decode_pcm16_base64(encoded, self.max_single_append_pcm_bytes)?;
        let in_samples = decoded.len() / PCM16_BYTES_PER_SAMPLE;
        let projected_samples = self.check_buffer_limits(in_samples)?;
        if let Some(limit) = max_additional_worker_bytes {
            if self.additional_worker_bytes(projected_samples)? > limit {
                return Err(AudioError {
                    code: "buffer_exceeded",
                    message: "Pending audio buffer while awaiting previous commit exceeded limit"
                        .to_string(),
                });
            }
        }

        match &mut self.mode {
            ConversionMode::PassThrough { total_samples } => {
                *total_samples = total_samples
                    .checked_add(in_samples)
                    .ok_or_else(|| AudioError::invalid("audio sample counter overflow"))?;
                Ok(split_pcm_chunks(
                    Bytes::from(decoded),
                    self.effective_chunk_bytes,
                ))
            }
            ConversionMode::Resample(resampler) => {
                self.f32_in.clear();
                self.f32_in.reserve(in_samples);
                for pair in decoded.as_chunks::<PCM16_BYTES_PER_SAMPLE>().0 {
                    let sample = i16::from_le_bytes(*pair);
                    self.f32_in.push(f32::from(sample) * PCM16_SCALE_IN);
                }
                self.f32_out.clear();
                resampler
                    .push(&self.f32_in, &mut self.f32_out)
                    .map_err(|err| {
                        AudioError::invalid(format!("audio resampling failed: {err}"))
                    })?;
                if self.f32_out.is_empty() {
                    return Ok(Vec::new());
                }
                let bytes = encode_pcm16_le(&self.f32_out);
                Ok(split_pcm_chunks(bytes, self.effective_chunk_bytes))
            }
        }
    }

    pub fn flush(&mut self) -> Result<Vec<PcmChunk>, AudioError> {
        match &mut self.mode {
            ConversionMode::PassThrough { total_samples } => {
                *total_samples = 0;
                Ok(Vec::new())
            }
            ConversionMode::Resample(resampler) => {
                if !resampler.has_buffered() {
                    return Ok(Vec::new());
                }
                self.f32_out.clear();
                resampler
                    .flush(&mut self.f32_out)
                    .map_err(|err| AudioError::invalid(format!("audio flush failed: {err}")))?;
                if self.f32_out.is_empty() {
                    return Ok(Vec::new());
                }
                let bytes = encode_pcm16_le(&self.f32_out);
                Ok(split_pcm_chunks(bytes, self.effective_chunk_bytes))
            }
        }
    }

    fn projected_worker_samples(&self, additional_in_samples: usize) -> Result<u64, AudioError> {
        match &self.mode {
            ConversionMode::PassThrough { total_samples } => total_samples
                .checked_add(additional_in_samples)
                .map(|samples| samples as u64)
                .ok_or_else(|| AudioError::invalid("audio sample counter overflow")),
            ConversionMode::Resample(resampler) => {
                let next_in = resampler
                    .total_input_samples()
                    .checked_add(additional_in_samples)
                    .ok_or_else(|| AudioError::invalid("audio sample counter overflow"))?;
                resampler
                    .expected_output_len(next_in)
                    .map(|samples| samples as u64)
                    .map_err(|err| AudioError::invalid(format!("audio length overflow: {err}")))
            }
        }
    }

    fn additional_worker_bytes(&self, projected_samples: u64) -> Result<usize, AudioError> {
        let projected_bytes = usize::try_from(projected_samples)
            .ok()
            .and_then(|samples| samples.checked_mul(PCM16_BYTES_PER_SAMPLE))
            .ok_or_else(|| AudioError::invalid("audio byte counter overflow"))?;
        Ok(projected_bytes.saturating_sub(self.emitted_worker_bytes()))
    }

    fn check_buffer_limits(&self, additional_in_samples: usize) -> Result<u64, AudioError> {
        let projected_worker_samples = self.projected_worker_samples(additional_in_samples)?;
        let projected_bytes = projected_worker_samples
            .checked_mul(PCM16_BYTES_PER_SAMPLE as u64)
            .ok_or_else(|| AudioError::invalid("audio byte counter overflow"))?;
        let projected_ms = samples_to_ms(projected_worker_samples, self.worker_rate_hz);
        if projected_bytes > self.limits.max_buffered_bytes
            || projected_ms > self.limits.max_buffered_audio_ms
        {
            return Err(AudioError {
                code: "buffer_exceeded",
                message: "Session input audio buffer limit exceeded".to_string(),
            });
        }
        if self.limits.max_utterance_duration_ms > 0
            && projected_ms > self.limits.max_utterance_duration_ms
        {
            return Err(AudioError {
                code: "utterance_too_long",
                message: "Utterance exceeds maximum allowed duration".to_string(),
            });
        }
        Ok(projected_worker_samples)
    }
}

/// Largest even `AudioAppend.pcm` payload length permitted by `limits`.
#[must_use]
pub fn effective_audio_chunk_bytes(limits: RealtimeSessionLimits) -> Option<usize> {
    let raw = limits.max_audio_chunk_bytes.min(
        limits
            .max_frame_bytes
            .saturating_sub(CLIENT_FRAME_OVERHEAD_BYTES),
    );
    let aligned = (raw as usize) & !1;
    (aligned >= PCM16_BYTES_PER_SAMPLE).then_some(aligned)
}

/// Strictly decode RFC 4648 padded base64 into a non-empty, even-length PCM16 buffer.
pub fn decode_pcm16_base64(encoded: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, AudioError> {
    if encoded.is_empty() {
        return Err(AudioError::invalid("audio must be non-empty"));
    }
    let max_encoded_bytes = max_decoded_bytes.div_ceil(3).saturating_mul(4);
    if encoded.len() > max_encoded_bytes {
        return Err(AudioError {
            code: "frame_too_large",
            message: format!("audio chunk exceeds maximum size of {max_decoded_bytes} PCM bytes"),
        });
    }
    let decoded = BASE64_STANDARD
        .decode(encoded)
        .map_err(|_| AudioError::invalid("audio is not valid canonical base64"))?;
    if decoded.is_empty() {
        return Err(AudioError::invalid("audio must be non-empty"));
    }
    if decoded.len() > max_decoded_bytes {
        return Err(AudioError {
            code: "frame_too_large",
            message: format!("audio chunk exceeds maximum size of {max_decoded_bytes} PCM bytes"),
        });
    }
    if !decoded.len().is_multiple_of(PCM16_BYTES_PER_SAMPLE) {
        return Err(AudioError::invalid(
            "PCM16 audio length must be a multiple of 2 bytes",
        ));
    }
    Ok(decoded)
}

fn encode_pcm16_le(samples: &[f32]) -> Bytes {
    let mut out = Vec::with_capacity(samples.len() * PCM16_BYTES_PER_SAMPLE);
    for &sample in samples {
        let clamped = (sample * PCM16_SCALE_OUT)
            .round()
            .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    Bytes::from(out)
}

fn split_pcm_chunks(bytes: Bytes, chunk_bytes: usize) -> Vec<PcmChunk> {
    let mut chunks = Vec::with_capacity(bytes.len().div_ceil(chunk_bytes));
    let mut offset = 0;
    while offset < bytes.len() {
        let end = (offset + chunk_bytes).min(bytes.len());
        let slice = bytes.slice(offset..end);
        let samples = (slice.len() / PCM16_BYTES_PER_SAMPLE) as u64;
        chunks.push(PcmChunk {
            bytes: slice,
            samples,
        });
        offset = end;
    }
    chunks
}
