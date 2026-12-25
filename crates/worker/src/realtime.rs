//! Worker-level capability descriptor for native gRPC Realtime audio streaming.
//!
//! Kept separate from the legacy `"realtime"` label so an HTTP relay worker is never mistaken for
//! a gRPC worker that accepts binary PCM natively over `smg.grpc.realtime.v1.RealtimeService`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Canonical worker label holding JSON-encoded [`NativeRealtimeCapabilities`], populated once
/// during gRPC metadata discovery.
pub const REALTIME_NATIVE_CAPABILITIES_LABEL: &str = "realtime_native_capabilities";

/// Current wire protocol version of `smg.grpc.realtime.v1.RealtimeService`.
pub const REALTIME_PROTOCOL_VERSION: u32 = 1;

/// Distinguishes a legacy HTTP/external WebSocket relay from a native gRPC audio worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTransportKind {
    HttpRelay,
    NativeGrpc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeOperation {
    Transcription,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeAudioEncoding {
    PcmS16le,
}

impl RealtimeAudioEncoding {
    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::PcmS16le => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RealtimeAudioFormat {
    pub encoding: RealtimeAudioEncoding,
    pub sample_rate_hz: u32,
    pub channels: u32,
}

impl RealtimeAudioFormat {
    /// Bytes occupied by one multi-channel sample frame, or `None` on invalid geometry.
    #[must_use]
    pub fn frame_bytes(self) -> Option<usize> {
        let channels = usize::try_from(self.channels).ok().filter(|&c| c > 0)?;
        self.encoding.bytes_per_sample().checked_mul(channels)
    }

    pub fn validate(self) -> Result<(), &'static str> {
        if self.sample_rate_hz == 0 {
            return Err("sample_rate_hz must be non-zero");
        }
        if self.channels != 1 {
            return Err("realtime v1 supports mono (channels = 1) audio only");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTurnDetection {
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeSessionLimits {
    pub max_frame_bytes: u32,
    pub max_audio_chunk_bytes: u32,
    pub max_buffered_bytes: u64,
    pub max_buffered_audio_ms: u32,
    pub max_utterance_duration_ms: u32,
    pub setup_timeout_ms: u32,
    pub idle_timeout_ms: u32,
    #[serde(default)]
    pub max_context_tokens: u32,
}

impl Default for RealtimeSessionLimits {
    fn default() -> Self {
        Self {
            max_frame_bytes: 256 * 1024,
            max_audio_chunk_bytes: 64 * 1024,
            max_buffered_bytes: 4 * 1024 * 1024,
            max_buffered_audio_ms: 60_000,
            max_utterance_duration_ms: 0,
            setup_timeout_ms: 10_000,
            idle_timeout_ms: 60_000,
            max_context_tokens: 0,
        }
    }
}

impl RealtimeSessionLimits {
    pub fn validate(self) -> Result<(), &'static str> {
        if self.max_frame_bytes == 0 || self.max_audio_chunk_bytes == 0 {
            return Err("frame and audio chunk limits must be non-zero");
        }
        if self.max_audio_chunk_bytes > self.max_frame_bytes {
            return Err("max_audio_chunk_bytes cannot exceed max_frame_bytes");
        }
        if self.max_buffered_bytes == 0 || self.max_buffered_audio_ms == 0 {
            return Err("buffer limits must be non-zero");
        }
        Ok(())
    }
}

/// Validated static native realtime capabilities discovered once from a gRPC worker.
///
/// Volatile `GetCapabilitiesResponse.ready` is intentionally omitted so warmup or drain
/// transitions cannot cause strict-read label mismatches; live readiness is enforced via worker
/// availability and retryable pre-open refusals (`WARMING_UP`, `NOT_READY`, `DRAINING`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeRealtimeCapabilities {
    pub protocol_version: u32,
    pub min_protocol_version: u32,
    pub max_protocol_version: u32,
    pub engine: String,
    pub model_id: String,
    #[serde(default)]
    pub model_revision: String,
    pub operations: Vec<RealtimeOperation>,
    pub supported_input_formats: Vec<RealtimeAudioFormat>,
    pub native_input_format: RealtimeAudioFormat,
    pub supported_turn_detection: Vec<RealtimeTurnDetection>,
    pub max_sessions: u32,
    pub data_parallel_size: u32,
    #[serde(default)]
    pub available_dp_ranks: Vec<u32>,
    pub limits: RealtimeSessionLimits,
    #[serde(default)]
    pub emits_provisional_partials: bool,
    #[serde(default)]
    pub supports_language_hint: bool,
    #[serde(default)]
    pub supports_prompt_hint: bool,
    #[serde(default)]
    pub emits_pre_commit_partials: bool,
    #[serde(default)]
    pub segment_duration_ms: Option<u32>,
}

impl NativeRealtimeCapabilities {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.protocol_version == 0
            || self.min_protocol_version == 0
            || self.min_protocol_version > self.max_protocol_version
            || self.protocol_version < self.min_protocol_version
            || self.protocol_version > self.max_protocol_version
        {
            return Err("invalid realtime protocol version range");
        }
        if self.engine.trim().is_empty() {
            return Err("engine must be non-empty");
        }
        if self.model_id.trim().is_empty() {
            return Err("model_id must be non-empty");
        }
        if self.operations.is_empty() {
            return Err("operations must be non-empty");
        }
        self.native_input_format.validate()?;
        if self.supported_input_formats.is_empty() {
            return Err("supported_input_formats must be non-empty");
        }
        for format in &self.supported_input_formats {
            format.validate()?;
        }
        if !self
            .supported_input_formats
            .contains(&self.native_input_format)
        {
            return Err("native_input_format must appear in supported_input_formats");
        }
        if self.supported_turn_detection.is_empty() {
            return Err("supported_turn_detection must be non-empty");
        }
        if self.max_sessions == 0 {
            return Err("max_sessions must be non-zero for a supported worker");
        }
        if self.data_parallel_size == 0 {
            return Err("data_parallel_size must be non-zero");
        }
        if self
            .available_dp_ranks
            .iter()
            .any(|&rank| rank >= self.data_parallel_size)
        {
            return Err("available_dp_ranks contains a rank outside data_parallel_size");
        }
        self.limits.validate()?;
        Ok(())
    }

    #[must_use]
    pub fn supports_version(&self, version: u32) -> bool {
        version >= self.min_protocol_version && version <= self.max_protocol_version
    }

    /// Whether `rank` is advertised in `available_dp_ranks` (an empty list implies `[0]`).
    #[must_use]
    pub fn supports_dp_rank(&self, rank: u32) -> bool {
        if self.available_dp_ranks.is_empty() {
            rank == 0
        } else {
            self.available_dp_ranks.contains(&rank)
        }
    }

    pub fn encode_label(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string(self).map_err(|error| error.to_string())
    }

    pub fn decode_label(raw: &str) -> Result<Self, String> {
        let caps: Self = serde_json::from_str(raw).map_err(|error| error.to_string())?;
        caps.validate()?;
        Ok(caps)
    }

    #[must_use]
    pub fn from_labels(labels: &HashMap<String, String>) -> Option<Self> {
        labels
            .get(REALTIME_NATIVE_CAPABILITIES_LABEL)
            .and_then(|raw| Self::decode_label(raw).ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> NativeRealtimeCapabilities {
        let pcm16k = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        NativeRealtimeCapabilities {
            protocol_version: REALTIME_PROTOCOL_VERSION,
            min_protocol_version: 1,
            max_protocol_version: 1,
            engine: "vllm".to_string(),
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            model_revision: "7278e1e70fe206f11671096ffdd38061171dd6e5".to_string(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm16k],
            native_input_format: pcm16k,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 4,
            data_parallel_size: 1,
            available_dp_ranks: vec![0],
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: false,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: true,
            segment_duration_ms: Some(5_000),
        }
    }

    #[test]
    fn valid_capabilities_round_trip_through_label() {
        let caps = sample();
        let encoded = caps.encode_label().expect("valid capabilities encode");
        assert_eq!(NativeRealtimeCapabilities::decode_label(&encoded), Ok(caps));
    }

    #[test]
    fn zero_sessions_and_missing_native_format_are_rejected() {
        let mut caps = sample();
        caps.max_sessions = 0;
        assert!(caps.validate().is_err());

        let mut caps = sample();
        caps.native_input_format.sample_rate_hz = 24_000;
        assert!(caps.validate().is_err());

        let mut caps = sample();
        caps.available_dp_ranks = vec![1];
        assert!(caps.validate().is_err());
    }

    #[test]
    fn supports_dp_rank_treats_empty_as_rank_zero() {
        let mut caps = sample();
        caps.available_dp_ranks.clear();
        assert!(caps.supports_dp_rank(0));
        assert!(!caps.supports_dp_rank(1));

        caps.data_parallel_size = 2;
        caps.available_dp_ranks = vec![1];
        assert!(!caps.supports_dp_rank(0));
        assert!(caps.supports_dp_rank(1));
    }
}
