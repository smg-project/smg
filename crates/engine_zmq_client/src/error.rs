// Error variants for the vLLM EngineCore protocol are adapted from the
// Apache-2.0 reference `vllm-engine-core-client` (vllm-project/vllm,
// rust/src/engine-core-client/src/error.rs). See crate root for provenance.

use std::{sync::Arc, time::Duration};

use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

/// Public error type for the engine ZMQ client.
#[derive(Debug, Error)]
pub enum Error {
    #[error("messagepack encode failed for {target_type}: {message}")]
    Encode {
        target_type: &'static str,
        message: String,
    },
    #[error("messagepack decode failed for {target_type}: {message}")]
    Decode {
        target_type: &'static str,
        message: String,
    },
    #[error("messagepack value decode failed")]
    ValueDecode(#[from] rmpv::decode::Error),
    #[error("messagepack ext value decode failed: {message}")]
    ExtValueDecode { message: String },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("transport error: {0}")]
    Transport(#[from] zeromq::ZmqError),
    #[error("engine core reported fatal failure")]
    EngineCoreDead,
    #[error("startup handshake timed out while waiting for {stage} after {timeout:?}")]
    HandshakeTimeout {
        stage: &'static str,
        timeout: Duration,
    },
    #[error("startup handshake reached its ceiling of {ceiling:?} while waiting for {stage}")]
    StartupCeiling {
        stage: &'static str,
        ceiling: Duration,
    },
    #[error("engine input registration timed out after {timeout:?}")]
    InputRegistrationTimeout { timeout: Duration },
    #[error("unexpected startup handshake message: {message}")]
    UnexpectedHandshakeMessage { message: String },
    /// The engine's handshake-declared field order for a positional struct differs from the prefix
    /// this client encodes for it.
    #[error("wire layout mismatch: {message}")]
    WireLayoutMismatch { message: String },
    #[error("unsupported field `{field}` in {context}")]
    UnsupportedField {
        context: &'static str,
        field: &'static str,
    },
    #[error("invalid structured outputs params: {message}")]
    InvalidStructuredOutputsParams { message: String },
    #[error("request `{request_id}` is already in flight")]
    DuplicateRequestId { request_id: String },
    #[error("request `{request_id}` is awaiting cancellation on this engine")]
    CancellationPending { request_id: String },
    #[error("engine cancellation tracking capacity exhausted, retry after pending aborts drain")]
    CancellationCapacity,
    #[error("data parallel rank {rank} is out of range for {num_engines} engine(s)")]
    InvalidDataParallelRank { rank: u32, num_engines: u32 },
    #[error("request output stream for `{request_id}` closed unexpectedly")]
    RequestStreamClosed { request_id: String },
    #[error("engine ZMQ client is closed: {message}")]
    ClientClosed { message: String },
    #[error("engine did not accept the request within {timeout:?}: its input is not being read")]
    EngineInputBlocked { timeout: Duration },
    #[error(
        "engine is not reading its input: this request's {request_bytes} bytes and the {frames} request frames ({bytes} bytes) already waiting for it would pass the bound of {limit_frames} frames or {limit_bytes} bytes; request refused"
    )]
    EngineInputFull {
        frames: usize,
        bytes: usize,
        request_bytes: usize,
        limit_frames: usize,
        limit_bytes: usize,
    },
    #[error(
        "engine input retains {retained_bytes} bytes; request of {request_bytes} bytes exceeds the {limit_bytes} byte budget"
    )]
    EngineInputBytesFull {
        retained_bytes: usize,
        request_bytes: usize,
        limit_bytes: usize,
    },
    #[error("engine utility call failed: {message}")]
    UtilityCallFailed { message: String },
    #[error("utility call `{method}` got no reply within {timeout:?}")]
    UtilityTimeout { method: String, timeout: Duration },
    #[error("utility call `{method}` is not available on this engine protocol")]
    UtilityUnsupported { method: String },

    #[error(transparent)]
    Shared(Arc<Self>),
}

impl Error {
    /// Construct an [`Error::Encode`] for `T`.
    pub fn encode<T>(err: impl std::fmt::Display) -> Self {
        Self::Encode {
            target_type: std::any::type_name::<T>(),
            message: err.to_string(),
        }
    }

    /// The error for a log line above DEBUG: a decode error's message may quote the output.
    pub(crate) fn logged(&self) -> String {
        match self {
            Self::Decode {
                target_type,
                message,
            } => format!(
                "{target_type} not decoded, message of {} bytes",
                message.len()
            ),
            Self::ExtValueDecode { message } => {
                format!("ext value not decoded, message of {} bytes", message.len())
            }
            Self::Shared(error) => error.logged(),
            _ => self.to_string(),
        }
    }

    /// Construct an [`Error::Decode`] for `T`.
    pub fn decode<T>(err: impl std::fmt::Display) -> Self {
        Self::Decode {
            target_type: std::any::type_name::<T>(),
            message: err.to_string(),
        }
    }
}
