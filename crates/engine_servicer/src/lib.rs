//! Rust engine servicers serving the engine's own gRPC proto over the same-host ZMQ engine adapter,
//! indistinguishable to the Router from the Python servicer.

mod admin;
mod choice;
mod embed;
pub mod engine_hash;
mod engine_link;
mod error;
mod health;
mod health_probe;
pub mod kv_events;
pub mod kv_history;
pub mod kv_state;
pub mod kv_wire;
mod load_report;
mod load_stream;
mod load_tracker;
/// SGLang managed worker APIs.
pub mod managed {
    pub use crate::sglang::{encoder, native, ManagedConfig};
}
mod metrics;
mod proto_json;
pub mod realtime;
mod requests;
mod rpc;
mod server;
mod servicer;
mod servicer_config;
pub mod sglang;
mod stop_match;
mod stream;
#[cfg(test)]
#[path = "../tests/unit/testing.rs"]
mod testing;
mod tokenizer_bundle;
pub mod tokenspeed;
mod trace_context;
pub mod trtllm;
pub mod vllm;

use std::{pin::Pin, time::Duration};

pub use engine_zmq_adapter::{
    EncodeDispatchErrorSink, EncodeDispatchOutcome, EncodeDispatchRequest, EncodeFuture,
    EncodeMediaRefs, EncodeRelease, EncodeTransport, EncoderDispatchErrorReq,
    SglangEncodeDispatcher,
};
pub use engine_zmq_client::codec::OpaqueValue;
pub use error::ServicerError;
use futures::Stream;
#[cfg(feature = "test-util")]
pub use kv_events::{
    FrameMessage, KvEventRelay, LoadSample, LoadSource, RelayConfig, ReplayFrameStream,
    SubFrameStream, ZmqFrameTransport,
};
pub use server::init_tracing;
pub(crate) use server::{lock, record_error, ServerThread, SharedError, Shutdown, STOP_MARGIN};
pub use servicer_config::ServicerConfig;
pub use sglang::{
    SglangMediaProcessor, SglangModelInfo, SglangServicerConfig, SglangServicerServer,
};
pub use tokenspeed::{TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer};
use tonic::Status;
pub use trtllm::{TrtllmModelInfo, TrtllmServicerConfig, TrtllmServicerServer};
pub use vllm::{
    BoxFuture, MediaError, MediaFeatures, MediaProcessor, MediaRefItem, MediaRequest,
    ProcessedMedia, VllmModelInfo, VllmServicerConfig, VllmServicerServer, ALL_MODALITIES,
    PIXEL_MODALITIES,
};
#[cfg(feature = "test-util")]
pub use vllm::{VllmInProcessHandle, VllmInProcessServicer};

pub(crate) type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

pub(crate) fn grpc_timeout(metadata: &tonic::metadata::MetadataMap) -> Option<Duration> {
    let value = metadata.get("grpc-timeout")?.to_str().ok()?;
    let unit = value.chars().last()?;
    let digits = &value[..value.len() - unit.len_utf8()];
    if digits.is_empty() || digits.len() > 8 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let amount: u64 = digits.parse().ok()?;
    Some(match unit {
        'H' => Duration::from_secs(amount * 3600),
        'M' => Duration::from_secs(amount * 60),
        'S' => Duration::from_secs(amount),
        'm' => Duration::from_millis(amount),
        'u' => Duration::from_micros(amount),
        'n' => Duration::from_nanos(amount),
        _ => return None,
    })
}

/// An engine start sends nothing between its first and last handshake message; the lifecycle
/// owner's liveness notes let a healthy start outlast this bound, up to the ceiling.
pub const DEFAULT_ENGINE_STARTUP_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The most a servicer's engine start may take however alive the engine is: a bound on an engine
/// that stays alive without ever completing its handshake.
pub const DEFAULT_ENGINE_STARTUP_CEILING: Duration = Duration::from_secs(4 * 60 * 60);

/// A hard engine death sends nothing over the wire, so silence is the only sign of it; pending
/// prompt tokens extend the bound.
pub const DEFAULT_ENGINE_SILENCE_TIMEOUT: Duration =
    engine_zmq_client::ENGINE_SILENCE_DEATH_TIMEOUT;

/// The slowest prefill rate the engine-silence bound allows a healthy engine for its pending prompt
/// tokens: a bound, not an estimate of how fast it prefills.
pub const DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC: u64 =
    engine_zmq_client::ENGINE_PREFILL_TOKENS_PER_SEC;
