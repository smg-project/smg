//! Engine-agnostic ZMQ transport + per-engine protocol modules for same-host
//! SMG backend connections.
//!
//! When SMG and an inference engine share a host, the gRPC path
//! (gateway → gRPC → Python servicer → ZMQ → scheduler) collapses to a direct
//! ZMQ connection over `ipc://`, dropping a process, a serialization round-trip, and a context
//! switch per message. This crate owns that wire.
//!
//! # Layout
//!
//! - [`codec`] — msgpack positional-tuple serde, numpy dtype handling, and the zero-copy tensor
//!   aux-frame codec.
//! - `protocol` — one module per engine: vLLM EngineCore, TokenSpeed, SGLang (through the SMG
//!   plugin that performs the handshake inside the scheduler) and TensorRT-LLM (through the shim
//!   beside its LLM API).
//! - `transport` — the ZMQ socket topology (SMG binds; engines connect in).
//! - `connector` — request submission, streaming output, and DP wave handling.
//!
//! # Provenance
//!
//! The vLLM EngineCore protocol module is a clean-room port of vLLM's Apache-2.0
//! `vllm-engine-core-client` crate (vllm-project/vllm, `rust/src/engine-core-client`). That client
//! is the reference for the protocol layer, not a dependency.

pub mod codec;
pub mod connector;
mod error;
mod load_signal;
pub mod protocol;
pub mod startup;
pub mod transport;

/// Engine-side ZMQ driver for a mock vLLM EngineCore. Built for this crate's tests and, behind
/// the `mock-engine` feature, for consumers such as `mock-worker`.
#[cfg(any(test, feature = "mock-engine"))]
pub mod mock_engine;

// Crate-root shortcuts; everything else stays reachable through its own module path.
pub use connector::{
    AtSend, Client, EngineCoreClient, EngineCoreStream, RequestStream, SglangClient, SglangStream,
    TokenSpeedClient, TokenSpeedStream, TrtllmClient, TrtllmStream, ENGINE_PREFILL_TOKENS_PER_SEC,
    ENGINE_SILENCE_DEATH_TIMEOUT,
};
pub use error::{Error, Result};
pub use load_signal::LoadSignal;
pub use startup::{EngineLiveness, StartupBudget};
pub use transport::{
    check_engine_layouts, connect_handshake, ConnectedEngine, EngineCount, EngineId,
    HandshakeConfig, ENGINE_CORE_DEAD_SENTINEL,
};
