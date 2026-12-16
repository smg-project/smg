//! Each engine's own gRPC-proto surface over the same-host ZMQ engine wire.
//!
//! [`ZmqEngineClient`] presents each engine's own gRPC proto request/response
//! types (the contract `smg-grpc-client` speaks to a Python servicer) but talks
//! ZMQ directly to the colocated engine via `engine-zmq-client`, bypassing the
//! Python frontend: vLLM's EngineCore, TokenSpeed's scheduler, SGLang's
//! scheduler (behind the SMG plugin that performs the handshake inside it) and
//! TensorRT-LLM's LLM API (behind the shim that performs it beside the API),
//! each with its protocol module and translation here. It consumes the exact proto requests the builders
//! produce (`vllm::GenerateRequest` for vLLM) and emits the matching proto
//! responses built from the engine's outputs, so a consumer's proto
//! request-execution path is reused unchanged.
//!
//! Two consumers share it: the gateway's direct-ZMQ worker lane, and the Rust
//! engine servicer (`engine-servicer`), which serves the same proto over gRPC
//! on the engine's node. Neither owns the translation; this crate does.
//!
//! Beyond the wire translation, this crate also owns the frontend duties the
//! tokenizer-less EngineCore cannot perform: EOS stop ids
//! ([`fold_tokenizer_eos_backstop`]), the `max_tokens` default, the `n > 1`
//! fan-out, the string-stop resolution helpers in [`stops`], and the pooling
//! params an `Embed` request carries ([`translate_embed_request`]).

mod abort_status;
pub mod admin;
mod client;
mod context_window;
mod embed;
mod eos;
mod fanout;
pub mod multimodal;
mod pin_yield;
mod sglang;
pub mod sglang_encode;
mod sglang_mm_hash;
mod sglang_v41_items;
mod sockets;
pub mod stops;
mod stream;
mod structured_outputs;
#[cfg(test)]
mod test_support;
mod tokenspeed;
mod trtllm;
mod vllm;
mod vllm_cache_salt;

pub use client::{
    connect_for_worker, connect_with_eos, kv_transfer_rejection_params, AtSend,
    ManagedExternalEncode, ZmqDialect, ZmqEngineClient, ZmqModelInfo, ZmqServerInfo,
};
pub use embed::translate_embed_request;
pub use engine_zmq_client::{
    protocol::vllm::{
        pooling::{PoolerDefaults, PoolingParams},
        structured_outputs::StructuredOutputBackend,
    },
    EngineCount,
};
pub use eos::{fold_tokenizer_eos_backstop, EosTokenIds};
pub use sglang::{
    cache_partition_fields_arg, to_sglang_response, SglangGenerateStream, SglangProfileStart,
};
pub use sglang_encode::{
    EncodeDispatchErrorSink, EncodeDispatchOutcome, EncodeDispatchRequest, EncodeFuture,
    EncodeMediaRefs, EncodeRelease, EncodeTransport, EncoderDispatchErrorReq,
    SglangEncodeDispatcher,
};
pub use sglang_mm_hash::SglangCpuMmHasher;
#[cfg(unix)]
pub use sockets::knock_ipc_socket;
pub use sockets::{is_leftover_handshake_socket, zmq_handshake_address, Handshake};
pub use stream::{FrontendFinish, ZmqGenerateStream};
pub use structured_outputs::{
    refuse_unenforceable_constraint, ConstraintKinds, ConstraintRef,
    StructuredOutputsBackendConfig, StructuredOutputsSupport,
};
pub use tokenspeed::{
    qwen35_lineage, tensor_dtype_width, to_tokenspeed_response, translate_encode_request,
    wire_tensor_tokenspeed, EncodeRendezvous, GridTensors, MropeLayout, OmniLayout, PositionFacts,
    PositionRule, RuleFamily, TokenSpeedCacheSession, TokenSpeedGenerateStream,
};
pub use trtllm::{to_trtllm_response, TrtllmGenerateStream};
pub use vllm::{structured_outputs_backend_from_config, ProcessedMedia, VllmGenerateStream};
pub use vllm_cache_salt::validate_cache_salt;
