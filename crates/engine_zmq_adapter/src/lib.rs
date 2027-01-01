//! Each engine's own gRPC-proto surface over the same-host ZMQ engine wire, bypassing the Python
//! frontend. It also owns the frontend duties the tokenizer-less EngineCore cannot perform: EOS
//! stop ids, the `max_tokens` default, `n > 1` fan-out, string stops and embed pooling params.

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
mod sglang_grid_items;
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
    connect_for_worker, connect_with_eos, is_engine_lost_status, is_own_report,
    kv_transfer_rejection_params, AtSend, EngineLost, ManagedDecodeInput, ManagedExternalEncode,
    ObservedRankLoad, RankLoadSample, RankLoadsSnapshot, ZmqDialect, ZmqEngineClient, ZmqModelInfo,
    ZmqServerInfo,
};
pub use embed::translate_embed_request;
pub use engine_zmq_client::{
    protocol::vllm::{
        pooling::{PoolerDefaults, PoolingParams},
        structured_outputs::StructuredOutputBackend,
    },
    EngineCount,
};
#[cfg(feature = "test-util")]
pub use engine_zmq_client::{with_bind_observer, BindObserver};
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
#[cfg(feature = "test-util")]
pub use sockets::{with_removal_observer, RemovalObserver};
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
pub use vllm::{
    allows_remote_prefill, consumes_remote_prefill, may_pull_remote_prefill,
    pulls_on_do_remote_prefill, structured_outputs_backend_from_config, ProcessedMedia,
    VllmEngineTiming, VllmGenerateStream,
};
pub use vllm_cache_salt::validate_cache_salt;
