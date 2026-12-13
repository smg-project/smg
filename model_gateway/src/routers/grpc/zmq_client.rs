//! Gateway seam over the ZMQ engine adapter (`engine-zmq-adapter`).
//!
//! The adapter speaks each engine's own proto; the gateway holds requests in
//! its per-engine wrapper (`ProtoGenerateRequest`) and reports metadata in
//! its per-runtime enums, so the variant dispatch lives here, next to the
//! other transport glue, and nowhere else.

use std::{collections::HashMap, sync::Arc};

pub use engine_zmq_adapter::{
    connect_for_worker, zmq_handshake_address, EncodeRendezvous, EngineCount, EosTokenIds,
    SglangProfileStart, ZmqDialect, ZmqEngineClient, ZmqGenerateStream, ZmqModelInfo,
    ZmqServerInfo,
};
use llm_tokenizer::traits::Tokenizer;
use smg_grpc_client::engine_labels::{ModelInfo, ServerInfo};
use smg_worker::{identity::basic::CONTEXT_WINDOW_LABELS, labels::ATTN_DP_SIZE_LABEL};

use crate::routers::{common::placement::CountAtSend, grpc::proto_wrapper::ProtoGenerateRequest};

mod cache_session;
pub(crate) use cache_session::{validate_cache_session_config, CacheSessionHeaders};

/// Submit the wrapper's request to the engine it was built for. The adapter
/// makes `count` ahead of the request's first frame, past every refusal.
pub(crate) async fn generate(
    client: &ZmqEngineClient,
    req: ProtoGenerateRequest,
    session_headers: Option<&CacheSessionHeaders<'_>>,
    mut count: CountAtSend,
) -> Result<ZmqGenerateStream, tonic::Status> {
    let at_send = &mut || std::mem::take(&mut count).count();
    match req {
        ProtoGenerateRequest::Vllm(req) => client.generate_vllm_at_send(*req, at_send).await,
        ProtoGenerateRequest::TokenSpeed(req) => {
            let session = CacheSessionHeaders::resolve(session_headers)?;
            let sent = client.generate_tokenspeed_at_send(*req, session, at_send);
            sent.await
        }
        ProtoGenerateRequest::Sglang(req) => client.generate_sglang_at_send(*req, at_send).await,
        // A TensorRT-LLM engine is reached through its gRPC servicer (the
        // Rust servicer speaks this wire on the engine's node); the direct
        // lane serves no request of its proto.
        ProtoGenerateRequest::Trtllm(_) | ProtoGenerateRequest::Mlx(_) => Err(
            tonic::Status::internal("ZMQ backends serve vLLM, TokenSpeed and SGLang requests only"),
        ),
    }
}

/// Model metadata as the gateway's per-runtime variant.
pub(crate) fn model_info(client: &ZmqEngineClient) -> ModelInfo {
    match client.model_info() {
        ZmqModelInfo::Vllm(info) => ModelInfo::Vllm(info),
        ZmqModelInfo::TokenSpeed(info) => ModelInfo::TokenSpeed(info),
        ZmqModelInfo::Sglang(info) => ModelInfo::Sglang(info),
        ZmqModelInfo::Trtllm(info) => ModelInfo::Trtllm(*info),
    }
}

/// The labels a ZMQ worker's own link learned at the handshake: the engine's
/// context window, under the key its dialect's model info carries it as
/// (one of the card's window labels), so a refresh after the handshake gives
/// the card the window the gateway's admission reads; and a TokenSpeed
/// group's running window ([`tokenspeed_running_window`]). The rest of the
/// handshake's report stays the link's own.
pub(crate) fn link_labels(client: &ZmqEngineClient) -> HashMap<String, String> {
    let info = model_info(client);
    let tokenspeed = matches!(info, ModelInfo::TokenSpeed(_));
    let mut labels = info.to_labels();
    labels.retain(|key, _| CONTEXT_WINDOW_LABELS.contains(&key.as_str()));
    if tokenspeed {
        let engines = client.engines();
        let max_num_seqs = engines
            .first()
            .map_or(0, |engine| engine.ready_response.max_num_seqs);
        labels.extend(tokenspeed_running_window(max_num_seqs, engines.len()));
    }
    labels
}

/// The labels of [`tokenspeed_running_window`].
const RUNNING_WINDOW_LABELS: [&str; 2] = ["max_num_seqs", ATTN_DP_SIZE_LABEL];

/// A ZMQ worker's `record` of its engine's labels with what its link reports
/// now. The record holds a rank worker's running window as that rank's
/// share, and a refresh reads the report as the whole group's, so the
/// record's share is dropped: left in place under a link that reports no
/// window, every refresh would divide it by the ranks again.
pub(crate) fn refreshed_labels(
    record: &HashMap<String, String>,
    link: HashMap<String, String>,
) -> HashMap<String, String> {
    let mut fresh = record.clone();
    fresh.retain(|key, _| !RUNNING_WINDOW_LABELS.contains(&key.as_str()));
    fresh.extend(link);
    fresh
}

/// A TokenSpeed link's running window (`max_num_seqs`, when the engine
/// declares one) and connected attention-DP width (`attn_dp_size`, whenever
/// `engines > 1`, independent of whether a running window was declared), so a
/// rank worker takes its share (`labels_for_rank`) and decode `least_load`
/// scales the group's drain rate by its shared attention-DP width.
fn tokenspeed_running_window(max_num_seqs: u64, engines: usize) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    if max_num_seqs > 0 {
        labels.insert("max_num_seqs".to_string(), max_num_seqs.to_string());
    }
    if engines > 1 {
        labels.insert(ATTN_DP_SIZE_LABEL.to_string(), engines.to_string());
    }
    labels
}

/// Server metadata as the gateway's per-runtime variant.
pub(crate) fn server_info(client: &ZmqEngineClient) -> ServerInfo {
    match client.server_info() {
        ZmqServerInfo::Vllm(info) => ServerInfo::Vllm(info),
        ZmqServerInfo::TokenSpeed(info) => ServerInfo::TokenSpeed(info),
        ZmqServerInfo::Sglang(info) => ServerInfo::Sglang(info),
        ZmqServerInfo::Trtllm(info) => ServerInfo::Trtllm(*info),
    }
}

/// Request-time EOS backstop for the tokenizer-less EngineCore, dispatched on
/// the wrapper's variant: only a vLLM request takes it (TokenSpeed's and
/// SGLang's schedulers stop at EOS themselves). See `engine_zmq_adapter::fold_tokenizer_eos_backstop`.
pub(crate) fn fold_tokenizer_eos_backstop(
    request: &mut ProtoGenerateRequest,
    tokenizer: Option<&Arc<dyn Tokenizer>>,
) {
    if let ProtoGenerateRequest::Vllm(req) = request {
        engine_zmq_adapter::fold_tokenizer_eos_backstop(req, tokenizer);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/zmq_client/tests.rs"]
mod tests;
