use std::{collections::HashMap, sync::Arc};

pub use engine_zmq_adapter::{
    connect_for_worker, zmq_handshake_address, EncodeRendezvous, EngineCount, EosTokenIds,
    SglangProfileStart, ZmqDialect, ZmqEngineClient, ZmqGenerateStream, ZmqModelInfo,
    ZmqServerInfo,
};
use llm_tokenizer::traits::Tokenizer;
use smg_grpc_client::engine_labels::{ModelInfo, ServerInfo};
use smg_worker::{
    identity::basic::CONTEXT_WINDOW_LABELS,
    labels::{PEER_PREFIX_ENDPOINTS_LABEL, PEER_PREFIX_IDENTITY_LABEL},
};

use crate::routers::{common::placement::CountAtSend, grpc::proto_wrapper::ProtoGenerateRequest};

mod cache_session;
pub(crate) use cache_session::{validate_cache_session_config, CacheSessionHeaders};

/// The adapter makes `count` ahead of the request's first frame, past every refusal.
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
        ProtoGenerateRequest::Trtllm(_) | ProtoGenerateRequest::Mlx(_) => Err(
            tonic::Status::internal("ZMQ backends serve vLLM, TokenSpeed and SGLang requests only"),
        ),
    }
}

pub(crate) fn model_info(client: &ZmqEngineClient) -> ModelInfo {
    match client.model_info() {
        ZmqModelInfo::Vllm(info) => ModelInfo::Vllm(info),
        ZmqModelInfo::TokenSpeed(info) => ModelInfo::TokenSpeed(info),
        ZmqModelInfo::Sglang(info) => ModelInfo::Sglang(info),
        ZmqModelInfo::Trtllm(info) => ModelInfo::Trtllm(*info),
    }
}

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
        labels.extend(tokenspeed_peer_prefix(client.peer_prefix()));
    }
    labels
}

const LINK_OWNED_LABELS: [&str; 5] = [
    "max_num_seqs",
    "attn_dp_size",
    "enable_dp_attention",
    PEER_PREFIX_ENDPOINTS_LABEL,
    PEER_PREFIX_IDENTITY_LABEL,
];

/// Of the labels only the link states, the record's are dropped: a kept per-rank share of the
/// running window would be divided at every refresh, and a kept peer endpoint could be another
/// engine's.
pub(crate) fn refreshed_labels(
    record: &HashMap<String, String>,
    link: HashMap<String, String>,
) -> HashMap<String, String> {
    let mut fresh = record.clone();
    fresh.retain(|key, _| !LINK_OWNED_LABELS.contains(&key.as_str()));
    fresh.extend(link);
    fresh
}

/// Every engine of a group declares `max_num_seqs` as the whole group's; a rank worker takes its
/// share (`labels_for_rank`).
fn tokenspeed_running_window(max_num_seqs: u64, engines: usize) -> HashMap<String, String> {
    let mut labels = HashMap::new();
    if max_num_seqs == 0 {
        return labels;
    }
    labels.insert("max_num_seqs".to_string(), max_num_seqs.to_string());
    labels.insert("enable_dp_attention".to_string(), "true".to_string());
    if engines > 1 {
        labels.insert("attn_dp_size".to_string(), engines.to_string());
    }
    labels
}

/// The spelling the server info's labels have: a list is its JSON.
fn tokenspeed_peer_prefix(stated: Option<(Vec<String>, String)>) -> HashMap<String, String> {
    let Some((endpoints, identity)) = stated else {
        return HashMap::new();
    };
    let endpoints = serde_json::Value::from(endpoints).to_string();
    HashMap::from([
        (PEER_PREFIX_ENDPOINTS_LABEL.to_string(), endpoints),
        (PEER_PREFIX_IDENTITY_LABEL.to_string(), identity),
    ])
}

pub(crate) fn server_info(client: &ZmqEngineClient) -> ServerInfo {
    match client.server_info() {
        ZmqServerInfo::Vllm(info) => ServerInfo::Vllm(info),
        ZmqServerInfo::TokenSpeed(info) => ServerInfo::TokenSpeed(info),
        ZmqServerInfo::Sglang(info) => ServerInfo::Sglang(info),
        ZmqServerInfo::Trtllm(info) => ServerInfo::Trtllm(*info),
    }
}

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
