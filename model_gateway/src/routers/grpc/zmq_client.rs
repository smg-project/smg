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
    labels::{
        CACHE_PARTITION_FIELDS_LABEL, PEER_PREFIX_ENDPOINTS_LABEL, PEER_PREFIX_IDENTITY_LABEL,
    },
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

pub(crate) fn link_labels(
    client: &ZmqEngineClient,
    dp_rank: Option<usize>,
) -> HashMap<String, String> {
    let info = model_info(client);
    let tokenspeed = matches!(info, ModelInfo::TokenSpeed(_));
    let vllm = matches!(info, ModelInfo::Vllm(_));
    let mut labels = info.to_labels();
    labels.retain(|key, _| CONTEXT_WINDOW_LABELS.contains(&key.as_str()));
    if tokenspeed {
        let engines = client.engines();
        let max_num_seqs = engines
            .first()
            .map_or(0, |engine| engine.ready_response.max_num_seqs);
        labels.extend(tokenspeed_running_window(max_num_seqs, engines.len()));
        labels.extend(tokenspeed_peer_prefix(client.peer_prefix()));
    } else if vllm {
        labels.extend(vllm_link_labels(client, dp_rank));
    }
    labels
}

pub(crate) fn vllm_rank_window(client: &ZmqEngineClient, dp_rank: usize) -> Option<i32> {
    let r = (client.dialect() == ZmqDialect::Vllm).then(|| u32::try_from(dp_rank).ok())??;
    client
        .ready_response_for_rank(r)
        .map(|r| i32::try_from(r.max_num_seqs).unwrap_or(i32::MAX))
}

fn vllm_link_labels(client: &ZmqEngineClient, dp_rank: Option<usize>) -> HashMap<String, String> {
    let ZmqServerInfo::Vllm(info) = client.server_info() else {
        return HashMap::new();
    };
    let max_num_seqs = dp_rank
        .and_then(|r| vllm_rank_window(client, r))
        .unwrap_or(info.max_num_seqs);
    let dp_size = i32::try_from(client.engine_count()).unwrap_or(i32::MAX);
    let nums = [
        ("dp_size", dp_size),
        ("page_size", info.block_size),
        ("max_num_seqs", max_num_seqs),
    ];
    let strs = [
        ("model_dtype", info.model_dtype),
        ("multimodal_encoder_dtype", info.multimodal_encoder_dtype),
        (CACHE_PARTITION_FIELDS_LABEL, info.cache_partition_fields),
    ];
    nums.into_iter()
        .filter(|&(_, v)| v > 0)
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .chain(
            strs.into_iter()
                .filter(|(_, v)| !v.is_empty())
                .map(|(k, v)| (k.to_string(), v)),
        )
        .collect()
}

const LINK_OWNED_LABELS: [&str; 8] = [
    "max_num_seqs",
    "attn_dp_size",
    "dp_size",
    "page_size",
    "model_dtype",
    "multimodal_encoder_dtype",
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
