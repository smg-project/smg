use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::config::{parse_port, Config, KvConnector};

const DEFAULT_NIXL_SIDE_CHANNEL_PORT: u16 = 5600;
const DEFAULT_MORIIO_HANDSHAKE_PORT: u16 = 6301;
const DEFAULT_MORIIO_NOTIFY_PORT: u16 = 61005;

pub(crate) struct PrefillHandoff<'a> {
    pub(crate) cfg: &'a Config,
    pub(crate) info_overrides: &'a BTreeMap<String, Value>,
    pub(crate) worker_name: &'a str,
    pub(crate) request_id: &'a str,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: u32,
    pub(crate) req_params: &'a Map<String, Value>,
}

fn parse_port_value(value: &Value) -> Option<u16> {
    value
        .as_u64()
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&p| p != 0)
        .or_else(|| value.as_str().and_then(parse_port))
}

fn resolve_moriio_port(
    info_overrides: &BTreeMap<String, Value>,
    server_args: &BTreeMap<String, String>,
    key: &str,
    default: u16,
) -> u16 {
    info_overrides
        .get(key)
        .and_then(parse_port_value)
        .or_else(|| server_args.get(key).and_then(|s| parse_port(s)))
        .unwrap_or(default)
}

pub(crate) fn override_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

pub(crate) fn vllm_prefill_transfer_params(input: PrefillHandoff<'_>) -> Option<Value> {
    let connector = input.cfg.effective_kv_connector(input.info_overrides)?;
    let override_engine_id = input
        .info_overrides
        .get("kv_engine_id")
        .map(override_text)
        .filter(|s| !s.is_empty());
    let engine_id = override_engine_id
        .as_deref()
        .or_else(|| {
            input
                .cfg
                .server_args
                .get("kv_engine_id")
                .map(String::as_str)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(input.worker_name);
    let host = input.cfg.host.as_str();
    match connector {
        KvConnector::Mooncake | KvConnector::NixlPush => None,
        KvConnector::Nixl => Some(json!({
            "do_remote_prefill": true,
            "do_remote_decode": false,
            "remote_block_ids": [[1]],
            "remote_engine_id": engine_id,
            "remote_request_id": input.request_id,
            "remote_host": host,
            "remote_port": DEFAULT_NIXL_SIDE_CHANNEL_PORT,
            "tp_size": 1,
            "dcp_size": 1,
            "pp_size": 1,
            "remote_num_tokens": input.prompt_tokens,
            "remote_blocks_expiry_time": Value::Null,
            "remote_lease_extension": Value::Null,
            "remote_registration_generation": 0,
            "transfer_mode": "pull",
            "remote_prefill_cached_tokens": input.cached_tokens,
        })),
        KvConnector::MoriIo => {
            let dp_rank = input
                .req_params
                .get("remote_dp_rank")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let dp_size = input
                .req_params
                .get("remote_dp_size")
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .unwrap_or(1);
            let transfer_id = input
                .req_params
                .get("transfer_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())?;
            let handshake_port = resolve_moriio_port(
                input.info_overrides,
                &input.cfg.server_args,
                "moriio_handshake_port",
                DEFAULT_MORIIO_HANDSHAKE_PORT,
            );
            let notify_port = resolve_moriio_port(
                input.info_overrides,
                &input.cfg.server_args,
                "moriio_notify_port",
                DEFAULT_MORIIO_NOTIFY_PORT,
            );
            Some(json!({
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_block_ids": [[1]],
                "remote_engine_id": engine_id,
                "remote_host": host,
                "remote_handshake_port": handshake_port,
                "remote_notify_port": notify_port,
                "remote_dp_rank": dp_rank,
                "remote_dp_rank_override": true,
                "remote_dp_size": dp_size,
                "remote_dp_size_local": dp_size,
                "tp_size": 1,
                "transfer_id": transfer_id,
                "remote_prefill_cached_tokens": input.cached_tokens,
            }))
        }
    }
}
