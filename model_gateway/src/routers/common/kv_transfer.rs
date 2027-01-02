use std::borrow::Cow;

use axum::response::Response;
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent},
    common::ContentPart,
    completion::CompletionRequest,
};
use serde_json::{value::RawValue, Map, Value};
use smg_worker::{
    identity::{
        basic::{
            Worker, DEFAULT_BOOTSTRAP_PORT, MOONCAKE_CONNECTOR, MORIIO_CONNECTOR,
            MORIIO_MODE_LABEL, NIXL_CONNECTOR, NIXL_PULL_CONNECTOR, NIXL_PUSH_CONNECTOR,
        },
        metadata::NixlPushEndpoint,
    },
    pd::pairing::{connector_profile, KvTransferProfile},
};
use tracing::warn;

use crate::{observability::metrics::metrics_labels, routers::error};

pub(crate) const NIXL_PREFILL_KV_PARAMS: &str =
    r#"{"do_remote_decode":true,"do_remote_prefill":false}"#;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum KvConnectorMode {
    Mooncake {
        host: String,
        port: u32,
        engine_id: Option<String>,
    },
    Nixl,
    MoriIo,
    Store,
    Passthrough,
}

impl KvConnectorMode {
    pub(crate) fn metrics_label(&self) -> &'static str {
        match self {
            Self::Mooncake { .. } => metrics_labels::KV_CONNECTOR_MOONCAKE,
            Self::Nixl => metrics_labels::KV_CONNECTOR_NIXL,
            Self::MoriIo => metrics_labels::KV_CONNECTOR_MORIIO,
            Self::Store => metrics_labels::KV_CONNECTOR_STORE,
            Self::Passthrough => metrics_labels::KV_CONNECTOR_PASSTHROUGH,
        }
    }
}

pub(crate) fn kv_connector_mode(
    kv_connector: Option<&str>,
    bootstrap_host: &str,
    bootstrap_port: Option<u16>,
    kv_engine_id: Option<&str>,
) -> KvConnectorMode {
    match kv_connector {
        Some(MOONCAKE_CONNECTOR) => KvConnectorMode::Mooncake {
            host: bootstrap_host.to_string(),
            port: u32::from(bootstrap_port.unwrap_or(DEFAULT_BOOTSTRAP_PORT)),
            // Empty means unknown (forces the legacy fallback)
            engine_id: kv_engine_id.filter(|s| !s.is_empty()).map(str::to_string),
        },
        Some(NIXL_CONNECTOR | NIXL_PULL_CONNECTOR) => KvConnectorMode::Nixl,
        Some(MORIIO_CONNECTOR) => KvConnectorMode::MoriIo,
        Some(connector) if connector_profile(connector) == KvTransferProfile::Store => {
            KvConnectorMode::Store
        }
        _ => KvConnectorMode::Passthrough,
    }
}

pub(crate) trait NixlPushInput {
    fn supports_nixl_push(&self) -> bool {
        false
    }
}

pub(crate) fn supports_nixl_push_options(other: &Map<String, Value>) -> bool {
    !other.contains_key("kv_transfer_params")
        && !other.contains_key("prompt_embeds")
        && other.get("use_beam_search") != Some(&Value::Bool(true))
}

impl NixlPushInput for CompletionRequest {
    fn supports_nixl_push(&self) -> bool {
        self.choices() == 1 && self.prompt.len() == 1 && supports_nixl_push_options(&self.other)
    }
}

impl NixlPushInput for ChatCompletionRequest {
    fn supports_nixl_push(&self) -> bool {
        self.choices() == 1
            && supports_nixl_push_options(&self.other)
            && self.messages.iter().all(|message| {
                let content = match message {
                    ChatMessage::Assistant { audio: Some(_), .. } => return false,
                    ChatMessage::System { content, .. }
                    | ChatMessage::User { content, .. }
                    | ChatMessage::Tool { content, .. }
                    | ChatMessage::Developer { content, .. }
                    | ChatMessage::Root { content, .. }
                    | ChatMessage::Assistant {
                        content: Some(content),
                        ..
                    } => content,
                    ChatMessage::Assistant { content: None, .. } | ChatMessage::Function { .. } => {
                        return true
                    }
                };
                match content {
                    MessageContent::Text(_) => true,
                    MessageContent::Parts(parts) => parts.iter().all(|part| {
                        matches!(part, ContentPart::Text { .. } | ContentPart::Refusal { .. })
                    }),
                }
            })
    }
}

pub(crate) fn is_nixl_push_worker(worker: &dyn Worker) -> bool {
    worker.metadata().spec.kv_connector.as_deref() == Some(NIXL_PUSH_CONNECTOR)
}

pub(crate) fn nixl_push_unsupported_response() -> Response {
    error::bad_request(
        "nixl_push_request_unsupported",
        "NIXL Push requires one text-only prompt, one sample and gateway-managed KV parameters",
    )
}

fn push_endpoint(worker: &dyn Worker) -> Result<(&NixlPushEndpoint, String), String> {
    let meta = worker.metadata();
    let invalid = |reason: &str| format!("{}: {reason}", worker.redacted_url());
    let endpoint = meta
        .nixl_push
        .as_ref()
        .map_err(|why| invalid(why))?
        .as_ref()
        .ok_or_else(|| invalid("expected a NixlPushConnector worker"))?;
    let engine_id = worker
        .kv_engine_id()
        .filter(|id| !id.trim().is_empty() && worker.kv_engine_id_confirmed())
        .ok_or_else(|| invalid("missing or unconfirmed kv_engine_id"))?;
    Ok((endpoint, engine_id))
}

pub(crate) struct NixlPush {
    pub(crate) request_id: String,
    pub(crate) prefill_params: String,
    pub(crate) decode_params: String,
}

/// Validate both sides even when PD pairing is disabled. Decode registers its own
/// address with prefill, so both engines need a reachable NIXL side channel.
pub(crate) fn nixl_push_pair(
    prefill: &dyn Worker,
    decode: &dyn Worker,
    attempt_id: Option<&str>,
) -> Result<Option<NixlPush>, String> {
    if !is_nixl_push_worker(prefill) && !is_nixl_push_worker(decode) {
        return Ok(None);
    }
    let (p, prefill_id) = push_endpoint(prefill)?;
    let (d, decode_id) = push_endpoint(decode)?;
    if prefill.connection_mode() != decode.connection_mode() || p.tp != d.tp {
        return Err("NIXL Push requires matching transports and tensor parallel sizes".into());
    }
    if prefill_id == decode_id || (p.host == d.host && p.port == d.port) {
        return Err("NIXL Push requires distinct engine IDs and side channels".into());
    }

    // vLLM 0.35 matches registrations by base request ID. Give each attempt
    // its own ID so a late write cannot match a retry or another caller.
    let request_id = attempt_id.map_or_else(|| uuid::Uuid::now_v7().to_string(), str::to_owned);
    let transfer_id = format!("xfer-{request_id}");
    let decode_params = serde_json::json!({
        "do_remote_prefill": true, "do_remote_decode": false, "transfer_id": transfer_id,
        "remote_engine_id": prefill_id, "remote_host": p.host, "remote_port": p.port,
        "remote_request_id": request_id, "tp_size": p.tp, "pp_size": 1,
    })
    .to_string();
    Ok(Some(NixlPush {
        request_id,
        prefill_params: prefill_params_with_transfer_id(&transfer_id),
        decode_params,
    }))
}

/// Worker labels carrying a MoRI-IO engine's side channel. HTTP vLLM workers report none, so the
/// operator sets them at registration to match the engine's `kv_connector_extra_config`.
pub(crate) const MORIIO_HOST_LABEL: &str = "moriio_host";
pub(crate) const MORIIO_HANDSHAKE_PORT_LABEL: &str = "moriio_handshake_port";
pub(crate) const MORIIO_NOTIFY_PORT_LABEL: &str = "moriio_notify_port";
/// How the two WRITE sides are sent: `sequential` (default) or `concurrent`, honoured on the
/// decode worker; an invalid value on either worker refuses the pair.
pub(crate) const MORIIO_WRITE_DISPATCH_LABEL: &str = "moriio_write_dispatch";
/// vLLM `MoRIIOConstants.DEFAULT_HANDSHAKE_PORT` / `DEFAULT_NOTIFY_PORT`.
const MORIIO_DEFAULT_HANDSHAKE_PORT: u16 = 6301;
const MORIIO_DEFAULT_NOTIFY_PORT: u16 = 61005;

/// The MoRI-IO connector parses a peer address from these request-id markers before explicit peer
/// fields, so a client-chosen id carrying them would redirect the transfer.
const MORIIO_REQUEST_ID_MARKERS: [&str; 2] = ["___prefill_addr_", "___decode_addr_"];

pub(crate) fn carries_moriio_peer_markers(request_id: &str) -> bool {
    MORIIO_REQUEST_ID_MARKERS
        .iter()
        .any(|marker| request_id.contains(marker))
}

/// MoRI-IO transfer direction; both sides of a pair must run the same one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoriIoTransfer {
    Read,
    Write,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MoriIoEndpoint {
    pub(crate) transfer: MoriIoTransfer,
    pub(crate) host: String,
    pub(crate) handshake_port: u16,
    pub(crate) notify_port: u16,
    /// Unset means the peer's TP is unknown, which the connector treats as equal to its own.
    pub(crate) tp_size: Option<usize>,
    pub(crate) dp_size: usize,
    /// Send the WRITE sides at once. Opt-in: a decode request aborted before the prefill
    /// pushes leaves its blocks allocated in the vLLM connector.
    pub(crate) concurrent_write: bool,
}

pub(crate) fn is_moriio_worker(worker: &dyn Worker) -> bool {
    worker.metadata().spec.kv_connector.as_deref() == Some(MORIIO_CONNECTOR)
}

/// The transfer mode has no safe default: a READ engine paired with WRITE params returns garbage or
/// hangs.
pub(crate) fn moriio_endpoint(worker: &dyn Worker) -> Result<MoriIoEndpoint, String> {
    let spec = &worker.metadata().spec;
    let url = worker.redacted_url();
    if !is_moriio_worker(worker) {
        return Err(format!("{url} is not a {MORIIO_CONNECTOR} worker"));
    }
    let labels = &spec.labels;
    let label = |name: &str| labels.get(name).map(|v| v.trim()).filter(|v| !v.is_empty());
    let transfer = match label(MORIIO_MODE_LABEL)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("read") => MoriIoTransfer::Read,
        Some("write") => MoriIoTransfer::Write,
        other => {
            return Err(format!(
                "{url}: label {MORIIO_MODE_LABEL} must be \"read\" or \"write\", got {other:?}"
            ))
        }
    };
    if worker.dp_rank().is_some() {
        return Err(format!(
            "{url}: MoRI-IO PD pins both sides of a request to one data-parallel rank itself; \
             register the engine once, with a dp_size label, instead of one worker per rank"
        ));
    }
    let dp_size = match (worker.dp_size(), label("dp_size")) {
        (Some(dp_size), _) => dp_size,
        (None, None) => 1,
        (None, Some(v)) => v
            .parse::<usize>()
            .map_err(|_| format!("{url}: label dp_size is not an integer: {v:?}"))?,
    };
    if dp_size == 0 {
        return Err(format!("{url}: dp_size must be at least 1"));
    }
    let port = |name: &str, default: u16| match label(name) {
        None => Ok(default),
        Some(v) => v
            .parse::<u16>()
            .ok()
            .filter(|p| *p > 0)
            .ok_or_else(|| format!("{url}: label {name} is not a port: {v:?}")),
    };
    let tp_size = label("tp_size")
        .map(|v| {
            v.parse::<usize>()
                .ok()
                .filter(|t| *t > 0)
                .ok_or_else(|| format!("{url}: label tp_size is not a positive integer: {v:?}"))
        })
        .transpose()?;
    let host = label(MORIIO_HOST_LABEL).unwrap_or(spec.bootstrap_host.as_str());
    if host.is_empty() {
        return Err(format!(
            "{url}: no MoRI-IO host (set label {MORIIO_HOST_LABEL})"
        ));
    }
    let concurrent_write = match label(MORIIO_WRITE_DISPATCH_LABEL)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("sequential") => false,
        Some("concurrent") => true,
        Some(other) => {
            return Err(format!(
                "{url}: label {MORIIO_WRITE_DISPATCH_LABEL} must be \"sequential\" or \
                 \"concurrent\", got {other:?}"
            ))
        }
    };
    Ok(MoriIoEndpoint {
        transfer,
        host: host.to_string(),
        handshake_port: port(MORIIO_HANDSHAKE_PORT_LABEL, MORIIO_DEFAULT_HANDSHAKE_PORT)?,
        notify_port: port(MORIIO_NOTIFY_PORT_LABEL, MORIIO_DEFAULT_NOTIFY_PORT)?,
        tp_size,
        dp_size,
        concurrent_write,
    })
}

/// The header by which vLLM's API server sends a request to one data-parallel engine core.
pub(crate) const DATA_PARALLEL_RANK_HEADER: &str = "x-data-parallel-rank";

/// A WRITE decode engine notifies the prefill only from the rank the prefill ran on, so both sides
/// go to the same rank.
pub(crate) fn moriio_dp_mismatch_error(
    prefill: &MoriIoEndpoint,
    decode: &MoriIoEndpoint,
) -> Option<String> {
    (prefill.dp_size != decode.dp_size).then(|| {
        format!(
            "prefill dp_size={} but decode dp_size={}: MoRI-IO PD sends both sides of a \
             request to the same data-parallel rank, so both engines need the same dp_size",
            prefill.dp_size, decode.dp_size
        )
    })
}

pub(crate) fn moriio_prefill_params(
    transfer_id: &str,
    decode: &MoriIoEndpoint,
    dp_rank: Option<usize>,
) -> String {
    let mut params = serde_json::json!({
        "do_remote_decode": true,
        "do_remote_prefill": false,
        "remote_engine_id": null,
        "remote_block_ids": null,
        "transfer_id": transfer_id,
        "remote_dp_size": decode.dp_size,
    });
    if let Some(rank) = dp_rank {
        params["remote_dp_rank"] = Value::from(rank);
    }
    if let Some(tp_size) = decode.tp_size {
        params["remote_tp_size"] = Value::from(tp_size);
    }
    if decode.transfer == MoriIoTransfer::Write {
        params["remote_host"] = Value::from(decode.host.as_str());
        params["remote_handshake_port"] = Value::from(decode.handshake_port);
        params["remote_notify_port"] = Value::from(decode.notify_port);
    }
    params.to_string()
}

pub(crate) fn moriio_decode_params(
    transfer_id: &str,
    prefill: &MoriIoEndpoint,
    dp_rank: Option<usize>,
) -> String {
    let mut params = serde_json::json!({
        "do_remote_decode": false,
        "do_remote_prefill": true,
        "remote_engine_id": null,
        "remote_block_ids": null,
        "transfer_id": transfer_id,
        "remote_dp_size": prefill.dp_size,
        "remote_host": prefill.host,
        "remote_handshake_port": prefill.handshake_port,
        "remote_notify_port": prefill.notify_port,
    });
    if let Some(rank) = dp_rank {
        params["remote_dp_rank"] = Value::from(rank);
    }
    if let Some(tp_size) = prefill.tp_size {
        params["remote_tp_size"] = Value::from(tp_size);
    }
    params.to_string()
}

pub(crate) fn moriio_write_target_error(
    prefill: &MoriIoEndpoint,
    decode: &MoriIoEndpoint,
) -> Option<String> {
    let local_only = |host: &str| {
        host.eq_ignore_ascii_case("localhost")
            || host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback() || ip.is_unspecified())
    };
    let (prefill_local, decode_local) = (local_only(&prefill.host), local_only(&decode.host));
    if decode_local && !prefill_local {
        return Some(format!(
            "decode MoRI-IO host {} is loopback or unspecified but the prefill is at {}; \
             set label {MORIIO_HOST_LABEL} on the decode worker",
            decode.host, prefill.host
        ));
    }
    if decode.concurrent_write && prefill_local && !decode_local {
        return Some(format!(
            "prefill MoRI-IO host {} is loopback or unspecified but the decode, dispatched \
             concurrently, is at {}; set label {MORIIO_HOST_LABEL} on the prefill worker",
            prefill.host, decode.host
        ));
    }
    let same_host = prefill.host == decode.host || (prefill_local && decode_local);
    if same_host
        && (prefill.handshake_port == decode.handshake_port
            || prefill.notify_port == decode.notify_port)
    {
        return Some(format!(
            "prefill and decode share the MoRI-IO side channel on {} \
             (handshake {}/{}, notify {}/{}); label distinct ports",
            decode.host,
            prefill.handshake_port,
            decode.handshake_port,
            prefill.notify_port,
            decode.notify_port
        ));
    }
    None
}

pub(crate) fn validate_moriio_handoff(
    handoff: &RawValue,
    transfer_id: &str,
    dp_rank: Option<usize>,
) -> Result<(), String> {
    let params: Value = serde_json::from_str(handoff.get())
        .map_err(|e| format!("unparsable kv_transfer_params: {e}"))?;
    let params = params
        .as_object()
        .ok_or("kv_transfer_params is not an object")?;
    if params.get("do_remote_prefill") != Some(&Value::Bool(true)) {
        return Err("handoff does not ask decode for a remote prefill".to_string());
    }
    let returned_id = params.get("transfer_id").and_then(Value::as_str);
    if returned_id != Some(transfer_id) {
        return Err(format!(
            "handoff transfer_id {returned_id:?} does not match the minted {transfer_id}"
        ));
    }
    for key in [
        "remote_engine_id",
        "remote_block_ids",
        "remote_host",
        "remote_handshake_port",
        "remote_notify_port",
    ] {
        if params.get(key).is_none_or(Value::is_null) {
            return Err(format!("handoff is missing {key}"));
        }
    }
    // The decode engine's connector parses these in its scheduler step, where a value of the
    // wrong shape raises instead of failing one request.
    let malformed = |key: &str| format!("handoff {key} is malformed: {}", params[key]);
    if !params["remote_engine_id"]
        .as_str()
        .is_some_and(|id| !id.is_empty())
    {
        return Err(malformed("remote_engine_id"));
    }
    if !is_block_id_list(&params["remote_block_ids"]) {
        return Err(malformed("remote_block_ids"));
    }
    if !params["remote_host"]
        .as_str()
        .is_some_and(|host| !host.is_empty() && !host.contains(char::is_whitespace))
    {
        return Err(malformed("remote_host"));
    }
    for key in ["remote_handshake_port", "remote_notify_port"] {
        if handoff_port(&params[key]).is_none() {
            return Err(malformed(key));
        }
    }
    // The connector uses some of these unconverted (a string `remote_dp_rank` never equals the
    // engine's own rank), and the producer reports them as integers.
    for key in [
        "remote_dp_size",
        "remote_dp_size_local",
        "remote_dp_rank",
        "tp_size",
        "remote_tp_size",
    ] {
        if params
            .get(key)
            .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
        {
            return Err(malformed(key));
        }
    }
    if let Some(rank) = dp_rank {
        let named = params.get("remote_dp_rank").and_then(Value::as_u64);
        if named.and_then(|n| usize::try_from(n).ok()) != Some(rank) {
            return Err(format!(
                "handoff remote_dp_rank {} is not the pinned data-parallel rank {rank}",
                params.get("remote_dp_rank").unwrap_or(&Value::Null)
            ));
        }
    }
    Ok(())
}

fn is_block_id_list(value: &Value) -> bool {
    let Some(groups) = value.as_array() else {
        return false;
    };
    let mut blocks = 0;
    for group in groups {
        let Some(ids) = group.as_array() else {
            return false;
        };
        if !ids.iter().all(|id| id.as_u64().is_some()) {
            return false;
        }
        blocks += ids.len();
    }
    blocks > 0
}

/// A side-channel port in a handoff: the engine reports it as a string or a number.
fn handoff_port(value: &Value) -> Option<u16> {
    let port = match value {
        Value::String(port) => port.trim().parse::<u16>().ok(),
        Value::Number(port) => port.as_u64().and_then(|port| u16::try_from(port).ok()),
        _ => None,
    };
    port.filter(|port| *port != 0)
}

pub(crate) fn moriio_side_channel_error(
    handoff: &RawValue,
    prefill: &MoriIoEndpoint,
) -> Option<String> {
    let params: Value = serde_json::from_str(handoff.get()).ok()?;
    let port = |key: &str| params.get(key).and_then(handoff_port);
    let reported = (port("remote_handshake_port"), port("remote_notify_port"));
    if reported == (Some(prefill.handshake_port), Some(prefill.notify_port)) {
        return None;
    }
    let shown = |key: &str| {
        params
            .get(key)
            .map_or_else(|| "none".to_string(), Value::to_string)
    };
    Some(format!(
        "prefill reports MoRI-IO side channel handshake {} / notify {}, but the decode worker \
         was told {} / {}; set labels {MORIIO_HANDSHAKE_PORT_LABEL} / \
         {MORIIO_NOTIFY_PORT_LABEL} on the prefill worker",
        shown("remote_handshake_port"),
        shown("remote_notify_port"),
        prefill.handshake_port,
        prefill.notify_port
    ))
}

/// With DP the cores suffix the configured id as `{base}_dp{rank}`, so unpinned DP>1 yields None
/// (no mint: decode recomputes locally).
fn effective_kv_engine_id(
    base: Option<&str>,
    dp_size: Option<usize>,
    dp_rank: Option<usize>,
) -> Option<String> {
    let base = base.filter(|s| !s.is_empty())?;
    if dp_size.unwrap_or(1) > 1 {
        dp_rank.map(|rank| format!("{base}_dp{rank}"))
    } else {
        Some(base.to_string())
    }
}

pub(crate) fn connector_mode_for_worker(worker: &dyn Worker) -> KvConnectorMode {
    let meta = worker.metadata();
    let engine_id = worker_kv_engine_id(worker).unwrap_or_else(|dp_label| {
        warn!(
            worker = %worker.redacted_url(),
            dp_size = ?dp_label,
            "invalid dp_size label; treating DP topology as unknown and \
             skipping KV engine-id minting"
        );
        None
    });
    kv_connector_mode(
        meta.spec.kv_connector.as_deref(),
        &meta.spec.bootstrap_host,
        meta.bootstrap_port(),
        engine_id.as_deref(),
    )
}

/// A `dp_size` label that is not a positive integer, with no discovered size, means the topology
/// is unknown, so nothing is minted and the label is returned for the caller to report.
fn worker_kv_engine_id(worker: &dyn Worker) -> Result<Option<String>, Option<&String>> {
    let dp_label = worker.metadata().spec.labels.get("dp_size");
    let label_dp = dp_label.and_then(|s| s.parse::<usize>().ok().filter(|v| *v > 0));
    if worker.dp_size().is_none() && dp_label.is_some() && label_dp.is_none() {
        return Err(dp_label);
    }
    let dp_size = worker.dp_size().or(label_dp);
    Ok(effective_kv_engine_id(
        worker.kv_engine_id().as_deref(),
        dp_size,
        worker.dp_rank(),
    ))
}

pub(crate) fn mints_kv_engine_id(worker: &dyn Worker) -> bool {
    matches!(worker_kv_engine_id(worker), Ok(Some(_)))
}

pub(crate) fn prefill_params_with_transfer_id(transfer_id: &str) -> String {
    serde_json::json!({
        "do_remote_decode": true,
        "do_remote_prefill": false,
        "transfer_id": transfer_id,
    })
    .to_string()
}

fn url_host(host: &str) -> Cow<'_, str> {
    if host.contains(':') && !host.starts_with('[') {
        Cow::Owned(format!("[{host}]"))
    } else {
        Cow::Borrowed(host)
    }
}

pub(crate) fn mooncake_decode_params(
    transfer_id: &str,
    engine_id: &str,
    host: &str,
    port: u32,
) -> String {
    serde_json::json!({
        "do_remote_decode": false,
        "do_remote_prefill": true,
        "transfer_id": transfer_id,
        "remote_engine_id": engine_id,
        "remote_bootstrap_addr": format!("http://{}:{port}", url_host(host)),
    })
    .to_string()
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/kv_transfer/tests.rs"]
mod tests;
