use std::{collections::HashMap, time::Duration};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::warn;

use super::{
    host::POOL_TLS_SUPERSEDED,
    model_list::ModelsResponse,
    reach::{connect_grpc_for_probe, grpc_probe, http_base_url},
    runtimes::{http_runtime, MetadataRead},
};
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard, engine::EngineConnector,
        http_client::STALE_POOL_TLS_POLICY,
    },
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
        metadata::{check_worker_key_with_tls, http_route_url},
        running_window::DP_SIZE_LOCAL_LABEL,
        sampling_defaults::{SamplingDefaults, DEFAULT_SAMPLING_PARAMS_LABEL},
    },
    labels::flat_labels,
    settings::DEFAULT_HEALTH_CHECK_TIMEOUT_SECS,
    worker::EngineDial,
};

const METADATA_TIMEOUT: Duration = Duration::from_secs(10);
// Bounded below the 10 s `discover_metadata` step budget so a stalled optional probe falls into
// the warning path without discarding already-fetched model and server labels.
const REALTIME_CAPABILITIES_TIMEOUT: Duration =
    Duration::from_secs(DEFAULT_HEALTH_CHECK_TIMEOUT_SECS);

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(super) struct ServerInfo {
    #[serde(alias = "model")]
    pub model_id: Option<String>,
    pub model_path: Option<String>,
    pub served_model_name: Option<String>,
    pub tp_size: Option<usize>,
    pub dp_size: Option<usize>,
    pub attn_dp_size: Option<usize>,
    pub pp_size: Option<usize>,
    pub load_balance_method: Option<String>,
    pub disaggregation_mode: Option<String>,
    pub disaggregation_transfer_backend: Option<String>,
    pub disaggregation_bootstrap_port: Option<u16>,
    pub kv_cache_dtype: Option<String>,
    pub page_size: Option<usize>,
    pub block_size: Option<usize>,
    pub attention_backend: Option<String>,
    pub dsv4_attn_backend: Option<String>,
    pub dtype: Option<String>,
    pub model_dtype: Option<String>,
    pub pairing_protocol: Option<String>,
    pub version: Option<String>,
    pub is_embedding: Option<bool>,
    pub context_length: Option<usize>,
    pub max_total_tokens: Option<usize>,
    /// The gRPC label read carries it too, so the label is the same on either transport.
    pub max_running_requests: Option<usize>,
    /// A host that registers one worker per attention-DP rank gives each its share of
    /// `max_running_requests`.
    pub enable_dp_attention: Option<bool>,
    pub weight_version: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ModelInfo {
    pub model_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub is_generation: Option<bool>,
    pub has_image_understanding: Option<bool>,
    pub has_audio_understanding: Option<bool>,
    pub model_type: Option<String>,
    pub architectures: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct VersionResponse {
    version: String,
}

/// Registration tolerates `NotOffered` and `Failed`; a strict refresh tolerates only `NotOffered`.
#[derive(Debug)]
enum MetadataError {
    NotOffered,
    Failed(String),
    PolicySuperseded(String),
}

impl std::fmt::Display for MetadataError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotOffered => f.write_str("not offered (404)"),
            Self::Failed(reason) | Self::PolicySuperseded(reason) => f.write_str(reason),
        }
    }
}

fn check_metadata_policy(policy_guard: Option<&PoolTlsPolicyGuard>) -> Result<(), String> {
    if policy_guard.is_some_and(|guard| !guard.is_current()) {
        return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
    }
    Ok(())
}

async fn get_json_with_fallback_classified<T: serde::de::DeserializeOwned>(
    client: &Client,
    base_url: &str,
    endpoint: &str,
    api_key: Option<&str>,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<T, MetadataError> {
    match http_get_json_classified(
        client,
        &http_route_url(base_url, endpoint),
        api_key,
        policy_guard,
    )
    .await
    {
        Err(MetadataError::NotOffered) => {
            warn!("'/{endpoint}' returned 404, falling back to deprecated '/get_{endpoint}'");
            http_get_json_classified(
                client,
                &http_route_url(base_url, &format!("get_{endpoint}")),
                api_key,
                policy_guard,
            )
            .await
        }
        read => read,
    }
}

async fn http_get_json_classified<T: serde::de::DeserializeOwned>(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<T, MetadataError> {
    check_metadata_policy(policy_guard).map_err(MetadataError::PolicySuperseded)?;
    let shown = Endpoint::redacted_str(url);
    let mut req = client.get(url).timeout(METADATA_TIMEOUT);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.map_err(|e| {
        MetadataError::Failed(format!("Failed to connect to {shown}: {}", e.without_url()))
    })?;
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(MetadataError::NotOffered);
    }
    if !resp.status().is_success() {
        return Err(MetadataError::Failed(format!(
            "status {} from {shown}",
            resp.status()
        )));
    }
    resp.json::<T>()
        .await
        .map_err(|e| MetadataError::Failed(format!("Failed to parse {shown}: {}", e.without_url())))
}

/// A refresh reads strictly, because a gap would read as labels the engine dropped; an endpoint the
/// engine does not offer is tolerated in both modes, except a gRPC engine's model info.
pub async fn discover_engine_labels(
    client: &Client,
    connector: &dyn EngineConnector,
    url: &str,
    connection_mode: ConnectionMode,
    runtime_type: &str,
    api_key: Option<&str>,
    strict: bool,
) -> Result<(HashMap<String, String>, Option<String>), String> {
    discover_engine_labels_guarded(
        client,
        connector,
        url,
        connection_mode,
        runtime_type,
        api_key,
        strict,
        None,
    )
    .await
}

/// [`discover_engine_labels`] with an optional live [`PoolTlsPolicyGuard`] re-checked before every
/// sequential HTTP or gRPC metadata request.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors discover_engine_labels with an optional live PoolTlsPolicyGuard"
)]
pub async fn discover_engine_labels_guarded(
    client: &Client,
    connector: &dyn EngineConnector,
    url: &str,
    connection_mode: ConnectionMode,
    runtime_type: &str,
    api_key: Option<&str>,
    strict: bool,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<(HashMap<String, String>, Option<String>), String> {
    check_worker_key_with_tls(
        url,
        Some(connection_mode),
        api_key.is_some(),
        connector.supports_tls(),
    )?;
    match connection_mode {
        ConnectionMode::Http => {
            let labels = match http_runtime(runtime_type) {
                Some(row) if row.metadata == MetadataRead::ModelListAndPath => {
                    read_model_list_and_path_guarded(
                        client,
                        url,
                        api_key,
                        strict,
                        row.path,
                        policy_guard,
                    )
                    .await?
                }
                _ => read_info_routes_guarded(client, url, api_key, strict, policy_guard).await?,
            };
            Ok((labels, None))
        }
        ConnectionMode::Grpc => {
            let dial = EngineDial::for_key(api_key).with_policy_guard(policy_guard.cloned());
            fetch_grpc_metadata_guarded(connector, url, runtime_type, strict, &dial)
                .await
                .map(|(labels, runtime)| (labels, Some(runtime)))
        }
        ConnectionMode::Zmq => Err(
            "a ZMQ engine reports its metadata at the handshake, not at an endpoint".to_string(),
        ),
    }
}

#[cfg(test)]
async fn read_info_routes(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
    strict: bool,
) -> Result<HashMap<String, String>, String> {
    read_info_routes_guarded(client, url, api_key, strict, None).await
}

async fn read_info_routes_guarded(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
    strict: bool,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<HashMap<String, String>, String> {
    let base = http_base_url(url);
    let mut labels = HashMap::new();

    match get_json_with_fallback_classified::<ServerInfo>(
        client,
        &base,
        "server_info",
        api_key,
        policy_guard,
    )
    .await
    {
        Ok(info) => labels.extend(flat_labels(&info)),
        Err(MetadataError::PolicySuperseded(e)) => return Err(e),
        Err(MetadataError::Failed(e)) if strict => return Err(format!("server_info: {e}")),
        // The gap holds the data-parallel size: a registration that reads no size
        // registers one worker, however many ranks the engine runs.
        Err(MetadataError::Failed(e)) => warn!(
            "server_info: {e}; the labels are read without it, the engine's data-parallel \
             size among what it holds"
        ),
        Err(MetadataError::NotOffered) => {}
    }
    match get_json_with_fallback_classified::<ModelInfo>(
        client,
        &base,
        "model_info",
        api_key,
        policy_guard,
    )
    .await
    {
        Ok(info) => labels.extend(flat_labels(&info)),
        Err(MetadataError::PolicySuperseded(e)) => return Err(e),
        Err(MetadataError::Failed(e)) if strict => return Err(format!("model_info: {e}")),
        Err(_) => {}
    }

    match http_get_json_classified::<ModelsResponse>(
        client,
        &http_route_url(&base, "/v1/models"),
        api_key,
        policy_guard,
    )
    .await
    {
        Ok(models) => {
            if let Some(m) = models.data.first() {
                if let Some(id) = m.id.as_ref().filter(|id| !id.is_empty()) {
                    labels
                        .entry("served_model_name".to_string())
                        .or_insert_with(|| id.clone());
                }
                if let Some(root) = m.root.as_ref().filter(|root| !root.is_empty()) {
                    labels
                        .entry("model_path".to_string())
                        .or_insert_with(|| root.clone());
                }
                if let Some(len) = m.max_model_len.filter(|&n| n > 0) {
                    labels
                        .entry("max_model_len".to_string())
                        .or_insert_with(|| len.to_string());
                }
            }
        }
        Err(MetadataError::PolicySuperseded(e)) => return Err(e),
        Err(MetadataError::Failed(e)) if strict => return Err(format!("/v1/models: {e}")),
        Err(_) => {}
    }

    Ok(labels)
}

#[cfg(test)]
async fn read_model_list_and_path(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
    strict: bool,
    path: &str,
) -> Result<HashMap<String, String>, String> {
    read_model_list_and_path_guarded(client, url, api_key, strict, path, None).await
}

async fn read_model_list_and_path_guarded(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
    strict: bool,
    path: &str,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<HashMap<String, String>, String> {
    let base = http_base_url(url);
    let mut labels = HashMap::new();

    match http_get_json_classified::<ModelsResponse>(
        client,
        &http_route_url(&base, "/v1/models"),
        api_key,
        policy_guard,
    )
    .await
    {
        Ok(models) => {
            if let Some(m) = models.data.first() {
                if let Some(ref root) = m.root {
                    labels.insert("model_path".to_string(), root.clone());
                }
                if let Some(ref id) = m.id {
                    labels.insert("served_model_name".to_string(), id.clone());
                }
                if let Some(len) = m.max_model_len.filter(|&n| n > 0) {
                    labels.insert("max_model_len".to_string(), len.to_string());
                }
            }
        }
        Err(MetadataError::PolicySuperseded(e)) => return Err(e),
        Err(MetadataError::Failed(e)) if strict => return Err(format!("/v1/models: {e}")),
        Err(_) => {}
    }

    match http_get_json_classified::<VersionResponse>(
        client,
        &http_route_url(&base, path),
        api_key,
        policy_guard,
    )
    .await
    {
        Ok(v) => {
            if !v.version.is_empty() {
                labels.insert("version".to_string(), v.version);
            }
        }
        Err(MetadataError::PolicySuperseded(e)) => return Err(e),
        Err(MetadataError::Failed(e)) if strict => return Err(format!("{path}: {e}")),
        Err(_) => {}
    }

    Ok(labels)
}

#[cfg(test)]
pub(super) async fn fetch_grpc_metadata(
    connector: &dyn EngineConnector,
    url: &str,
    runtime_type: &str,
    strict: bool,
) -> Result<(HashMap<String, String>, String), String> {
    let dial = EngineDial::default();
    fetch_grpc_metadata_guarded(connector, url, runtime_type, strict, &dial).await
}

/// A strict refresh keeps model labels alone only when server info is `Unimplemented`; any other
/// failure is an error.
pub(super) async fn fetch_grpc_metadata_guarded(
    connector: &dyn EngineConnector,
    url: &str,
    runtime_type: &str,
    strict: bool,
    dial: &EngineDial,
) -> Result<(HashMap<String, String>, String), String> {
    let runtime: RuntimeType = runtime_type
        .parse()
        .map_err(|_| format!("Failed to connect to gRPC: Unknown runtime type: {runtime_type}"))?;
    let connection = connect_grpc_for_probe(connector, url, runtime, dial)
        .await
        .map_err(|e| format!("Failed to connect to gRPC: {e}"))?;

    let model = grpc_probe(dial, connection.model_labels()).await?;
    let mut labels = model.map_err(|e| format!("Failed to fetch gRPC model info: {e}"))?;

    let server = grpc_probe(dial, connection.server_labels()).await?;
    match server {
        Ok(server) => labels.extend(server),
        Err(e) if strict && e.code() != tonic::Code::Unimplemented => {
            return Err(format!("Failed to fetch gRPC server info: {e}"));
        }
        Err(e) => warn!("Failed to fetch gRPC server info: {}", e),
    }

    let reported_dp = (runtime == RuntimeType::Vllm)
        .then(|| {
            labels
                .get("data_parallel_size")
                .or_else(|| labels.get("dp_size"))
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 1)
        })
        .flatten();
    if let Some(reported_dp) = reported_dp {
        let loads = grpc_probe(
            dial,
            tokio::time::timeout(REALTIME_CAPABILITIES_TIMEOUT, connection.get_loads()),
        )
        .await?;
        match loads {
            Ok(Ok(loads)) => {
                let managed = (!loads.dp_rank_count_unverified)
                    .then(|| usize::try_from(loads.dp_rank_count).ok())
                    .flatten()
                    .filter(|&n| n > 0 && n < reported_dp);
                if let Some(managed) = managed {
                    labels.insert(DP_SIZE_LOCAL_LABEL.to_string(), managed.to_string());
                }
            }
            Ok(Err(e)) if e.code() == tonic::Code::Unimplemented => {}
            Ok(Err(e)) if strict => {
                return Err(format!("Failed to fetch gRPC loads: {e}"));
            }
            Ok(Err(e)) => warn!("Failed to fetch gRPC loads: {}", e),
            Err(_) if strict => {
                return Err(format!(
                    "Failed to fetch gRPC loads: timed out after {}s",
                    REALTIME_CAPABILITIES_TIMEOUT.as_secs()
                ));
            }
            Err(_) => warn!(
                "Failed to fetch gRPC loads: timed out after {}s",
                REALTIME_CAPABILITIES_TIMEOUT.as_secs()
            ),
        }
    }

    let realtime = grpc_probe(
        dial,
        tokio::time::timeout(
            REALTIME_CAPABILITIES_TIMEOUT,
            connection.realtime_capabilities(),
        ),
    )
    .await?;
    match realtime {
        Ok(Ok(Some(caps))) => match caps.encode_label() {
            Ok(encoded) => {
                labels.insert(
                    crate::realtime::REALTIME_NATIVE_CAPABILITIES_LABEL.to_string(),
                    encoded,
                );
            }
            Err(error) if strict => {
                return Err(format!("Invalid gRPC realtime capabilities: {error}"));
            }
            Err(error) => warn!(%error, "Ignoring invalid native realtime capabilities"),
        },
        Ok(Ok(None)) => {}
        Ok(Err(e)) if e.code() == tonic::Code::Unimplemented => {}
        Ok(Err(e)) if strict => {
            return Err(format!("Failed to fetch gRPC realtime capabilities: {e}"));
        }
        Ok(Err(e)) => warn!("Failed to fetch gRPC realtime capabilities: {}", e),
        Err(_) if strict => {
            return Err(format!(
                "Failed to fetch gRPC realtime capabilities: timed out after {}s",
                REALTIME_CAPABILITIES_TIMEOUT.as_secs()
            ));
        }
        Err(_) => warn!(
            "Failed to fetch gRPC realtime capabilities: timed out after {}s",
            REALTIME_CAPABILITIES_TIMEOUT.as_secs()
        ),
    }

    normalize_grpc_keys(&mut labels);
    Ok((labels, runtime_type.to_string()))
}

fn normalize_grpc_keys(labels: &mut HashMap<String, String>) {
    for &(from, to) in &[
        ("tensor_parallel_size", "tp_size"),
        // One runtime reports no `tp_size`; `attn_tp_size` is its full TP width for a dense model,
        // narrower only under attention DP or CP.
        ("attn_tp_size", "tp_size"),
        ("pipeline_parallel_size", "pp_size"),
        ("context_parallel_size", "cp_size"),
        ("data_parallel_size", "dp_size"),
        ("block_size", "page_size"),
    ] {
        if let Some(val) = labels.remove(from) {
            labels.entry(to.to_string()).or_insert(val);
        }
    }
    for key in [
        "active_requests",
        "is_paused",
        "last_receive_timestamp",
        "uptime_seconds",
        "server_type",
    ] {
        labels.remove(key);
    }
    normalize_default_sampling_params_label(labels);
}

fn normalize_default_sampling_params_label(labels: &mut HashMap<String, String>) {
    let Some(raw) = labels.get(DEFAULT_SAMPLING_PARAMS_LABEL).cloned() else {
        return;
    };

    match SamplingDefaults::canonical_json_from_str(&raw) {
        Ok(Some(canonical)) => {
            labels.insert(DEFAULT_SAMPLING_PARAMS_LABEL.to_string(), canonical);
        }
        Ok(None) => {
            labels.remove(DEFAULT_SAMPLING_PARAMS_LABEL);
        }
        Err(e) => {
            warn!(
                error = %e,
                "Ignoring invalid default sampling params label"
            );
            labels.remove(DEFAULT_SAMPLING_PARAMS_LABEL);
        }
    }
}

#[cfg(test)]
mod tests;
