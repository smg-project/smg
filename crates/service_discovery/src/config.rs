use std::{collections::HashMap, path::PathBuf};

use serde::{de, Deserialize, Deserializer, Serialize};

/// Why a provider refuses its settings.
#[derive(Debug, thiserror::Error)]
pub enum DiscoveryConfigError {
    #[error("Validation failed: {reason}")]
    ValidationFailed { reason: String },

    #[error("Invalid value for field '{field}': {value} - {reason}")]
    InvalidValue {
        field: String,
        value: String,
        reason: String,
    },
}

pub type DiscoveryConfigResult<T> = Result<T, DiscoveryConfigError>;

/// Presence means discovery is on; there is no `enabled` flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
#[expect(
    clippy::large_enum_variant,
    reason = "one per router, built at startup; boxing the Kubernetes variant would complicate every construction and match to save a few hundred bytes"
)]
pub enum DiscoveryConfig {
    Kubernetes(KubernetesDiscoveryConfig),
    File(FileDiscoveryConfig),
    Slurm(SlurmDiscoveryConfig),
    Consul(ConsulDiscoveryConfig),
}

impl From<KubernetesDiscoveryConfig> for DiscoveryConfig {
    fn from(config: KubernetesDiscoveryConfig) -> Self {
        Self::Kubernetes(config)
    }
}

impl From<FileDiscoveryConfig> for DiscoveryConfig {
    fn from(config: FileDiscoveryConfig) -> Self {
        Self::File(config)
    }
}

impl From<SlurmDiscoveryConfig> for DiscoveryConfig {
    fn from(config: SlurmDiscoveryConfig) -> Self {
        Self::Slurm(config)
    }
}

impl From<ConsulDiscoveryConfig> for DiscoveryConfig {
    fn from(config: ConsulDiscoveryConfig) -> Self {
        Self::Consul(config)
    }
}

/// `enabled: false` becomes `None` so a disabled config read and written back stays disabled; a
/// YAML label value that looks like a number or boolean must be quoted.
pub fn deserialize_discovery<'de, D>(deserializer: D) -> Result<Option<DiscoveryConfig>, D::Error>
where
    D: Deserializer<'de>,
{
    let Some(mut value) = Option::<serde_json::Value>::deserialize(deserializer)? else {
        return Ok(None);
    };
    if let Some(fields) = value.as_object_mut() {
        match fields.remove("enabled") {
            None | Some(serde_json::Value::Bool(true)) => {}
            Some(serde_json::Value::Bool(false)) => return Ok(None),
            Some(other) => {
                return Err(de::Error::custom(format!(
                    "discovery.enabled must be a boolean, got {other}"
                )));
            }
        }
        fields
            .entry("provider")
            .or_insert_with(|| serde_json::Value::from("kubernetes"));
    }
    DiscoveryConfig::deserialize(value)
        .map(Some)
        .map_err(de::Error::custom)
}

/// Kubernetes worker discovery: Pods matching a selector become workers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KubernetesDiscoveryConfig {
    /// None = all namespaces
    pub namespace: Option<String>,
    pub port: u16,
    pub check_interval_secs: u64,
    pub selector: HashMap<String, String>,
    #[serde(default)]
    pub encode_selector: HashMap<String, String>,
    pub prefill_selector: HashMap<String, String>,
    pub decode_selector: HashMap<String, String>,
    pub bootstrap_port_annotation: String,
    /// Comma-separated; absent on a pod = single worker at `port`.
    #[serde(default = "default_worker_ports_annotation")]
    pub worker_ports_annotation: String,
    #[serde(default = "default_kv_connector_annotation")]
    pub kv_connector_annotation: String,
    #[serde(default = "default_kv_engine_id_annotation")]
    pub kv_engine_id_annotation: String,
    /// Pod label holding the worker's pairing protocol: a prefill and a decode pair only when
    /// equal. The value is trimmed; an absent or empty label states none.
    #[serde(default = "default_pairing_protocol_label")]
    pub pairing_protocol_label: String,
    #[serde(default)]
    pub router_selector: HashMap<String, String>,
    #[serde(default = "default_router_mesh_port_annotation")]
    pub router_mesh_port_annotation: String,
    /// Source for per-worker model_id override: `namespace`, `label:<key>`, or `annotation:<key>`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id_source: Option<String>,
}

fn default_router_mesh_port_annotation() -> String {
    "sglang.ai/mesh-port".to_string()
}

fn default_worker_ports_annotation() -> String {
    "smg.ai/worker-ports".to_string()
}

fn default_kv_connector_annotation() -> String {
    "smg.ai/kv-connector".to_string()
}

fn default_kv_engine_id_annotation() -> String {
    "smg.ai/kv-engine-id".to_string()
}

fn default_pairing_protocol_label() -> String {
    "smg.ai/pairing-protocol".to_string()
}

impl Default for KubernetesDiscoveryConfig {
    fn default() -> Self {
        Self {
            namespace: None,
            port: 8000,
            check_interval_secs: 120,
            selector: HashMap::new(),
            encode_selector: HashMap::new(),
            prefill_selector: HashMap::new(),
            decode_selector: HashMap::new(),
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            worker_ports_annotation: default_worker_ports_annotation(),
            kv_connector_annotation: default_kv_connector_annotation(),
            kv_engine_id_annotation: default_kv_engine_id_annotation(),
            pairing_protocol_label: default_pairing_protocol_label(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: default_router_mesh_port_annotation(),
            model_id_source: None,
        }
    }
}

/// Default periodic-pass interval in seconds, for every provider: Slurm polls on it; the others
/// apply changes as they happen and retry on it. [`KubernetesDiscoveryConfig`]'s `Default` is 120.
pub const DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS: u64 = 30;

fn default_discovery_check_interval_secs() -> u64 {
    DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS
}

/// File worker discovery: the workers listed in a JSON manifest on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileDiscoveryConfig {
    pub path: PathBuf,
    #[serde(default = "default_discovery_check_interval_secs")]
    pub check_interval_secs: u64,
}

/// Slurm worker discovery: one worker on every node of each running job whose name maps to a type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlurmDiscoveryConfig {
    #[serde(default)]
    pub job_names: Vec<String>,
    #[serde(default)]
    pub encode_job_names: Vec<String>,
    #[serde(default)]
    pub prefill_job_names: Vec<String>,
    #[serde(default)]
    pub decode_job_names: Vec<String>,
    pub port: u16,
    #[serde(default)]
    pub bootstrap_port: Option<u16>,
    /// The user whose jobs are discovered; by default, the user `squeue` runs as.
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub account: Option<String>,
    #[serde(default)]
    pub partition: Option<String>,
    #[serde(default = "default_discovery_check_interval_secs")]
    pub check_interval_secs: u64,
}

/// Consul worker discovery: the instances of one Consul service whose health checks all pass, each
/// configured by its `smg_*` service metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsulDiscoveryConfig {
    pub service: String,
    #[serde(default)]
    pub address: Option<String>,
    #[serde(default)]
    pub datacenter: Option<String>,
    #[serde(default = "default_discovery_check_interval_secs")]
    pub check_interval_secs: u64,
}
