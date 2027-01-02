use std::collections::HashMap;

use once_cell::sync::OnceCell;
use pyo3::prelude::*;

// Prefixed symbols leave CPython's allocators untouched; disable_initial_exec_tls is required for a
// dlopen'd cdylib.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

// The extension is a final artifact, so it exports the gateway's jemalloc options
// (`SERVER_MALLOC_CONF`) as jemalloc's application-provided `malloc_conf`, as the `smg` executable
// does.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[expect(
    unsafe_code,
    reason = "jemalloc reads its options from this exported symbol; a NUL-terminated byte string nothing in Rust dereferences"
)]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: &[u8; 100] = observability::metrics::SERVER_MALLOC_CONF;
use openai_protocol::worker::{ConnectionMode, RuntimeType};
use smg::*;
use smg_auth as auth;

mod servicer;
use servicer::{
    init_servicer_tracing, PySglangGrpcServer, PyTokenSpeedGrpcServer, PyTrtllmGrpcServer,
    PyVllmGrpcServer,
};

mod tokenizer;
use tokenizer::PyTokenizer;

#[pyclass(eq, from_py_object)]
#[derive(Clone, PartialEq, Debug)]
pub enum PolicyType {
    Random,
    RoundRobin,
    Passthrough,
    CacheAware,
    PowerOfTwo,
    LeastLoad,
    Bucket,
    Manual,
    ConsistentHashing,
    PrefixHash,
}

#[pyclass(eq, from_py_object)]
#[derive(Clone, PartialEq, Debug)]
pub enum BackendType {
    Sglang,
    Openai,
    Anthropic,
    /// vLLM engine. Routing behaves like the default; over ZMQ this pins the
    /// startup workers' wire protocol to vLLM EngineCore.
    Vllm,
    /// TokenSpeed engine. Routing behaves like the default; over ZMQ this pins
    /// the startup workers' wire protocol to TokenSpeed.
    Tokenspeed,
    /// TensorRT-LLM engine, as the CLI's `--backend trtllm`: routing behaves
    /// like the default and no wire is pinned (its servicer speaks gRPC).
    Trtllm,
    /// The Gemini provider route (`RoutingMode::Gemini`), as the CLI's
    /// `--backend gemini`.
    Gemini,
}

impl BackendType {
    /// The routing mode of a provider backend, with the URLs it is given: a
    /// provider backend is a mode of its own and wins over the disaggregation
    /// flags, as the CLI's `--backend` does. `None` for an engine backend,
    /// whose mode those flags select.
    fn provider_mode(&self, worker_urls: &[String]) -> Option<config::RoutingMode> {
        use config::RoutingMode;

        let mode = match self {
            Self::Openai => RoutingMode::OpenAI {
                worker_urls: worker_urls.to_vec(),
            },
            Self::Anthropic => RoutingMode::Anthropic {
                worker_urls: worker_urls.to_vec(),
            },
            Self::Gemini => RoutingMode::Gemini {
                worker_urls: worker_urls.to_vec(),
            },
            Self::Sglang | Self::Vllm | Self::Tokenspeed | Self::Trtllm => return None,
        };
        Some(mode)
    }

    /// The wire a startup worker over ZMQ speaks when this backend names its
    /// engine. The shared EngineCore handshake carries no engine identity, so
    /// the wire cannot be probed; a provider or TensorRT-LLM pins none, and
    /// without a backend the detection step decides, as it does for the CLI
    /// without `--backend`.
    fn startup_worker_runtime(&self) -> Option<RuntimeType> {
        match self {
            Self::Vllm => Some(RuntimeType::Vllm),
            Self::Tokenspeed => Some(RuntimeType::TokenSpeed),
            Self::Sglang => Some(RuntimeType::Sglang),
            Self::Openai | Self::Anthropic | Self::Trtllm | Self::Gemini => None,
        }
    }
}

#[pyclass(eq, from_py_object)]
#[derive(Clone, PartialEq, Debug)]
pub enum HistoryBackendType {
    Memory,
    None,
    Oracle,
    Postgres,
    Redis,
}

#[pyclass(eq, from_py_object)]
#[derive(Clone, PartialEq, Debug, Default)]
pub enum PyRole {
    Admin,
    #[default]
    User,
}

impl PyRole {
    pub fn to_auth_role(&self) -> auth::Role {
        match self {
            PyRole::Admin => auth::Role::Admin,
            PyRole::User => auth::Role::User,
        }
    }

    /// The role as the gateway's parser read it from a key file's entry.
    fn from_auth_role(role: auth::Role) -> Self {
        match role {
            auth::Role::Admin => PyRole::Admin,
            auth::Role::User => PyRole::User,
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub struct PyApiKeyEntry {
    #[pyo3(get, set)]
    pub id: String,
    #[pyo3(get, set)]
    pub name: String,
    #[pyo3(get, set)]
    pub key: String,
    #[pyo3(get, set)]
    pub role: PyRole,
}

#[pymethods]
impl PyApiKeyEntry {
    #[new]
    #[pyo3(signature = (id, name, key, role = PyRole::User))]
    fn new(id: String, name: String, key: String, role: PyRole) -> Self {
        PyApiKeyEntry {
            id,
            name,
            key,
            role,
        }
    }
}

impl PyApiKeyEntry {
    pub fn to_auth_api_key_entry(&self) -> auth::ApiKeyEntry {
        auth::ApiKeyEntry::new(&self.id, &self.name, &self.key, self.role.to_auth_role())
    }
}

/// The keys of a start once the key files are read (`Router::read_key_files`):
/// each one the value given, or its file's.
#[derive(Debug)]
struct KeysRead {
    api_key: Option<String>,
    tenant_api_keys: Vec<(String, String)>,
    control_plane_auth: Option<PyControlPlaneAuthConfig>,
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub struct PyJwtConfig {
    #[pyo3(get, set)]
    pub issuer: String,
    #[pyo3(get, set)]
    pub audience: String,
    #[pyo3(get, set)]
    pub jwks_uri: Option<String>,
    #[pyo3(get, set)]
    pub role_mapping: HashMap<String, String>,
    /// The claim that carries the role (the CLI's `--jwt-role-claim`, default
    /// `roles`); appended last so positional callers keep their binding.
    #[pyo3(get, set)]
    pub role_claim: String,
}

#[pymethods]
impl PyJwtConfig {
    #[new]
    #[pyo3(signature = (
        issuer,
        audience,
        jwks_uri = None,
        role_mapping = HashMap::new(),
        role_claim = String::from("roles"),
    ))]
    fn new(
        issuer: String,
        audience: String,
        jwks_uri: Option<String>,
        role_mapping: HashMap<String, String>,
        role_claim: String,
    ) -> Self {
        PyJwtConfig {
            issuer,
            audience,
            jwks_uri,
            role_mapping,
            role_claim,
        }
    }
}

impl PyJwtConfig {
    pub fn to_auth_jwt_config(&self) -> config::ConfigResult<auth::JwtConfig> {
        let mut config = auth::JwtConfig::new(&self.issuer, &self.audience);
        config.role_claim.clone_from(&self.role_claim);

        if let Some(ref uri) = self.jwks_uri {
            config = config.with_jwks_uri(uri);
        }

        // A gateway role that is neither admin nor user, or an empty IdP role, is refused as the
        // CLI refuses it, not mapped to user in silence.
        for (idp_role, gateway_role) in &self.role_mapping {
            if idp_role.is_empty() {
                return Err(config::ConfigError::invalid_value(
                    "role_mapping",
                    format!("={gateway_role}"),
                    "the IdP role must not be empty",
                ));
            }
            let role: auth::Role = gateway_role.parse().map_err(|_: String| {
                config::ConfigError::invalid_value(
                    "role_mapping",
                    format!("{idp_role}={gateway_role}"),
                    "the gateway role must be 'admin' or 'user'",
                )
            })?;
            config = config.with_role_mapping(idp_role, role);
        }

        Ok(config)
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PyControlPlaneAuthConfig {
    #[pyo3(get, set)]
    pub jwt: Option<PyJwtConfig>,
    #[pyo3(get, set)]
    pub api_keys: Vec<PyApiKeyEntry>,
    #[pyo3(get, set)]
    pub audit_enabled: bool,
}

#[pymethods]
impl PyControlPlaneAuthConfig {
    #[new]
    #[pyo3(signature = (
        jwt = None,
        api_keys = vec![],
        audit_enabled = true,
    ))]
    fn new(jwt: Option<PyJwtConfig>, api_keys: Vec<PyApiKeyEntry>, audit_enabled: bool) -> Self {
        PyControlPlaneAuthConfig {
            jwt,
            api_keys,
            audit_enabled,
        }
    }
}

impl PyControlPlaneAuthConfig {
    pub fn to_auth_control_plane_config(
        &self,
    ) -> config::ConfigResult<auth::ControlPlaneAuthConfig> {
        Ok(auth::ControlPlaneAuthConfig {
            jwt: self
                .jwt
                .as_ref()
                .map(|j| j.to_auth_jwt_config())
                .transpose()?,
            api_keys: self
                .api_keys
                .iter()
                .map(|k| k.to_auth_api_key_entry())
                .collect(),
            audit_enabled: self.audit_enabled,
        })
    }
}

#[pyclass(from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyOracleConfig {
    #[pyo3(get, set)]
    pub wallet_path: Option<String>,
    #[pyo3(get, set)]
    pub connect_descriptor: Option<String>,
    #[pyo3(get, set)]
    pub external_auth: bool,
    #[pyo3(get, set)]
    pub username: Option<String>,
    #[pyo3(get, set)]
    pub password: Option<String>,
    #[pyo3(get, set)]
    pub pool_min: usize,
    #[pyo3(get, set)]
    pub pool_max: usize,
    #[pyo3(get, set)]
    pub pool_timeout_secs: u64,
    /// Bound in seconds on each call to the store (default 5).
    #[pyo3(get, set)]
    pub op_timeout_secs: u64,
}

impl std::fmt::Debug for PyOracleConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyOracleConfig")
            .field("wallet_path", &self.wallet_path)
            .field("connect_descriptor", &"<redacted>")
            .field("external_auth", &self.external_auth)
            .field("username", &self.username)
            .field("password", &"<redacted>")
            .field("pool_min", &self.pool_min)
            .field("pool_max", &self.pool_max)
            .field("pool_timeout_secs", &self.pool_timeout_secs)
            .field("op_timeout_secs", &self.op_timeout_secs)
            .finish()
    }
}

#[pymethods]
impl PyOracleConfig {
    #[expect(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        password = None,
        username = None,
        connect_descriptor = None,
        wallet_path = None,
        external_auth = false,
        pool_min = 1,
        pool_max = 16,
        pool_timeout_secs = 30,
        op_timeout_secs = 5,
    ))]
    fn new(
        password: Option<String>,
        username: Option<String>,
        connect_descriptor: Option<String>,
        wallet_path: Option<String>,
        external_auth: bool,
        pool_min: usize,
        pool_max: usize,
        pool_timeout_secs: u64,
        op_timeout_secs: u64,
    ) -> PyResult<Self> {
        if pool_min == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pool_min must be at least 1",
            ));
        }
        if pool_max < pool_min {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pool_max must be >= pool_min",
            ));
        }

        Ok(PyOracleConfig {
            wallet_path,
            connect_descriptor,
            external_auth,
            username,
            password,
            pool_min,
            pool_max,
            pool_timeout_secs,
            op_timeout_secs,
        })
    }
}

impl PyOracleConfig {
    pub fn to_config_oracle(&self) -> config::OracleConfig {
        config::OracleConfig {
            wallet_path: self.wallet_path.clone(),
            connect_descriptor: self.connect_descriptor.clone().unwrap_or_default(),
            external_auth: self.external_auth,
            username: self.username.clone().unwrap_or_default(),
            password: self.password.clone().unwrap_or_default(),
            pool_min: self.pool_min,
            pool_max: self.pool_max,
            pool_timeout_secs: self.pool_timeout_secs,
            op_timeout_secs: self.op_timeout_secs,
            schema: None,
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyRedisConfig {
    #[pyo3(get, set)]
    pub url: String,
    #[pyo3(get, set)]
    pub pool_max: usize,
    #[pyo3(get, set)]
    pub retention_days: Option<u64>,
    /// Bound in seconds on each call to the store (default 5).
    #[pyo3(get, set)]
    pub op_timeout_secs: u64,
}

#[pymethods]
impl PyRedisConfig {
    #[new]
    #[pyo3(signature = (url, pool_max = 16, retention_days = Some(30), op_timeout_secs = 5))]
    #[expect(
        clippy::unnecessary_wraps,
        reason = "PyO3 #[new] method signature requires PyResult"
    )]
    fn new(
        url: String,
        pool_max: usize,
        retention_days: Option<u64>,
        op_timeout_secs: u64,
    ) -> PyResult<Self> {
        Ok(PyRedisConfig {
            url,
            pool_max,
            retention_days,
            op_timeout_secs,
        })
    }
}

impl PyRedisConfig {
    pub fn to_config_redis(&self) -> config::RedisConfig {
        config::RedisConfig {
            url: self.url.clone(),
            pool_max: self.pool_max,
            op_timeout_secs: self.op_timeout_secs,
            retention_days: self.retention_days,
            schema: None,
        }
    }
}

#[pyclass(from_py_object)]
#[derive(Debug, Clone, PartialEq)]
pub struct PyPostgresConfig {
    #[pyo3(get, set)]
    pub db_url: Option<String>,

    #[pyo3(get, set)]
    pub pool_max: usize,

    /// Bound in seconds on each call to the store (default 5).
    #[pyo3(get, set)]
    pub op_timeout_secs: u64,
}

#[pymethods]
impl PyPostgresConfig {
    #[new]
    #[pyo3(signature = (db_url = None, pool_max = 16, op_timeout_secs = 5))]
    #[expect(
        clippy::unnecessary_wraps,
        reason = "PyO3 #[new] method signature requires PyResult"
    )]
    fn new(db_url: Option<String>, pool_max: usize, op_timeout_secs: u64) -> PyResult<Self> {
        Ok(PyPostgresConfig {
            db_url,
            pool_max,
            op_timeout_secs,
        })
    }
}

impl PyPostgresConfig {
    pub fn to_config_postgres(&self) -> config::PostgresConfig {
        config::PostgresConfig {
            db_url: self.db_url.clone().unwrap_or_default(),
            pool_max: self.pool_max,
            op_timeout_secs: self.op_timeout_secs,
            schema: None,
        }
    }
}

fn read_answer_wait_ms(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    use pyo3::exceptions::PyValueError;

    value.extract().map_err(|_| {
        PyValueError::new_err("grand_central_answer_wait_ms must be an integer from 1 to 50")
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct OverloadArg<T>(Option<Option<T>>);

impl<'a, 'py, T: FromPyObject<'a, 'py>> FromPyObject<'a, 'py> for OverloadArg<T> {
    type Error = PyErr;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.is(pyo3::types::PyEllipsis::get(obj.py())) {
            return Ok(Self(None));
        }
        Ok(Self(Some(obj.extract().map_err(Into::into)?)))
    }
}

#[pyclass(from_py_object)]
#[derive(Debug, Clone, PartialEq)]
struct Router {
    worker_urls: Vec<String>,
    policy: Option<PolicyType>,
    host: String,
    port: u16,
    // Keep keywords alphabetical here, in the PyO3 signature, the parameters and the literal.
    /// The optional fields of the access-log record.
    access_log_fields: Vec<String>,
    admin_host: Option<String>,
    admin_max_connections: usize,
    admin_port: Option<u16>,
    api_key: Option<String>,
    api_key_file: Option<String>,
    assignment_mode: Option<String>,
    backend: Option<BackendType>,
    balance_abs_threshold: usize,
    balance_prefix_margin_tokens: u32,
    balance_rel_threshold: f32,
    balance_token_usage_threshold: f32,
    balance_uncached_credit: bool,
    block_size: usize,
    bootstrap_port_annotation: String,
    bucket_adjust_interval_secs: usize,
    ca_cert_paths: Vec<String>,
    cache_boundaries: Vec<usize>,
    cache_index: String,
    cache_threshold: f32,
    cache_ttl_secs: Option<u64>,
    cb_failure_threshold: u32,
    cb_success_threshold: u32,
    cb_timeout_duration_secs: u64,
    cb_window_duration_secs: u64,
    chat_template: Option<String>,
    check_policy_spec: bool,
    client_cert_path: Option<String>,
    client_key_path: Option<String>,
    control_plane_api_keys_file: Option<String>,
    control_plane_auth: Option<PyControlPlaneAuthConfig>,
    cors_allowed_origins: Vec<String>,
    debug_headers: bool,
    decode_dp_aware: bool,
    decode_engine_count: Option<usize>,
    decode_expected_workers: Option<usize>,
    decode_min_ready_percent: Option<u8>,
    decode_min_ready_workers: Option<usize>,
    decode_policy: Option<PolicyType>,
    decode_selector: HashMap<String, String>,
    decode_urls: Option<Vec<String>>,
    decode_zmq_engine_count: Option<usize>,
    disable_circuit_breaker: bool,
    disable_health_check: bool,
    disable_load_monitoring: bool,
    disable_pd_admission: bool,
    disable_retries: bool,
    disable_tokenizer_autoload: bool,
    /// The `discovery` mapping, read by the same rules as
    /// `RouterConfig.discovery`.
    discovery: Option<config::DiscoveryConfig>,
    /// The interval of `service_discovery=True` Kubernetes discovery
    /// (`None`: the default every provider has, 30s).
    discovery_check_interval_secs: Option<u64>,
    dp_aware: bool,
    dp_minimum_tokens_scheduler: bool,
    drain_settle_secs: u64,
    enable_igw: bool,
    enable_mesh: bool,
    enable_responses_websocket: bool,
    enable_rl: bool,
    enable_trace: bool,
    enable_wasm: bool,
    encode_dp_aware: bool,
    encode_engine_count: Option<usize>,
    encode_policy: Option<PolicyType>,
    encode_selector: HashMap<String, String>,
    encode_urls: Option<Vec<(String, Option<u16>)>>,
    engine_count: Option<usize>,
    engine_metrics: bool,
    epd_disaggregation: bool,
    eviction_interval_secs: u64,
    grand_central: String,
    grand_central_address: Option<String>,
    grand_central_answer_wait_ms: i64,
    grand_central_ca_cert_path: Option<String>,
    grand_central_client_cert_path: Option<String>,
    grand_central_client_key_path: Option<String>,
    grouped_dp_sticky: String,
    grpc_request_timeout_secs: u64,
    header_read_timeout_secs: u64,
    health_check_endpoint: String,
    health_check_interval_secs: u64,
    health_check_port: Option<u16>,
    health_check_timeout_secs: u64,
    health_failure_threshold: u32,
    health_success_threshold: u32,
    history_backend: HistoryBackendType,
    history_memory_max_items: usize,
    history_memory_max_responses: usize,
    history_memory_retention_secs: u64,
    http2_connection_window_bytes: Option<u32>,
    idle_connection_timeout_secs: u64,
    jemalloc_prof_dir: Option<String>,
    job_queue_capacity: usize,
    job_queue_concurrency: usize,
    kv_connector_annotation: String,
    kv_engine_id_annotation: String,
    least_load_default_throughput: f64,
    least_load_kv_pressure_weight: f64,
    least_load_mean_prefill_tokens: u32,
    load_monitor_interval: u64,
    load_monitor_interval_ms: Option<u64>,
    log_dir: Option<String>,
    log_json: bool,
    log_level: Option<String>,
    log_mm_timing: bool,
    max_background_responses: usize,
    max_buffered_request_bytes: u64,
    max_concurrent_requests: i32,
    max_connections: usize,
    max_idle_secs: u64,
    max_payload_size: usize,
    max_tree_size: usize,
    mcp_config_path: Option<String>,
    mesh_advertise_host: Option<String>,
    mesh_host: String,
    mesh_peer_urls: Vec<String>,
    mesh_port: u16,
    mesh_server_name: Option<String>,
    /// The mesh CA, this node's certificate and key (PEM
    /// paths); all three or none.
    mesh_tls_ca_cert: Option<String>,
    mesh_tls_cert: Option<String>,
    mesh_tls_key: Option<String>,
    mm_allow_private_media_hosts: bool,
    mm_allowed_media_domains: Option<Vec<String>>,
    mm_fetch_initial_backoff_ms: Option<u64>,
    mm_fetch_max_backoff_ms: Option<u64>,
    mm_fetch_max_retries: Option<u32>,
    mm_fetch_timeout_ms: Option<u64>,
    mm_per_request_image_limit: Option<usize>,
    mm_pixel_cache_mb: Option<usize>,
    mm_pixel_rdma: bool,
    mm_processing: Option<String>,
    mm_turbojpeg: Option<String>,
    mm_video_fetch_timeout_ms: Option<u64>,
    model_aliases: HashMap<String, String>,
    model_id_from: Option<String>,
    model_path: Option<String>,
    multimodal_max_inflight_bytes: Option<usize>,
    multimodal_shm_min_bytes: Option<usize>,
    multimodal_tensor_transport: Option<String>,
    oracle_config: Option<PyOracleConfig>,
    otlp_traces_endpoint: String,
    overlap_decay: f32,
    overload_token_usage_threshold: f32,
    pairing_protocol_label: String,
    pd_admission_wait_secs: u64,
    pd_disaggregation: bool,
    pd_pairing_mode: String,
    policy_spec: Option<String>,
    postgres_config: Option<PyPostgresConfig>,
    power_of_two_load_metric: String,
    prefill_dp_aware: bool,
    prefill_engine_count: Option<usize>,
    prefill_expected_workers: Option<usize>,
    prefill_max_inflight_requests_per_worker: i32,
    prefill_min_ready_percent: Option<u8>,
    prefill_min_ready_workers: Option<usize>,
    prefill_policy: Option<PolicyType>,
    prefill_queue_size: Option<usize>,
    prefill_queue_timeout_secs: Option<u64>,
    prefill_selector: HashMap<String, String>,
    prefill_urls: Option<Vec<(String, Option<u16>)>>,
    prefix_hash_balance_abs_threshold: usize,
    prefix_hash_load_factor: f64,
    prefix_token_count: usize,
    print_policy_spec: bool,
    priority_scheduler_config: Option<String>,
    priority_scheduler_default_max_class: String,
    priority_scheduler_enabled: bool,
    priority_scheduler_tenant_metric_top_n: u32,
    prometheus_duration_buckets: Option<Vec<f64>>,
    prometheus_host: Option<String>,
    prometheus_port: Option<u16>,
    queue_size: Option<usize>,
    queue_timeout_secs: u64,
    rate_limit_tokens_per_second: Option<i32>,
    rdma_listen_ip: Option<String>,
    rdma_slot_ttl_s: Option<u64>,
    reasoning_parser: Option<String>,
    redis_config: Option<PyRedisConfig>,
    remove_unhealthy_workers: Option<bool>,
    request_id_headers: Option<Vec<String>>,
    request_timeout_secs: u64,
    retry_backoff_multiplier: f32,
    retry_initial_backoff_ms: u64,
    retry_jitter_factor: f32,
    retry_max_backoff_ms: u64,
    retry_max_retries: u32,
    rl_control_timeout_secs: u64,
    rl_fanout_concurrency: usize,
    router_selector: HashMap<String, String>,
    routing_key_headers: Vec<String>,
    routing_key_override: bool,
    runtime_worker_threads: Option<usize>,
    schema_config: Option<String>,
    secrets_auto_reload: bool,
    selection_accounting_ttl_ms: u64,
    selection_policy: String,
    selection_temperature: f32,
    selector: HashMap<String, String>,
    server_cert_path: Option<String>,
    server_key_path: Option<String>,
    service_discovery: bool,
    service_discovery_namespace: Option<String>,
    service_discovery_port: u16,
    shutdown_grace_period_secs: u64,
    shutdown_settle_secs: Option<u64>,
    sse_keepalive_secs: u64,
    storage_context_headers: HashMap<String, String>,
    storage_hook_wasm_path: Option<String>,
    stream_body_stall_timeout_secs: u64,
    /// Per-tenant data-plane keys as `(tenant_id, key)` pairs; each resolves
    /// to its own tenant identity (`auth:<tenant_id>`) on top of `api_key`.
    tenant_api_keys: Vec<(String, String)>,
    tenant_api_keys_file: Option<String>,
    tenant_header_name: String,
    tenant_rate_limit_config: Option<String>,
    tenant_rate_limit_enabled: bool,
    tenant_token_metrics_enabled: bool,
    tls_client_auth: Option<String>,
    tls_client_ca_paths: Vec<String>,
    tokenizer_cache_enable_l0: bool,
    tokenizer_cache_enable_l1: bool,
    tokenizer_cache_l0_max_entries: usize,
    tokenizer_cache_l0_max_memory: usize,
    tokenizer_cache_l1_max_memory: usize,
    tokenizer_path: Option<String>,
    tool_call_parser: Option<String>,
    trust_remote_code: bool,
    trust_tenant_header: bool,
    upstream_http2: bool,
    upstream_pool_idle_timeout_secs: u64,
    webrtc_bind_addr: Option<String>,
    webrtc_stun_server: Option<String>,
    worker_overload_protection: Option<bool>,
    worker_overload_shed: bool,
    worker_overload_token_usage: OverloadArg<f64>,
    worker_overload_waiting_requests: OverloadArg<usize>,
    worker_ports_annotation: String,
    worker_stale_secs: u64,
    worker_stall_secs: u64,
    worker_startup_check_interval: u64,
    worker_startup_delay: u64,
    worker_startup_timeout_secs: u64,
    worker_warmup_blocks: usize,
    worker_warmup_divert_every: u64,
    worker_warmup_secs: u64,
    worker_warmup_share: f32,
    worker_warmup_thin_ratio: f32,
    worker_wedge_secs: u64,
    zmq_engine_count: Option<usize>,
    /// Seconds any one stage of a ZMQ engine's startup handshake may stay
    /// silent; it alone covers the engine's init between HELLO and READY.
    zmq_startup_timeout_secs: Option<u64>,
}

/// Read the keyword-only `discovery` mapping by the same rules as
/// `RouterConfig.discovery`. It goes through JSON, so nested mappings and
/// lists convert without a hand-written walker.
fn parse_discovery(mapping: &Bound<'_, PyAny>) -> PyResult<Option<config::DiscoveryConfig>> {
    let invalid = |e: serde_json::Error| {
        pyo3::exceptions::PyValueError::new_err(format!("Invalid discovery mapping: {e}"))
    };
    let json: String = PyModule::import(mapping.py(), "json")?
        .call_method1("dumps", (mapping,))?
        .extract()?;
    let value: serde_json::Value = serde_json::from_str(&json).map_err(invalid)?;
    config::deserialize_discovery(value).map_err(invalid)
}

impl Router {
    fn effective_connection_mode(
        mode: &config::RoutingMode,
        epd_disaggregation: bool,
        backend: Option<&BackendType>,
    ) -> ConnectionMode {
        if epd_disaggregation && matches!(backend, Some(BackendType::Sglang)) {
            ConnectionMode::Grpc
        } else {
            mode.connection_mode()
        }
    }

    /// The metrics bind host: `prometheus_host`, or the unspecified address
    /// of `host`'s family when it is not given.
    fn metrics_host(&self) -> String {
        self.prometheus_host
            .clone()
            .unwrap_or_else(|| config::MetricsConfig::default_host_for(&self.host))
    }

    /// The mesh mTLS configuration from `mesh_tls_ca_cert`, `mesh_tls_cert`
    /// and `mesh_tls_key`: all three or none, each a readable file.
    fn mesh_mtls_config(&self) -> PyResult<Option<smg_mesh::MTLSConfig>> {
        let (ca, cert, key) = match (
            &self.mesh_tls_ca_cert,
            &self.mesh_tls_cert,
            &self.mesh_tls_key,
        ) {
            (None, None, None) => return Ok(None),
            (Some(ca), Some(cert), Some(key)) => (ca, cert, key),
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mesh_tls_ca_cert, mesh_tls_cert and mesh_tls_key come together: give all \
                     three or none",
                ))
            }
        };
        for (field, path) in [
            ("mesh_tls_ca_cert", ca),
            ("mesh_tls_cert", cert),
            ("mesh_tls_key", key),
        ] {
            std::fs::metadata(path).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "Invalid value for {field}='{path}': cannot read the file: {e}"
                ))
            })?;
        }
        Ok(Some(smg_mesh::MTLSConfig {
            ca_cert_path: ca.into(),
            server_cert_path: cert.into(),
            server_key_path: key.into(),
            ..smg_mesh::MTLSConfig::default()
        }))
    }

    /// The files the keys were read from, where a file was the source: the
    /// targets of the key reload. A key given as a value came from the
    /// launcher's flag or environment, which the binding does not see, so
    /// it has no file.
    fn secret_files(
        api_key_file: Option<&str>,
        tenant_api_keys_file: Option<&str>,
        control_plane_api_keys_file: Option<&str>,
    ) -> secrets::SecretFiles {
        let path = |file: Option<&str>| file.map(std::path::PathBuf::from);
        secrets::SecretFiles {
            api_key: path(api_key_file),
            tenant_api_keys: path(tenant_api_keys_file),
            control_plane_api_keys: path(control_plane_api_keys_file),
        }
    }

    /// The sources record: each file with the entries the binding read
    /// from it; a key given as a value, or the selected history backend's
    /// store URL, is the launcher's, from its flag or its environment, which
    /// the binding does not tell apart; a secret neither given nor filed is
    /// unnamed.
    fn secret_sources(
        files: &secrets::SecretFiles,
        api_key_given: bool,
        tenant_entries: usize,
        control_plane_entries: usize,
        postgres_db_url_given: bool,
        redis_url_given: bool,
    ) -> server::posture::SecretSources {
        use smg::server::posture::SecretSource;
        let source = |file: Option<&std::path::PathBuf>, given: bool| match (file, given) {
            (Some(_), _) => Some(SecretSource::File),
            (None, true) => Some(SecretSource::Launcher),
            (None, false) => None,
        };
        server::posture::SecretSources {
            api_key: source(files.api_key.as_ref(), api_key_given),
            tenant_api_keys: source(files.tenant_api_keys.as_ref(), tenant_entries > 0)
                .map(|source| (source, tenant_entries)),
            control_plane_api_keys: source(
                files.control_plane_api_keys.as_ref(),
                control_plane_entries > 0,
            )
            .map(|source| (source, control_plane_entries)),
            postgres_db_url: postgres_db_url_given.then_some(SecretSource::Launcher),
            redis_url: redis_url_given.then_some(SecretSource::Launcher),
        }
    }

    /// The keys a key file gives, read here as the CLI reads them: the
    /// shared key as the one line of its file, the tenant and control-plane
    /// keys as one entry per line (blank and `#` lines skipped), through the
    /// gateway's readers and entry parsers. A value and a file for one key
    /// are refused as given twice: ranking them would honour a stale secret
    /// in silence. The shared key alone may come beside its file when the
    /// file holds it: a launcher that checked the key it read starts the
    /// gateway with that key, and the file stays the reload's source; a file
    /// that changed since is refused by its path. A refusal names the
    /// keywords, or the file's setting and its path, never a value. The
    /// control-plane entries join the auth config the launcher built, or one
    /// with its defaults when it built none.
    fn read_key_files(
        api_key: Option<String>,
        api_key_file: Option<&str>,
        tenant_api_keys: Vec<(String, String)>,
        tenant_api_keys_file: Option<&str>,
        control_plane_auth: Option<PyControlPlaneAuthConfig>,
        control_plane_api_keys_file: Option<&str>,
    ) -> Result<KeysRead, String> {
        use config::secrets::{
            control_plane_api_key_parts, parse_tenant_api_key, API_KEY_FILE,
            CONTROL_PLANE_API_KEYS_FILE, TENANT_API_KEYS_FILE,
        };
        let given_twice =
            |value: &str, file: &str| format!("{value} and {file} are both given; give one source");
        let api_key = match (api_key, api_key_file) {
            (value, Some(path)) => {
                let read = API_KEY_FILE
                    .value(std::path::Path::new(path))
                    .map_err(|error| error.to_string())?;
                if value.is_some_and(|value| value != read) {
                    return Err(format!(
                        "api_key_file {path} no longer holds the api_key read from it; \
                         check the file and start again"
                    ));
                }
                Some(read)
            }
            (value, None) => value,
        };
        let tenant_api_keys = match (tenant_api_keys.is_empty(), tenant_api_keys_file) {
            (false, Some(_)) => {
                return Err(given_twice("tenant_api_keys", "tenant_api_keys_file"));
            }
            (true, Some(path)) => Self::key_file_entries(&TENANT_API_KEYS_FILE, path, |entry| {
                parse_tenant_api_key(entry).map(|entry| (entry.tenant_id, entry.key))
            })?,
            (_, None) => tenant_api_keys,
        };
        let control_plane_auth = match (control_plane_auth, control_plane_api_keys_file) {
            (Some(auth), Some(_)) if !auth.api_keys.is_empty() => {
                return Err(given_twice(
                    "control_plane_auth.api_keys",
                    "control_plane_api_keys_file",
                ));
            }
            (auth, Some(path)) => {
                let api_keys =
                    Self::key_file_entries(&CONTROL_PLANE_API_KEYS_FILE, path, |entry| {
                        control_plane_api_key_parts(entry).map(|parts| PyApiKeyEntry {
                            id: parts.id.to_string(),
                            name: parts.name.to_string(),
                            key: parts.key.to_string(),
                            role: PyRole::from_auth_role(parts.role),
                        })
                    })?;
                Some(PyControlPlaneAuthConfig {
                    api_keys,
                    ..auth.unwrap_or_default()
                })
            }
            (auth, None) => auth,
        };
        Ok(KeysRead {
            api_key,
            tenant_api_keys,
            control_plane_auth,
        })
    }

    /// The entries of a key file, each read by `parse`; a bad entry is
    /// refused under the file's setting and path, as a reload refuses it.
    fn key_file_entries<T>(
        file: &config::secrets::SecretFile,
        path: &str,
        parse: impl Fn(&str) -> config::ConfigResult<T>,
    ) -> Result<Vec<T>, String> {
        let path = std::path::Path::new(path);
        file.entries(path)
            .map_err(|error| error.to_string())?
            .iter()
            .map(|entry| {
                parse(entry).map_err(|error| {
                    file.bad_file(path, &secrets::entry_refusal(error))
                        .to_string()
                })
            })
            .collect()
    }

    /// The join peers of `mesh_peer_urls` given as an `ip:port`. The binary's
    /// flag takes the entries space- or comma-separated (clap splits the
    /// list); the Python launcher hands each argument through as typed, so
    /// the comma list is split here for both. An empty entry (an empty
    /// string, a trailing comma) is refused like any other bad one: dropped
    /// in silence, it would leave the gateway outside the mesh it was
    /// configured to join. The error is the message the binding raises as a
    /// `ValueError`: a plain string, so the unit test needs no interpreter
    /// (the extension module's test binary links none).
    fn parse_mesh_peer_urls(entries: &[String]) -> Result<Vec<std::net::SocketAddr>, String> {
        entries
            .iter()
            .flat_map(|entry| entry.split(','))
            .filter(|url| !config::is_mesh_peer_name(url))
            .map(|url| {
                if url.trim().is_empty() {
                    return Err(String::from(
                        "Invalid mesh peer URL '': an entry of mesh_peer_urls is empty; \
                         every entry is an ip:port or a host:port",
                    ));
                }
                let peer = url.parse::<std::net::SocketAddr>().ok();
                peer.filter(|peer| peer.port() != 0).ok_or_else(|| {
                    format!("Invalid mesh peer URL '{url}': expected ip:port or host:port")
                })
            })
            .collect()
    }

    /// The other join peers, each a `host:port`.
    fn mesh_peer_names(entries: &[String]) -> Vec<String> {
        let urls = entries.iter().flat_map(|entry| entry.split(','));
        let names = urls.filter(|url| config::is_mesh_peer_name(url));
        names.map(str::to_owned).collect()
    }

    fn parse_mesh_socket_addr(
        host: &str,
        port: u16,
        field: &str,
    ) -> PyResult<std::net::SocketAddr> {
        config::bind_socket_addr(host, port).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "Invalid value for {field}='{host}': invalid mesh socket address: {e}"
            ))
        })
    }

    fn parse_cache_index(&self) -> Result<config::CacheIndexKind, config::ConfigError> {
        match self.cache_index.as_str() {
            "tree" => Ok(config::CacheIndexKind::Tree),
            "hash" => Ok(config::CacheIndexKind::Hash),
            other => Err(config::ConfigError::InvalidValue {
                field: "cache_index".to_string(),
                value: other.to_string(),
                reason: "expected 'tree' or 'hash'".to_string(),
            }),
        }
    }

    /// The pairing rule by its CLI spelling (`off`, `lenient`, `strict`; any
    /// case, trimmed); anything else is refused by name, as the CLI's choices
    /// refuse it.
    fn parse_pd_pairing_mode(&self) -> Result<config::PdPairingMode, config::ConfigError> {
        config::PdPairingMode::parse(&self.pd_pairing_mode).ok_or_else(|| {
            config::ConfigError::InvalidValue {
                field: "pd_pairing_mode".to_string(),
                value: self.pd_pairing_mode.clone(),
                reason: "expected 'off', 'lenient', or 'strict'".to_string(),
            }
        })
    }

    /// The grouped data-parallel pinning by its CLI spelling, read as the
    /// CLI's value parser reads it; anything else is refused by name.
    fn parse_grouped_dp_sticky(&self) -> Result<config::GroupedDpSticky, config::ConfigError> {
        self.grouped_dp_sticky
            .parse()
            .map_err(|reason| config::ConfigError::InvalidValue {
                field: "grouped_dp_sticky".to_string(),
                value: self.grouped_dp_sticky.clone(),
                reason,
            })
    }

    fn parse_grand_central(&self) -> Result<bool, config::ConfigError> {
        match self.grand_central.as_str() {
            "on" => Ok(true),
            "off" => Ok(false),
            other => Err(config::ConfigError::invalid_value(
                "grand_central",
                other,
                "expected 'on' or 'off'",
            )),
        }
    }

    fn parse_assignment_mode(
        &self,
        default: config::ManualAssignmentMode,
    ) -> Result<config::ManualAssignmentMode, config::ConfigError> {
        let Some(mode) = self.assignment_mode.as_deref() else {
            return Ok(default);
        };
        match mode {
            "random" => Ok(config::ManualAssignmentMode::Random),
            "min_load" => Ok(config::ManualAssignmentMode::MinLoad),
            "min_group" => Ok(config::ManualAssignmentMode::MinGroup),
            "delegate" => Ok(config::ManualAssignmentMode::Delegate),
            other => Err(config::ConfigError::InvalidValue {
                field: "assignment_mode".to_string(),
                value: other.to_string(),
                reason: "expected 'random', 'min_load', 'min_group', or 'delegate'".to_string(),
            }),
        }
    }

    /// Build optional per-role readiness thresholds from Python arguments.
    fn pd_readiness_config(&self) -> Option<config::PdReadinessConfig> {
        let configured = self.prefill_expected_workers.is_some()
            || self.prefill_min_ready_workers.is_some()
            || self.prefill_min_ready_percent.is_some()
            || self.decode_min_ready_workers.is_some()
            || self.decode_expected_workers.is_some()
            || self.decode_min_ready_percent.is_some();
        configured.then(|| config::PdReadinessConfig {
            prefill: config::ReadinessRoleConfig {
                expected_workers: self.prefill_expected_workers,
                min_healthy_workers: self.prefill_min_ready_workers.unwrap_or(1),
                min_healthy_percent: self.prefill_min_ready_percent,
            },
            decode: config::ReadinessRoleConfig {
                expected_workers: self.decode_expected_workers,
                min_healthy_workers: self.decode_min_ready_workers.unwrap_or(1),
                min_healthy_percent: self.decode_min_ready_percent,
            },
        })
    }

    /// The routing settings shared by startup and policy printing. No files are read here.
    fn routing_part(&self) -> config::ConfigResult<config::RouterConfigBuilder> {
        use config::{
            DiscoveryConfig, KubernetesDiscoveryConfig, PolicyConfig as ConfigPolicyConfig,
            RoutingMode,
        };

        let power_of_two_load_metric = config::PowerOfTwoLoadMetric::parse(
            &self.power_of_two_load_metric,
        )
        .ok_or_else(|| config::ConfigError::InvalidValue {
            field: "power_of_two_load_metric".to_string(),
            value: self.power_of_two_load_metric.clone(),
            reason: "expected expected_wait, requests, least_requests or \
                     resident_tokens:<request_tokens>"
                .to_string(),
        })?;

        let convert_policy = |policy: &PolicyType| -> config::ConfigResult<ConfigPolicyConfig> {
            Ok(match policy {
                PolicyType::Random => ConfigPolicyConfig::Random,
                PolicyType::RoundRobin => ConfigPolicyConfig::RoundRobin,
                PolicyType::Passthrough => ConfigPolicyConfig::Passthrough,
                PolicyType::CacheAware => ConfigPolicyConfig::CacheAware {
                    cache_threshold: self.cache_threshold,
                    balance_abs_threshold: self.balance_abs_threshold,
                    balance_rel_threshold: self.balance_rel_threshold,
                    eviction_interval_secs: self.eviction_interval_secs,
                    max_tree_size: self.max_tree_size,
                    block_size: self.block_size,
                    balance_token_usage_threshold: self.balance_token_usage_threshold,
                    overload_token_usage_threshold: self.overload_token_usage_threshold,
                    overlap_decay: self.overlap_decay,
                    selection_temperature: self.selection_temperature,
                    cache_index: self.parse_cache_index()?,
                    cache_ttl_secs: self.cache_ttl_secs,
                    cache_boundaries: self.cache_boundaries.clone(),
                    selection_policy: (self.selection_policy != policies::cost::DEFAULT_POLICY)
                        .then(|| self.selection_policy.clone()),
                    selection_accounting_ttl_ms: self.selection_accounting_ttl_ms,
                    balance_prefix_margin_tokens: self.balance_prefix_margin_tokens,
                    balance_uncached_credit: self.balance_uncached_credit,
                },
                PolicyType::PowerOfTwo => ConfigPolicyConfig::PowerOfTwo {
                    load_metric: power_of_two_load_metric,
                },
                PolicyType::LeastLoad => ConfigPolicyConfig::LeastLoad {
                    kv_pressure_weight: self.least_load_kv_pressure_weight,
                    mean_prefill_tokens: self.least_load_mean_prefill_tokens,
                    default_throughput: self.least_load_default_throughput,
                },
                PolicyType::Bucket => ConfigPolicyConfig::Bucket {
                    balance_abs_threshold: self.balance_abs_threshold,
                    balance_rel_threshold: self.balance_rel_threshold,
                    bucket_adjust_interval_secs: self.bucket_adjust_interval_secs,
                },
                PolicyType::Manual => ConfigPolicyConfig::Manual {
                    eviction_interval_secs: self.eviction_interval_secs,
                    max_idle_secs: self.max_idle_secs,
                    assignment_mode: self
                        .parse_assignment_mode(config::ManualAssignmentMode::Random)?,
                },
                PolicyType::ConsistentHashing => ConfigPolicyConfig::ConsistentHashing,
                PolicyType::PrefixHash => ConfigPolicyConfig::PrefixHash {
                    prefix_token_count: self.prefix_token_count,
                    load_factor: self.prefix_hash_load_factor,
                    balance_abs_threshold: self.prefix_hash_balance_abs_threshold,
                    cache_boundaries: self.cache_boundaries.clone(),
                },
            })
        };

        let encode_policy = self
            .encode_policy
            .as_ref()
            .map(convert_policy)
            .transpose()?;
        if let Some(policy) = &encode_policy {
            config::validate_encode_policy(policy)?;
        }

        let provider = self
            .backend
            .as_ref()
            .and_then(|backend| backend.provider_mode(&self.worker_urls));
        let mode = if let Some(provider) = provider {
            provider
        } else if self.epd_disaggregation {
            RoutingMode::EncodePrefillDecode {
                encode_urls: self.encode_urls.clone().unwrap_or_default(),
                prefill_urls: self.prefill_urls.clone().unwrap_or_default(),
                decode_urls: self.decode_urls.clone().unwrap_or_default(),
                encode_policy,
                prefill_policy: self
                    .prefill_policy
                    .as_ref()
                    .map(convert_policy)
                    .transpose()?,
                decode_policy: self
                    .decode_policy
                    .as_ref()
                    .map(convert_policy)
                    .transpose()?,
            }
        } else if self.pd_disaggregation {
            RoutingMode::PrefillDecode {
                prefill_urls: self.prefill_urls.clone().unwrap_or_default(),
                decode_urls: self.decode_urls.clone().unwrap_or_default(),
                prefill_policy: self
                    .prefill_policy
                    .as_ref()
                    .map(convert_policy)
                    .transpose()?,
                decode_policy: self
                    .decode_policy
                    .as_ref()
                    .map(convert_policy)
                    .transpose()?,
            }
        } else {
            RoutingMode::Regular {
                worker_urls: self.worker_urls.clone(),
            }
        };

        let policy = match self.policy.as_ref() {
            Some(policy) => convert_policy(policy)?,
            None if self.policy_spec.is_some() => config::RouterConfig::default().policy,
            None => convert_policy(&PolicyType::CacheAware)?,
        };

        let discovery = if self.service_discovery {
            Some(DiscoveryConfig::Kubernetes(KubernetesDiscoveryConfig {
                namespace: self.service_discovery_namespace.clone(),
                port: self.service_discovery_port,
                check_interval_secs: self
                    .discovery_check_interval_secs
                    .unwrap_or(config::DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS),
                selector: self.selector.clone(),
                encode_selector: self.encode_selector.clone(),
                prefill_selector: self.prefill_selector.clone(),
                decode_selector: self.decode_selector.clone(),
                bootstrap_port_annotation: self.bootstrap_port_annotation.clone(),
                worker_ports_annotation: self.worker_ports_annotation.clone(),
                kv_connector_annotation: self.kv_connector_annotation.clone(),
                kv_engine_id_annotation: self.kv_engine_id_annotation.clone(),
                pairing_protocol_label: self.pairing_protocol_label.clone(),
                router_selector: self.router_selector.clone(),
                router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
                model_id_source: self.model_id_from.clone(),
            }))
        } else {
            self.discovery.clone()
        };

        let connection_mode =
            Self::effective_connection_mode(&mode, self.epd_disaggregation, self.backend.as_ref());
        // Over ZMQ, or for explicit SGLang EPD, an engine backend pins the startup workers'
        // runtime; otherwise None keeps auto-detection. Mirrors `routing_part` in
        // model_gateway/src/cli/configure.rs.
        let startup_worker_runtime_type = if matches!(connection_mode, ConnectionMode::Zmq)
            || (self.epd_disaggregation && matches!(self.backend, Some(BackendType::Sglang)))
        {
            self.backend
                .as_ref()
                .and_then(BackendType::startup_worker_runtime)
        } else {
            None
        };

        let pd_pairing_mode = self.parse_pd_pairing_mode()?;
        let grouped_dp_sticky = self.parse_grouped_dp_sticky()?;
        let grand_central = self.parse_grand_central()?;

        Ok(config::RouterConfig::builder()
            .mode(mode)
            .policy(policy)
            .grand_central(grand_central)
            .maybe_grand_central_address(self.grand_central_address.as_ref())
            .grand_central_answer_wait_ms(self.grand_central_answer_wait_ms)
            .cache_boundaries(self.cache_boundaries.clone())
            .connection_mode(connection_mode)
            .startup_worker_runtime_type(startup_worker_runtime_type)
            .maybe_discovery(discovery)
            .igw(self.enable_igw)
            .enable_mesh(self.enable_mesh)
            .dp_aware(self.dp_aware)
            .worker_warmup(
                self.worker_warmup_secs,
                self.worker_warmup_share,
                self.worker_warmup_blocks,
                self.worker_warmup_thin_ratio,
                self.worker_warmup_divert_every,
            )
            .overload_flags(
                self.worker_overload_protection,
                self.worker_overload_waiting_requests.0,
                self.worker_overload_token_usage.0,
            )
            .worker_overload_shed(self.worker_overload_shed)
            .tenant_header_name(&self.tenant_header_name)
            .trust_tenant_header(self.trust_tenant_header)
            .priority_scheduler_default_max_class(self.priority_scheduler_default_max_class.clone())
            .priority_scheduler_config(self.priority_scheduler_config.clone())
            .pd_pairing_mode(pd_pairing_mode)
            .grouped_dp_sticky(grouped_dp_sticky)
            .routing_key_override(config::RoutingKeyOverrideConfig {
                enabled: self.routing_key_override,
                eviction_interval_secs: self.eviction_interval_secs,
                max_idle_secs: self.max_idle_secs,
                assignment_mode: self
                    .parse_assignment_mode(config::ManualAssignmentMode::Delegate)?,
                headers: self.routing_key_headers.clone(),
            })
            .prefill_dp_aware(self.prefill_dp_aware)
            .decode_dp_aware(self.decode_dp_aware)
            .encode_dp_aware(self.encode_dp_aware)
            .dp_minimum_tokens_scheduler(self.dp_minimum_tokens_scheduler))
    }

    /// Convert Python settings through the shared validating configuration builder.
    pub fn to_router_config(&self) -> config::ConfigResult<config::RouterConfig> {
        use config::MetricsConfig;

        let multimodal_tensor_transport = self
            .multimodal_tensor_transport
            .as_deref()
            .map(|value| {
                config::TransportMode::parse(value).ok_or_else(|| {
                    config::ConfigError::InvalidValue {
                        field: "multimodal_tensor_transport".to_string(),
                        value: value.to_string(),
                        reason: "expected 'inline', 'shm', 'auto', or 'rdma'".to_string(),
                    }
                })
            })
            .transpose()?;
        let mm_processing = self
            .mm_processing
            .as_deref()
            .map(|value| {
                config::MmProcessingMode::parse(value).ok_or_else(|| {
                    config::ConfigError::InvalidValue {
                        field: "mm_processing".to_string(),
                        value: value.to_string(),
                        reason: "expected 'auto', 'router', or 'worker'".to_string(),
                    }
                })
            })
            .transpose()?;
        let mm_turbojpeg = self
            .mm_turbojpeg
            .as_deref()
            .map(|value| {
                config::TurboJpegPolicy::parse(value).ok_or_else(|| {
                    config::ConfigError::InvalidValue {
                        field: "mm_turbojpeg".to_string(),
                        value: value.to_string(),
                        reason: "expected 'prefer' or 'require'".to_string(),
                    }
                })
            })
            .transpose()?;

        let access_log_fields = self
            .access_log_fields
            .iter()
            .map(|name| {
                name.parse::<config::AccessLogField>().map_err(|reason| {
                    config::ConfigError::InvalidValue {
                        field: "access_log_fields".to_string(),
                        value: name.clone(),
                        reason,
                    }
                })
            })
            .collect::<config::ConfigResult<Vec<_>>>()?;

        let routing = self.routing_part()?;
        // An unset port is the exporter's default, so the validator's port checks see the listener
        // that will bind.
        let metrics = Some(MetricsConfig {
            port: self.prometheus_port.unwrap_or(29000),
            host: self.metrics_host(),
        });

        let trace_config = Some(config::TraceConfig {
            enable_trace: self.enable_trace,
            otlp_traces_endpoint: self.otlp_traces_endpoint.clone(),
        });

        let history_backend = match self.history_backend {
            HistoryBackendType::Memory => config::HistoryBackend::Memory,
            HistoryBackendType::None => config::HistoryBackend::None,
            HistoryBackendType::Oracle => config::HistoryBackend::Oracle,
            HistoryBackendType::Postgres => config::HistoryBackend::Postgres,
            HistoryBackendType::Redis => config::HistoryBackend::Redis,
        };

        let schema = if let Some(ref path) = self.schema_config {
            let content = std::fs::read_to_string(path).map_err(|e| {
                config::ConfigError::ValidationFailed {
                    reason: format!("Failed to read schema config file '{path}': {e}"),
                }
            })?;
            let schema: config::SchemaConfig = serde_yaml::from_str(&content).map_err(|e| {
                config::ConfigError::ValidationFailed {
                    reason: format!("Failed to parse schema config file '{path}': {e}"),
                }
            })?;
            Some(schema)
        } else {
            None
        };

        let oracle = if matches!(self.history_backend, HistoryBackendType::Oracle) {
            self.oracle_config.as_ref().map(|cfg| {
                let mut c = cfg.to_config_oracle();
                c.schema.clone_from(&schema);
                c
            })
        } else {
            None
        };

        let postgres_config = if matches!(self.history_backend, HistoryBackendType::Postgres) {
            self.postgres_config.as_ref().map(|cfg| {
                let mut c = cfg.to_config_postgres();
                c.schema.clone_from(&schema);
                c
            })
        } else {
            None
        };

        let redis_config = if matches!(self.history_backend, HistoryBackendType::Redis) {
            self.redis_config.as_ref().map(|cfg| {
                let mut c = cfg.to_config_redis();
                c.schema = schema;
                c
            })
        } else {
            None
        };

        let supplied_worker_urls = if self.grand_central_address.is_some() {
            self.worker_urls
                .iter()
                .chain(self.encode_urls.iter().flatten().map(|(url, _)| url))
                .chain(self.prefill_urls.iter().flatten().map(|(url, _)| url))
                .chain(self.decode_urls.iter().flatten())
                .cloned()
                .collect()
        } else {
            Vec::new()
        };

        routing
            .host(&self.host)
            .port(self.port)
            .health_check_port(self.health_check_port)
            .pd_readiness(self.pd_readiness_config())
            .admin_port(self.admin_port)
            .admin_host(self.admin_host.clone())
            .zmq_engine_count(self.zmq_engine_count)
            .decode_zmq_engine_count(self.decode_zmq_engine_count)
            .engine_count(self.engine_count)
            .prefill_engine_count(self.prefill_engine_count)
            .decode_engine_count(self.decode_engine_count)
            .encode_engine_count(self.encode_engine_count)
            .maybe_zmq_startup_timeout_secs(self.zmq_startup_timeout_secs)
            .supplied_worker_urls(supplied_worker_urls)
            .max_payload_size(self.max_payload_size)
            .request_timeout_secs(self.request_timeout_secs)
            .grpc_request_timeout_secs(self.grpc_request_timeout_secs)
            .worker_startup_timeout_secs(self.worker_startup_timeout_secs)
            .worker_startup_delay_secs(self.worker_startup_delay)
            .worker_startup_check_interval_secs(self.worker_startup_check_interval)
            .job_queue_capacity(self.job_queue_capacity)
            .job_queue_concurrency(self.job_queue_concurrency)
            .worker_stall_secs(self.worker_stall_secs)
            .worker_wedge_secs(self.worker_wedge_secs)
            .worker_stale_secs(self.worker_stale_secs)
            .disable_load_monitoring(self.disable_load_monitoring)
            .load_monitor_interval_secs(self.load_monitor_interval)
            .load_monitor_interval_ms(self.load_monitor_interval_ms)
            .pd_admission_wait_secs(self.pd_admission_wait_secs)
            .disable_pd_admission(self.disable_pd_admission)
            .max_concurrent_requests(self.max_concurrent_requests)
            .maybe_queue_size(self.queue_size)
            .queue_timeout_secs(self.queue_timeout_secs)
            .priority_scheduler_enabled(self.priority_scheduler_enabled)
            .priority_scheduler_tenant_metric_top_n(self.priority_scheduler_tenant_metric_top_n)
            .tenant_rate_limit_enabled(self.tenant_rate_limit_enabled)
            .tenant_rate_limit_config(self.tenant_rate_limit_config.clone())
            .tenant_token_metrics_enabled(self.tenant_token_metrics_enabled)
            .prefill_max_inflight_requests_per_worker(self.prefill_max_inflight_requests_per_worker)
            .prefill_queue_size(self.prefill_queue_size)
            .prefill_queue_timeout_secs(self.prefill_queue_timeout_secs)
            .cors_allowed_origins(self.cors_allowed_origins.clone())
            .retry_config(config::RetryConfig {
                max_retries: self.retry_max_retries,
                initial_backoff_ms: self.retry_initial_backoff_ms,
                max_backoff_ms: self.retry_max_backoff_ms,
                backoff_multiplier: self.retry_backoff_multiplier,
                jitter_factor: self.retry_jitter_factor,
            })
            .circuit_breaker_config(config::CircuitBreakerConfig {
                failure_threshold: self.cb_failure_threshold,
                success_threshold: self.cb_success_threshold,
                timeout_duration_secs: self.cb_timeout_duration_secs,
                window_duration_secs: self.cb_window_duration_secs,
            })
            .health_check_config(config::HealthCheckConfig {
                failure_threshold: self.health_failure_threshold,
                success_threshold: self.health_success_threshold,
                timeout_secs: self.health_check_timeout_secs,
                check_interval_secs: self.health_check_interval_secs,
                endpoint: self.health_check_endpoint.clone(),
                disable_health_check: self.disable_health_check,
                // Kept unresolved: the server resolves it against the
                // discovery the configuration selects.
                remove_unhealthy_workers: self.remove_unhealthy_workers,
                drain_settle_secs: self.drain_settle_secs,
            })
            .tokenizer_cache(config::TokenizerCacheConfig {
                enable_l0: self.tokenizer_cache_enable_l0,
                l0_max_entries: self.tokenizer_cache_l0_max_entries,
                l0_max_memory: self.tokenizer_cache_l0_max_memory,
                enable_l1: self.tokenizer_cache_enable_l1,
                l1_max_memory: self.tokenizer_cache_l1_max_memory,
            })
            .disable_tokenizer_autoload(self.disable_tokenizer_autoload)
            .history_backend(history_backend)
            .memory_config(config::MemoryConfig {
                max_responses: self.history_memory_max_responses,
                max_items: self.history_memory_max_items,
                retention_secs: (self.history_memory_retention_secs > 0)
                    .then_some(self.history_memory_retention_secs),
            })
            .maybe_api_key(self.api_key.as_ref())
            .tenant_api_keys(
                self.tenant_api_keys
                    .iter()
                    .map(|(tenant_id, key)| config::TenantApiKeyEntry {
                        tenant_id: tenant_id.clone(),
                        key: key.clone(),
                    })
                    .collect(),
            )
            .maybe_metrics(metrics)
            .maybe_trace(trace_config)
            .maybe_log_dir(self.log_dir.as_ref())
            .maybe_jemalloc_prof_dir(self.jemalloc_prof_dir.as_ref())
            .maybe_log_level(self.log_level.as_ref())
            .maybe_request_id_headers(self.request_id_headers.clone())
            .maybe_storage_context_headers(
                (!self.storage_context_headers.is_empty())
                    .then(|| self.storage_context_headers.clone()),
            )
            .maybe_rate_limit_tokens_per_second(self.rate_limit_tokens_per_second)
            .max_background_responses(self.max_background_responses)
            .sse_keepalive_secs(self.sse_keepalive_secs)
            .maybe_model_path(self.model_path.as_ref())
            .maybe_tokenizer_path(self.tokenizer_path.as_ref())
            .maybe_chat_template(self.chat_template.as_ref())
            .trust_remote_code(self.trust_remote_code)
            .model_aliases(self.model_aliases.clone())
            .maybe_oracle(oracle)
            .maybe_postgres(postgres_config)
            .maybe_redis(redis_config)
            .maybe_reasoning_parser(self.reasoning_parser.as_ref())
            .maybe_tool_call_parser(self.tool_call_parser.as_ref())
            .maybe_mcp_config_path(self.mcp_config_path.as_ref())
            .maybe_grand_central_ca_cert_path(self.grand_central_ca_cert_path.as_ref())
            .maybe_grand_central_client_cert_path(self.grand_central_client_cert_path.as_ref())
            .maybe_grand_central_client_key_path(self.grand_central_client_key_path.as_ref())
            .maybe_policy_spec_path(self.policy_spec.as_ref())
            .maybe_storage_hook_wasm_path(self.storage_hook_wasm_path.as_deref())
            .enable_responses_websocket(self.enable_responses_websocket)
            .enable_wasm(self.enable_wasm)
            .prefill_dp_aware(self.prefill_dp_aware)
            .decode_dp_aware(self.decode_dp_aware)
            .encode_dp_aware(self.encode_dp_aware)
            .engine_metrics(self.engine_metrics)
            .runtime_worker_threads(self.runtime_worker_threads)
            .upstream_http2(self.upstream_http2)
            .upstream_pool_idle_timeout_secs(self.upstream_pool_idle_timeout_secs)
            .max_buffered_request_bytes(self.max_buffered_request_bytes)
            .stream_body_stall_timeout_secs(self.stream_body_stall_timeout_secs)
            .header_read_timeout_secs(self.header_read_timeout_secs)
            .http2_connection_window_bytes(self.http2_connection_window_bytes)
            .idle_connection_timeout_secs(self.idle_connection_timeout_secs)
            .max_connections(self.max_connections)
            .admin_max_connections(self.admin_max_connections)
            .multimodal_tensor_transport(multimodal_tensor_transport)
            .multimodal_shm_min_bytes(self.multimodal_shm_min_bytes)
            .multimodal_max_inflight_bytes(self.multimodal_max_inflight_bytes)
            .mm_per_request_image_limit(self.mm_per_request_image_limit)
            .mm_processing(mm_processing)
            .mm_pixel_cache_mb(self.mm_pixel_cache_mb)
            .mm_pixel_rdma(self.mm_pixel_rdma)
            .mm_allowed_media_domains(self.mm_allowed_media_domains.clone())
            .mm_allow_private_media_hosts(self.mm_allow_private_media_hosts)
            .mm_turbojpeg(mm_turbojpeg)
            .mm_video_fetch_timeout_ms(self.mm_video_fetch_timeout_ms)
            .mm_fetch_timeout_ms(self.mm_fetch_timeout_ms)
            .mm_fetch_max_retries(self.mm_fetch_max_retries)
            .mm_fetch_initial_backoff_ms(self.mm_fetch_initial_backoff_ms)
            .mm_fetch_max_backoff_ms(self.mm_fetch_max_backoff_ms)
            .rdma_listen_ip(self.rdma_listen_ip.clone())
            .rdma_slot_ttl_s(self.rdma_slot_ttl_s)
            .log_mm_timing(self.log_mm_timing)
            .access_log_fields(access_log_fields)
            .debug_headers(self.debug_headers)
            .retries(!self.disable_retries)
            .circuit_breaker(!self.disable_circuit_breaker)
            .rl(smg_rl::RlConfig {
                enabled: self.enable_rl,
                control_timeout_secs: self.rl_control_timeout_secs,
                fanout_concurrency: self.rl_fanout_concurrency,
            })
            .maybe_client_cert_and_key(
                self.client_cert_path.as_ref(),
                self.client_key_path.as_ref(),
            )
            .add_ca_certificates(self.ca_cert_paths.clone())
            .maybe_server_cert_and_key(
                self.server_cert_path.as_ref(),
                self.server_key_path.as_ref(),
            )
            .add_server_client_ca_paths(self.tls_client_ca_paths.clone())
            .maybe_server_client_auth(
                self.tls_client_auth
                    .as_deref()
                    .map(str::parse)
                    .transpose()?,
            )
            .build()
    }
}

#[pymethods]
impl Router {
    #[new]
    #[pyo3(signature = (
        worker_urls,
        policy = None,
        host = String::from("0.0.0.0"),
        port = 30000,
        *,
        access_log_fields = vec![],
        admin_host = None,
        admin_max_connections = 0,
        admin_port = None,
        api_key = None,
        api_key_file = None,
        assignment_mode = None,
        backend = None,
        balance_abs_threshold = 64,
        balance_prefix_margin_tokens = 0,
        balance_rel_threshold = 1.5,
        balance_token_usage_threshold = 1.0,
        balance_uncached_credit = false,
        block_size = 16,
        bootstrap_port_annotation = String::from("sglang.ai/bootstrap-port"),
        bucket_adjust_interval_secs = 5,
        ca_cert_paths = vec![],
        cache_boundaries = vec![],
        cache_index = String::from("tree"),
        cache_threshold = 0.3,
        cache_ttl_secs = None,
        cb_failure_threshold = 10,
        cb_success_threshold = 3,
        cb_timeout_duration_secs = 60,
        cb_window_duration_secs = 120,
        chat_template = None,
        check_policy_spec = false,
        client_cert_path = None,
        client_key_path = None,
        control_plane_api_keys_file = None,
        control_plane_auth = None,
        cors_allowed_origins = vec![],
        debug_headers = false,
        decode_dp_aware = true,
        decode_engine_count = None,
        decode_expected_workers = None,
        decode_min_ready_percent = None,
        decode_min_ready_workers = None,
        decode_policy = None,
        decode_selector = HashMap::new(),
        decode_urls = None,
        decode_zmq_engine_count = None,
        disable_circuit_breaker = false,
        disable_health_check = false,
        disable_load_monitoring = false,
        disable_pd_admission = false,
        disable_retries = false,
        disable_tokenizer_autoload = false,
        discovery = None,
        discovery_check_interval_secs = None,
        dp_aware = false,
        dp_minimum_tokens_scheduler = false,
        drain_settle_secs = 5,
        enable_igw = false,
        enable_mesh = false,
        enable_responses_websocket = false,
        enable_rl = false,
        enable_trace = false,
        enable_wasm = false,
        encode_dp_aware = true,
        encode_engine_count = None,
        encode_policy = None,
        encode_selector = HashMap::new(),
        encode_urls = None,
        engine_count = None,
        engine_metrics = false,
        epd_disaggregation = false,
        eviction_interval_secs = 120,
        grand_central = String::from("on"),
        grand_central_address = None,
        grand_central_answer_wait_ms = 5,
        grand_central_ca_cert_path = None,
        grand_central_client_cert_path = None,
        grand_central_client_key_path = None,
        grouped_dp_sticky = String::from("off"),
        grpc_request_timeout_secs = 0,
        header_read_timeout_secs = 30,
        health_check_endpoint = String::from("/health"),
        health_check_interval_secs = 60,
        health_check_port = None,
        health_check_timeout_secs = 5,
        health_failure_threshold = 3,
        health_success_threshold = 2,
        history_backend = HistoryBackendType::Memory,
        history_memory_max_items = 100000,
        history_memory_max_responses = 10000,
        history_memory_retention_secs = 86400,
        http2_connection_window_bytes = None,
        idle_connection_timeout_secs = 90,
        jemalloc_prof_dir = None,
        job_queue_capacity = 1000,
        job_queue_concurrency = 200,
        kv_connector_annotation = String::from("smg.ai/kv-connector"),
        kv_engine_id_annotation = String::from("smg.ai/kv-engine-id"),
        least_load_default_throughput = 2000.0,
        least_load_kv_pressure_weight = 0.15,
        least_load_mean_prefill_tokens = 1024,
        load_monitor_interval = 10,
        load_monitor_interval_ms = None,
        log_dir = None,
        log_json = false,
        log_level = None,
        log_mm_timing = false,
        max_background_responses = 1024,
        max_buffered_request_bytes = 1_048_576,
        max_concurrent_requests = -1,
        max_connections = 0,
        max_idle_secs = 14400,
        max_payload_size = 512 * 1024 * 1024,
        max_tree_size = 2usize.pow(26),
        mcp_config_path = None,
        mesh_advertise_host = None,
        mesh_host = String::from("0.0.0.0"),
        mesh_peer_urls = vec![],
        mesh_port = 39527u16,
        mesh_server_name = None,
        mesh_tls_ca_cert = None,
        mesh_tls_cert = None,
        mesh_tls_key = None,
        mm_allow_private_media_hosts = false,
        mm_allowed_media_domains = None,
        mm_fetch_initial_backoff_ms = None,
        mm_fetch_max_backoff_ms = None,
        mm_fetch_max_retries = None,
        mm_fetch_timeout_ms = None,
        mm_per_request_image_limit = None,
        mm_pixel_cache_mb = None,
        mm_pixel_rdma = false,
        mm_processing = None,
        mm_turbojpeg = None,
        mm_video_fetch_timeout_ms = None,
        model_aliases = HashMap::new(),
        model_id_from = None,
        model_path = None,
        multimodal_max_inflight_bytes = None,
        multimodal_shm_min_bytes = None,
        multimodal_tensor_transport = None,
        oracle_config = None,
        otlp_traces_endpoint = String::from("localhost:4317"),
        overlap_decay = 0.0,
        overload_token_usage_threshold = 1.0,
        pairing_protocol_label = String::from("smg.ai/pairing-protocol"),
        pd_admission_wait_secs = 30,
        pd_disaggregation = false,
        pd_pairing_mode = String::from("lenient"),
        policy_spec = None,
        postgres_config = None,
        power_of_two_load_metric = String::from("expected_wait"),
        prefill_dp_aware = true,
        prefill_engine_count = None,
        prefill_expected_workers = None,
        prefill_max_inflight_requests_per_worker = -1,
        prefill_min_ready_percent = None,
        prefill_min_ready_workers = None,
        prefill_policy = None,
        prefill_queue_size = None,
        prefill_queue_timeout_secs = None,
        prefill_selector = HashMap::new(),
        prefill_urls = None,
        prefix_hash_balance_abs_threshold = 10,
        prefix_hash_load_factor = 1.25,
        prefix_token_count = 256,
        print_policy_spec = false,
        priority_scheduler_config = None,
        priority_scheduler_default_max_class = String::from("default"),
        priority_scheduler_enabled = false,
        priority_scheduler_tenant_metric_top_n = 32,
        prometheus_duration_buckets = None,
        prometheus_host = None,
        prometheus_port = None,
        queue_size = None,
        queue_timeout_secs = 60,
        rate_limit_tokens_per_second = None,
        rdma_listen_ip = None,
        rdma_slot_ttl_s = None,
        reasoning_parser = None,
        redis_config = None,
        remove_unhealthy_workers = None,
        request_id_headers = None,
        request_timeout_secs = 1800,
        retry_backoff_multiplier = 1.5,
        retry_initial_backoff_ms = 50,
        retry_jitter_factor = 0.2,
        retry_max_backoff_ms = 30_000,
        retry_max_retries = 5,
        rl_control_timeout_secs = 600,
        rl_fanout_concurrency = 32,
        router_selector = HashMap::new(),
        routing_key_headers = vec![String::from("x-smg-routing-key")],
        routing_key_override = false,
        runtime_worker_threads = None,
        schema_config = None,
        secrets_auto_reload = false,
        selection_accounting_ttl_ms = 0,
        selection_policy = String::from("cache-aware-default"),
        selection_temperature = 0.0,
        selector = HashMap::new(),
        server_cert_path = None,
        server_key_path = None,
        service_discovery = false,
        service_discovery_namespace = None,
        service_discovery_port = 80,
        shutdown_grace_period_secs = 180,
        shutdown_settle_secs = None,
        sse_keepalive_secs = 15,
        storage_context_headers = HashMap::new(),
        storage_hook_wasm_path = None,
        stream_body_stall_timeout_secs = 300,
        tenant_api_keys = vec![],
        tenant_api_keys_file = None,
        tenant_header_name = String::from("x-smg-tenant-id"),
        tenant_rate_limit_config = None,
        tenant_rate_limit_enabled = false,
        tenant_token_metrics_enabled = false,
        tls_client_auth = None,
        tls_client_ca_paths = vec![],
        tokenizer_cache_enable_l0 = false,
        tokenizer_cache_enable_l1 = false,
        tokenizer_cache_l0_max_entries = 10000,
        tokenizer_cache_l0_max_memory = 268435456,
        tokenizer_cache_l1_max_memory = 52428800,
        tokenizer_path = None,
        tool_call_parser = None,
        trust_remote_code = false,
        trust_tenant_header = false,
        upstream_http2 = false,
        upstream_pool_idle_timeout_secs = 3,
        webrtc_bind_addr = None,
        webrtc_stun_server = None,
        worker_overload_protection = None,
        worker_overload_shed = false,
        worker_overload_token_usage = OverloadArg(None),
        worker_overload_waiting_requests = OverloadArg(None),
        worker_ports_annotation = String::from("smg.ai/worker-ports"),
        worker_stale_secs = 15,
        worker_stall_secs = 2,
        worker_startup_check_interval = 30,
        worker_startup_delay = 0,
        worker_startup_timeout_secs = 1800,
        worker_warmup_blocks = 1024,
        worker_warmup_divert_every = 8,
        worker_warmup_secs = 60,
        worker_warmup_share = 0.25,
        worker_warmup_thin_ratio = 0.5,
        worker_wedge_secs = 3,
        zmq_engine_count = None,
        zmq_startup_timeout_secs = None,
    ))]
    #[expect(clippy::too_many_arguments)]
    /// Store launcher settings; configuration validation runs before the server starts.
    fn new(
        worker_urls: Vec<String>,
        policy: Option<PolicyType>,
        host: String,
        port: u16,
        // Keyword-only, in the signature's order (pyo3 wants the two orders to agree).
        access_log_fields: Vec<String>,
        admin_host: Option<String>,
        admin_max_connections: usize,
        admin_port: Option<u16>,
        api_key: Option<String>,
        api_key_file: Option<String>,
        assignment_mode: Option<String>,
        backend: Option<BackendType>,
        balance_abs_threshold: usize,
        balance_prefix_margin_tokens: u32,
        balance_rel_threshold: f32,
        balance_token_usage_threshold: f32,
        balance_uncached_credit: bool,
        block_size: usize,
        bootstrap_port_annotation: String,
        bucket_adjust_interval_secs: usize,
        ca_cert_paths: Vec<String>,
        cache_boundaries: Vec<usize>,
        cache_index: String,
        cache_threshold: f32,
        cache_ttl_secs: Option<u64>,
        cb_failure_threshold: u32,
        cb_success_threshold: u32,
        cb_timeout_duration_secs: u64,
        cb_window_duration_secs: u64,
        chat_template: Option<String>,
        check_policy_spec: bool,
        client_cert_path: Option<String>,
        client_key_path: Option<String>,
        control_plane_api_keys_file: Option<String>,
        control_plane_auth: Option<PyControlPlaneAuthConfig>,
        cors_allowed_origins: Vec<String>,
        debug_headers: bool,
        decode_dp_aware: bool,
        decode_engine_count: Option<usize>,
        decode_expected_workers: Option<usize>,
        decode_min_ready_percent: Option<u8>,
        decode_min_ready_workers: Option<usize>,
        decode_policy: Option<PolicyType>,
        decode_selector: HashMap<String, String>,
        decode_urls: Option<Vec<String>>,
        decode_zmq_engine_count: Option<usize>,
        disable_circuit_breaker: bool,
        disable_health_check: bool,
        disable_load_monitoring: bool,
        disable_pd_admission: bool,
        disable_retries: bool,
        disable_tokenizer_autoload: bool,
        discovery: Option<Bound<'_, PyAny>>,
        discovery_check_interval_secs: Option<u64>,
        dp_aware: bool,
        dp_minimum_tokens_scheduler: bool,
        drain_settle_secs: u64,
        enable_igw: bool,
        enable_mesh: bool,
        enable_responses_websocket: bool,
        enable_rl: bool,
        enable_trace: bool,
        enable_wasm: bool,
        encode_dp_aware: bool,
        encode_engine_count: Option<usize>,
        encode_policy: Option<PolicyType>,
        encode_selector: HashMap<String, String>,
        encode_urls: Option<Vec<(String, Option<u16>)>>,
        engine_count: Option<usize>,
        engine_metrics: bool,
        epd_disaggregation: bool,
        eviction_interval_secs: u64,
        grand_central: String,
        grand_central_address: Option<String>,
        #[pyo3(from_py_with = read_answer_wait_ms)] grand_central_answer_wait_ms: i64,
        grand_central_ca_cert_path: Option<String>,
        grand_central_client_cert_path: Option<String>,
        grand_central_client_key_path: Option<String>,
        grouped_dp_sticky: String,
        grpc_request_timeout_secs: u64,
        header_read_timeout_secs: u64,
        health_check_endpoint: String,
        health_check_interval_secs: u64,
        health_check_port: Option<u16>,
        health_check_timeout_secs: u64,
        health_failure_threshold: u32,
        health_success_threshold: u32,
        history_backend: HistoryBackendType,
        history_memory_max_items: usize,
        history_memory_max_responses: usize,
        history_memory_retention_secs: u64,
        http2_connection_window_bytes: Option<u32>,
        idle_connection_timeout_secs: u64,
        jemalloc_prof_dir: Option<String>,
        job_queue_capacity: usize,
        job_queue_concurrency: usize,
        kv_connector_annotation: String,
        kv_engine_id_annotation: String,
        least_load_default_throughput: f64,
        least_load_kv_pressure_weight: f64,
        least_load_mean_prefill_tokens: u32,
        load_monitor_interval: u64,
        load_monitor_interval_ms: Option<u64>,
        log_dir: Option<String>,
        log_json: bool,
        log_level: Option<String>,
        log_mm_timing: bool,
        max_background_responses: usize,
        max_buffered_request_bytes: u64,
        max_concurrent_requests: i32,
        max_connections: usize,
        max_idle_secs: u64,
        max_payload_size: usize,
        max_tree_size: usize,
        mcp_config_path: Option<String>,
        mesh_advertise_host: Option<String>,
        mesh_host: String,
        mesh_peer_urls: Vec<String>,
        mesh_port: u16,
        mesh_server_name: Option<String>,
        mesh_tls_ca_cert: Option<String>,
        mesh_tls_cert: Option<String>,
        mesh_tls_key: Option<String>,
        mm_allow_private_media_hosts: bool,
        mm_allowed_media_domains: Option<Vec<String>>,
        mm_fetch_initial_backoff_ms: Option<u64>,
        mm_fetch_max_backoff_ms: Option<u64>,
        mm_fetch_max_retries: Option<u32>,
        mm_fetch_timeout_ms: Option<u64>,
        mm_per_request_image_limit: Option<usize>,
        mm_pixel_cache_mb: Option<usize>,
        mm_pixel_rdma: bool,
        mm_processing: Option<String>,
        mm_turbojpeg: Option<String>,
        mm_video_fetch_timeout_ms: Option<u64>,
        model_aliases: HashMap<String, String>,
        model_id_from: Option<String>,
        model_path: Option<String>,
        multimodal_max_inflight_bytes: Option<usize>,
        multimodal_shm_min_bytes: Option<usize>,
        multimodal_tensor_transport: Option<String>,
        oracle_config: Option<PyOracleConfig>,
        otlp_traces_endpoint: String,
        overlap_decay: f32,
        overload_token_usage_threshold: f32,
        pairing_protocol_label: String,
        pd_admission_wait_secs: u64,
        pd_disaggregation: bool,
        pd_pairing_mode: String,
        policy_spec: Option<String>,
        postgres_config: Option<PyPostgresConfig>,
        power_of_two_load_metric: String,
        prefill_dp_aware: bool,
        prefill_engine_count: Option<usize>,
        prefill_expected_workers: Option<usize>,
        prefill_max_inflight_requests_per_worker: i32,
        prefill_min_ready_percent: Option<u8>,
        prefill_min_ready_workers: Option<usize>,
        prefill_policy: Option<PolicyType>,
        prefill_queue_size: Option<usize>,
        prefill_queue_timeout_secs: Option<u64>,
        prefill_selector: HashMap<String, String>,
        prefill_urls: Option<Vec<(String, Option<u16>)>>,
        prefix_hash_balance_abs_threshold: usize,
        prefix_hash_load_factor: f64,
        prefix_token_count: usize,
        print_policy_spec: bool,
        priority_scheduler_config: Option<String>,
        priority_scheduler_default_max_class: String,
        priority_scheduler_enabled: bool,
        priority_scheduler_tenant_metric_top_n: u32,
        prometheus_duration_buckets: Option<Vec<f64>>,
        prometheus_host: Option<String>,
        prometheus_port: Option<u16>,
        queue_size: Option<usize>,
        queue_timeout_secs: u64,
        rate_limit_tokens_per_second: Option<i32>,
        rdma_listen_ip: Option<String>,
        rdma_slot_ttl_s: Option<u64>,
        reasoning_parser: Option<String>,
        redis_config: Option<PyRedisConfig>,
        remove_unhealthy_workers: Option<bool>,
        request_id_headers: Option<Vec<String>>,
        request_timeout_secs: u64,
        retry_backoff_multiplier: f32,
        retry_initial_backoff_ms: u64,
        retry_jitter_factor: f32,
        retry_max_backoff_ms: u64,
        retry_max_retries: u32,
        rl_control_timeout_secs: u64,
        rl_fanout_concurrency: usize,
        router_selector: HashMap<String, String>,
        routing_key_headers: Vec<String>,
        routing_key_override: bool,
        runtime_worker_threads: Option<usize>,
        schema_config: Option<String>,
        secrets_auto_reload: bool,
        selection_accounting_ttl_ms: u64,
        selection_policy: String,
        selection_temperature: f32,
        selector: HashMap<String, String>,
        server_cert_path: Option<String>,
        server_key_path: Option<String>,
        service_discovery: bool,
        service_discovery_namespace: Option<String>,
        service_discovery_port: u16,
        shutdown_grace_period_secs: u64,
        shutdown_settle_secs: Option<u64>,
        sse_keepalive_secs: u64,
        storage_context_headers: HashMap<String, String>,
        storage_hook_wasm_path: Option<String>,
        stream_body_stall_timeout_secs: u64,
        tenant_api_keys: Vec<(String, String)>,
        tenant_api_keys_file: Option<String>,
        tenant_header_name: String,
        tenant_rate_limit_config: Option<String>,
        tenant_rate_limit_enabled: bool,
        tenant_token_metrics_enabled: bool,
        tls_client_auth: Option<String>,
        tls_client_ca_paths: Vec<String>,
        tokenizer_cache_enable_l0: bool,
        tokenizer_cache_enable_l1: bool,
        tokenizer_cache_l0_max_entries: usize,
        tokenizer_cache_l0_max_memory: usize,
        tokenizer_cache_l1_max_memory: usize,
        tokenizer_path: Option<String>,
        tool_call_parser: Option<String>,
        trust_remote_code: bool,
        trust_tenant_header: bool,
        upstream_http2: bool,
        upstream_pool_idle_timeout_secs: u64,
        webrtc_bind_addr: Option<String>,
        webrtc_stun_server: Option<String>,
        worker_overload_protection: Option<bool>,
        worker_overload_shed: bool,
        worker_overload_token_usage: OverloadArg<f64>,
        worker_overload_waiting_requests: OverloadArg<usize>,
        worker_ports_annotation: String,
        worker_stale_secs: u64,
        worker_stall_secs: u64,
        worker_startup_check_interval: u64,
        worker_startup_delay: u64,
        worker_startup_timeout_secs: u64,
        worker_warmup_blocks: usize,
        worker_warmup_divert_every: u64,
        worker_warmup_secs: u64,
        worker_warmup_share: f32,
        worker_warmup_thin_ratio: f32,
        worker_wedge_secs: u64,
        zmq_engine_count: Option<usize>,
        zmq_startup_timeout_secs: Option<u64>,
    ) -> PyResult<Self> {
        if service_discovery && discovery.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Pass service_discovery=True or a discovery mapping, not both",
            ));
        }
        if discovery_check_interval_secs.is_some() && !service_discovery {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "discovery_check_interval_secs applies to service_discovery=True; \
                 a discovery mapping takes check_interval_secs",
            ));
        }
        let KeysRead {
            api_key,
            tenant_api_keys,
            control_plane_auth,
        } = if print_policy_spec {
            KeysRead {
                api_key,
                tenant_api_keys,
                control_plane_auth,
            }
        } else {
            Self::read_key_files(
                api_key,
                api_key_file.as_deref(),
                tenant_api_keys,
                tenant_api_keys_file.as_deref(),
                control_plane_auth,
                control_plane_api_keys_file.as_deref(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?
        };
        let discovery = discovery
            .as_ref()
            .map(parse_discovery)
            .transpose()?
            .flatten();

        Ok(Router {
            worker_urls,
            policy,
            host,
            port,
            access_log_fields,
            admin_host,
            admin_max_connections,
            admin_port,
            api_key,
            api_key_file,
            assignment_mode,
            backend,
            balance_abs_threshold,
            balance_prefix_margin_tokens,
            balance_rel_threshold,
            balance_token_usage_threshold,
            balance_uncached_credit,
            block_size,
            bootstrap_port_annotation,
            bucket_adjust_interval_secs,
            ca_cert_paths,
            cache_boundaries,
            cache_index,
            cache_threshold,
            cache_ttl_secs,
            cb_failure_threshold,
            cb_success_threshold,
            cb_timeout_duration_secs,
            cb_window_duration_secs,
            chat_template,
            check_policy_spec,
            client_cert_path,
            client_key_path,
            control_plane_api_keys_file,
            control_plane_auth,
            cors_allowed_origins,
            debug_headers,
            decode_dp_aware,
            decode_engine_count,
            decode_expected_workers,
            decode_min_ready_percent,
            decode_min_ready_workers,
            decode_policy,
            decode_selector,
            decode_urls,
            decode_zmq_engine_count,
            disable_circuit_breaker,
            disable_health_check,
            disable_load_monitoring,
            disable_pd_admission,
            disable_retries,
            disable_tokenizer_autoload,
            discovery,
            discovery_check_interval_secs,
            dp_aware,
            dp_minimum_tokens_scheduler,
            drain_settle_secs,
            enable_igw,
            enable_mesh,
            enable_responses_websocket,
            enable_rl,
            enable_trace,
            enable_wasm,
            encode_dp_aware,
            encode_engine_count,
            encode_policy,
            encode_selector,
            encode_urls,
            engine_count,
            engine_metrics,
            epd_disaggregation,
            eviction_interval_secs,
            grand_central,
            grand_central_address,
            grand_central_answer_wait_ms,
            grand_central_ca_cert_path,
            grand_central_client_cert_path,
            grand_central_client_key_path,
            grouped_dp_sticky,
            grpc_request_timeout_secs,
            header_read_timeout_secs,
            health_check_endpoint,
            health_check_interval_secs,
            health_check_port,
            health_check_timeout_secs,
            health_failure_threshold,
            health_success_threshold,
            history_backend,
            history_memory_max_items,
            history_memory_max_responses,
            history_memory_retention_secs,
            http2_connection_window_bytes,
            idle_connection_timeout_secs,
            jemalloc_prof_dir,
            job_queue_capacity,
            job_queue_concurrency,
            kv_connector_annotation,
            kv_engine_id_annotation,
            least_load_default_throughput,
            least_load_kv_pressure_weight,
            least_load_mean_prefill_tokens,
            load_monitor_interval,
            load_monitor_interval_ms,
            log_dir,
            log_json,
            log_level,
            log_mm_timing,
            max_background_responses,
            max_buffered_request_bytes,
            max_concurrent_requests,
            max_connections,
            max_idle_secs,
            max_payload_size,
            max_tree_size,
            mcp_config_path,
            mesh_advertise_host,
            mesh_host,
            mesh_peer_urls,
            mesh_port,
            mesh_server_name,
            mesh_tls_ca_cert,
            mesh_tls_cert,
            mesh_tls_key,
            mm_allow_private_media_hosts,
            mm_allowed_media_domains,
            mm_fetch_initial_backoff_ms,
            mm_fetch_max_backoff_ms,
            mm_fetch_max_retries,
            mm_fetch_timeout_ms,
            mm_per_request_image_limit,
            mm_pixel_cache_mb,
            mm_pixel_rdma,
            mm_processing,
            mm_turbojpeg,
            mm_video_fetch_timeout_ms,
            model_aliases,
            model_id_from,
            model_path,
            multimodal_max_inflight_bytes,
            multimodal_shm_min_bytes,
            multimodal_tensor_transport,
            oracle_config,
            otlp_traces_endpoint,
            overlap_decay,
            overload_token_usage_threshold,
            pairing_protocol_label,
            pd_admission_wait_secs,
            pd_disaggregation,
            pd_pairing_mode,
            policy_spec,
            postgres_config,
            power_of_two_load_metric,
            prefill_dp_aware,
            prefill_engine_count,
            prefill_expected_workers,
            prefill_max_inflight_requests_per_worker,
            prefill_min_ready_percent,
            prefill_min_ready_workers,
            prefill_policy,
            prefill_queue_size,
            prefill_queue_timeout_secs,
            prefill_selector,
            prefill_urls,
            prefix_hash_balance_abs_threshold,
            prefix_hash_load_factor,
            prefix_token_count,
            print_policy_spec,
            priority_scheduler_config,
            priority_scheduler_default_max_class,
            priority_scheduler_enabled,
            priority_scheduler_tenant_metric_top_n,
            prometheus_duration_buckets,
            prometheus_host,
            prometheus_port,
            queue_size,
            queue_timeout_secs,
            rate_limit_tokens_per_second,
            rdma_listen_ip,
            rdma_slot_ttl_s,
            reasoning_parser,
            redis_config,
            remove_unhealthy_workers,
            request_id_headers,
            request_timeout_secs,
            retry_backoff_multiplier,
            retry_initial_backoff_ms,
            retry_jitter_factor,
            retry_max_backoff_ms,
            retry_max_retries,
            rl_control_timeout_secs,
            rl_fanout_concurrency,
            router_selector,
            routing_key_headers,
            routing_key_override,
            runtime_worker_threads,
            schema_config,
            secrets_auto_reload,
            selection_accounting_ttl_ms,
            selection_policy,
            selection_temperature,
            selector,
            server_cert_path,
            server_key_path,
            service_discovery,
            service_discovery_namespace,
            service_discovery_port,
            shutdown_grace_period_secs,
            shutdown_settle_secs,
            sse_keepalive_secs,
            storage_context_headers,
            storage_hook_wasm_path,
            stream_body_stall_timeout_secs,
            tenant_api_keys,
            tenant_api_keys_file,
            tenant_header_name,
            tenant_rate_limit_config,
            tenant_rate_limit_enabled,
            tenant_token_metrics_enabled,
            tls_client_auth,
            tls_client_ca_paths,
            tokenizer_cache_enable_l0,
            tokenizer_cache_enable_l1,
            tokenizer_cache_l0_max_entries,
            tokenizer_cache_l0_max_memory,
            tokenizer_cache_l1_max_memory,
            tokenizer_path,
            tool_call_parser,
            trust_remote_code,
            trust_tenant_header,
            upstream_http2,
            upstream_pool_idle_timeout_secs,
            webrtc_bind_addr,
            webrtc_stun_server,
            worker_overload_protection,
            worker_overload_shed,
            worker_overload_token_usage,
            worker_overload_waiting_requests,
            worker_ports_annotation,
            worker_stale_secs,
            worker_stall_secs,
            worker_startup_check_interval,
            worker_startup_delay,
            worker_startup_timeout_secs,
            worker_warmup_blocks,
            worker_warmup_divert_every,
            worker_warmup_secs,
            worker_warmup_share,
            worker_warmup_thin_ratio,
            worker_wedge_secs,
            zmq_engine_count,
            zmq_startup_timeout_secs,
        })
    }

    /// Run the gateway with the configured propagation window and shared shutdown deadline.
    ///
    /// Under `print_policy_spec` or `check_policy_spec` it answers as the
    /// binary's switch of that name answers, and starts nothing.
    fn start(&self, py: Python<'_>) -> PyResult<()> {
        use observability::metrics::PrometheusConfig;

        let buckets = self
            .prometheus_duration_buckets
            .as_deref()
            .map_or(Ok(()), PrometheusConfig::validate_duration_buckets);
        if self.print_policy_spec {
            if self.policy_spec.is_some() || self.check_policy_spec {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Configuration error: print_policy_spec prints the document that the \
                     routing settings mean: remove policy_spec and check_policy_spec",
                ));
            }
            let routing = buckets
                .and_then(|()| self.routing_part())
                .and_then(config::RouterConfigBuilder::build_routing);
            return if print_policy_spec(routing) {
                Ok(())
            } else {
                Err(pyo3::exceptions::PySystemExit::new_err(1))
            };
        }
        buckets.map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Configuration error: {e}"))
        })?;
        if self.check_policy_spec && self.policy_spec.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Configuration error: check_policy_spec needs policy_spec",
            ));
        }

        // An explicit policy name always differs from the constructor default.
        if self.policy_spec.is_some() {
            let plain: Self = py
                .get_type::<Self>()
                .call1((Vec::<String>::new(),))?
                .extract()?;
            macro_rules! moved {
                ($($setting:ident),* $(,)?) => {
                    [$((stringify!($setting), self.$setting != plain.$setting)),*]
                };
            }
            let moved: Vec<&str> = moved![
                policy,
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                balance_prefix_margin_tokens,
                balance_uncached_credit,
                bucket_adjust_interval_secs,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                worker_overload_protection,
                worker_overload_waiting_requests,
                worker_overload_token_usage,
                worker_overload_shed,
                overlap_decay,
                selection_temperature,
                selection_policy,
                selection_accounting_ttl_ms,
                eviction_interval_secs,
                max_tree_size,
                block_size,
                cache_boundaries,
                cache_index,
                cache_ttl_secs,
                max_idle_secs,
                assignment_mode,
                prefix_token_count,
                prefix_hash_load_factor,
                prefix_hash_balance_abs_threshold,
                least_load_kv_pressure_weight,
                least_load_default_throughput,
                least_load_mean_prefill_tokens,
                power_of_two_load_metric,
                routing_key_override,
                pd_pairing_mode,
                grouped_dp_sticky,
                dp_minimum_tokens_scheduler,
                worker_warmup_secs,
                worker_warmup_share,
                worker_warmup_blocks,
                worker_warmup_thin_ratio,
                worker_warmup_divert_every,
                prefill_policy,
                decode_policy,
                encode_policy,
            ]
            .into_iter()
            .filter_map(|(name, moved)| moved.then_some(name))
            .collect();
            if !moved.is_empty() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Configuration error: a policy document replaces the routing settings, and these are set beside it: {}",
                    moved.join(", ")
                )));
            }
        }

        // Both the builder and startup validate so library callers can skip the builder.
        let router_config = self.to_router_config().map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("Configuration error: {e}"))
        })?;

        let service_discovery_config = router_config
            .discovery
            .as_ref()
            .map(|discovery| {
                smg_service_discovery::RuntimeDiscoveryConfig::from_config(
                    discovery,
                    router_config.mode.discovery_roles(),
                )
            })
            .transpose()
            .map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("Configuration error: {e}"))
            })?;
        let mesh_discovery_config = router_config
            .discovery
            .as_ref()
            .and_then(mesh::discovery::MeshDiscoveryConfig::from_discovery);

        let prometheus_config = Some(PrometheusConfig {
            port: self.prometheus_port.unwrap_or(29000),
            host: self.metrics_host(),
            duration_buckets: self.prometheus_duration_buckets.clone(),
        });

        let webrtc_bind_addr = self
            .webrtc_bind_addr
            .as_deref()
            .map(|addr| {
                addr.parse::<std::net::IpAddr>().map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid value for webrtc_bind_addr='{addr}': {e}"
                    ))
                })
            })
            .transpose()?;

        let secret_files = Self::secret_files(
            self.api_key_file.as_deref(),
            self.tenant_api_keys_file.as_deref(),
            self.control_plane_api_keys_file.as_deref(),
        );
        let server_config = server::ServerConfig {
            router_config,
            log_dir: self.log_dir.clone(),
            log_level: self.log_level.clone(),
            log_json: self.log_json,
            service_discovery_config,
            mesh_discovery_config,
            prometheus_config,
            shutdown_grace_period_secs: self.shutdown_grace_period_secs,
            shutdown_settle_secs: self.shutdown_settle_secs,
            control_plane_auth: self
                .control_plane_auth
                .as_ref()
                .map(|c| c.to_auth_control_plane_config())
                .transpose()
                .map_err(|e| {
                    pyo3::exceptions::PyValueError::new_err(format!("Configuration error: {e}"))
                })?,
            mesh_server_config: if self.enable_mesh {
                let self_name = self.mesh_server_name.clone().unwrap_or_else(|| {
                    use rand::{distr::Alphanumeric, RngExt};
                    let random_string: String = (0..4)
                        .map(|_| rand::rng().sample(Alphanumeric) as char)
                        .collect();
                    format!("Mesh_{random_string}")
                });
                let init_peers = Self::parse_mesh_peer_urls(&self.mesh_peer_urls)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                // Mirrors the CLI check in `cli/configure.rs`: port 0 parses as a socket address
                // but is undialable once gossiped to peers.
                if self.mesh_port == 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Invalid value for mesh_port='0': mesh port cannot be 0; peers dial \
                         the advertised port, so it must be a fixed, routable one",
                    ));
                }
                let bind_addr =
                    Self::parse_mesh_socket_addr(&self.mesh_host, self.mesh_port, "mesh_host")?;
                let (advertise_host, advertise_field) =
                    if let Some(host) = self.mesh_advertise_host.as_deref() {
                        (host, "mesh_advertise_host")
                    } else {
                        (self.mesh_host.as_str(), "mesh_host")
                    };
                let advertise_addr =
                    Self::parse_mesh_socket_addr(advertise_host, self.mesh_port, advertise_field)?;
                if advertise_addr.ip().is_unspecified() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "Invalid value for {advertise_field}='{advertise_host}': mesh advertise address cannot be unspecified; set mesh_advertise_host to a routable node IP"
                    )));
                }
                Some(smg_mesh::MeshServerConfig {
                    self_name,
                    bind_addr,
                    advertise_addr,
                    init_peers,
                    mtls_config: self.mesh_mtls_config()?,
                })
            } else {
                None
            },
            mesh_peer_names: Self::mesh_peer_names(&self.mesh_peer_urls),
            webrtc_bind_addr,
            webrtc_stun_server: self.webrtc_stun_server.clone(),
            secret_sources: Self::secret_sources(
                &secret_files,
                self.api_key.is_some(),
                self.tenant_api_keys.len(),
                self.control_plane_auth
                    .as_ref()
                    .map_or(0, |auth| auth.api_keys.len()),
                matches!(self.history_backend, HistoryBackendType::Postgres)
                    && self
                        .postgres_config
                        .as_ref()
                        .is_some_and(|config| config.db_url.is_some()),
                matches!(self.history_backend, HistoryBackendType::Redis)
                    && self.redis_config.is_some(),
            ),
            secret_files,
            secrets_auto_reload: self.secrets_auto_reload,
        };
        // The check stands where a start's configuration is whole, so every refusal ahead of it is
        // a start's own.
        if self.check_policy_spec {
            return check_policy_spec(&server_config, server::Extensions::default())
                .map_err(pyo3::exceptions::PyRuntimeError::new_err);
        }

        let runtime = server::build_runtime(server_config.router_config.runtime_worker_threads)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        py.detach(|| {
            runtime.block_on(async move {
                Box::pin(server::startup(server_config))
                    .await
                    .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
            })
        })
    }
}

/// Get simple version string (default for --version)
#[pyfunction]
fn get_version_string() -> String {
    version::get_version_string()
}

/// Get verbose version information string with full build details (for --version-verbose)
#[pyfunction]
fn get_verbose_version_string() -> String {
    version::get_verbose_version_string()
}

/// Print the startup banner with braille art and key configuration info.
#[pyfunction]
fn print_banner(host: &str, port: u16, mode: &str) {
    version::print_banner(host, port, mode);
}

/// Both format selectors accept the registered tables and the tokenizer's response template.
fn parser_names() -> Vec<String> {
    static NAMES: OnceCell<Vec<String>> = OnceCell::new();
    NAMES
        .get_or_init(|| {
            let mut names: Vec<_> = symphony::formats::Table::ALL
                .iter()
                .map(|table| table.name().to_owned())
                .collect();
            names.push(config::TEMPLATE_PARSER.to_owned());
            names.sort_unstable();
            names
        })
        .clone()
}

#[pyfunction]
fn get_available_tool_call_parsers() -> Vec<String> {
    parser_names()
}

#[pyfunction]
fn get_available_reasoning_parsers() -> Vec<String> {
    parser_names()
}

#[pymodule]
fn smg_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Installed once at import: every HTTP client a binding builds takes it, whether or not a
    // router is started.
    server::install_crypto_provider();

    m.add_class::<PolicyType>()?;
    m.add_class::<BackendType>()?;
    m.add_class::<HistoryBackendType>()?;
    m.add_class::<PyRole>()?;
    m.add_class::<PyApiKeyEntry>()?;
    m.add_class::<PyJwtConfig>()?;
    m.add_class::<PyControlPlaneAuthConfig>()?;
    m.add_class::<PyOracleConfig>()?;
    m.add_class::<PyPostgresConfig>()?;
    m.add_class::<PyRedisConfig>()?;
    m.add_class::<Router>()?;
    m.add_class::<PyVllmGrpcServer>()?;
    m.add_class::<PyTokenSpeedGrpcServer>()?;
    m.add_class::<PySglangGrpcServer>()?;
    m.add_class::<servicer::PyManagedEncoderServer>()?;
    m.add_class::<PyTrtllmGrpcServer>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_function(wrap_pyfunction!(get_version_string, m)?)?;
    m.add_function(wrap_pyfunction!(get_verbose_version_string, m)?)?;
    m.add_function(wrap_pyfunction!(print_banner, m)?)?;
    m.add_function(wrap_pyfunction!(get_available_tool_call_parsers, m)?)?;
    m.add_function(wrap_pyfunction!(get_available_reasoning_parsers, m)?)?;
    m.add_function(wrap_pyfunction!(init_servicer_tracing, m)?)?;
    Ok(())
}

// These run without an interpreter: the tests reach pure-Rust code only, so the linker drops the
// module's Python references.
#[cfg(test)]
mod tests {
    use config::RoutingMode;

    use super::*;

    #[test]
    fn a_provider_backend_is_its_routing_mode_and_an_engine_backend_is_none() {
        let urls = vec!["https://provider.example".to_string()];
        let provider = |backend: BackendType| backend.provider_mode(&urls);

        assert!(matches!(
            provider(BackendType::Openai),
            Some(RoutingMode::OpenAI { worker_urls }) if worker_urls == urls
        ));
        assert!(matches!(
            provider(BackendType::Anthropic),
            Some(RoutingMode::Anthropic { worker_urls }) if worker_urls == urls
        ));
        assert!(matches!(
            provider(BackendType::Gemini),
            Some(RoutingMode::Gemini { worker_urls }) if worker_urls == urls
        ));
        for engine in [
            BackendType::Sglang,
            BackendType::Vllm,
            BackendType::Tokenspeed,
            BackendType::Trtllm,
        ] {
            assert!(
                engine.provider_mode(&urls).is_none(),
                "{engine:?} is an engine backend: the disaggregation flags select its mode"
            );
        }
    }

    /// An engine backend pins the wire its startup workers speak over ZMQ; no
    /// backend, a provider and TensorRT-LLM leave the choice to the detection
    /// step, as the CLI does without `--backend`.
    #[test]
    fn an_engine_backend_pins_its_wire_and_no_backend_pins_none() {
        let pin = |backend: Option<BackendType>| {
            backend
                .as_ref()
                .and_then(BackendType::startup_worker_runtime)
        };
        assert_eq!(pin(None), None);
        assert_eq!(pin(Some(BackendType::Vllm)), Some(RuntimeType::Vllm));
        assert_eq!(
            pin(Some(BackendType::Tokenspeed)),
            Some(RuntimeType::TokenSpeed)
        );
        assert_eq!(pin(Some(BackendType::Sglang)), Some(RuntimeType::Sglang));
        for unpinned in [
            BackendType::Openai,
            BackendType::Anthropic,
            BackendType::Trtllm,
            BackendType::Gemini,
        ] {
            assert_eq!(unpinned.startup_worker_runtime(), None, "{unpinned:?}");
        }
    }

    /// Each key file the binding read reaches the gateway under its own
    /// name, and a key given as a value has no file.
    #[test]
    fn secret_files_keep_each_file_under_its_own_name() {
        let files = Router::secret_files(Some("/run/keys/api"), None, Some("/run/keys/control"));
        assert_eq!(
            files.api_key.as_deref(),
            Some(std::path::Path::new("/run/keys/api"))
        );
        assert!(files.tenant_api_keys.is_none(), "given as a value: no file");
        assert_eq!(
            files.control_plane_api_keys.as_deref(),
            Some(std::path::Path::new("/run/keys/control"))
        );
        let none = Router::secret_files(None, None, None);
        assert_eq!(none, secrets::SecretFiles::default());
    }

    /// The sources record names a file for each key a file gave, with the
    /// entries read from it; a count without a file or a value names nothing.
    #[test]
    fn secret_sources_name_the_files_with_their_own_entry_counts() {
        use smg::server::posture::SecretSource;
        let files =
            Router::secret_files(None, Some("/run/keys/tenants"), Some("/run/keys/control"));
        let sources = Router::secret_sources(&files, false, 3, 2, false, false);
        assert!(
            sources.api_key.is_none(),
            "neither given nor filed: unnamed"
        );
        assert_eq!(sources.tenant_api_keys, Some((SecretSource::File, 3)));
        assert_eq!(
            sources.control_plane_api_keys,
            Some((SecretSource::File, 2))
        );
        assert!(sources.postgres_db_url.is_none() && sources.redis_url.is_none());

        let serving_only = Router::secret_files(Some("/run/keys/api"), None, None);
        let sources = Router::secret_sources(&serving_only, true, 0, 0, false, false);
        assert_eq!(sources.api_key, Some(SecretSource::File));
        assert!(
            sources.tenant_api_keys.is_none(),
            "neither given nor filed names nothing"
        );
        assert!(sources.control_plane_api_keys.is_none());
    }

    /// A key given as a value and no file is the launcher's in the record,
    /// with its entry count, and so is the selected backend's store URL; the
    /// binding does not tell flag from environment.
    #[test]
    fn secret_sources_name_a_value_given_key_as_the_launchers() {
        use smg::server::posture::SecretSource;
        let none = Router::secret_files(None, None, None);
        let sources = Router::secret_sources(&none, true, 3, 2, true, false);
        assert_eq!(sources.api_key, Some(SecretSource::Launcher));
        assert_eq!(sources.postgres_db_url, Some(SecretSource::Launcher));
        assert!(
            sources.redis_url.is_none(),
            "the other backend's URL is not given"
        );
        assert_eq!(sources.tenant_api_keys, Some((SecretSource::Launcher, 3)));
        assert_eq!(
            sources.control_plane_api_keys,
            Some((SecretSource::Launcher, 2))
        );
        assert!(Router::secret_sources(&none, false, 0, 0, false, false)
            .api_key
            .is_none());
    }

    /// A path written under a temporary directory, for the key-file tests.
    fn key_file(dir: &tempfile::TempDir, name: &str, content: &str) -> String {
        let path = dir.path().join(name);
        std::fs::write(&path, content).expect("the file written");
        path.display().to_string()
    }

    /// A key file keyword alone is read: the shared key as its file's one
    /// line, the tenant and control-plane keys as entries with blank and
    /// comment lines skipped; the control-plane entries join the launcher's
    /// auth config, or one with its defaults. Without a file the values
    /// pass as given.
    #[test]
    fn key_files_are_read_by_the_binding() {
        let dir = tempfile::tempdir().expect("a directory");
        let api_key = key_file(&dir, "api-key", "file-shared-key\n");
        let tenants = key_file(
            &dir,
            "tenants",
            "# the tenants\n\nred:file-red\n  blue : file-blue  \n",
        );
        let operators = key_file(
            &dir,
            "control-plane-keys",
            "ops:Ops:admin:file-ops-key\nro:Read:user:file-ro-key\n",
        );
        let read = Router::read_key_files(
            None,
            Some(api_key.as_str()),
            vec![],
            Some(tenants.as_str()),
            None,
            Some(operators.as_str()),
        )
        .expect("the files read");
        assert_eq!(read.api_key.as_deref(), Some("file-shared-key"));
        assert_eq!(
            read.tenant_api_keys,
            vec![
                ("red".to_string(), "file-red".to_string()),
                ("blue".to_string(), "file-blue".to_string()),
            ]
        );
        let auth = read
            .control_plane_auth
            .expect("an auth config from the file alone");
        assert_eq!(auth.api_keys.len(), 2);
        assert_eq!(
            (
                auth.api_keys[0].id.as_str(),
                auth.api_keys[0].name.as_str(),
                auth.api_keys[0].key.as_str(),
                auth.api_keys[0].role.clone(),
            ),
            ("ops", "Ops", "file-ops-key", PyRole::Admin)
        );
        assert_eq!(auth.api_keys[1].role, PyRole::User);
        assert!(
            !auth.audit_enabled,
            "the defaults when the launcher built none"
        );

        let launcher = PyControlPlaneAuthConfig {
            jwt: None,
            api_keys: vec![],
            audit_enabled: true,
        };
        let read = Router::read_key_files(
            None,
            None,
            vec![],
            None,
            Some(launcher),
            Some(operators.as_str()),
        )
        .expect("the file read into the launcher's config");
        let auth = read.control_plane_auth.expect("kept");
        assert!(auth.audit_enabled, "the launcher's setting stands");
        assert_eq!(auth.api_keys.len(), 2);

        let read = Router::read_key_files(
            Some("k".to_string()),
            None,
            vec![("t".to_string(), "k2".to_string())],
            None,
            None,
            None,
        )
        .expect("no file");
        assert_eq!(read.api_key.as_deref(), Some("k"));
        assert_eq!(read.tenant_api_keys.len(), 1);
        assert!(read.control_plane_auth.is_none());
    }

    /// The shared key beside its file is taken when the file holds it.
    #[test]
    fn a_shared_key_beside_its_file_is_taken_when_the_file_holds_it() {
        let dir = tempfile::tempdir().expect("a directory");
        let api_key = key_file(&dir, "api-key", "file-shared-key\n");
        let read = Router::read_key_files(
            Some("file-shared-key".to_string()),
            Some(api_key.as_str()),
            vec![],
            None,
            None,
            None,
        )
        .expect("the file holds the key");
        assert_eq!(read.api_key.as_deref(), Some("file-shared-key"));
    }

    /// A value and a file for one key are refused as given twice (the
    /// shared key, by its file's path, when they differ); a file the reader
    /// refuses, or a bad entry, is refused under the file's setting and
    /// path; no refusal carries a key.
    #[test]
    fn a_key_given_twice_or_a_bad_key_file_is_refused() {
        let dir = tempfile::tempdir().expect("a directory");
        let api_key = key_file(&dir, "api-key", "file-shared-key\n");
        let err = Router::read_key_files(
            Some("k".to_string()),
            Some(api_key.as_str()),
            vec![],
            None,
            None,
            None,
        )
        .expect_err("the file holds another key");
        assert_eq!(
            err,
            format!(
                "api_key_file {api_key} no longer holds the api_key read from it; \
                 check the file and start again"
            )
        );
        let err = Router::read_key_files(
            None,
            None,
            vec![("t".to_string(), "k".to_string())],
            Some(api_key.as_str()),
            None,
            None,
        )
        .expect_err("given twice");
        assert!(
            err.starts_with("tenant_api_keys and tenant_api_keys_file"),
            "{err}"
        );
        let launcher = PyControlPlaneAuthConfig {
            jwt: None,
            api_keys: vec![PyApiKeyEntry {
                id: "a".to_string(),
                name: "A".to_string(),
                key: "k".to_string(),
                role: PyRole::Admin,
            }],
            audit_enabled: false,
        };
        let err = Router::read_key_files(
            None,
            None,
            vec![],
            None,
            Some(launcher),
            Some(api_key.as_str()),
        )
        .expect_err("given twice");
        assert!(
            err.starts_with("control_plane_auth.api_keys and control_plane_api_keys_file"),
            "{err}"
        );

        let empty = key_file(&dir, "empty", "");
        let err = Router::read_key_files(None, Some(empty.as_str()), vec![], None, None, None)
            .expect_err("an empty file");
        assert!(
            err.contains("api-key-file")
                && err.contains(&empty)
                && err.contains("the file is empty"),
            "{err}"
        );
        let bad = key_file(&dir, "operators", "ops:Ops:owner:file-ops-key\n");
        let err = Router::read_key_files(None, None, vec![], None, None, Some(bad.as_str()))
            .expect_err("a bad role");
        assert!(
            err.contains("control-plane-api-keys-file")
                && err.contains(&bad)
                && err.contains("the role must be 'admin' or 'user'"),
            "{err}"
        );
        assert!(!err.contains("file-ops-key"), "{err}");
    }

    /// The join peers parse the same from a comma list and from separate
    /// values, and an empty entry is refused rather than dropped.
    #[test]
    fn mesh_peer_urls_split_on_commas_and_refuse_an_empty_entry() {
        let separate =
            Router::parse_mesh_peer_urls(&["10.0.0.1:1".to_string(), "10.0.0.2:2".to_string()])
                .expect("two entries");
        let comma = Router::parse_mesh_peer_urls(&["10.0.0.1:1,10.0.0.2:2".to_string()])
            .expect("a comma list");
        assert_eq!(separate, comma);
        assert_eq!(separate.len(), 2);
        let named = ["smg-1.smg:1,10.0.0.2:2".to_string()];
        assert_eq!(
            Router::parse_mesh_peer_urls(&named),
            Ok(vec!["10.0.0.2:2".parse().unwrap()])
        );
        assert_eq!(Router::mesh_peer_names(&named), ["smg-1.smg:1"]);
        for bad in [
            vec![String::new()],
            vec!["10.0.0.1:1,".to_string()],
            vec!["10.0.0.1:1".to_string(), " ".to_string()],
        ] {
            let err = Router::parse_mesh_peer_urls(&bad).expect_err("an empty entry is refused");
            assert!(err.contains("is empty"), "{bad:?}: {err}");
        }
        let err = Router::parse_mesh_peer_urls(&["not-an-address".to_string()])
            .expect_err("a bad entry is refused");
        assert!(
            err.contains("Invalid mesh peer URL 'not-an-address'"),
            "{err}"
        );
    }

    #[test]
    fn effective_connection_mode_reads_active_routing_mode_urls() {
        let http_pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["http://decode:8001".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(
            Router::effective_connection_mode(&http_pd, false, None),
            ConnectionMode::Http
        );

        let zmq_epd = RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("tcp://127.0.0.1:5555".to_string(), None)],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(
            Router::effective_connection_mode(&zmq_epd, true, None),
            ConnectionMode::Zmq
        );
        assert_eq!(
            Router::effective_connection_mode(&zmq_epd, true, Some(&BackendType::Sglang)),
            ConnectionMode::Grpc
        );
    }
}
