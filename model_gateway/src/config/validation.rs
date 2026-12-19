use std::{
    net::{IpAddr, SocketAddr},
    path::Path,
    time::Duration,
};

use axum::http::{uri::Authority, HeaderName, HeaderValue, Uri};
use sha2::{Digest, Sha256};
#[cfg(test)]
use smg_worker::identity::url_door::listed_worker_url_refusal;
use smg_worker::{
    identity::{
        basic::ConnectionMode,
        endpoint::Endpoint,
        url_door::{worker_url_refusal, worker_url_refusal_under, DoorSettings, UrlRefusal},
    },
    load::monitor::LEAST_POLL_INTERVAL,
};
use tokio::sync::Semaphore;

use super::*;
use crate::{
    middleware::scheduler, policies::cost as selection_cost,
    routers::grpc::regular::symphony::check_names, tenant::MAX_TENANT_ID_LEN,
};

/// Keep the credential names barred from `routing_key_override.headers` in sync with
/// Grand Central's `DENIED_HEADERS` for policy specs.
const DENIED_HEADERS: [&str; 7] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
];

/// Pass `(field, flag, port)` in configuration order. Report the first collision under the
/// later field with both flags, before a partial startup can expose the first listener.
fn validate_distinct_listener_ports(listeners: &[(&str, &str, u16)]) -> ConfigResult<()> {
    for (i, (field, flag, port)) in listeners.iter().enumerate() {
        if let Some((_, other_flag, _)) = listeners[..i].iter().find(|(_, _, p)| p == port) {
            return Err(ConfigError::invalid_value(
                *field,
                port,
                format!(
                    "{flag} and {other_flag} are both {port}; each listener needs its own port"
                ),
            ));
        }
    }
    Ok(())
}

/// Mesh settings live outside `RouterConfig`. When mesh is configured, check its port
/// in `server::startup`, the common entry point for CLI, Python and library callers.
pub fn validate_mesh_listener_port(
    mesh_port: u16,
    port: u16,
    metrics_port: Option<u16>,
    health_check_port: Option<u16>,
    admin_port: Option<u16>,
) -> ConfigResult<()> {
    let listeners = [
        Some(("port", "--port", port)),
        metrics_port.map(|port| ("metrics.port", "--prometheus-port", port)),
        health_check_port.map(|port| ("health_check_port", "--health-check-port", port)),
        admin_port.map(|port| ("admin_port", "--admin-port", port)),
        Some(("mesh_port", "--mesh-port", mesh_port)),
    ];
    let listeners: Vec<_> = listeners.into_iter().flatten().collect();
    validate_distinct_listener_ports(&listeners)
}

/// Hub IDs have the form `owner/name`. An existing local path takes precedence.
fn names_a_local_path(source: &str) -> bool {
    source.starts_with('/')
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with('~')
        || source.matches('/').count() > 1
        || Path::new(source).exists()
}

/// The connection mode reflects startup URLs alone. IGW may accept a `grpc://` URL
/// via `POST /workers`, and discovery may add bare `host:port` addresses whose mode
/// is probed at registration.
fn a_grpc_worker_may_register(config: &RouterConfig) -> bool {
    if config.connection_mode == ConnectionMode::Grpc
        || config.enable_igw
        || config.discovery.is_some()
    {
        return true;
    }
    let grpc = |url: &str| url.starts_with("grpc://");
    match &config.mode {
        RoutingMode::Regular { worker_urls } => worker_urls.iter().any(|url| grpc(url)),
        RoutingMode::PrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        }
        | RoutingMode::EncodePrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        } => {
            prefill_urls.iter().any(|(url, _)| grpc(url)) || decode_urls.iter().any(|url| grpc(url))
        }
        // External providers: no worker of ours registers.
        RoutingMode::OpenAI { .. } | RoutingMode::Anthropic { .. } | RoutingMode::Gemini { .. } => {
            false
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SourceProblem {
    Missing,
    Unusable(String),
}

impl SourceProblem {
    fn reason(self) -> String {
        match self {
            Self::Missing => "does not exist".to_string(),
            Self::Unusable(reason) => reason,
        }
    }
}

fn local_tokenizer_source_error(path: &Path) -> Result<(), SourceProblem> {
    let unusable = |reason: String| SourceProblem::Unusable(reason);
    let metadata = std::fs::metadata(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => SourceProblem::Missing,
        _ => unusable(format!("cannot be read: {error}")),
    })?;
    if !metadata.is_dir() {
        std::fs::File::open(path).map_err(|error| unusable(format!("cannot be read: {error}")))?;
        if metadata.len() == 0 {
            return Err(unusable("is empty".to_string()));
        }
        return Ok(());
    }
    let mut entries =
        std::fs::read_dir(path).map_err(|error| unusable(format!("cannot be read: {error}")))?;
    // Match the loader's layouts. A vocab.json file needs merges.txt.
    let holds_a_tokenizer = entries.any(|entry| {
        entry.is_ok_and(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name == "tokenizer.json"
                || name == "tekken.json"
                || name == "tiktoken.model"
                || name.ends_with(".tiktoken")
        })
    }) || (path.join("vocab.json").is_file()
        && path.join("merges.txt").is_file());
    if holds_a_tokenizer {
        Ok(())
    } else {
        Err(unusable(
            "contains no tokenizer file (tokenizer.json, tekken.json, tiktoken.model, *.tiktoken, or vocab.json with merges.txt)"
                .to_string(),
        ))
    }
}

fn text_file_error(path: &Path) -> Result<(), String> {
    let metadata = std::fs::metadata(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => "does not exist".to_string(),
        _ => format!("cannot be read: {error}"),
    })?;
    if metadata.is_dir() {
        return Err("is a directory, not a file".to_string());
    }
    let content =
        std::fs::read_to_string(path).map_err(|error| format!("cannot be read: {error}"))?;
    if content.trim().is_empty() {
        return Err("is empty".to_string());
    }
    Ok(())
}

/// An empty name or a colon would corrupt `rl:{counter}:{name}` rate-limit shard keys.
/// Reject both before mesh adapter construction can panic.
pub fn validate_mesh_server_name(name: &str) -> ConfigResult<()> {
    if name.is_empty() || name.contains(':') {
        return Err(ConfigError::invalid_value(
            "mesh_server_name",
            name,
            "must be non-empty and must not contain ':'",
        ));
    }
    Ok(())
}

fn require_positive<T: Default + Ord + std::fmt::Display>(
    field: &str,
    value: T,
) -> ConfigResult<()> {
    if value <= T::default() {
        return Err(ConfigError::invalid_value(field, value, "Must be > 0"));
    }
    Ok(())
}

fn require_at_least_one<T: Copy + Into<f64> + std::fmt::Display>(
    field: &str,
    value: T,
) -> ConfigResult<()> {
    let factor: f64 = value.into();
    if !factor.is_finite() || factor < 1.0 {
        return Err(ConfigError::invalid_value(
            field,
            value,
            "Must be finite and >= 1.0",
        ));
    }
    Ok(())
}

/// Startup and the worker API share the same URL rules. Require an allowed scheme before
/// reserving `url_to_id` because `AddWorker` rewrites schemeless input to a different key.
/// For network URLs, the client's URL parser and the gateway's `Endpoint` must agree on the
/// host and port as written and on the HTTP(S) base for routes. `ipc://` needs a socket path.
pub fn validate_worker_url(url: &str) -> ConfigResult<()> {
    door_answer(worker_url_refusal(url))
}

/// [`validate_worker_url`] under `door` in place of the settings the
/// process's host stated: a start validates its configuration before it
/// states them, and reads them from that configuration.
fn validate_worker_url_under(url: &str, door: DoorSettings) -> ConfigResult<()> {
    door_answer(worker_url_refusal_under(url, door))
}

fn door_answer(refusal: Option<UrlRefusal>) -> ConfigResult<()> {
    match refusal {
        None => Ok(()),
        Some(refusal) => Err(ConfigError::invalid_value(
            "worker_url",
            refusal.named,
            refusal.reason,
        )),
    }
}

/// Return a masked warning only for a parseable `grpc://` URL with userinfo. HTTP sends
/// userinfo as basic auth, but gRPC uses only the host and port. Otherwise valid URLs stay
/// accepted. Log once after startup installs the subscriber (validation runs earlier) or
/// when the add-worker route registers the worker.
pub fn unused_credentials_warning(url: &str) -> Option<String> {
    let endpoint = Endpoint::parse(url).ok()?;
    (url.starts_with("grpc://") && endpoint.has_credentials()).then(|| {
        format!(
            "worker URL {} carries userinfo, which is not sent to a gRPC worker: the gateway's \
             channel names the host and port alone",
            endpoint.redacted()
        )
    })
}

/// Collect [`unused_credentials_warning`] results in configured worker URL order.
pub fn unused_credentials_warnings(mode: &RoutingMode) -> Vec<String> {
    let urls: Vec<&str> = match mode {
        RoutingMode::Regular { worker_urls }
        | RoutingMode::OpenAI { worker_urls }
        | RoutingMode::Anthropic { worker_urls }
        | RoutingMode::Gemini { worker_urls } => worker_urls.iter().map(String::as_str).collect(),
        RoutingMode::PrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        } => prefill_urls
            .iter()
            .map(|(url, _)| url.as_str())
            .chain(decode_urls.iter().map(String::as_str))
            .collect(),
        RoutingMode::EncodePrefillDecode {
            encode_urls,
            prefill_urls,
            decode_urls,
            ..
        } => encode_urls
            .iter()
            .chain(prefill_urls.iter())
            .map(|(url, _)| url.as_str())
            .chain(decode_urls.iter().map(String::as_str))
            .collect(),
    };
    urls.into_iter()
        .filter_map(unused_credentials_warning)
        .collect()
}

/// The validator checks encode policies in EPD mode. The Python binding uses the
/// same list even for an encode policy supplied outside EPD.
pub fn validate_encode_policy(policy: &PolicyConfig) -> ConfigResult<()> {
    match policy {
        PolicyConfig::Random | PolicyConfig::RoundRobin | PolicyConfig::ConsistentHashing => Ok(()),
        _ => Err(ConfigError::invalid_value(
            "encode_policy",
            policy.name(),
            "expected random, round_robin or consistent_hashing",
        )),
    }
}

/// HTTP, metrics, probe, admin and mesh listeners share this rule. Bind to an IP literal,
/// with optional brackets around IPv6. Hostnames are invalid.
pub fn parse_bind_host(host: &str) -> Result<IpAddr, String> {
    let bare = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    bare.parse::<IpAddr>().map_err(|_| {
        format!(
            "invalid bind host '{host}': expected an IP address such as \
             0.0.0.0, ::, [::] or [fd00::1]"
        )
    })
}

/// Accepts the same host spellings as [`parse_bind_host`].
pub fn bind_socket_addr(host: &str, port: u16) -> Result<SocketAddr, String> {
    parse_bind_host(host).map(|ip| SocketAddr::new(ip, port))
}

/// Workers connect directly to the RDMA metadata address (`--rdma-listen-ip` or
/// `SMG_RDMA_LISTEN_IP`). Apart from surrounding whitespace, it must be a bare
/// IPv4 or IPv6 literal without brackets or a port.
pub(crate) fn parse_listen_ip(value: &str) -> Result<IpAddr, String> {
    value.trim().parse::<IpAddr>().map_err(|_| {
        format!("invalid listen IP '{value}': expected an IP address such as 10.0.0.7 or fd00::1")
    })
}

/// This fixed ceiling catches typos in `runtime_worker_threads` before allocating stacks.
/// It allows for large hosts and stays the same under cgroup CPU quotas.
pub const RUNTIME_WORKER_THREADS_CEILING: usize = 4096;

/// Warn above this many threads per available CPU. Blocking handlers can justify
/// oversubscription, so a host's CPU quota must not veto an explicit count.
pub const RUNTIME_WORKER_THREADS_PER_CPU: usize = 4;

/// Warn when an explicit count exceeds [`RUNTIME_WORKER_THREADS_PER_CPU`] times
/// the available CPUs. Count at least one CPU, as [`available_cpus`] does on failure.
pub fn runtime_worker_threads_oversubscription(threads: usize, cpus: usize) -> Option<String> {
    let advised = cpus.max(1).saturating_mul(RUNTIME_WORKER_THREADS_PER_CPU);
    (threads > advised).then(|| {
        format!(
            "runtime_worker_threads {threads} is above {advised}, \
             {RUNTIME_WORKER_THREADS_PER_CPU} x the {cpus} CPUs available to this process: a \
             worker thread beyond the CPUs only waits for one and costs its stack"
        )
    })
}

pub fn dp_aware_deprecation_warning(dp_aware: bool) -> Option<String> {
    dp_aware.then(|| {
        "dp_aware (--dp-aware) is deprecated and does nothing. Registration exposes one worker per rank \
         by default. Set --prefill-dp-aware, --decode-dp-aware or --encode-dp-aware to false to group that role."
            .to_string()
    })
}

pub fn dp_minimum_tokens_scheduler_scope_warning(
    dp_minimum_tokens_scheduler: bool,
) -> Option<String> {
    dp_minimum_tokens_scheduler.then(|| {
        "dp_minimum_tokens_scheduler chooses nothing for an engine registered as separate rank \
         workers: the routing policy picks the rank; the scheduler applies to the HTTP \
         prefill-decode router for an engine registered as one worker"
            .to_string()
    })
}

/// Match the runtime's default parallelism, including CPU affinity and cgroup quotas.
/// Fall back to one CPU if the count is unavailable.
pub fn available_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Check `RouterConfig` uniformly across CLI, file, binding and library inputs.
/// Leave checks for CLI values outside `RouterConfig` to the CLI.
pub(crate) struct ConfigValidator;
impl ConfigValidator {
    fn validate_routing_shapes(config: &RouterConfig, door: DoorSettings) -> ConfigResult<()> {
        Self::validate_mode(&config.mode, door)?;
        if config.is_sglang_epd()
            && (config.enable_igw
                || config.connection_mode != ConnectionMode::Grpc
                || matches!(
                    &config.mode,
                    RoutingMode::EncodePrefillDecode {
                        encode_urls,
                        prefill_urls,
                        decode_urls,
                        ..
                    } if encode_urls
                        .iter()
                        .any(|(url, _)| url.starts_with("ipc://") || url.starts_with("tcp://"))
                        || encode_urls
                            .iter()
                            .map(|(url, _)| url.as_str())
                            .chain(prefill_urls.iter().map(|(url, _)| url.as_str()))
                            .chain(decode_urls.iter().map(String::as_str))
                            .any(|url| url.starts_with("https://"))
                ))
        {
            return Err(ConfigError::ValidationFailed {
                reason: "SGLang prepared-input EPD requires plain gRPC/HTTP E/P/D routing (no https://, ipc:// or tcp:// encoder, or IGW)".into(),
            });
        }
        bounds::validate(config)?;
        Self::validate_policy(&config.policy)?;
        Self::validate_routing_key_headers(config)?;
        Self::validate_cache_boundaries(&config.cache_boundaries)
    }

    /// Match the CLI bounds. Both overload checks use `>=`, so zero would exclude every worker.
    fn validate_overload_thresholds(config: &RouterConfig) -> ConfigResult<()> {
        if config.worker_overload_waiting_requests == Some(0) {
            return Err(ConfigError::invalid_value(
                "worker_overload_waiting_requests",
                "0",
                "Must be >= 1 (0 would mark every worker overloaded)",
            ));
        }
        if let Some(threshold) = config.worker_overload_token_usage {
            if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
                return Err(ConfigError::invalid_value(
                    "worker_overload_token_usage",
                    threshold,
                    "Must be a fraction in (0.0, 1.0]",
                ));
            }
        }
        Ok(())
    }

    /// Run these checks first in [`Self::validate`] and alone for `--print-policy-spec` on
    /// a routing-only configuration. They read no files. Startup checks the Consul address
    /// and environment when it resolves discovery settings.
    pub(crate) fn validate_routing(config: &RouterConfig) -> ConfigResult<()> {
        // The settings that dial `grpcs://` workers are files, which a
        // start reads and this does not: a `grpcs://` worker passes here,
        // and a start asks for the files. The switch is of the routing
        // part, so under it a worker of another scheme is refused here as
        // a start refuses it.
        let door = DoorSettings {
            grpcs: true,
            tls_only: config.require_peer_tls,
        };
        Self::validate_routing_at(config, door)
    }

    /// [`Self::validate_routing`], with the worker URLs asked at `door`: a
    /// start asks them at the door its own settings open.
    fn validate_routing_at(config: &RouterConfig, door: DoorSettings) -> ConfigResult<()> {
        Self::validate_routing_shapes(config, door)?;
        Self::validate_overload_thresholds(config)?;
        Self::validate_tenant_resolution(config)?;
        if let Some(discovery) = &config.discovery {
            Self::validate_discovery(discovery, &config.mode)?;
        }
        Self::validate_compatibility(config)
    }

    pub(crate) fn validate(config: &RouterConfig) -> ConfigResult<()> {
        Self::validate_peer_tls_switch(config, &|name| std::env::var(name).ok())?;
        // Refuses an unloaded spec path before validate_scheduler_beside_a_waiting_pair reads it.
        Self::validate_routing_at(config, config.door_settings())?;
        Self::validate_server_settings(config)?;
        Self::validate_server_tls(config)?;
        Self::validate_cors_allowed_origins(config)?;
        Self::validate_value_shapes(config)?;
        Self::validate_log_dir(config)?;
        Self::validate_access_log_fields(config)?;
        Self::validate_storage_context_headers(config)?;
        Self::validate_tenant_api_keys(config)?;
        Self::validate_memory_history(config)?;
        Self::validate_model_aliases(config)?;
        check_names(
            config.tool_call_parser.as_deref(),
            config.reasoning_parser.as_deref(),
        )
        .map_err(|error| ConfigError::ValidationFailed {
            reason: error.to_string(),
        })?;
        Self::validate_scheduler_beside_a_waiting_pair(config)?;
        Self::validate_rl(config)?;
        Self::validate_prefill_admission_beside_a_spec(config)?;
        Self::validate_prefill_admission(config)?;
        Self::validate_priority_scheduler(config)?;

        if let Some(metrics) = &config.metrics {
            Self::validate_metrics(metrics)?;
        }

        if let Some(trace_config) = &config.trace_config {
            Self::validate_trace(trace_config)?;
        }

        let retry_cfg = config.effective_retry_config();
        let cb_cfg = config.effective_circuit_breaker_config();
        Self::validate_retry(&retry_cfg)?;
        Self::validate_circuit_breaker(
            [
                "circuit_breaker.failure_threshold",
                "circuit_breaker.success_threshold",
                "circuit_breaker.timeout_duration_secs",
                "circuit_breaker.window_duration_secs",
            ],
            &cb_cfg,
        )?;
        Self::validate_health_check(&config.health_check)?;

        if config.history_backend == HistoryBackend::Oracle {
            if config.oracle.is_none() {
                return Err(ConfigError::MissingRequired {
                    field: "oracle".to_string(),
                });
            }
            if let Some(oracle) = &config.oracle {
                Self::validate_oracle(oracle)?;
            }
        }
        // Bindings and direct callers can bypass CLI pool and timeout checks. Zero days of Redis
        // retention would expire records on write. Leave socket paths and key=value strings to
        // the drivers here. The CLI keeps its URL check.
        if config.history_backend == HistoryBackend::Redis {
            if let Some(redis) = &config.redis {
                redis
                    .validate_bounds()
                    .map_err(|reason| ConfigError::ValidationFailed { reason })?;
            }
        }
        if config.history_backend == HistoryBackend::Postgres {
            if let Some(postgres) = &config.postgres {
                postgres
                    .validate_bounds()
                    .map_err(|reason| ConfigError::ValidationFailed { reason })?;
            }
        }

        Self::validate_tokenizer_cache(&config.tokenizer_cache)?;
        Self::validate_tokenizer_sources(config)?;

        Ok(())
    }

    fn validate_server_tls(config: &RouterConfig) -> ConfigResult<()> {
        let has_cert = config.server_cert.is_some();
        let has_key = config.server_key.is_some();
        if has_cert != has_key {
            return Err(ConfigError::ValidationFailed {
                reason: "Both --tls-cert-path and --tls-key-path must be specified together"
                    .to_string(),
            });
        }
        let has_server_tls = has_cert && has_key;
        if let Some(client_tls) = config.server_client_tls.as_deref() {
            if !client_tls.ca_paths.is_empty() && client_tls.ca_certs.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason:
                        "--tls-client-ca-paths was specified without loaded client CA certificates"
                            .to_string(),
                });
            }
            if !client_tls.ca_certs.is_empty() && !has_server_tls {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--tls-client-ca-paths requires --tls-cert-path and --tls-key-path"
                        .to_string(),
                });
            }
            if client_tls.auth_mode.is_some() && client_tls.ca_certs.is_empty() {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--tls-client-auth requires --tls-client-ca-paths".to_string(),
                });
            }
        }
        // The listener's peer rules are read from files and watched there:
        // the certificate, the key and the client CA certificates by their
        // paths, and a name to hold a client to. Rules set beside less
        // would leave the listener under its other TLS settings, with no
        // name and no serial checked.
        if config.server_peer_rules.is_some() && config.listener_peer_tls().is_none() {
            return Err(ConfigError::IncompatibleConfig {
                reason: "the peer rules of the HTTPS listener's clients need the listener's \
                         certificate, its key and the client CA certificates as file paths \
                         (--tls-cert-path, --tls-key-path, --tls-client-ca-paths) and a name \
                         (--tls-client-peer-names)"
                    .to_string(),
            });
        }
        Ok(())
    }

    /// The priority scheduler already queues requests by class, so `RouterConfig::stage_table`
    /// rules out policy holds. Reject the scheduler here if Grand Central plans a pair from
    /// gateway flags (PD, EPD or IGW) and the pair can wait. This check reads no files.
    /// A prefill cap can queue a pair. Decode admission can hold a dispatch over gRPC or ZMQ,
    /// or in IGW, unless disabled or the wait is zero. At zero it refuses dispatch immediately
    /// when the window is full.
    /// A loaded spec or controller address bypasses this check. Decode admission still follows
    /// the flags in either case, so a request may wait twice. A path alone leaves the flags in
    /// force, but [`Self::validate_policy_document`] rejects an unloaded path during validation.
    /// Run this before `validate_prefill_admission` so the pair conflict takes precedence.
    /// With Grand Central off, the separate prefill check still rejects a cap with the scheduler.
    pub(crate) fn validate_scheduler_beside_a_waiting_pair(
        config: &RouterConfig,
    ) -> ConfigResult<()> {
        let from_elsewhere = config.policy_spec.is_some() || config.grand_central_address.is_some();
        if !config.priority_scheduler_enabled || from_elsewhere || !config.engine_decides() {
            return Ok(());
        }
        let pair_mode = matches!(
            config.mode,
            RoutingMode::PrefillDecode { .. } | RoutingMode::EncodePrefillDecode { .. }
        );
        if !pair_mode && !config.enable_igw {
            return Ok(());
        }
        let decodes_wait = !config.disable_pd_admission
            && config.pd_admission_wait_secs > 0
            && (config.enable_igw || config.connection_mode != ConnectionMode::Http);
        let capped = config.prefill_max_inflight_requests_per_worker > 0;
        // Startup builds the cap's queue in every mode, and IGW pair routers can use it.
        // Outside pair mode, name a waiting decode first because prefill admission
        // independently rejects the cap there.
        let waits = if capped && (pair_mode || !decodes_wait) {
            "--prefill-max-inflight-requests-per-worker sets a prefill cap"
        } else if decodes_wait {
            "the decode admission holds a dispatch for --pd-admission-wait-secs, as it does for a pair over gRPC or ZMQ and in a gateway of many routers"
        } else {
            return Ok(());
        };
        Err(ConfigError::invalid_value(
            "priority_scheduler_enabled",
            true,
            format!(
                "--priority-scheduler-enabled is refused together with --grand-central on where this gateway's flags make a pair wait, and here {waits}. A request waits in one hold alone. Switch the scheduler off; or set no prefill cap and state --disable-pd-admission or --pd-admission-wait-secs 0; or write a policy spec (--policy-spec) whose admission holds requests by priority in its `queues`, in the scheduler's place"
            ),
        ))
    }

    /// A supplied spec holds a pair in a queue of its admission's scheduler, so the gateway's own
    /// prefill admission is refused beside one. A path alone leaves the flags' spec in force.
    pub(crate) fn validate_prefill_admission_beside_a_spec(
        config: &RouterConfig,
    ) -> ConfigResult<()> {
        if config.policy_spec.is_none() {
            return Ok(());
        }
        let cap = config.prefill_max_inflight_requests_per_worker;
        let (field, value) = if cap > 0 {
            ("prefill_max_inflight_requests_per_worker", cap.to_string())
        } else if let Some(size) = config.prefill_queue_size {
            ("prefill_queue_size", size.to_string())
        } else if let Some(secs) = config.prefill_queue_timeout_secs {
            ("prefill_queue_timeout_secs", secs.to_string())
        } else {
            return Ok(());
        };
        let flag = field.replace('_', "-");
        Err(ConfigError::invalid_value(
            field,
            value,
            format!(
                "--{flag} is refused beside a policy spec (--policy-spec). A request waits in one place only, the queue of an admission's scheduler, and the gateway's own prefill admission would be a second place. Remove --prefill-max-inflight-requests-per-worker, --prefill-queue-size and --prefill-queue-timeout-secs; in the spec, write the cap as a load limit of the `prefill` role on `sent.requests`, and the wait as a queue of that admission's `scheduler`. That load limit is not a strict cap on requests in flight: it counts a send until its request ends or its worker's report states it, so more requests than the limit can prefill on one worker at once. Where the cap must be strict, keep the three flags and state no --policy-spec"
            ),
        ))
    }

    fn validate_prefill_admission(config: &RouterConfig) -> ConfigResult<()> {
        if config.prefill_max_inflight_requests_per_worker <= 0 {
            if config.prefill_queue_size.is_some() || config.prefill_queue_timeout_secs.is_some() {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "Prefill queue options require --prefill-max-inflight-requests-per-worker to be positive".to_string(),
                });
            }
            return Ok(());
        }

        if !matches!(
            config.mode,
            RoutingMode::PrefillDecode { .. } | RoutingMode::EncodePrefillDecode { .. }
        ) {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Prefill admission is only supported in PD or EPD mode".to_string(),
            });
        }

        if config.priority_scheduler_enabled {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Prefill admission cannot be combined with --priority-scheduler-enabled"
                    .to_string(),
            });
        }

        if config.effective_prefill_queue_size() > 0
            && config.effective_prefill_queue_timeout_secs() == 0
        {
            return Err(ConfigError::invalid_value(
                "prefill_queue_timeout_secs",
                "0",
                "Must be > 0 when the Prefill queue is enabled",
            ));
        }

        Ok(())
    }

    /// When enabled, require one of the four classes as the default maximum and readable,
    /// valid YAML if supplied. Reject unknown YAML keys. As with `tenant_rate_limit_config`,
    /// report the invalid field at startup to avoid applying a different policy or falling
    /// back to legacy admission. With the scheduler off, read neither setting.
    fn validate_priority_scheduler(config: &RouterConfig) -> ConfigResult<()> {
        if !config.priority_scheduler_enabled {
            return Ok(());
        }
        scheduler::settings_from_config(config)
            .map(drop)
            .map_err(|e| ConfigError::invalid_value(e.field, e.value, e.reason))
    }

    fn validate_model_aliases(config: &RouterConfig) -> ConfigResult<()> {
        for (alias, canonical) in &config.model_aliases {
            if alias.is_empty() || canonical.is_empty() {
                return Err(ConfigError::invalid_value(
                    "model_aliases",
                    format!("{alias}={canonical}"),
                    "Alias and canonical model ID must be non-empty",
                ));
            }
            if alias == canonical {
                return Err(ConfigError::invalid_value(
                    "model_aliases",
                    alias,
                    "Alias must differ from the canonical model ID",
                ));
            }
        }

        Ok(())
    }

    fn validate_value_shapes(config: &RouterConfig) -> ConfigResult<()> {
        let invalid = |field: &str, value: &str, reason: &str| {
            ConfigError::invalid_value(field, value, reason)
        };
        for (field, count) in [
            ("engine_count", config.engine_count),
            ("zmq_engine_count", config.zmq_engine_count),
            ("decode_zmq_engine_count", config.decode_zmq_engine_count),
            ("prefill_engine_count", config.prefill_engine_count),
            ("decode_engine_count", config.decode_engine_count),
            ("encode_engine_count", config.encode_engine_count),
        ] {
            if let Some(count) = count {
                require_positive(field, count)?;
            }
        }
        for (field, count, legacy, old) in [
            (
                "engine_count",
                config.engine_count,
                "zmq_engine_count",
                config.zmq_engine_count,
            ),
            (
                "decode_engine_count",
                config.decode_engine_count,
                "decode_zmq_engine_count",
                config.decode_zmq_engine_count,
            ),
        ] {
            if let (Some(value), Some(_)) = (count, old) {
                return Err(ConfigError::invalid_value(
                    field,
                    value,
                    format!("also set through {legacy}"),
                ));
            }
        }
        for name in config.request_id_headers.iter().flatten() {
            if HeaderName::try_from(name.as_str()).is_err() {
                return Err(invalid(
                    "request_id_headers",
                    name,
                    "not a valid HTTP header name: it could never match a request",
                ));
            }
        }
        if let Some(key) = &config.api_key {
            if key.trim().is_empty() {
                return Err(invalid(
                    "api_key",
                    "",
                    "an empty credential would switch authentication on with a key nothing can present",
                ));
            }
        }
        Ok(())
    }

    fn validate_storage_context_headers(config: &RouterConfig) -> ConfigResult<()> {
        let mut seen_context_keys = std::collections::HashSet::new();

        for (header_name, context_key) in &config.storage_context_headers {
            let header_name = header_name.trim();
            let context_key = context_key.trim();

            if header_name.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "storage_context_headers must not contain empty header names"
                        .to_string(),
                });
            }

            if HeaderName::try_from(header_name).is_err() {
                return Err(ConfigError::invalid_value(
                    "storage_context_headers",
                    header_name,
                    "not a valid HTTP header name: it could never match a request",
                ));
            }

            if context_key.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "storage_context_headers must not contain empty context keys"
                        .to_string(),
                });
            }

            if !seen_context_keys.insert(context_key.to_string()) {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "storage_context_headers must not map multiple headers to the same context key: '{context_key}'"
                    ),
                });
            }
        }

        Ok(())
    }

    /// A thread turn sends its client lineage under the first configured name. Provider
    /// paths forward request `Authorization` over the worker key, so using a credential
    /// header can send lineage as a credential and cause the upstream to reject the turn.
    fn validate_routing_key_headers(config: &RouterConfig) -> ConfigResult<()> {
        for name in &config.routing_key_override.headers {
            HeaderName::try_from(name.as_str()).map_err(|e| ConfigError::ValidationFailed {
                reason: format!(
                    "routing_key_override.headers contains an invalid HTTP header name '{name}': {e}"
                ),
            })?;
            if DENIED_HEADERS
                .iter()
                .any(|denied| denied.eq_ignore_ascii_case(name))
            {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "routing_key_override.headers contains the credential header name '{name}': a routing key is never a credential"
                    ),
                });
            }
        }
        Ok(())
    }

    /// The memory history backend's bounds: at least one record of each kind.
    fn validate_memory_history(config: &RouterConfig) -> ConfigResult<()> {
        if let Some(memory) = &config.memory {
            memory
                .validate()
                .map_err(|reason| ConfigError::ValidationFailed { reason })?;
        }
        Ok(())
    }

    /// Each optional field has one column, so a duplicate indicates a configuration mistake.
    fn validate_access_log_fields(config: &RouterConfig) -> ConfigResult<()> {
        let mut seen: Vec<AccessLogField> = Vec::with_capacity(config.access_log_fields.len());
        for field in &config.access_log_fields {
            if seen.contains(field) {
                return Err(ConfigError::invalid_value(
                    "access_log_fields",
                    field,
                    "listed twice",
                ));
            }
            seen.push(*field);
        }
        Ok(())
    }

    fn validate_tenant_resolution(config: &RouterConfig) -> ConfigResult<()> {
        let header_name = config.tenant_resolution.tenant_header_name.trim();
        if header_name.is_empty() {
            return Err(ConfigError::ValidationFailed {
                reason: "tenant_resolution.tenant_header_name must not be empty".to_string(),
            });
        }

        HeaderName::try_from(header_name).map_err(|e| ConfigError::ValidationFailed {
            reason: format!(
                "tenant_resolution.tenant_header_name must be a valid HTTP header name: {e}"
            ),
        })?;

        Ok(())
    }

    fn validate_tenant_api_keys(config: &RouterConfig) -> ConfigResult<()> {
        Self::tenant_credentials(config.api_key.as_deref(), &config.tenant_api_keys)
    }

    /// At startup or reload, check the entire set of keys about to take effect. Each tenant
    /// entry needs a nonempty ID and key without padding. The ID must fit the storage column.
    /// Compare secrets by hash only, including the shared key, and keep raw keys out of
    /// errors. Duplicate secrets could attribute requests to the wrong tenant.
    /// The CLI trims IDs and keys, but config files and bindings can supply untrimmed
    /// `TenantApiKeyEntry` values directly. The ID goes into `auth:<tenant_id>` verbatim.
    /// Padding a key changes its hash and can hide a duplicate.
    pub(crate) fn tenant_credentials(
        api_key: Option<&str>,
        entries: &[TenantApiKeyEntry],
    ) -> ConfigResult<()> {
        fn hash(key: &str) -> [u8; 32] {
            Sha256::digest(key.as_bytes()).into()
        }

        let mut seen: std::collections::HashMap<[u8; 32], String> =
            std::collections::HashMap::new();

        if let Some(api_key) = api_key {
            seen.insert(hash(api_key), "the shared api_key".to_string());
        }

        for entry in entries {
            let trimmed_tenant_id = entry.tenant_id.trim();
            if trimmed_tenant_id.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "tenant_api_keys entries must have a non-empty tenant_id".to_string(),
                });
            }
            if trimmed_tenant_id != entry.tenant_id {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "tenant_api_keys tenant_id '{}' must not have surrounding whitespace",
                        entry.tenant_id
                    ),
                });
            }
            // The canonical key is stored with every response and
            // conversation, in a 255-byte column on the SQL backends.
            if entry.tenant_id.len() > MAX_TENANT_ID_LEN {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "tenant_api_keys tenant_id '{}' is longer than {} bytes",
                        entry.tenant_id, MAX_TENANT_ID_LEN
                    ),
                });
            }
            let trimmed_key = entry.key.trim();
            if trimmed_key.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "tenant_api_keys entry for tenant_id '{}' must have a non-empty key",
                        entry.tenant_id
                    ),
                });
            }
            if trimmed_key != entry.key {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "tenant_api_keys entry for tenant_id '{}' key must not have surrounding whitespace",
                        entry.tenant_id
                    ),
                });
            }

            let label = format!("tenant_id '{}'", entry.tenant_id);
            if let Some(existing) = seen.insert(hash(&entry.key), label.clone()) {
                return Err(ConfigError::ValidationFailed {
                    reason: format!(
                        "duplicate API key value: {label} uses the same credential as {existing}. Each credential must be unique, or requests authenticate as whichever entry is checked last."
                    ),
                });
            }
        }

        Ok(())
    }

    fn validate_oracle(oracle: &OracleConfig) -> ConfigResult<()> {
        if oracle.external_auth {
            if !oracle.username.is_empty() || !oracle.password.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "oracle.username and oracle.password must be empty when oracle.external_auth is true"
                        .to_string(),
                });
            }
        } else {
            if oracle.username.is_empty() {
                return Err(ConfigError::MissingRequired {
                    field: "oracle.username".to_string(),
                });
            }

            if oracle.password.is_empty() {
                return Err(ConfigError::MissingRequired {
                    field: "oracle.password".to_string(),
                });
            }
        }

        if oracle.connect_descriptor.is_empty() {
            return Err(ConfigError::MissingRequired {
                field: "oracle_dsn or oracle_tns_alias".to_string(),
            });
        }

        if oracle.pool_min < 1 {
            return Err(ConfigError::invalid_value(
                "oracle.pool_min",
                oracle.pool_min,
                "Must be at least 1",
            ));
        }

        if oracle.pool_max < oracle.pool_min {
            return Err(ConfigError::invalid_value(
                "oracle.pool_max",
                oracle.pool_max,
                "Must be >= oracle.pool_min",
            ));
        }

        require_positive("oracle.pool_timeout_secs", oracle.pool_timeout_secs)?;

        require_positive("oracle.op_timeout_secs", oracle.op_timeout_secs)?;

        Ok(())
    }

    /// Worker lists may be empty even without discovery because workers can register later.
    fn validate_mode(mode: &RoutingMode, door: DoorSettings) -> ConfigResult<()> {
        match mode {
            RoutingMode::Regular { worker_urls }
            | RoutingMode::OpenAI { worker_urls }
            | RoutingMode::Anthropic { worker_urls }
            | RoutingMode::Gemini { worker_urls } => {
                if !worker_urls.is_empty() {
                    Self::validate_urls(worker_urls, door)?;
                }
            }
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
            } => {
                Self::validate_url_port_urls(prefill_urls, door)?;
                if !decode_urls.is_empty() {
                    Self::validate_urls(decode_urls, door)?;
                }
                Self::validate_bootstrap_ports(prefill_urls)?;

                if let Some(p_policy) = prefill_policy {
                    Self::validate_policy(p_policy)?;
                }
                if let Some(d_policy) = decode_policy {
                    Self::validate_policy(d_policy)?;
                }
            }
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                encode_policy,
                prefill_policy,
                decode_policy,
            } => {
                for urls in [encode_urls, prefill_urls] {
                    Self::validate_url_port_urls(urls, door)?;
                    Self::validate_bootstrap_ports(urls)?;
                }
                if !decode_urls.is_empty() {
                    Self::validate_urls(decode_urls, door)?;
                }
                if let Some(policy) = encode_policy {
                    Self::validate_policy(policy)?;
                    validate_encode_policy(policy)?;
                }
                if let Some(policy) = prefill_policy {
                    Self::validate_policy(policy)?;
                }
                if let Some(policy) = decode_policy {
                    Self::validate_policy(policy)?;
                }
            }
        }
        Ok(())
    }

    fn validate_url_port_urls(
        urls: &[(String, Option<u16>)],
        door: DoorSettings,
    ) -> ConfigResult<()> {
        urls.iter()
            .try_for_each(|(url, _)| validate_worker_url_under(url, door))
    }

    fn validate_bootstrap_ports(urls: &[(String, Option<u16>)]) -> ConfigResult<()> {
        for (_url, port) in urls {
            if let Some(port) = port {
                if *port == 0 {
                    return Err(ConfigError::invalid_value(
                        "bootstrap_port",
                        port,
                        "Port must be between 1 and 65535",
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_policy(policy: &PolicyConfig) -> ConfigResult<()> {
        match policy {
            PolicyConfig::Random
            | PolicyConfig::RoundRobin
            | PolicyConfig::Passthrough
            | PolicyConfig::Manual { .. }
            | PolicyConfig::ConsistentHashing => {}
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold: _,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
                block_size,
                balance_token_usage_threshold,
                overload_token_usage_threshold,
                overlap_decay,
                selection_temperature,
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                selection_policy,
                selection_accounting_ttl_ms: _,
                balance_prefix_margin_tokens: _,
                balance_uncached_credit: _,
            } => {
                Self::validate_cache_boundaries(cache_boundaries)?;

                // Build here so bad names or parameters fail before routing.
                let selection_policy_name = selection_policy
                    .as_deref()
                    .unwrap_or(selection_cost::DEFAULT_POLICY);
                if let Err(err) =
                    selection_cost::build(selection_policy_name, *selection_temperature)
                {
                    return Err(ConfigError::invalid_value(
                        "selection_policy",
                        selection_policy_name,
                        err.to_string(),
                    ));
                }

                require_positive("cache_ttl_secs", *cache_ttl_secs)?;

                if *cache_index == CacheIndexKind::Hash && cache_boundaries.is_empty() {
                    return Err(ConfigError::invalid_value(
                        "cache_index",
                        "hash",
                        "cache_index=hash requires non-empty cache_boundaries",
                    ));
                }

                if !overlap_decay.is_finite() || *overlap_decay < 0.0 {
                    return Err(ConfigError::invalid_value(
                        "overlap_decay",
                        overlap_decay,
                        "Must be finite and >= 0.0 (0.0 disables)",
                    ));
                }

                if !selection_temperature.is_finite() || *selection_temperature < 0.0 {
                    return Err(ConfigError::invalid_value(
                        "selection_temperature",
                        selection_temperature,
                        "Must be finite and >= 0.0 (0.0 is argmax)",
                    ));
                }

                require_positive("block_size", *block_size)?;

                // A sign check misses NaN and positive infinity. Use finite values >= 1 to disable.
                if !balance_token_usage_threshold.is_finite()
                    || *balance_token_usage_threshold <= 0.0
                {
                    return Err(ConfigError::invalid_value(
                        "balance_token_usage_threshold",
                        balance_token_usage_threshold,
                        "Must be finite and > 0.0 (use >= 1.0 to disable)",
                    ));
                }

                if !overload_token_usage_threshold.is_finite()
                    || *overload_token_usage_threshold <= 0.0
                {
                    return Err(ConfigError::invalid_value(
                        "overload_token_usage_threshold",
                        overload_token_usage_threshold,
                        "Must be finite and > 0.0 (use >= 1.0 to disable)",
                    ));
                }

                if !(0.0..=1.0).contains(cache_threshold) {
                    return Err(ConfigError::invalid_value(
                        "cache_threshold",
                        cache_threshold,
                        "Must be between 0.0 and 1.0",
                    ));
                }

                require_at_least_one("balance_rel_threshold", *balance_rel_threshold)?;

                require_positive("eviction_interval_secs", *eviction_interval_secs)?;

                require_positive("max_tree_size", *max_tree_size)?;
            }
            PolicyConfig::PowerOfTwo { .. } => {}
            PolicyConfig::LeastLoad {
                kv_pressure_weight,
                mean_prefill_tokens,
                default_throughput,
            } => {
                if !kv_pressure_weight.is_finite() || *kv_pressure_weight < 0.0 {
                    return Err(ConfigError::invalid_value(
                        "kv_pressure_weight",
                        kv_pressure_weight,
                        "Must be finite and >= 0.0",
                    ));
                }

                require_positive("mean_prefill_tokens", *mean_prefill_tokens)?;

                if !default_throughput.is_finite() || *default_throughput <= 0.0 {
                    return Err(ConfigError::invalid_value(
                        "default_throughput",
                        default_throughput,
                        "Must be finite and > 0.0",
                    ));
                }
            }
            PolicyConfig::Bucket {
                balance_abs_threshold: _,
                balance_rel_threshold,
                bucket_adjust_interval_secs,
            } => {
                require_at_least_one("balance_rel_threshold", *balance_rel_threshold)?;

                if *bucket_adjust_interval_secs < 1 {
                    return Err(ConfigError::invalid_value(
                        "bucket_adjust_interval_secs",
                        bucket_adjust_interval_secs,
                        "Must be >= 1s",
                    ));
                }
                if *bucket_adjust_interval_secs >= 4294967296 {
                    return Err(ConfigError::invalid_value(
                        "bucket_adjust_interval_secs",
                        bucket_adjust_interval_secs,
                        "Must be < 4294967296s",
                    ));
                }
            }
            PolicyConfig::PrefixHash {
                prefix_token_count,
                load_factor,
                balance_abs_threshold: _,
                cache_boundaries,
            } => {
                require_positive("prefix_token_count", *prefix_token_count)?;

                require_at_least_one("load_factor", *load_factor)?;

                Self::validate_cache_boundaries(cache_boundaries)?;
            }
        }
        Ok(())
    }

    fn validate_cache_boundaries(boundaries: &[usize]) -> ConfigResult<()> {
        if boundaries.first() == Some(&0) {
            return Err(ConfigError::invalid_value(
                "cache_boundaries",
                "0",
                "Boundaries must be > 0",
            ));
        }
        if boundaries.windows(2).any(|w| w[0] >= w[1]) {
            return Err(ConfigError::invalid_value(
                "cache_boundaries",
                format!("{boundaries:?}"),
                "Boundaries must be strictly ascending",
            ));
        }
        Ok(())
    }

    fn validate_server_settings(config: &RouterConfig) -> ConfigResult<()> {
        if let Err(reason) = parse_bind_host(&config.host) {
            return Err(ConfigError::invalid_value("host", &config.host, reason));
        }

        // The RDMA lane treats a blank listen IP as unset.
        if let Some(ip) = config
            .rdma_listen_ip
            .as_deref()
            .filter(|ip| !ip.trim().is_empty())
        {
            if let Err(reason) = parse_listen_ip(ip) {
                return Err(ConfigError::invalid_value("rdma_listen_ip", ip, reason));
            }
        }

        if config.port == 0 {
            return Err(ConfigError::invalid_value(
                "port",
                config.port,
                "Port must be > 0",
            ));
        }

        // Configured probes need a stable port. Tests can still pass zero directly to
        // `start_probe_listener` for an ephemeral port.
        if config.health_check_port == Some(0) {
            return Err(ConfigError::invalid_value(
                "health_check_port",
                "0",
                "Port must be > 0 (0 would request an unstable OS-ephemeral port)",
            ));
        }

        if let Some(pd_readiness) = config.pd_readiness {
            if !matches!(
                config.mode,
                RoutingMode::PrefillDecode { .. } | RoutingMode::EncodePrefillDecode { .. }
            ) {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "PD readiness thresholds require --pd-disaggregation or --epd-disaggregation"
                        .to_string(),
                });
            }

            Self::validate_readiness_role("prefill", pd_readiness.prefill)?;
            Self::validate_readiness_role("decode", pd_readiness.decode)?;
        }
        if config.admin_port == Some(0) {
            return Err(ConfigError::invalid_value(
                "admin_port",
                "0",
                "Port must be > 0 (0 would request an unstable OS-ephemeral port)",
            ));
        }
        if let Some(admin_host) = &config.admin_host {
            if config.admin_port.is_none() {
                return Err(ConfigError::invalid_value(
                    "admin_host",
                    admin_host,
                    "--admin-host needs --admin-port: the admin listener exists only \
                             with a port",
                ));
            }
            if let Err(reason) = parse_bind_host(admin_host) {
                return Err(ConfigError::invalid_value("admin_host", admin_host, reason));
            }
        }
        if config.admin_max_connections > 0 && config.admin_port.is_none() {
            return Err(ConfigError::invalid_value(
                "admin_max_connections",
                config.admin_max_connections,
                "--admin-max-connections needs --admin-port: the admin listener exists only \
                 with a port",
            ));
        }

        let listeners = [
            Some(("port", "--port", config.port)),
            config
                .metrics
                .as_ref()
                .map(|metrics| ("metrics.port", "--prometheus-port", metrics.port)),
            config
                .health_check_port
                .map(|port| ("health_check_port", "--health-check-port", port)),
            config
                .admin_port
                .map(|port| ("admin_port", "--admin-port", port)),
        ];
        let listeners: Vec<_> = listeners.into_iter().flatten().collect();
        validate_distinct_listener_ports(&listeners)?;

        #[cfg(feature = "gateway-api")]
        config
            .gateway_api
            .validate(config.port, config.admin_port, config.health_check_port)?;

        require_positive("max_payload_size", config.max_payload_size)?;

        if config.mm_per_request_image_limit == Some(0) {
            return Err(ConfigError::invalid_value(
                "mm_per_request_image_limit",
                "0",
                "Must be at least 1",
            ));
        }

        // Check before the CLI allocates threads. The runtime builder panics on zero.
        match config.runtime_worker_threads {
            Some(0) => {
                return Err(ConfigError::invalid_value(
                    "runtime_worker_threads",
                    "0",
                    "Must be >= 1",
                ));
            }
            Some(threads) if threads > RUNTIME_WORKER_THREADS_CEILING => {
                return Err(ConfigError::invalid_value(
                    "runtime_worker_threads",
                    threads,
                    format!(
                        "Must be at most {RUNTIME_WORKER_THREADS_CEILING} (a worker thread is a \
                         stack and a thread the scheduler wakes; a count this size is a typo or \
                         a misread unit)"
                    ),
                ));
            }
            Some(_) | None => {}
        }

        // Match CLI bounds to limit allocations. A zero-capacity channel panics at construction,
        // and a dispatcher with zero permits never dequeues a job.
        if !(1..=1_000_000).contains(&config.job_queue_capacity) {
            return Err(ConfigError::invalid_value(
                "job_queue_capacity",
                config.job_queue_capacity,
                "Must be in 1..=1000000",
            ));
        }
        if !(1..=100_000).contains(&config.job_queue_concurrency) {
            return Err(ConfigError::invalid_value(
                "job_queue_concurrency",
                config.job_queue_concurrency,
                "Must be in 1..=100000",
            ));
        }

        require_positive("request_timeout_secs", config.request_timeout_secs)?;

        // Connection limits count semaphore permits. Exceeding the maximum panics at construction.
        if config.max_connections > Semaphore::MAX_PERMITS {
            return Err(ConfigError::invalid_value(
                "max_connections",
                config.max_connections,
                format!("Must be at most {} (0 = no bound)", Semaphore::MAX_PERMITS),
            ));
        }
        if config.admin_max_connections > Semaphore::MAX_PERMITS {
            return Err(ConfigError::invalid_value(
                "admin_max_connections",
                config.admin_max_connections,
                format!("Must be at most {} (0 = no bound)", Semaphore::MAX_PERMITS),
            ));
        }

        if config.queue_size > 0 && config.queue_timeout_secs == 0 {
            return Err(ConfigError::invalid_value(
                "queue_timeout_secs",
                config.queue_timeout_secs,
                "Must be > 0 when queue_size > 0",
            ));
        }

        if let Some(tokens_per_second) = config.rate_limit_tokens_per_second {
            // Allow 0 for pure concurrency limiting (semaphore behavior)
            if tokens_per_second < 0 {
                return Err(ConfigError::invalid_value(
                    "rate_limit_tokens_per_second",
                    tokens_per_second,
                    "Must be >= 0 when specified",
                ));
            }
        }

        require_positive(
            "worker_startup_timeout_secs",
            config.worker_startup_timeout_secs,
        )?;
        require_positive(
            "worker_startup_check_interval_secs",
            config.worker_startup_check_interval_secs,
        )?;
        require_positive("zmq_startup_timeout_secs", config.zmq_startup_timeout_secs)?;
        require_positive(
            "load_monitor_interval_secs",
            config.load_monitor_interval_secs,
        )?;
        if let Some(millis) = config.load_monitor_interval_ms {
            if Duration::from_millis(millis) < LEAST_POLL_INTERVAL {
                return Err(ConfigError::invalid_value(
                    "load_monitor_interval_ms",
                    millis,
                    format!("Must be >= {}", LEAST_POLL_INTERVAL.as_millis()),
                ));
            }
        }

        Ok(())
    }

    fn validate_readiness_role(role: &str, threshold: ReadinessRoleConfig) -> ConfigResult<()> {
        if threshold.min_healthy_workers == 0 {
            return Err(ConfigError::InvalidValue {
                field: format!("pd_readiness.{role}.min_healthy_workers"),
                value: "0".to_string(),
                reason: "Must be > 0".to_string(),
            });
        }

        if threshold.min_healthy_percent.is_some() && threshold.expected_workers.is_none() {
            return Err(ConfigError::MissingRequired {
                field: format!(
                    "pd_readiness.{role}.expected_workers (required when a percentage is set)"
                ),
            });
        }

        if let Some(expected) = threshold.expected_workers {
            if expected == 0 {
                return Err(ConfigError::InvalidValue {
                    field: format!("pd_readiness.{role}.expected_workers"),
                    value: "0".to_string(),
                    reason: "Must be > 0".to_string(),
                });
            }
            if threshold.min_healthy_workers > expected {
                return Err(ConfigError::InvalidValue {
                    field: format!("pd_readiness.{role}.min_healthy_workers"),
                    value: threshold.min_healthy_workers.to_string(),
                    reason: format!("Must not exceed expected worker count ({expected})"),
                });
            }
        }

        if let Some(percent) = threshold.min_healthy_percent {
            if !(1..=100).contains(&percent) {
                return Err(ConfigError::InvalidValue {
                    field: format!("pd_readiness.{role}.min_healthy_percent"),
                    value: percent.to_string(),
                    reason: "Must be in 1..=100".to_string(),
                });
            }
        }

        Ok(())
    }

    fn validate_cors_allowed_origins(config: &RouterConfig) -> ConfigResult<()> {
        let invalid = |origin: &str, reason: &str| {
            ConfigError::invalid_value("cors_allowed_origins", origin, reason)
        };
        for origin in &config.cors_allowed_origins {
            // The CORS layer cannot combine a wildcard with exact origins.
            if origin == "*" {
                if config.cors_allowed_origins.len() == 1 {
                    continue;
                }
                return Err(invalid(
                    origin,
                    "'*' stands alone: either any origin or a list of exact origins",
                ));
            }
            // The CORS layer matches the browser's Origin header exactly. Even a trailing slash
            // prevents a match.
            let default_port = |scheme: &str| match scheme {
                "http" | "ws" => Some(80),
                "https" | "wss" => Some(443),
                _ => None,
            };
            let parsed = Uri::try_from(origin.as_str()).ok().filter(|uri| {
                matches!((uri.scheme_str(), uri.authority()), (Some(scheme), Some(authority))
                    if origin.as_str() == format!("{scheme}://{authority}")
                        && authority.as_str() == authority.as_str().to_ascii_lowercase()
                        && !authority.as_str().contains('@')
                        && authority
                            .port_u16()
                            .is_none_or(|port| Some(port) != default_port(scheme)))
            });
            if parsed.is_none() || HeaderValue::from_str(origin).is_err() {
                return Err(invalid(
                    origin,
                    "not exactly an origin (lower-case scheme://host[:port], no userinfo, no default port, nothing after it); the policy would silently narrow to the origins that match",
                ));
            }
        }
        Ok(())
    }

    /// Check writability before binding. An existing file can make the appender panic,
    /// and a directory it cannot create can leave the gateway without logs. Logging startup
    /// creates missing directories under the nearest existing ancestor. Validation alone
    /// must leave no directory behind for callers that only build or check a configuration.
    fn validate_log_dir(config: &RouterConfig) -> ConfigResult<()> {
        let Some(log_dir) = config.log_dir.as_deref() else {
            return Ok(());
        };
        let invalid = |reason: String| ConfigError::invalid_value("log_dir", log_dir, reason);
        if log_dir.trim().is_empty() {
            return Err(invalid("must name a directory".to_string()));
        }
        let path = Path::new(log_dir);
        let (probed, missing) = match std::fs::metadata(path) {
            Ok(metadata) if metadata.is_dir() => (path, false),
            Ok(_) => return Err(invalid("exists and is not a directory".to_string())),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                (
                    Self::nearest_existing_ancestor(path).map_err(&invalid)?,
                    true,
                )
            }
            Err(error) => return Err(invalid(format!("cannot be read: {error}"))),
        };
        // An unnamed temporary file tests write access without leaving a file behind.
        tempfile::tempfile_in(probed).map(drop).map_err(|error| {
            if missing {
                invalid(format!(
                    "cannot be created: {} is not writable: {error}",
                    probed.display()
                ))
            } else {
                invalid(format!("is not writable: {error}"))
            }
        })
    }

    /// For a missing path, report a blocking file by name. A relative path's last ancestor
    /// is `""`, which means the current directory but needs to be written as `.` for stat.
    fn nearest_existing_ancestor(path: &Path) -> Result<&Path, String> {
        let ancestor = path
            .ancestors()
            .skip(1)
            .map(|ancestor| {
                if ancestor.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    ancestor
                }
            })
            .find(|ancestor| ancestor.exists())
            .ok_or_else(|| "cannot be created: no existing ancestor".to_string())?;
        if !ancestor.is_dir() {
            return Err(format!(
                "cannot be created: {} is not a directory",
                ancestor.display()
            ));
        }
        Ok(ancestor)
    }

    fn validate_rl(config: &RouterConfig) -> ConfigResult<()> {
        config.rl.validate().map_err(|reason| {
            ConfigError::invalid_value(
                "rl",
                format!(
                    "control_timeout_secs={} fanout_concurrency={}",
                    config.rl.control_timeout_secs, config.rl.fanout_concurrency
                ),
                reason,
            )
        })
    }

    fn validate_discovery(discovery: &DiscoveryConfig, mode: &RoutingMode) -> ConfigResult<()> {
        let Some(roles) = mode.discovery_roles() else {
            let unsupported = match mode {
                RoutingMode::OpenAI { .. } => "OpenAI",
                RoutingMode::Anthropic { .. } => "Anthropic",
                RoutingMode::Gemini { .. } => "Gemini",
                RoutingMode::Regular { .. } => "Regular",
                RoutingMode::PrefillDecode { .. } => "PD",
                RoutingMode::EncodePrefillDecode { .. } => "EPD",
            };
            let reason = format!("{unsupported} mode does not support service discovery");
            return Err(ConfigError::ValidationFailed { reason });
        };
        discovery.validate(roles).map_err(ConfigError::from)
    }

    fn validate_metrics(metrics: &MetricsConfig) -> ConfigResult<()> {
        if metrics.port == 0 {
            return Err(ConfigError::invalid_value(
                "metrics.port",
                metrics.port,
                "Port must be > 0 (0 would request an unstable OS-ephemeral port)",
            ));
        }

        if metrics.host.is_empty() {
            return Err(ConfigError::invalid_value(
                "metrics.host",
                &metrics.host,
                "Host cannot be empty",
            ));
        }

        if let Err(reason) = parse_bind_host(&metrics.host) {
            return Err(ConfigError::invalid_value(
                "metrics.host",
                &metrics.host,
                reason,
            ));
        }

        Ok(())
    }

    fn validate_trace(trace_config: &TraceConfig) -> ConfigResult<()> {
        if !trace_config.enable_trace {
            return Ok(());
        }

        let endpoint = &trace_config.otlp_traces_endpoint;
        let invalid = |reason: String| {
            ConfigError::invalid_value("trace_config.otlp_traces_endpoint", endpoint, reason)
        };
        const EXPECTED: &str = "expected <host>:<port> or http(s)://<host>:<port>, with an \
                                IPv6 literal in brackets, e.g. otel-collector:4317, \
                                127.0.0.1:4317 or [::1]:4317";

        // Match the exporter's default scheme. Splitting at the last colon can mistake
        // the end of an unbracketed IPv6 address for a port.
        let with_scheme = if endpoint.contains("://") {
            endpoint.clone()
        } else {
            format!("http://{endpoint}")
        };
        let url =
            ::url::Url::parse(&with_scheme).map_err(|e| invalid(format!("{EXPECTED}: {e}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(invalid(format!(
                "{EXPECTED}: unsupported scheme '{}'",
                url.scheme()
            )));
        }
        if url.host_str().is_none_or(str::is_empty) {
            return Err(invalid(format!("{EXPECTED}: host part cannot be empty")));
        }
        if !matches!(Self::written_port(&with_scheme, &url), Some(1..)) {
            return Err(invalid(format!(
                "{EXPECTED}: port must be a number between 1 and 65535"
            )));
        }

        Ok(())
    }

    /// `Url::port()` drops scheme defaults. Check the authority to distinguish an explicit
    /// `:80` or `:443` from an omitted port.
    fn written_port(with_scheme: &str, url: &::url::Url) -> Option<u16> {
        url.port().or_else(|| {
            let authority = with_scheme
                .split_once("://")
                .map_or("", |(_, rest)| rest)
                .split(['/', '?', '#'])
                .next()
                .unwrap_or("");
            url.port_or_known_default()
                .filter(|default| authority.ends_with(&format!(":{default}")))
        })
    }

    fn validate_retry(retry: &RetryConfig) -> ConfigResult<()> {
        if retry.max_retries < 1 {
            return Err(ConfigError::invalid_value(
                "retry.max_retries",
                retry.max_retries,
                "Must be >= 1 (set to 1 to effectively disable retries)",
            ));
        }
        require_positive("retry.initial_backoff_ms", retry.initial_backoff_ms)?;
        if retry.max_backoff_ms < retry.initial_backoff_ms {
            return Err(ConfigError::invalid_value(
                "retry.max_backoff_ms",
                retry.max_backoff_ms,
                "Must be >= initial_backoff_ms",
            ));
        }
        require_at_least_one("retry.backoff_multiplier", retry.backoff_multiplier)?;
        if !(0.0..=1.0).contains(&retry.jitter_factor) {
            return Err(ConfigError::invalid_value(
                "retry.jitter_factor",
                retry.jitter_factor,
                "Must be between 0.0 and 1.0",
            ));
        }
        Ok(())
    }

    /// Pass the global or per-worker field names in this order for error reporting.
    /// Use the failure threshold, success threshold, open duration and failure window.
    pub(crate) fn validate_circuit_breaker(
        [failure_threshold, success_threshold, timeout, window]: [&str; 4],
        cb: &CircuitBreakerConfig,
    ) -> ConfigResult<()> {
        if cb.failure_threshold < 1 {
            return Err(ConfigError::invalid_value(
                failure_threshold,
                cb.failure_threshold,
                "Must be >= 1 (set to u32::MAX to effectively disable CB)",
            ));
        }
        if cb.success_threshold < 1 {
            return Err(ConfigError::invalid_value(
                success_threshold,
                cb.success_threshold,
                "Must be >= 1",
            ));
        }
        require_positive(timeout, cb.timeout_duration_secs)?;
        require_positive(window, cb.window_duration_secs)?;
        Ok(())
    }

    /// Intervals and timeouts are whole seconds. Thresholds count consecutive probes.
    /// Even with probing disabled, the checker sleeps between connect signals, so the
    /// interval must stay positive.
    fn validate_health_check(health_check: &HealthCheckConfig) -> ConfigResult<()> {
        if !health_check.endpoint.starts_with('/') {
            return Err(ConfigError::invalid_value(
                "health_check.endpoint",
                &health_check.endpoint,
                "must start with '/': it is appended to every HTTP worker's URL",
            ));
        }
        let knobs = [
            (
                "health_check.check_interval_secs",
                health_check.check_interval_secs,
                "--health-check-interval-secs 0 would probe every worker in a busy loop; \
                 --disable-health-check turns probing off",
            ),
            (
                "health_check.timeout_secs",
                health_check.timeout_secs,
                "--health-check-timeout-secs 0 would time every probe out at once",
            ),
            (
                "health_check.failure_threshold",
                u64::from(health_check.failure_threshold),
                "--health-failure-threshold 0 would fail a worker without a probe",
            ),
            (
                "health_check.success_threshold",
                u64::from(health_check.success_threshold),
                "--health-success-threshold 0 would pass a worker without a probe",
            ),
        ];
        for (field, value, consequence) in knobs {
            if value == 0 {
                return Err(ConfigError::invalid_value(
                    field,
                    value,
                    format!("Must be >= 1 ({consequence})"),
                ));
            }
        }
        Ok(())
    }

    fn validate_tokenizer_cache(cache: &TokenizerCacheConfig) -> ConfigResult<()> {
        if cache.enable_l0 && cache.l0_max_entries == 0 {
            return Err(ConfigError::invalid_value(
                "tokenizer_cache.l0_max_entries",
                cache.l0_max_entries,
                "Must be > 0 when L0 cache is enabled",
            ));
        }

        if cache.enable_l0 && cache.l0_max_memory == 0 {
            return Err(ConfigError::invalid_value(
                "tokenizer_cache.l0_max_memory",
                cache.l0_max_memory,
                "Must be > 0 when L0 cache is enabled",
            ));
        }

        if cache.enable_l1 && cache.l1_max_memory == 0 {
            return Err(ConfigError::invalid_value(
                "tokenizer_cache.l1_max_memory",
                cache.l1_max_memory,
                "Must be > 0 when L1 cache is enabled",
            ));
        }

        Ok(())
    }

    /// With autoload off, skip these paths. Otherwise, check any supplied `chat_template` and
    /// the local tokenizer source before binding. Use `tokenizer_path` if set, else `model_path`.
    /// Hub IDs load lazily. The source may exist only on worker hosts, so allow a missing
    /// local source only if a gRPC worker may register. Background loading at startup or
    /// registration can use the first worker bundle that installs.
    fn validate_tokenizer_sources(config: &RouterConfig) -> ConfigResult<()> {
        if config.disable_tokenizer_autoload {
            return Ok(());
        }
        let (field, source) = match config.tokenizer_path.as_deref() {
            Some(tokenizer_path) => ("tokenizer_path", Some(tokenizer_path)),
            None => ("model_path", config.model_path.as_deref()),
        };
        if let Some(source) = source.filter(|source| names_a_local_path(source)) {
            match local_tokenizer_source_error(Path::new(source)) {
                Ok(()) => {}
                Err(SourceProblem::Missing) if a_grpc_worker_may_register(config) => {}
                Err(problem) => {
                    return Err(ConfigError::invalid_value(field, source, problem.reason()));
                }
            }
        }
        if let Some(template) = config.chat_template.as_deref() {
            text_file_error(Path::new(template))
                .map_err(|reason| ConfigError::invalid_value("chat_template", template, reason))?;
        }
        Ok(())
    }

    /// What a gateway that requires peer TLS (`--require-peer-tls`) does
    /// not start with. First, anything less than the peer rules at both of
    /// its ends: the HTTPS listener's and the workers'. Then each feature
    /// that carries request text outside the connections under those
    /// rules: an external provider, MCP servers, a history backend that
    /// stores what it is given outside the gateway, a media transport other
    /// than inline (shared memory, the RDMA lane), and the cache-trace
    /// response header as a process setting. Then three that take or send
    /// request text by a way of their own: a controller's worker list
    /// (its workers pass no worker URL door), the Gateway API listeners
    /// (they take requests beside the HTTPS listener), and the RL proxy
    /// (it calls a worker's control address over HTTP). A feature set by an
    /// environment variable is refused as one set by a flag is: `env` reads
    /// the process's variables. The mesh is refused where its settings are
    /// read, beside the flags. A plaintext worker is refused by the worker
    /// URL door, under the same switch.
    pub(crate) fn validate_peer_tls_switch(
        config: &RouterConfig,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> ConfigResult<()> {
        if !config.require_peer_tls {
            return Ok(());
        }
        let refuse = |reason: String| {
            Err(ConfigError::IncompatibleConfig {
                reason: format!("--require-peer-tls: {reason}"),
            })
        };
        if config.worker_peer_tls().is_none() {
            return refuse(
                "the gateway's TLS settings for its workers are not all set: it needs \
                 --client-cert-path, --client-key-path, --ca-cert-paths and --worker-peer-names"
                    .to_string(),
            );
        }
        if config.listener_peer_tls().is_none() {
            return refuse(
                "the peer rules of the HTTPS listener are not all set: it needs \
                 --tls-cert-path, --tls-key-path, --tls-client-ca-paths and \
                 --tls-client-peer-names"
                    .to_string(),
            );
        }
        // A variable counts as set by its value less the blanks around it,
        // in lowercase: the readers of these settings take them so.
        let set = |name: &str| {
            env(name)
                .map(|value| value.trim().to_ascii_lowercase())
                .filter(|value| !value.is_empty())
        };
        let switched_on =
            |name: &str| set(name).is_some_and(|value| !matches!(value.as_str(), "0" | "false"));
        let other_transport = |name: &str| set(name).is_some_and(|value| value != "inline");
        #[cfg(feature = "gateway-api")]
        let gateway_api = config.gateway_api.enabled;
        #[cfg(not(feature = "gateway-api"))]
        let gateway_api = false;
        let carried_outside = [
            (
                matches!(
                    config.mode,
                    RoutingMode::OpenAI { .. }
                        | RoutingMode::Anthropic { .. }
                        | RoutingMode::Gemini { .. }
                ),
                "an external provider (the openai, anthropic and gemini modes)",
            ),
            (
                config
                    .mcp_config
                    .as_ref()
                    .is_some_and(|mcp| !mcp.servers.is_empty()),
                "MCP servers (--mcp-config-path)",
            ),
            (
                !matches!(
                    config.history_backend,
                    HistoryBackend::Memory | HistoryBackend::None
                ),
                "a history backend other than memory or none (--history-backend)",
            ),
            (
                config
                    .multimodal_tensor_transport
                    .is_some_and(|mode| mode != TransportMode::Inline),
                "a media transport other than inline (--multimodal-tensor-transport)",
            ),
            (
                other_transport("SMG_MM_TENSOR_TRANSPORT")
                    || other_transport("SMG_TOKENSPEED_MM_TENSOR_TRANSPORT"),
                "a media transport other than inline (SMG_MM_TENSOR_TRANSPORT)",
            ),
            (config.mm_pixel_rdma, "the RDMA lane (--mm-pixel-rdma)"),
            (
                switched_on("SMG_MM_PIXEL_RDMA"),
                "the RDMA lane (SMG_MM_PIXEL_RDMA)",
            ),
            (
                config.rdma_listen_ip.is_some(),
                "the RDMA lane (--rdma-listen-ip)",
            ),
            (
                set("SMG_RDMA_LISTEN_IP").is_some(),
                "the RDMA lane (SMG_RDMA_LISTEN_IP)",
            ),
            (
                // Read as its own reader does: `1` and nothing else.
                env("SMG_CACHE_TRACE_HEADER").as_deref() == Some("1"),
                "the cache-trace response header (SMG_CACHE_TRACE_HEADER)",
            ),
            (
                config.grand_central_address.is_some(),
                "a controller's worker list (--grand-central-address)",
            ),
            (gateway_api, "the Gateway API listeners (--gateway-api)"),
            (config.rl.enabled, "the RL proxy (--enable-rl)"),
        ];
        match carried_outside.iter().find(|(set, _)| *set) {
            Some((_, feature)) => refuse(format!(
                "the gateway cannot start with {feature}, which carries request text outside \
                 the connections under the peer rules"
            )),
            None => Ok(()),
        }
    }

    fn validate_mtls(config: &RouterConfig) -> ConfigResult<()> {
        if let Some(identity) = &config.client_identity {
            if identity.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: "Client identity cannot be empty".to_string(),
                });
            }
        }

        for (idx, ca_cert) in config.ca_certificates.iter().enumerate() {
            if ca_cert.is_empty() {
                return Err(ConfigError::ValidationFailed {
                    reason: format!("CA certificate at index {idx} cannot be empty"),
                });
            }
        }

        Ok(())
    }

    /// Startup can check unvalidated configurations here. With Grand Central off, a launcher
    /// path or host-supplied policy would be ignored and classic policies would serve.
    /// `RouterConfig` serializes the path but skips the document. Bypassing the builder can
    /// leave a path unloaded, so the gateway would use the routing settings instead.
    pub(crate) fn validate_policy_document(config: &RouterConfig) -> ConfigResult<()> {
        if !config.engine_decides()
            && (config.policy_spec_path.is_some() || config.policy_spec.is_some())
        {
            return Err(ConfigError::invalid_value(
                "policy_spec",
                config
                    .policy_spec_path
                    .as_deref()
                    .unwrap_or("the given document"),
                "a policy document is run by Grand Central: set --grand-central on",
            ));
        }
        if let (Some(path), None) = (&config.policy_spec_path, &config.policy_spec) {
            return Err(ConfigError::invalid_value(
                "policy_spec",
                path,
                "the policy document of this path is not loaded: the builder reads it, or set policy_spec",
            ));
        }
        Ok(())
    }

    /// Check every `--grand-central-address` entry even when startup skips full validation.
    /// The gateway needs Grand Central and a routing policy to place requests itself over the
    /// controller's list. That list replaces worker URLs and discovery. Tests for this mode
    /// start a controller, which builds only on Linux and macOS. The root file supplied with
    /// `--grand-central-ca-cert-path` verifies the controller's certificate and needs an address.
    pub(crate) fn validate_grand_central_address(config: &RouterConfig) -> ConfigResult<()> {
        if !bounds::CONTROLLER_ANSWER_WAIT_MS.contains(&config.grand_central_answer_wait_ms) {
            return Err(ConfigError::invalid_value(
                "grand_central_answer_wait_ms",
                config.grand_central_answer_wait_ms,
                bounds::ANSWER_WAIT_REQUIREMENT,
            ));
        }
        let Some(address) = &config.grand_central_address else {
            return match &config.grand_central_ca_cert_path {
                Some(path) => Err(ConfigError::invalid_value(
                    "grand_central_ca_cert_path",
                    path,
                    "the file proves a controller's certificate: set --grand-central-address",
                )),
                None => Ok(()),
            };
        };
        let refuse = |reason: &str| {
            Err(ConfigError::invalid_value(
                "grand_central_address",
                address,
                reason,
            ))
        };
        if !config.grand_central {
            return refuse(
                "a gateway under a controller decides with Grand Central: set --grand-central on",
            );
        }
        if !config.engine_decides() {
            return refuse(&format!(
                "mode = {} places its requests by no routing policy: such a gateway goes under no controller",
                config.mode_type()
            ));
        }
        if cfg!(not(any(target_os = "linux", target_os = "macos"))) {
            return refuse("a controller is followed on Linux and macOS alone");
        }
        for (index, entry) in address.split(',').enumerate() {
            let valid = entry.parse::<Authority>().is_ok_and(|authority| {
                !entry.contains('@')
                    && url::Host::parse(authority.host()).is_ok()
                    && authority.port_u16().is_some_and(|port| port != 0)
            });
            if !valid {
                let shape =
                    "host:port, with a port from 1 to 65535 and brackets around an IPv6 address";
                if address.contains(',') {
                    return refuse(&format!("entry {} must be {shape}", index + 1));
                }
                return refuse(&format!("the address is {shape}"));
            }
        }
        if config.mode.worker_count() != 0 {
            return refuse(
                "the controller supplies the workers: remove --worker-urls, --encode, --prefill and --decode",
            );
        }
        if config.discovery.is_some() {
            return refuse(
                "the controller supplies the workers: remove --service-discovery and --discovery-provider",
            );
        }
        Ok(())
    }

    /// Under a controller, warn about nondefault settings that reach no followed worker.
    /// The answer wait and breaker settings (including the off switch) still apply. Prefill
    /// and decode use `worker_wedge_secs`. Neither the gateway's client certificate nor its key
    /// reaches followed workers. Omit `api_key` from the list because it guards local routes.
    pub(crate) fn grand_central_address_scope_warning(config: &RouterConfig) -> Option<String> {
        macro_rules! stated {
            ($said:ident, $stock:ident: $($($field:ident).+)*) => {
                [$(($said.$($field).+ != $stock.$($field).+).then_some(stringify!($($field).+))),*]
            };
        }
        config.grand_central_address.as_ref()?;
        let stock = RouterConfig::default();
        let stated = stated!(config, stock:
            health_check.failure_threshold health_check.success_threshold health_check.timeout_secs
            health_check.check_interval_secs health_check.endpoint health_check.disable_health_check
            health_check.remove_unhealthy_workers health_check.drain_settle_secs
            load_monitor_interval_secs load_monitor_interval_ms disable_load_monitoring
            engine_metrics worker_stall_secs worker_stale_secs
            worker_overload_protection worker_overload_waiting_requests worker_overload_token_usage
            worker_overload_shed client_identity
        );
        let stated: Vec<&str> = stated.into_iter().flatten().collect();
        (!stated.is_empty()).then(|| {
            format!(
                "under grand_central_address (--grand-central-address) these settings reach no \
                 followed worker: {}. The controller probes and polls its workers. A followed \
                 worker is dialed with no client certificate (--client-cert-path) and no key \
                 (--api-key) of this gateway; the key still guards the gateway's own routes",
                stated.join(", ")
            )
        })
    }

    fn validate_compatibility(config: &RouterConfig) -> ConfigResult<()> {
        Self::validate_policy_document(config)?;
        Self::validate_grand_central_address(config)?;

        let has_service_discovery = config.discovery.is_some();
        let invalid_decode_policy = match &config.mode {
            RoutingMode::PrefillDecode { decode_policy, .. } if !config.enable_igw => {
                !has_service_discovery && matches!(decode_policy, Some(PolicyConfig::Bucket { .. }))
            }
            RoutingMode::PrefillDecode { .. } | RoutingMode::EncodePrefillDecode { .. } => {
                matches!(
                    config.mode.get_decode_policy(&config.policy),
                    PolicyConfig::Bucket { .. }
                )
            }
            _ => false,
        };
        if invalid_decode_policy {
            return Err(ConfigError::IncompatibleConfig {
                reason: "Decode policy should not be allowed to be bucket".to_string(),
            });
        }

        // IGW can receive workers dynamically, so only mode-level compatibility applies here.
        if config.enable_igw {
            return Ok(());
        }

        // Startup cannot infer worker counts from URLs. One URL can register a worker per
        // data-parallel rank. A policy that compares two workers can pick a lone worker.
        Self::validate_mtls(config)
    }

    fn validate_urls(urls: &[String], door: DoorSettings) -> ConfigResult<()> {
        for url in urls {
            validate_worker_url_under(url, door)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/config/validation/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/config/validation/scheduler_beside_a_waiting_pair.rs"]
mod scheduler_beside_a_waiting_pair;

#[cfg(test)]
#[path = "../../tests/unit/config/validation/prefill_admission_beside_a_spec.rs"]
mod prefill_admission_beside_a_spec;

#[cfg(test)]
#[path = "../../tests/unit/config/validation/grand_central_address.rs"]
mod grand_central_address;

#[cfg(test)]
#[path = "../../tests/unit/config/validation/routing_checks.rs"]
mod routing_checks;
