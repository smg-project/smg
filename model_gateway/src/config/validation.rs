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

/// The credential header names `routing_key_override.headers` may not carry
/// (see [`ConfigValidator::validate_routing_key_headers`]). The Grand
/// Central crate refuses the same names in a specification's header
/// lists.
const DENIED_HEADERS: [&str; 7] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
];

/// Each listener needs its own port. `listeners` are `(field, flag, port)`
/// in configuration order; the first two on one port are refused under the
/// later listener's field, naming both flags.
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

/// The mesh listener's port against the HTTP, metrics and probe ports. The
/// mesh configuration lives beside the router configuration, out of
/// `ConfigValidator`'s sight, so `server::startup` runs this check: it is
/// the one place every way of building the server configuration (the CLI,
/// the Python binding, a library caller) passes through.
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

/// Whether a tokenizer source names a path on this host rather than a hub
/// id: absolute or explicitly relative, more than one separator (a hub id is
/// `owner/name`), or simply present on disk.
fn names_a_local_path(source: &str) -> bool {
    source.starts_with('/')
        || source.starts_with("./")
        || source.starts_with("../")
        || source.starts_with('~')
        || source.matches('/').count() > 1
        || Path::new(source).exists()
}

/// Whether a gRPC worker can still bring the tokenizer when the local source
/// is missing: the connection mode is gRPC; IGW mode takes registrations at
/// run time (`POST /workers` with `grpc://` URLs); a discovery provider adds
/// workers later (bare `host:port` URLs whose mode is probed when they
/// register); or a start-up URL names a gRPC worker itself. The connection
/// mode alone misses the middle two: it follows the start-up URLs only.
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

/// Why a local tokenizer source cannot serve.
#[derive(Debug, PartialEq, Eq)]
enum SourceProblem {
    /// Nothing at the path on this host.
    Missing,
    /// The path is there and cannot serve, for the reason given.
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

/// Why `path` cannot serve as a local tokenizer source, if it cannot: it
/// must exist and be readable; a directory must hold one of the layouts the
/// tokenizer loader recognizes, a file must not be empty.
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
    // The loader's own rule: one of the single files, or the vocab.json +
    // merges.txt pair (vocab.json alone is not a layout it loads).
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

/// Why `path` is not a readable, non-empty text file, if it is not.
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

/// Validate a user-supplied mesh server name. The name keys rate-limit
/// shards as `rl:{counter}:{name}`, so an empty name or one containing the
/// separator would corrupt shard keys; rejecting at config time avoids a
/// panic at mesh adapter construction during startup.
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

/// Refuse a zero or a negative for a setting that must be positive.
fn require_positive<T: Default + Ord + std::fmt::Display>(
    field: &str,
    value: T,
) -> ConfigResult<()> {
    if value <= T::default() {
        return Err(ConfigError::invalid_value(field, value, "Must be > 0"));
    }
    Ok(())
}

/// Refuse a NaN, an infinity or a value under 1.0 for a factor that starts
/// at 1.0.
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

/// Validate a single worker URL: non-empty, an allowed scheme, a parseable
/// host, and one address to both of its readers (`read_two_ways`: the URL
/// library a client dials by and the gateway's own type every line names
/// by), as written and in the form routes are joined to. Shared by
/// `ConfigValidator::validate_urls` (startup
/// config) and the worker-management API so both reject schemeless or
/// unparsable URLs identically. Rejecting at the API boundary prevents
/// the orphaned `url_to_id` reservation from #1533: the AddWorker
/// workflow rewrites schemeless input via `normalize_url`, so a
/// reservation keyed on the raw URL would never match the registered
/// worker.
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

/// The warning for a `grpc://` worker URL that carries userinfo
/// (`user:secret@`), `None` for every other URL. An HTTP worker's userinfo
/// is sent as basic auth; a gRPC worker never receives it, since the channel
/// names the host and port alone, so a credential written there is named
/// once, masked, instead of dropped in silence. The URL stays accepted: it is
/// otherwise valid and deployments may carry one. Pure, so that start-up can
/// log it after the subscriber exists (the validator runs before) and the
/// add-worker route can log it at registration.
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

/// [`unused_credentials_warning`] over every worker URL the configuration
/// lists for a mode, in the order they are listed.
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

/// The encode side takes three policies. This is the one list: the mode walk
/// of the validator reads it in EPD mode, and the Python binding asks it in
/// every mode, which covers an encode policy given outside EPD.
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

/// Parse a listener host as operators write it: an IP literal, with or
/// without the brackets an IPv6 address carries inside a `host:port` string
/// (`0.0.0.0`, `::`, `[::]`, `::1`, `[fd00::1]`). Every bind flag goes
/// through this one rule, so `--host`, `--prometheus-host`, the probe
/// listener and the mesh listener accept the same spellings. A hostname is
/// not a bind address and is rejected, like anything else that is not an IP
/// address.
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

/// The socket address a listener binds for `host` (any spelling
/// [`parse_bind_host`] accepts) and `port`.
pub fn bind_socket_addr(host: &str, port: u16) -> Result<SocketAddr, String> {
    parse_bind_host(host).map(|ip| SocketAddr::new(ip, port))
}

/// The listener address of the RDMA pixel lane's metadata exchange
/// (`--rdma-listen-ip`, `SMG_RDMA_LISTEN_IP`): a plain IPv4 or IPv6 address,
/// surrounding whitespace aside. The workers connect to the address as it is
/// written, so a hostname, a port or the brackets of a `host:port` string are
/// refused with everything else that is not an IP address; `999.1.1.1` used
/// to pass and fail only when the lane came up, far from the flag.
pub(crate) fn parse_listen_ip(value: &str) -> Result<IpAddr, String> {
    value.trim().parse::<IpAddr>().map_err(|_| {
        format!("invalid listen IP '{value}': expected an IP address such as 10.0.0.7 or fd00::1")
    })
}

/// The most worker threads an explicit `runtime_worker_threads` may ask
/// for, on every host alike: the counts that are a typo or a misread unit
/// (10,000; 100,000), each of which is a stack and a thread the scheduler
/// wakes for nothing, are refused without reading the host, so a
/// configuration that validates on one host validates on another (a pod
/// under a cgroup CPU quota included). A few times the CPUs of the largest
/// hosts, not a budget.
pub const RUNTIME_WORKER_THREADS_CEILING: usize = 4096;

/// Worker threads per CPU available to the process above which an explicit
/// count is an oversubscription worth a warning: a worker thread beyond the
/// CPUs only waits for one. Advice at start-up, not a refusal: a runtime
/// deliberately oversubscribed (handlers that block a worker) is the
/// operator's choice, which the host's quota must not veto.
pub const RUNTIME_WORKER_THREADS_PER_CPU: usize = 4;

/// The warning for an explicit `runtime_worker_threads` above
/// [`RUNTIME_WORKER_THREADS_PER_CPU`] x the `cpus` available to the process
/// (never under one CPU's worth: a parallelism that cannot be read counts as
/// one), `None` within it. Pure over the CPU count so the rule is testable;
/// start-up logs it where it logs the runtime's size.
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

/// The global DP-awareness switch is deprecated. Each disaggregated role now
/// controls whether its routable ranks register as separate workers.
pub fn dp_aware_deprecation_warning(dp_aware: bool) -> Option<String> {
    dp_aware.then(|| {
        "dp_aware (--dp-aware) is deprecated and does nothing. Registration exposes one worker per rank \
         by default. Set --prefill-dp-aware, --decode-dp-aware or --encode-dp-aware to false to group that role."
            .to_string()
    })
}

/// The HTTP PD router's token-load scheduler chooses among a grouped worker's
/// ranks. A policy that selects a rank worker has already made that choice.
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

/// The CPUs available to this process, as the runtime's own default reads
/// them (the affinity mask and the cgroup quota included); 1 when the count
/// cannot be read.
pub fn available_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Configuration validator
pub(crate) struct ConfigValidator;
impl ConfigValidator {
    /// The shapes of the routing part: the mode, the bounds, the policy, the
    /// routing-key headers and the cache boundaries. A start's first checks.
    fn validate_routing_shapes(config: &RouterConfig) -> ConfigResult<()> {
        Self::validate_routing_shapes_at(config, config.door_settings())
    }

    /// [`Self::validate_routing_shapes`], with the worker URLs asked at
    /// `door`.
    fn validate_routing_shapes_at(config: &RouterConfig, door: DoorSettings) -> ConfigResult<()> {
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

    /// The two overload thresholds. They are `>=` comparisons, so the
    /// excluded ends of these ranges are exactly the values that would veto
    /// every worker unconditionally. Mirrors the CLI parsers for the
    /// config-file and bindings paths.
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

    /// The validator's checks of the routing part, in a start's order: its
    /// shapes, the overload thresholds, the tenant header's name, the
    /// discovery settings, then the fit of the policies to the pools. A
    /// start runs them among its other checks ([`Self::validate`]), and
    /// then resolves a discovery provider's runtime settings. Consul's
    /// address syntax and environment are checked during that resolution.
    /// `--print-policy-spec` runs these alone, over a configuration that
    /// holds the routing part alone. None reads a file.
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
        Self::validate_routing_shapes_at(config, door)?;
        Self::validate_overload_thresholds(config)?;
        Self::validate_tenant_resolution(config)?;
        if let Some(discovery) = &config.discovery {
            Self::validate_discovery(discovery, &config.mode)?;
        }
        Self::validate_compatibility(config)
    }

    pub(crate) fn validate(config: &RouterConfig) -> ConfigResult<()> {
        Self::validate_peer_tls_switch(config, &|name| std::env::var(name).ok())?;
        Self::validate_routing_shapes(config)?;
        Self::validate_server_settings(config)?;
        Self::validate_server_tls(config)?;
        Self::validate_cors_allowed_origins(config)?;
        Self::validate_value_shapes(config)?;
        Self::validate_log_dir(config)?;
        Self::validate_access_log_fields(config)?;
        Self::validate_storage_context_headers(config)?;
        Self::validate_tenant_resolution(config)?;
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
        // A path whose document was never loaded is refused for that first:
        // the rule below reads such a path as a gateway with no spec.
        Self::validate_policy_document(config)?;
        Self::validate_scheduler_beside_a_waiting_pair(config)?;
        Self::validate_rl(config)?;
        Self::validate_prefill_admission(config)?;
        Self::validate_priority_scheduler(config)?;
        if let Some(discovery) = &config.discovery {
            Self::validate_discovery(discovery, &config.mode)?;
        }

        if let Some(metrics) = &config.metrics {
            Self::validate_metrics(metrics)?;
        }

        if let Some(trace_config) = &config.trace_config {
            Self::validate_trace(trace_config)?;
        }

        Self::validate_compatibility(config)?;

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
        // The Redis and Postgres configurations carry their own numeric rules
        // (the pool size, the call bound, a retention of 0 days that would
        // expire every record as it is written); the command line ran them
        // while building its config, the bindings and a directly built
        // RouterConfig did not, so they run here for every start-up. The
        // connection string's shape is the driver's: a socket path or a
        // key=value string the driver understands is not refused here (the
        // command line's own URL check stays with the command line).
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

    /// Validates inbound server TLS / mTLS configuration regardless of how
    /// `RouterConfig` was constructed (CLI, Python binding, or Rust library).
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

    /// The refusal of the priority scheduler's switch beside Grand Central
    /// (`--priority-scheduler-enabled` with `--grand-central on`) where this
    /// gateway's flags make a pair wait. It reads the configuration alone,
    /// and no file.
    ///
    /// The switch is refused where all three hold:
    ///
    /// - Grand Central places this gateway's requests by the document that
    ///   its own flags mean (`RouterConfig::engine_decides`): no policy
    ///   spec is loaded, and the gateway follows no controller. A path
    ///   whose document was never loaded runs the flags' document too
    ///   ([`Self::validate_policy_document`]).
    /// - That document plans a pair: the gateway is in a pair mode, or it
    ///   is one of many routers.
    /// - A pair can wait: a prefill cap is set, or the decode admission
    ///   holds a dispatch. A cap holds a pair in a pair mode and in a
    ///   gateway of many routers, whose pair routers take the cap's queue.
    ///   The decode admission holds for a pair over gRPC or ZMQ and in a
    ///   gateway of many routers, unless `disable_pd_admission` is set or
    ///   `pd_admission_wait_secs` is zero: with no wait the admission
    ///   refuses at a full window and holds nobody.
    ///
    /// A request waits in one hold alone, and the scheduler holds it for
    /// its class already: the reason a document's holding admission is
    /// refused beside the scheduler (`RouterConfig::stage_table`). The
    /// refusal names the flag that makes the pair wait, and three ways out.
    ///
    /// Every other gateway starts as it did. A gateway of single workers
    /// takes both switches, and so does a pair gateway with no cap and no
    /// decode admission that waits. Beside a loaded policy spec this rule
    /// reads nothing, and under a controller's address neither: this
    /// gateway's flags write no document there. Its decode admission still
    /// runs by its flags beside either, so a request can wait twice there:
    /// that is no part of this rule. With Grand Central off it reads
    /// nothing either, and a prefill cap beside the scheduler keeps the
    /// prefill admission's own refusal
    /// ([`Self::validate_prefill_admission`]). This rule stands ahead of
    /// that one, so under Grand Central a cap that holds a pair is refused
    /// by this rule.
    pub(crate) fn validate_scheduler_beside_a_waiting_pair(
        config: &RouterConfig,
    ) -> ConfigResult<()> {
        // Where a spec is loaded, or a controller holds one, this gateway's
        // flags write no document. A path alone leaves the flags' document
        // in force.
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
        // The start builds a cap's queue in every mode, and the pair routers
        // of a gateway of many routers hold a pair in it. Outside a pair
        // mode the decode admission is named first where it holds: the
        // prefill admission refuses a cap in that mode by itself.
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

    /// With the priority scheduler enabled, the optional YAML file must be
    /// readable, parsable (no key the scheduler does not know) and valid, and
    /// the default max class must name one of the four classes: an operator
    /// who asked for tenant priorities gets a start-up error naming the field
    /// instead of a gateway that serves with the legacy admission or with a
    /// policy they did not write (the contract of `tenant_rate_limit_config`).
    /// Without the flag neither is read.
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

    /// The fields whose value has a required shape, refused by name when the
    /// shape is wrong, on every path that builds a `RouterConfig` (the
    /// command line, a configuration file, the language binding): checked on
    /// the command line alone, a wrong shape from a binding still matched no
    /// request's id header or switched authentication on with an empty
    /// credential, in silence. The CORS origins and the health-check endpoint
    /// have rules of their own (`validate_cors_allowed_origins`,
    /// `validate_health_check`); the command line keeps the shapes of what
    /// never reaches `RouterConfig`.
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

    /// `routing_key_override.headers` names routing keys, never credentials:
    /// a thread turn's client lineage goes out under the first configured
    /// name, and the provider paths forward a request's `Authorization` over
    /// the worker's own key, so a credential name there sends a lineage as a
    /// credential and the upstream refuses the turn. The names of
    /// [`DENIED_HEADERS`] are refused at load by name.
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

    /// `access_log_fields` names each optional field of the access-log
    /// record once: a field listed twice is a slip in the configuration, not
    /// a request for a second column, and is refused by name.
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

    /// Validates `tenant_api_keys` against the shared `api_key`: the rules
    /// of [`Self::tenant_credentials`] over the start's configuration. Runs
    /// regardless of construction path, since `TenantApiKeyEntry` is a
    /// public deserializable struct.
    fn validate_tenant_api_keys(config: &RouterConfig) -> ConfigResult<()> {
        Self::tenant_credentials(config.api_key.as_deref(), &config.tenant_api_keys)
    }

    /// The rules of a serving key set, the shared key and the tenant
    /// entries that are in force together: non-empty `tenant_id`/`key`
    /// without surrounding whitespace, a `tenant_id` within its column, and
    /// no two credentials (the shared key included) sharing a secret value —
    /// duplicates would silently attribute one tenant's traffic to another.
    /// The start runs it over its configuration, and a reload over the set
    /// it is about to put in force. Compares hashes only; errors never
    /// include a raw key value.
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
            // The CLI parser already trims tenant_id, but config-file/binding
            // entries bypass it — reject padding here instead of silently
            // normalizing, since `auth:<tenant_id>` embeds it verbatim and a
            // padded id would resolve to a different, likely-unintended
            // tenant identity than the canonical one.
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
            // Same asymmetry as tenant_id: the CLI trims the key, but
            // config-file/binding entries don't go through it. A padded key
            // would hash differently than the operator likely intended,
            // silently defeating the duplicate-value check above for that
            // entry.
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

    fn validate_mode(mode: &RoutingMode, door: DoorSettings) -> ConfigResult<()> {
        match mode {
            // Allow empty URLs to support dynamic worker addition
            // URLs will be validated if provided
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
                // Allow empty URLs even without service discovery to support dynamic worker addition
                // URLs will be validated if provided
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

                // Build the selection policy once here so a bad name or
                // parameter fails configuration instead of routing.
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

                // NaN passes every comparison and an infinite threshold is a typo
                // for "disabled": both are refused with the sign errors.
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

    /// Validate listener settings and mode-specific serving constraints.
    fn validate_server_settings(config: &RouterConfig) -> ConfigResult<()> {
        if let Err(reason) = parse_bind_host(&config.host) {
            return Err(ConfigError::invalid_value("host", &config.host, reason));
        }

        // The RDMA pixel lane's listener: an IP address or nothing (blank is
        // unset, as the lane reads it). Anything else used to pass here and
        // fail when the lane came up, far from the flag that caused it.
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

        // Reject a configured dedicated probe port of 0: 0 means "OS-assigned
        // ephemeral port", which breaks the fail-fast contract that probes
        // live on a stable operator-configured port. (`start_probe_listener`
        // itself still accepts 0 so the ephemeral-port unit tests can bind;
        // only the config-sourced value is rejected here.)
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
        // The admin listener: a port of 0 would be an unstable ephemeral one
        // (as for the probe listener), a host without a port names a listener
        // that does not exist, and the host must be a bind host.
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
        // The bound is the admin listener's own: without a port there is no
        // listener for it to bound, and nothing would say so.
        if config.admin_max_connections > 0 && config.admin_port.is_none() {
            return Err(ConfigError::invalid_value(
                "admin_max_connections",
                config.admin_max_connections,
                "--admin-max-connections needs --admin-port: the admin listener exists only \
                 with a port",
            ));
        }

        // Each listener needs its own port. Two of them on one port used to
        // bind the first, answer, and die at the second bind with a raw
        // AddrInUse that named no flag: a partial start an operator's
        // monitoring saw come up and vanish.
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

        // The async runtime builder panics on zero worker threads; refuse it
        // here like every other count that must be positive. Above the
        // ceiling every worker thread is one more stack and one more thread
        // the scheduler wakes for nothing: a count of 100,000 used to pass,
        // build its threads for over a minute and hold gigabytes before the
        // first bind. Both are refused here, before the command line builds
        // the runtime, so a refused count costs no thread. The ceiling reads
        // nothing of the host, so the verdict is the same on every host; an
        // oversubscription of the host's CPUs is a warning at start-up.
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

        // A zero-capacity job channel panics at construction and a
        // zero-permit dispatcher never dequeues; reject both here so a
        // config-file value fails as early as the CLI parsers do.
        // Mirror the CLI parser bounds so config-file and bindings paths get
        // the same guarantees (zero panics at channel construction; unbounded
        // values are allocation hazards).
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

        Self::validate_overload_thresholds(config)?;

        require_positive("request_timeout_secs", config.request_timeout_secs)?;

        // The connection limit is a semaphore's permit count, and the
        // runtime refuses more than its maximum at construction (a panic):
        // a named configuration error here instead, for the config-file and
        // bindings paths as much as the CLI.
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

    /// Reject invalid or incomplete per-role capacity thresholds.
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

    /// `cors_allowed_origins`: exact origins, or a lone `*` for the open
    /// policy. This is the one place the rule is checked, so the Python
    /// launcher and library callers (`RouterConfig::builder().build()`)
    /// refuse the same values by name as `smg launch` does.
    fn validate_cors_allowed_origins(config: &RouterConfig) -> ConfigResult<()> {
        let invalid = |origin: &str, reason: &str| {
            ConfigError::invalid_value("cors_allowed_origins", origin, reason)
        };
        for origin in &config.cors_allowed_origins {
            // A lone `*` is the open policy; next to an origin it would be
            // either a typo or a list the layer cannot express.
            if origin == "*" {
                if config.cors_allowed_origins.len() == 1 {
                    continue;
                }
                return Err(invalid(
                    origin,
                    "'*' stands alone: either any origin or a list of exact origins",
                ));
            }
            // Exactly what a browser sends as `Origin`: the scheme and the host
            // in lower case, no userinfo, no default port, nothing after the
            // authority (not even `/`); anything else never matches the exact
            // comparison of the CORS layer.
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

    /// `log_dir` names the directory the file log appender writes to, so it
    /// is checked before anything binds: a path that exists must be a
    /// directory the gateway can write; one that does not exist must sit
    /// under a directory the gateway can write (its nearest existing
    /// ancestor), where logging start-up creates it, as it always did.
    /// Anything else is a configuration error naming the path and the
    /// reason, where the appender used to panic (an existing file) or the
    /// gateway started without any log output at all (a path it could not
    /// create). Nothing is created here: `validate()` is also run by
    /// callers that build or check a configuration without starting the
    /// gateway, and leaves no directory behind on their host.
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
                // Logging start-up creates the missing part under the nearest
                // existing ancestor, which must therefore be a directory the
                // gateway can write.
                (
                    Self::nearest_existing_ancestor(path).map_err(&invalid)?,
                    true,
                )
            }
            Err(error) => return Err(invalid(format!("cannot be read: {error}"))),
        };
        // The appender opens a file for writing in this directory (or creates
        // the directory under the ancestor); an unnamed temporary file is the
        // same permission check with nothing left behind.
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

    /// The nearest existing ancestor of a path that does not exist: the
    /// directory the missing part would be created under. A relative path's
    /// last ancestor is "", which is the current directory but does not
    /// stat, so it reads as ".". The error is the reason of the refusal when
    /// there is no such ancestor or it is not a directory: a file in the way
    /// is named, which explains the failure better than the OS error for the
    /// leaf.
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

        // Parse exactly what the exporter dials (it prefixes `http://` to a
        // scheme-less endpoint), so a value that validates also builds a URI.
        // A last-colon split used to let an unbracketed IPv6 literal
        // (`::1:4317`) or a port-less one (`fd00::1`, host `fd00:` port `1`)
        // through, and startup then aborted in the exporter with an opaque
        // "invalid URI".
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
        // A missing port and port 0 are refused; a scheme-default port that
        // was written passes although `Url::port()` drops it.
        if !matches!(Self::written_port(&with_scheme, &url), Some(1..)) {
            return Err(invalid(format!(
                "{EXPECTED}: port must be a number between 1 and 65535"
            )));
        }

        Ok(())
    }

    /// The port of `with_scheme` as written: `Url::port()` drops a
    /// scheme-default port (`:80`, `:443`), so one that was written is read
    /// back off the authority; `None` when the endpoint names no port.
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

    /// The floors of the breaker's settings. The four names are the failure
    /// threshold, the success threshold, the open time and the failure
    /// window as the caller's input spells them: the global settings, or a
    /// worker's overrides at registration.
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

    /// The worker health checker's knobs: the interval and the timeout are
    /// periods in whole seconds, the thresholds counts of consecutive
    /// probes, and none of them means anything at 0. An interval of 0 made
    /// the checker a busy loop (thousands of probes per second against every
    /// worker, one core at 100 %); a timeout of 0 times every probe out at
    /// once; a threshold of 0 flips a worker's state without a probe. The
    /// interval is refused with probing disabled too: the checker's loop
    /// still sleeps on it between connect signals.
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

    /// The tokenizer source the gateway will load is checked before anything
    /// binds: `tokenizer_path`, else `model_path` (the source start-up and
    /// worker registration read, so a `model_path` beside an explicit
    /// tokenizer path is never read as one and not checked), when it names a
    /// path on this host (absolute, explicitly relative, more than one
    /// separator, or present on disk; anything else is a hub id the loader
    /// fetches lazily, as before), and `chat_template` always. A path that
    /// exists must be readable, a directory must hold a layout the loader
    /// knows, a file must not be empty. A path that does not exist is left
    /// alone when a gRPC worker can still register (the gateway then loads
    /// the tokenizer from the first one, and a model path that exists on the
    /// worker hosts only is a supported layout; see
    /// [`a_grpc_worker_may_register`]) and is a configuration error when
    /// none can. The load itself stays where it was, a background job at
    /// start-up and at worker registration: this is the part of it that can
    /// be known before serving. With autoload disabled the paths are never
    /// read and are not checked.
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

    /// The two refusals of a policy document that would not run as it was
    /// given: one beside the switch off, and a path whose document was
    /// never loaded. The validator holds a configuration to them, and so
    /// can a start that is handed a configuration it never validated.
    pub(crate) fn validate_policy_document(config: &RouterConfig) -> ConfigResult<()> {
        // A launcher gives the document's path, and a host may hand the
        // document itself. Either one, with the switch off, would be dropped
        // and the classic policies would serve.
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
        // The path is written with the configuration and the document is
        // not. A configuration that was not built by its builder holds the
        // path alone, and would run the routing settings' document.
        if let (Some(path), None) = (&config.policy_spec_path, &config.policy_spec) {
            return Err(ConfigError::invalid_value(
                "policy_spec",
                path,
                "the policy document of this path is not loaded: the builder reads it, or set policy_spec",
            ));
        }
        Ok(())
    }

    /// The refusals of a controller's address (`--grand-central-address`)
    /// that could not be followed as it was given. The gateway decides over
    /// the list it follows with its own engine, so the address needs Grand
    /// Central on, in a mode that places by a routing policy. The
    /// controller supplies the workers, so the address stands beside no
    /// worker URL and no discovery provider. The cases of a gateway under a
    /// controller serve one, and the controller builds on Linux and macOS
    /// alone, so the address is refused elsewhere. The
    /// root of the dial (`--grand-central-ca-cert-path`) proves that
    /// controller's certificate, so it is refused where no address is
    /// given. The validator holds a configuration to them, and so can a
    /// start that is handed a configuration it never validated.
    pub(crate) fn validate_grand_central_address(config: &RouterConfig) -> ConfigResult<()> {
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
        let shaped = address.parse::<Authority>().is_ok_and(|authority| {
            !address.contains('@')
                && url::Host::parse(authority.host()).is_ok()
                && authority.port_u16().is_some_and(|port| port != 0)
        });
        if !shaped {
            return refuse(
                "the address is host:port, with a port from 1 to 65535 and brackets around an IPv6 address",
            );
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

    /// The warning for the settings stated beside a controller's address
    /// (`--grand-central-address`) that reach no followed worker, each by
    /// its name in the configuration; `None` with no address, and where
    /// each of them is as a configuration that states nothing has it. The
    /// controller probes and polls the workers it tells, so this gateway's
    /// health, load and overload settings act on none of them, nor do its
    /// stall and stale bounds. Its wedge bound (`worker_wedge_secs`) is not
    /// listed: the stages of a prefill and decode pair read it at each
    /// request. The breaker's settings are not listed either: a followed
    /// worker's breaker takes them, the off switch among them. A followed
    /// worker is dialed with no client certificate of this gateway and is
    /// sent no key of it. The certificate is listed, and the warning
    /// says that it reaches no followed worker, never that it does nothing.
    /// The key (`api_key`) is not listed: it guards this gateway's own
    /// routes too, so a gateway that keeps its routes behind a key would be
    /// warned at every start. The warning's last sentence says both facts
    /// wherever a listed setting is named. A setting that starts to reach a
    /// followed worker leaves this list. Pure over the configuration so the
    /// rule is testable; start-up logs it with the configuration's other
    /// warnings.
    pub(crate) fn grand_central_address_scope_warning(config: &RouterConfig) -> Option<String> {
        // The name of each listed field that `$said` holds otherwise than
        // `$stock` does, in the order of the list.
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

        // IGW may receive workers dynamically: only the mode-level
        // compatibility above applies to it.
        if config.enable_igw {
            return Ok(());
        }

        // No rule counts the worker URLs a policy is given: a URL registers
        // one worker per data-parallel rank of its engine, which start-up
        // does not know. A policy that compares two workers picks the one
        // it has where there is one.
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
#[path = "../../tests/unit/config/validation/grand_central_address.rs"]
mod grand_central_address;
