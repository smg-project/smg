//! Phase 1b to phase 3 of the start-up: secrets resolved into the flag fields, the start-up
//! announced, and the server configuration assembled from the flags.

use std::{collections::HashMap, io};

use rand::{distr::Alphanumeric, RngExt};
use smg_auth::{ApiKeyEntry, ControlPlaneAuthConfig, JwtConfig, Role};
use smg_grand_central::document::operator::MAX_DOCUMENT_BYTES;
use smg_mesh::{MTLSConfig, MeshServerConfig};
use smg_service_discovery::RuntimeDiscoveryConfig;
use smg_worker::identity::{
    basic::{ConnectionMode, RuntimeType},
    endpoint::Endpoint,
};

use super::{
    secrets::{
        EnvLookup, API_KEY_SETTING, CONTROL_PLANE_API_KEYS_SETTING, POSTGRES_DB_URL_SETTING,
        REDIS_URL_SETTING, TENANT_API_KEYS_SETTING,
    },
    value::parse_role_mapping,
    Backend, CliArgs, DiscoveryProvider,
};
use crate::{
    config::{
        bind_socket_addr,
        secrets::{parse_control_plane_api_key, parse_tenant_api_key},
        validate_mesh_server_name, CacheIndexKind, CircuitBreakerConfig, ConfigError, ConfigResult,
        ConsulDiscoveryConfig, DiscoveryConfig, FileDiscoveryConfig, HealthCheckConfig,
        HistoryBackend, KubernetesDiscoveryConfig, ManualAssignmentMode, MemoryConfig,
        MetricsConfig, OracleConfig, PdPairingMode, PdReadinessConfig, PolicyConfig,
        PostgresConfig, ReadinessRoleConfig, RedisConfig, RetryConfig, RouterConfig,
        RouterConfigBuilder, RoutingKeyOverrideConfig, RoutingMode, SchemaConfig,
        SlurmDiscoveryConfig, TokenizerCacheConfig, TraceConfig,
        DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
    },
    mesh::discovery::MeshDiscoveryConfig,
    observability::metrics::PrometheusConfig,
    policies::cost::DEFAULT_POLICY as DEFAULT_SELECTION_POLICY,
    routers::common::placement::NO_PLAN_BOUND_CODE,
    secrets::SecretFiles,
    server::{
        posture::{SecretSource, SecretSources},
        ServerConfig,
    },
    version,
};

enum OracleConnectSource {
    Dsn { descriptor: String },
    Wallet { path: String, alias: String },
}

impl CliArgs {
    /// Phase 1b: the command line beats the environment, and a value from either together with a
    /// file is refused rather than ranked.
    pub(crate) fn resolve_secret_sources(&mut self, env: EnvLookup<'_>) -> ConfigResult<()> {
        let mut sources = SecretSources::default();
        let mut files = SecretFiles::default();
        let from_file = SecretSource::File;
        if let Some((value, source)) = API_KEY_SETTING.resolve_value(
            self.integrations.api_key.as_deref(),
            self.integrations.api_key_file.as_deref(),
            env,
        )? {
            self.integrations.api_key = Some(value);
            sources.api_key = Some(source);
            if source == from_file {
                files.api_key =
                    API_KEY_SETTING.file(self.integrations.api_key_file.as_deref(), env)?;
            }
        }
        if let Some((entries, source)) = TENANT_API_KEYS_SETTING.resolve_entries(
            &self.integrations.tenant_api_keys,
            self.integrations.tenant_api_keys_file.as_deref(),
            env,
        )? {
            sources.tenant_api_keys = Some((source, entries.len()));
            self.integrations.tenant_api_keys = entries;
            if source == from_file {
                files.tenant_api_keys = TENANT_API_KEYS_SETTING
                    .file(self.integrations.tenant_api_keys_file.as_deref(), env)?;
            }
        }
        if let Some((entries, source)) = CONTROL_PLANE_API_KEYS_SETTING.resolve_entries(
            &self.integrations.control_plane_api_keys,
            self.integrations.control_plane_api_keys_file.as_deref(),
            env,
        )? {
            sources.control_plane_api_keys = Some((source, entries.len()));
            self.integrations.control_plane_api_keys = entries;
            if source == from_file {
                files.control_plane_api_keys = CONTROL_PLANE_API_KEYS_SETTING.file(
                    self.integrations.control_plane_api_keys_file.as_deref(),
                    env,
                )?;
            }
        }
        if self.model.history_backend == "postgres" {
            if let Some((value, source)) = POSTGRES_DB_URL_SETTING.resolve_value(
                self.integrations.postgres_db_url.as_deref(),
                self.integrations.postgres_db_url_file.as_deref(),
                env,
            )? {
                self.integrations.postgres_db_url = Some(value);
                sources.postgres_db_url = Some(source);
            }
        }
        if self.model.history_backend == "redis" {
            if let Some((value, source)) = REDIS_URL_SETTING.resolve_value(
                self.integrations.redis_url.as_deref(),
                self.integrations.redis_url_file.as_deref(),
                env,
            )? {
                self.integrations.redis_url = Some(value);
                sources.redis_url = Some(source);
            }
        }
        self.integrations.secret_sources = sources;
        self.integrations.secret_files = files;
        Ok(())
    }
}

impl CliArgs {
    fn pd_readiness_config(&self) -> Option<PdReadinessConfig> {
        let configured = self.routing.readiness_prefill_expected_workers.is_some()
            || self.routing.readiness_prefill_min_healthy_workers.is_some()
            || self.routing.readiness_prefill_min_healthy_percent.is_some()
            || self.routing.readiness_decode_min_healthy_workers.is_some()
            || self.routing.readiness_decode_expected_workers.is_some()
            || self.routing.readiness_decode_min_healthy_percent.is_some();
        configured.then(|| PdReadinessConfig {
            prefill: ReadinessRoleConfig {
                expected_workers: self.routing.readiness_prefill_expected_workers,
                min_healthy_workers: self
                    .routing
                    .readiness_prefill_min_healthy_workers
                    .unwrap_or(1),
                min_healthy_percent: self.routing.readiness_prefill_min_healthy_percent,
            },
            decode: ReadinessRoleConfig {
                expected_workers: self.routing.readiness_decode_expected_workers,
                min_healthy_workers: self
                    .routing
                    .readiness_decode_min_healthy_workers
                    .unwrap_or(1),
                min_healthy_percent: self.routing.readiness_decode_min_healthy_percent,
            },
        })
    }

    /// A configuration that asks for authentication but cannot be honoured is an error: silently
    /// dropping it would start the control plane open.
    pub(crate) fn build_control_plane_auth_config(&self) -> ConfigResult<ControlPlaneAuthConfig> {
        let jwt = match (
            &self.integrations.jwt_issuer,
            &self.integrations.jwt_audience,
        ) {
            (Some(issuer), Some(audience)) => {
                // One malformed mapping refuses the start: dropped, it could widen access
                let role_mapping = self
                    .integrations
                    .jwt_role_mapping
                    .iter()
                    .map(|m| parse_role_mapping(m))
                    .collect::<ConfigResult<HashMap<String, Role>>>()?;

                let mut jwt_config = JwtConfig::new(issuer.clone(), audience.clone());
                jwt_config
                    .role_claim
                    .clone_from(&self.integrations.jwt_role_claim);
                jwt_config.role_mapping = role_mapping;
                if let Some(jwks_uri) = &self.integrations.jwt_jwks_uri {
                    jwt_config.jwks_uri = Some(jwks_uri.clone());
                }
                Some(jwt_config)
            }
            (Some(_), None) => {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--jwt-issuer requires --jwt-audience (control-plane JWT authentication would otherwise be silently disabled)".to_string(),
                });
            }
            (None, Some(_)) => {
                return Err(ConfigError::IncompatibleConfig {
                    reason: "--jwt-audience requires --jwt-issuer (control-plane JWT authentication would otherwise be silently disabled)".to_string(),
                });
            }
            (None, None) => None,
        };

        let api_keys = self
            .integrations
            .control_plane_api_keys
            .iter()
            .map(|k| parse_control_plane_api_key(k))
            .collect::<ConfigResult<Vec<ApiKeyEntry>>>()?;

        Ok(ControlPlaneAuthConfig {
            jwt,
            api_keys,
            audit_enabled: !self.integrations.disable_audit_logging,
        })
    }

    fn selected_discovery_provider(&self) -> Option<DiscoveryProvider> {
        if self.discovery.service_discovery {
            Some(DiscoveryProvider::Kubernetes)
        } else {
            self.discovery.discovery_provider
        }
    }

    pub(super) fn igw_mode(&self) -> (bool, Option<&'static str>) {
        if self.routing.enable_igw || self.is_sglang_epd() {
            return (self.routing.enable_igw, None);
        }
        let why = if self.selected_discovery_provider().is_some() {
            "service discovery is turned on"
        } else if self.routing.grand_central_address.is_some()
            && !matches!(
                self.model.backend,
                Some(Backend::Openai | Backend::Anthropic | Backend::Gemini)
            )
        {
            "the gateway follows its controller's worker list (--grand-central-address)"
        } else {
            return (false, None);
        };
        (true, Some(why))
    }

    fn parse_label_selector(selector_list: &[String]) -> HashMap<String, String> {
        let tokens: Vec<String> = selector_list
            .iter()
            .flat_map(|entry| entry.split_whitespace())
            .map(str::to_string)
            .collect();
        Self::parse_selector(&tokens)
    }

    /// Every list this reads has passed `validate_flag_formats`, so no entry lacks a `=`.
    fn parse_selector(selector_list: &[String]) -> HashMap<String, String> {
        let mut map = HashMap::new();
        for item in selector_list {
            if let Some(eq_pos) = item.find('=') {
                let key = item[..eq_pos].to_string();
                let value = item[eq_pos + 1..].to_string();
                map.insert(key, value);
            }
        }
        map
    }

    pub(crate) fn metrics_host(&self) -> String {
        self.serving
            .prometheus_host
            .clone()
            .unwrap_or_else(|| MetricsConfig::default_host_for(&self.routing.host))
    }

    fn parse_mesh_socket_addr(
        host: &str,
        port: u16,
        field: &str,
    ) -> ConfigResult<std::net::SocketAddr> {
        bind_socket_addr(host, port).map_err(|e| ConfigError::InvalidValue {
            field: field.to_string(),
            value: host.to_string(),
            reason: format!("invalid mesh socket address: {e}"),
        })
    }

    pub(crate) fn build_mesh_server_config(&self) -> ConfigResult<Option<MeshServerConfig>> {
        if !self.integrations.enable_mesh {
            return Ok(None);
        }

        let self_name = if let Some(name) = &self.integrations.mesh_server_name {
            validate_mesh_server_name(name)?;
            name.to_string()
        } else {
            let mut rng = rand::rng();
            let random_string: String = (0..4).map(|_| rng.sample(Alphanumeric) as char).collect();
            format!("Mesh_{random_string}")
        };

        let init_peers = self
            .integrations
            .mesh_peer_urls
            .iter()
            .filter(|url| !crate::config::is_mesh_peer_name(url))
            .map(|url| {
                url.parse::<std::net::SocketAddr>()
                    .ok()
                    .filter(|peer| peer.port() != 0)
                    .ok_or_else(|| ConfigError::InvalidValue {
                        field: "mesh_peer_urls".to_string(),
                        value: url.clone(),
                        reason: "expected ip:port or host:port".to_string(),
                    })
            })
            .collect::<ConfigResult<Vec<_>>>()?;

        // Port 0 is meaningless as an advertised mesh port: peers gossip this port and cannot dial
        // an ephemeral bind.
        if self.integrations.mesh_port == 0 {
            return Err(ConfigError::InvalidValue {
                field: "mesh_port".to_string(),
                value: self.integrations.mesh_port.to_string(),
                reason: "mesh port cannot be 0; peers dial the advertised port, \
                         so it must be a fixed, routable one"
                    .to_string(),
            });
        }

        let bind_addr = Self::parse_mesh_socket_addr(
            &self.integrations.mesh_host,
            self.integrations.mesh_port,
            "mesh_host",
        )?;
        let (advertise_host, advertise_field) =
            if let Some(host) = self.integrations.mesh_advertise_host.as_deref() {
                (host, "mesh_advertise_host")
            } else {
                (self.integrations.mesh_host.as_str(), "mesh_host")
            };
        let advertise_addr = Self::parse_mesh_socket_addr(
            advertise_host,
            self.integrations.mesh_port,
            advertise_field,
        )?;

        if advertise_addr.ip().is_unspecified() {
            return Err(ConfigError::InvalidValue {
                field: advertise_field.to_string(),
                value: advertise_host.to_string(),
                reason:
                    "mesh advertise address cannot be unspecified; set --mesh-advertise-host to a routable node IP".to_string(),
            });
        }

        Ok(Some(MeshServerConfig {
            self_name,
            bind_addr,
            advertise_addr,
            init_peers,
            mtls_config: self.mesh_mtls_config()?,
        }))
    }

    fn mesh_mtls_config(&self) -> ConfigResult<Option<MTLSConfig>> {
        let (Some(ca), Some(cert), Some(key)) = (
            &self.integrations.mesh_tls_ca_cert,
            &self.integrations.mesh_tls_cert,
            &self.integrations.mesh_tls_key,
        ) else {
            return Ok(None);
        };
        for (field, path) in [
            ("mesh_tls_ca_cert", ca),
            ("mesh_tls_cert", cert),
            ("mesh_tls_key", key),
        ] {
            std::fs::metadata(path).map_err(|e| ConfigError::InvalidValue {
                field: field.to_string(),
                value: path.clone(),
                reason: format!("cannot read the file: {e}"),
            })?;
        }
        Ok(Some(MTLSConfig {
            ca_cert_path: ca.into(),
            server_cert_path: cert.into(),
            server_key_path: key.into(),
            ..MTLSConfig::default()
        }))
    }

    /// A policy document replaces the routing flags, so with no policy named the configuration's
    /// default stands in and the document decides.
    fn routing_policy(&self) -> PolicyConfig {
        match self.routing.policy.as_deref() {
            Some(policy) => self.parse_policy(policy),
            None if self.routing.policy_spec.is_some() => RouterConfig::default().policy,
            None => self.parse_policy("cache_aware"),
        }
    }

    fn parse_policy(&self, policy_str: &str) -> PolicyConfig {
        match policy_str {
            "random" => PolicyConfig::Random,
            "round_robin" => PolicyConfig::RoundRobin,
            "passthrough" => PolicyConfig::Passthrough,
            "cache_aware" => PolicyConfig::CacheAware {
                cache_threshold: self.routing.cache_threshold,
                balance_abs_threshold: self.routing.balance_abs_threshold,
                balance_rel_threshold: self.routing.balance_rel_threshold,
                eviction_interval_secs: self.routing.eviction_interval,
                max_tree_size: self.routing.max_tree_size,
                block_size: self.routing.block_size,
                balance_token_usage_threshold: self.routing.balance_token_usage_threshold,
                overload_token_usage_threshold: self.routing.overload_token_usage_threshold,
                overlap_decay: self.routing.overlap_decay,
                selection_temperature: self.routing.selection_temperature,
                cache_index: Self::parse_cache_index(&self.routing.cache_index),
                cache_ttl_secs: self.routing.cache_ttl_secs,
                cache_boundaries: self.routing.cache_boundaries.clone(),
                selection_policy: (self.routing.selection_policy != DEFAULT_SELECTION_POLICY)
                    .then(|| self.routing.selection_policy.clone()),
                selection_accounting_ttl_ms: self.routing.selection_accounting_ttl_ms,
                balance_prefix_margin_tokens: self.routing.balance_prefix_margin_tokens,
                balance_uncached_credit: self.routing.balance_uncached_credit,
            },
            "power_of_two" => PolicyConfig::PowerOfTwo {
                load_metric: self.routing.power_of_two_load_metric,
            },
            "least_load" => PolicyConfig::LeastLoad {
                kv_pressure_weight: self.routing.least_load_kv_pressure_weight,
                mean_prefill_tokens: self.routing.least_load_mean_prefill_tokens,
                default_throughput: self.routing.least_load_default_throughput,
            },
            "bucket" => PolicyConfig::Bucket {
                balance_abs_threshold: self.routing.balance_abs_threshold,
                balance_rel_threshold: self.routing.balance_rel_threshold,
                bucket_adjust_interval_secs: self.routing.bucket_adjust_interval_secs,
            },
            "prefix_hash" => PolicyConfig::PrefixHash {
                prefix_token_count: self.routing.prefix_token_count,
                load_factor: self.routing.prefix_hash_load_factor,
                balance_abs_threshold: self.routing.prefix_hash_balance_abs_threshold,
                cache_boundaries: self.routing.cache_boundaries.clone(),
            },
            "consistent_hashing" => PolicyConfig::ConsistentHashing,
            "manual" => PolicyConfig::Manual {
                eviction_interval_secs: self.routing.eviction_interval,
                max_idle_secs: self.routing.max_idle_secs,
                assignment_mode: Self::parse_assignment_mode(
                    self.routing.assignment_mode.as_deref(),
                    ManualAssignmentMode::Random,
                ),
            },
            _ => PolicyConfig::RoundRobin,
        }
    }

    #[expect(
        clippy::panic,
        reason = "unreachable: clap value_parser restricts valid cache index kinds"
    )]
    fn parse_cache_index(kind: &str) -> CacheIndexKind {
        match kind {
            "tree" => CacheIndexKind::Tree,
            "hash" => CacheIndexKind::Hash,
            other => panic!("Unknown cache index: {other}"),
        }
    }

    #[expect(
        clippy::panic,
        reason = "unreachable: clap value_parser restricts valid assignment modes"
    )]
    fn parse_assignment_mode(
        mode: Option<&str>,
        default: ManualAssignmentMode,
    ) -> ManualAssignmentMode {
        let Some(mode) = mode else { return default };
        match mode {
            "random" => ManualAssignmentMode::Random,
            "min_load" => ManualAssignmentMode::MinLoad,
            "min_group" => ManualAssignmentMode::MinGroup,
            "delegate" => ManualAssignmentMode::Delegate,
            other => panic!("Unknown assignment mode: {other}"),
        }
    }

    fn load_schema_config(&self) -> ConfigResult<Option<SchemaConfig>> {
        match &self.model.schema_config {
            Some(path) => {
                let content =
                    std::fs::read_to_string(path).map_err(|e| ConfigError::ValidationFailed {
                        reason: format!("Failed to read schema config file '{path}': {e}"),
                    })?;
                let schema: SchemaConfig =
                    serde_yaml::from_str(&content).map_err(|e| ConfigError::ValidationFailed {
                        reason: format!("Failed to parse schema config file '{path}': {e}"),
                    })?;
                Ok(Some(schema))
            }
            None => Ok(None),
        }
    }

    fn resolve_oracle_connect_details(&self) -> ConfigResult<OracleConnectSource> {
        if let Some(dsn) = self.integrations.oracle_dsn.clone() {
            return Ok(OracleConnectSource::Dsn { descriptor: dsn });
        }

        let wallet_path = self
            .integrations
            .oracle_wallet_path
            .clone()
            .ok_or_else(|| ConfigError::MissingRequired {
                field: "oracle_wallet_path or ATP_WALLET_PATH".to_string(),
            })?;

        let tns_alias = self.integrations.oracle_tns_alias.clone().ok_or_else(|| {
            ConfigError::MissingRequired {
                field: "oracle_tns_alias or ATP_TNS_ALIAS".to_string(),
            }
        })?;

        Ok(OracleConnectSource::Wallet {
            path: wallet_path,
            alias: tns_alias,
        })
    }

    pub(crate) fn build_oracle_config(
        &self,
        schema: Option<SchemaConfig>,
    ) -> ConfigResult<OracleConfig> {
        let (wallet_path, connect_descriptor) = match self.resolve_oracle_connect_details()? {
            OracleConnectSource::Dsn { descriptor } => (None, descriptor),
            OracleConnectSource::Wallet { path, alias } => (Some(path), alias),
        };
        let (username, password) = if self.integrations.oracle_external_auth {
            (
                self.integrations.oracle_user.clone().unwrap_or_default(),
                self.integrations
                    .oracle_password
                    .clone()
                    .unwrap_or_default(),
            )
        } else {
            (
                self.integrations.oracle_user.clone().ok_or_else(|| {
                    ConfigError::MissingRequired {
                        field: "oracle_user or ATP_USER".to_string(),
                    }
                })?,
                self.integrations.oracle_password.clone().ok_or_else(|| {
                    ConfigError::MissingRequired {
                        field: "oracle_password or ATP_PASSWORD".to_string(),
                    }
                })?,
            )
        };

        let pool_min = self
            .integrations
            .oracle_pool_min
            .unwrap_or_else(OracleConfig::default_pool_min);
        let pool_max = self
            .integrations
            .oracle_pool_max
            .unwrap_or_else(OracleConfig::default_pool_max);

        if pool_min == 0 {
            return Err(ConfigError::InvalidValue {
                field: "oracle_pool_min".to_string(),
                value: pool_min.to_string(),
                reason: "pool minimum must be at least 1".to_string(),
            });
        }

        if pool_max < pool_min {
            return Err(ConfigError::InvalidValue {
                field: "oracle_pool_max".to_string(),
                value: pool_max.to_string(),
                reason: "pool maximum must be greater than or equal to minimum".to_string(),
            });
        }

        let pool_timeout_secs = self
            .integrations
            .oracle_pool_timeout_secs
            .unwrap_or_else(OracleConfig::default_pool_timeout_secs);

        let ocf = OracleConfig {
            wallet_path,
            connect_descriptor,
            external_auth: self.integrations.oracle_external_auth,
            username,
            password,
            pool_min,
            pool_max,
            pool_timeout_secs,
            op_timeout_secs: self
                .integrations
                .oracle_op_timeout_secs
                .unwrap_or_else(OracleConfig::default_op_timeout_secs),
            schema,
        };
        ocf.validate_bounds()
            .map_err(|e| ConfigError::ValidationFailed { reason: e })?;
        Ok(ocf)
    }

    pub(crate) fn build_postgres_config(
        &self,
        schema: Option<SchemaConfig>,
    ) -> ConfigResult<PostgresConfig> {
        let db_url = self
            .integrations
            .postgres_db_url
            .clone()
            .unwrap_or_default();
        let pool_max = self
            .integrations
            .postgres_pool_max_size
            .unwrap_or_else(PostgresConfig::default_pool_max);
        let pcf = PostgresConfig {
            db_url,
            pool_max,
            op_timeout_secs: self
                .integrations
                .postgres_op_timeout_secs
                .unwrap_or_else(PostgresConfig::default_op_timeout_secs),
            schema,
        };
        pcf.validate().map_err(|e| ConfigError::ValidationFailed {
            reason: e.to_string(),
        })?;
        Ok(pcf)
    }

    pub(crate) fn build_redis_config(
        &self,
        schema: Option<SchemaConfig>,
    ) -> ConfigResult<RedisConfig> {
        let url = self.integrations.redis_url.clone().unwrap_or_default();
        let pool_max = self.integrations.redis_pool_max_size.unwrap_or(16);

        let retention_days = match self.integrations.redis_retention_days {
            Some(-1) => None, // Persistent
            // A retention of 0 days would expire every record as it is
            // written; -1 is the one spelling of persistent records.
            Some(d) if d <= 0 => {
                return Err(ConfigError::InvalidValue {
                    field: "redis_retention_days".to_string(),
                    value: d.to_string(),
                    reason: "Must be at least 1 (-1 keeps records persistent)".to_string(),
                });
            }
            Some(d) => Some(d as u64),
            None => Some(30), // Default 30 days
        };

        let rcf = RedisConfig {
            url,
            pool_max,
            op_timeout_secs: self
                .integrations
                .redis_op_timeout_secs
                .unwrap_or_else(RedisConfig::default_op_timeout_secs),
            retention_days,
            schema,
        };
        rcf.validate().map_err(|e| ConfigError::ValidationFailed {
            reason: e.to_string(),
        })?;
        Ok(rcf)
    }

    /// Only flags whose raw form never reaches `RouterConfig`: a field it carries is checked by
    /// `ConfigValidator`, which every construction path runs.
    fn validate_flag_formats(&self) -> ConfigResult<()> {
        let invalid = |field: &str, value: &str, reason: &str| ConfigError::InvalidValue {
            field: field.to_string(),
            value: value.to_string(),
            reason: reason.to_string(),
        };
        PrometheusConfig::validate_duration_buckets(&self.serving.prometheus_duration_buckets)?;
        for entry in &self.serving.storage_context_headers {
            if !entry.contains('=') {
                return Err(invalid(
                    "storage_context_headers",
                    entry,
                    "expected 'header-name=context-key'",
                ));
            }
        }
        for (field, entries) in [
            ("selector", &self.discovery.selector),
            ("encode_selector", &self.discovery.encode_selector),
            ("prefill_selector", &self.discovery.prefill_selector),
            ("decode_selector", &self.discovery.decode_selector),
            ("router_selector", &self.discovery.router_selector),
        ] {
            for entry in entries {
                let mut tokens = entry.split_whitespace().peekable();
                if tokens.peek().is_none() {
                    return Err(invalid(field, entry, "expected 'key=value'"));
                }
                for token in tokens {
                    match token.split_once('=') {
                        Some((key, _)) if !key.is_empty() => {}
                        _ => return Err(invalid(field, token, "expected 'key=value'")),
                    }
                }
            }
        }
        for mapping in &self.integrations.jwt_role_mapping {
            match mapping.split_once('=') {
                Some((idp_role, gateway_role))
                    if !idp_role.is_empty()
                        && matches!(
                            gateway_role.to_ascii_lowercase().as_str(),
                            "admin" | "user"
                        ) => {}
                _ => {
                    return Err(invalid(
                        "jwt_role_mapping",
                        mapping,
                        "expected 'idp_role=admin' or 'idp_role=user'",
                    ))
                }
            }
        }
        Ok(())
    }

    pub(crate) fn ignored_companions(
        &self,
        prefill_urls: &[(String, Option<u16>)],
        encode_urls: &[(String, Option<u16>)],
    ) -> Vec<String> {
        const PD: &str = "without --pd-disaggregation (or --epd-disaggregation)";
        const EPD: &str = "without --epd-disaggregation";
        let pd = self.workers.pd_disaggregation || self.workers.epd_disaggregation;
        let epd = self.workers.epd_disaggregation;
        let provider = self.selected_discovery_provider();
        let kubernetes = provider == Some(DiscoveryProvider::Kubernetes);
        let selectors = match provider {
            None => "without --service-discovery".to_string(),
            Some(provider) => {
                format!("under --discovery-provider {provider}: it selects Kubernetes pods")
            }
        };
        let source = if self.discovery.service_discovery {
            "--service-discovery".to_string()
        } else {
            provider.map_or_else(String::new, |provider| {
                format!("--discovery-provider {provider}")
            })
        };
        let ignored = |flag: &str, needs: &str| format!("{flag} is ignored {needs}");
        let warnings = [
            (!prefill_urls.is_empty() && !pd, ignored("--prefill", PD)),
            (
                !self.workers.decode.is_empty() && !pd,
                ignored("--decode", PD),
            ),
            (
                self.workers.prefill_policy.is_some() && !pd,
                ignored("--prefill-policy", PD),
            ),
            (
                self.workers.decode_policy.is_some() && !pd,
                ignored("--decode-policy", PD),
            ),
            (!encode_urls.is_empty() && !epd, ignored("--encode", EPD)),
            (
                self.workers.encode_policy.is_some() && !epd,
                ignored("--encode-policy", EPD),
            ),
            (
                !self.discovery.selector.is_empty() && !kubernetes,
                ignored("--selector", selectors.as_str()),
            ),
            (
                !self.discovery.prefill_selector.is_empty() && !kubernetes,
                ignored("--prefill-selector", selectors.as_str()),
            ),
            (
                !self.discovery.decode_selector.is_empty() && !kubernetes,
                ignored("--decode-selector", selectors.as_str()),
            ),
            (
                !self.discovery.encode_selector.is_empty() && !kubernetes,
                ignored("--encode-selector", selectors.as_str()),
            ),
            (
                !self.discovery.router_selector.is_empty() && !kubernetes,
                ignored("--router-selector", selectors.as_str()),
            ),
            (
                provider.is_some() && !self.routing.worker_urls.is_empty(),
                format!(
                    "--worker-urls and {source} are both given: both are worker sources, \
                     the listed workers register first and the discovered ones join them"
                ),
            ),
            // Under Grand Central the spec built from the flags takes the file's classes as its
            // tenants' caps, with the scheduler on or off.
            (
                self.serving.priority_scheduler_config.is_some()
                    && !self.serving.priority_scheduler_enabled
                    && self.routing.grand_central != "on",
                ignored(
                    "--priority-scheduler-config",
                    "without --priority-scheduler-enabled",
                ),
            ),
            (
                self.serving.tenant_rate_limit_config.is_some()
                    && !self.serving.tenant_rate_limit_enabled,
                ignored(
                    "--tenant-rate-limit-config",
                    "without --tenant-rate-limit-enabled",
                ),
            ),
        ];
        warnings
            .into_iter()
            .filter_map(|(applies, warning)| applies.then_some(warning))
            .collect()
    }

    /// One line each on stderr: the logger is not up when the flags are read.
    #[expect(clippy::print_stderr, reason = "pre-logger CLI configuration warnings")]
    fn warn_ignored_companions(
        &self,
        prefill_urls: &[(String, Option<u16>)],
        encode_urls: &[(String, Option<u16>)],
    ) {
        for ignored in self.ignored_companions(prefill_urls, encode_urls) {
            eprintln!("WARNING: {ignored}");
        }
    }

    fn routing_mode(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
        encode_urls: Vec<(String, Option<u16>)>,
    ) -> RoutingMode {
        let policy = |name: Option<&String>| name.map(|p| self.parse_policy(p));
        match (
            self.model.backend,
            self.workers.epd_disaggregation,
            self.workers.pd_disaggregation,
        ) {
            (Some(Backend::Openai), _, _) => RoutingMode::OpenAI {
                worker_urls: self.routing.worker_urls.clone(),
            },
            (Some(Backend::Anthropic), _, _) => RoutingMode::Anthropic {
                worker_urls: self.routing.worker_urls.clone(),
            },
            (Some(Backend::Gemini), _, _) => RoutingMode::Gemini {
                worker_urls: self.routing.worker_urls.clone(),
            },
            (_, true, _) => RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls: self.workers.decode.clone(),
                encode_policy: policy(self.workers.encode_policy.as_ref()),
                prefill_policy: policy(self.workers.prefill_policy.as_ref()),
                decode_policy: policy(self.workers.decode_policy.as_ref()),
            },
            (_, false, true) => RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls: self.workers.decode.clone(),
                prefill_policy: policy(self.workers.prefill_policy.as_ref()),
                decode_policy: policy(self.workers.decode_policy.as_ref()),
            },
            (_, false, false) => RoutingMode::Regular {
                worker_urls: self.routing.worker_urls.clone(),
            },
        }
    }

    fn discovery_config(&self) -> ConfigResult<Option<DiscoveryConfig>> {
        let provider = self.selected_discovery_provider();
        let incompatible = |reason: &str| {
            Err(ConfigError::IncompatibleConfig {
                reason: reason.to_string(),
            })
        };
        if provider != Some(DiscoveryProvider::File) && self.discovery.discovery_file.is_some() {
            return incompatible("--discovery-file applies only to --discovery-provider file");
        }
        if provider.is_none() && self.discovery.discovery_check_interval_secs.is_some() {
            return incompatible("--discovery-check-interval-secs needs a discovery provider");
        }
        if provider != Some(DiscoveryProvider::Slurm) && self.has_slurm_flags() {
            return incompatible("The --slurm-* flags apply only to --discovery-provider slurm");
        }
        if provider != Some(DiscoveryProvider::Consul) && self.has_consul_flags() {
            return incompatible("The --consul-* flags apply only to --discovery-provider consul");
        }
        let interval = self
            .discovery
            .discovery_check_interval_secs
            .unwrap_or(DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS);
        Ok(match provider {
            None => None,
            Some(DiscoveryProvider::Kubernetes) => {
                Some(DiscoveryConfig::Kubernetes(KubernetesDiscoveryConfig {
                    namespace: self.discovery.service_discovery_namespace.clone(),
                    port: self.discovery.service_discovery_port,
                    check_interval_secs: interval,
                    selector: Self::parse_label_selector(&self.discovery.selector),
                    encode_selector: Self::parse_label_selector(&self.discovery.encode_selector),
                    prefill_selector: Self::parse_label_selector(&self.discovery.prefill_selector),
                    decode_selector: Self::parse_label_selector(&self.discovery.decode_selector),
                    bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
                    worker_ports_annotation: "smg.ai/worker-ports".to_string(),
                    kv_connector_annotation: self.discovery.kv_connector_annotation.clone(),
                    kv_engine_id_annotation: self.discovery.kv_engine_id_annotation.clone(),
                    pairing_protocol_label: self.discovery.pairing_protocol_label.clone(),
                    router_selector: Self::parse_label_selector(&self.discovery.router_selector),
                    router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
                    model_id_source: self.discovery.model_id_from.clone(),
                }))
            }
            Some(DiscoveryProvider::File) => Some(DiscoveryConfig::File(FileDiscoveryConfig {
                path: self.discovery.discovery_file.clone().ok_or_else(|| {
                    ConfigError::MissingRequired {
                        field: "--discovery-file".to_string(),
                    }
                })?,
                check_interval_secs: interval,
            })),
            Some(DiscoveryProvider::Slurm) => Some(DiscoveryConfig::Slurm(SlurmDiscoveryConfig {
                job_names: self.discovery.slurm_job_name.clone(),
                encode_job_names: self.discovery.slurm_encode_job_name.clone(),
                prefill_job_names: self.discovery.slurm_prefill_job_name.clone(),
                decode_job_names: self.discovery.slurm_decode_job_name.clone(),
                port: self
                    .discovery
                    .slurm_port
                    .ok_or_else(|| ConfigError::MissingRequired {
                        field: "--slurm-port".to_string(),
                    })?,
                bootstrap_port: self.discovery.slurm_bootstrap_port,
                user: self.discovery.slurm_user.clone(),
                account: self.discovery.slurm_account.clone(),
                partition: self.discovery.slurm_partition.clone(),
                check_interval_secs: interval,
            })),
            Some(DiscoveryProvider::Consul) => {
                Some(DiscoveryConfig::Consul(ConsulDiscoveryConfig {
                    service: self.discovery.consul_service.clone().ok_or_else(|| {
                        ConfigError::MissingRequired {
                            field: "--consul-service".to_string(),
                        }
                    })?,
                    address: self.discovery.consul_address.clone(),
                    datacenter: self.discovery.consul_datacenter.clone(),
                    check_interval_secs: interval,
                }))
            }
        })
    }

    fn has_consul_flags(&self) -> bool {
        self.discovery.consul_service.is_some()
            || self.discovery.consul_address.is_some()
            || self.discovery.consul_datacenter.is_some()
    }

    fn has_slurm_flags(&self) -> bool {
        [
            &self.discovery.slurm_job_name,
            &self.discovery.slurm_encode_job_name,
            &self.discovery.slurm_prefill_job_name,
            &self.discovery.slurm_decode_job_name,
        ]
        .iter()
        .any(|names| !names.is_empty())
            || self.discovery.slurm_port.is_some()
            || self.discovery.slurm_bootstrap_port.is_some()
            || self.discovery.slurm_user.is_some()
            || self.discovery.slurm_account.is_some()
            || self.discovery.slurm_partition.is_some()
    }

    /// Over ZMQ the EngineCore handshake carries no engine identity, so the runtime cannot be
    /// probed and must be declared; HTTP/gRPC keep auto-detection (None).
    fn startup_worker_runtime_type(&self, connection_mode: ConnectionMode) -> Option<RuntimeType> {
        if connection_mode != ConnectionMode::Zmq {
            return None;
        }
        match self.model.backend {
            Some(Backend::Vllm) => Some(RuntimeType::Vllm),
            Some(Backend::Tokenspeed) => Some(RuntimeType::TokenSpeed),
            Some(Backend::Sglang) => Some(RuntimeType::Sglang),
            _ => None,
        }
    }

    fn model_aliases(entries: &[String]) -> ConfigResult<HashMap<String, String>> {
        let mut model_aliases: HashMap<String, String> = HashMap::new();
        for entry in entries {
            let Some((alias, canonical)) = entry.split_once('=') else {
                return Err(ConfigError::InvalidValue {
                    field: "model_alias".to_string(),
                    value: entry.clone(),
                    reason: "Expected: <alias>=<canonical>".to_string(),
                });
            };
            if let Some(previous) = model_aliases.insert(alias.to_string(), canonical.to_string()) {
                if previous != canonical {
                    return Err(ConfigError::InvalidValue {
                        field: "model_alias".to_string(),
                        value: alias.to_string(),
                        reason: format!("Alias maps to both '{previous}' and '{canonical}'"),
                    });
                }
            }
        }
        Ok(model_aliases)
    }

    fn is_sglang_epd(&self) -> bool {
        self.workers.epd_disaggregation && matches!(self.model.backend, Some(Backend::Sglang))
    }

    fn effective_connection_mode(&self, mode: &RoutingMode) -> ConnectionMode {
        if self.is_sglang_epd() {
            ConnectionMode::Grpc
        } else {
            mode.connection_mode()
        }
    }

    fn effective_startup_worker_runtime_type(
        &self,
        connection_mode: ConnectionMode,
    ) -> Option<RuntimeType> {
        if self.is_sglang_epd() {
            Some(RuntimeType::Sglang)
        } else {
            self.startup_worker_runtime_type(connection_mode)
        }
    }

    /// The routing part of the configuration: what a policy document reads,
    /// the multi-router mode with it, and what the validator's routing rules
    /// read beside it (the workers' discovery and the data-parallel
    /// setting). The connection mode and startup worker runtime belong to it:
    /// worker URLs normally decide the transport, while native SGLang EPD pins
    /// gRPC and `RuntimeType::Sglang`, and a pair's document follows it. A
    /// start's assembly builds on the routing part and `--print-policy-spec`
    /// converts it alone, so the two read one routing part. No file is read
    /// here.
    ///
    /// The part holds what the document's caps are read from as well
    /// (`RouterConfig::policy_document`): the priority scheduler's default
    /// class, the path of its file, and whether the tenant header is
    /// trusted. The file is read where the document is built.
    fn routing_part(&self, mode: RoutingMode) -> ConfigResult<RouterConfigBuilder> {
        let (enable_igw, _) = self.igw_mode();
        let connection_mode = self.effective_connection_mode(&mode);
        let startup_worker_runtime_type =
            self.effective_startup_worker_runtime_type(connection_mode);
        Ok(RouterConfig::builder()
            .mode(mode)
            .connection_mode(connection_mode)
            .startup_worker_runtime_type(startup_worker_runtime_type)
            .policy(self.routing_policy())
            .grand_central(self.routing.grand_central == "on")
            .maybe_grand_central_address(self.routing.grand_central_address.as_ref())
            .grand_central_answer_wait_ms(self.routing.grand_central_answer_wait_ms)
            .cache_boundaries(self.routing.cache_boundaries.clone())
            .maybe_discovery(self.discovery_config()?)
            .igw(enable_igw)
            .enable_mesh(self.integrations.enable_mesh)
            .dp_aware(self.routing.dp_aware)
            .worker_warmup(
                self.routing.worker_warmup_secs,
                self.routing.worker_warmup_share,
                self.routing.worker_warmup_blocks,
                self.routing.worker_warmup_thin_ratio,
                self.routing.worker_warmup_divert_every,
            )
            .overload_flags(
                self.routing
                    .disable_worker_overload_protection
                    .then_some(false)
                    .or_else(|| self.routing.worker_overload_protection.then_some(true)),
                self.routing.worker_overload_waiting_requests.map(Some),
                self.routing.worker_overload_token_usage.map(Some),
            )
            .worker_overload_shed(self.routing.worker_overload_shed)
            .tenant_header_name(&self.serving.tenant_header_name)
            .trust_tenant_header(self.serving.trust_tenant_header)
            .priority_scheduler_default_max_class(
                self.serving.priority_scheduler_default_max_class.clone(),
            )
            .priority_scheduler_config(self.serving.priority_scheduler_config.clone())
            .pd_pairing_mode(
                PdPairingMode::parse(&self.routing.pd_pairing_mode).unwrap_or_default(),
            )
            .grouped_dp_sticky(self.routing.grouped_dp_sticky)
            .routing_key_override(RoutingKeyOverrideConfig {
                enabled: self.routing.routing_key_override,
                eviction_interval_secs: self.routing.eviction_interval,
                max_idle_secs: self.routing.max_idle_secs,
                assignment_mode: Self::parse_assignment_mode(
                    self.routing.assignment_mode.as_deref(),
                    ManualAssignmentMode::Delegate,
                ),
                headers: self.routing.routing_key_headers.clone(),
            })
            .prefill_dp_aware(self.routing.prefill_dp_aware)
            .decode_dp_aware(self.routing.decode_dp_aware)
            .encode_dp_aware(self.routing.encode_dp_aware)
            .dp_minimum_tokens_scheduler(self.routing.dp_minimum_tokens_scheduler))
    }

    pub(crate) fn to_router_config(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
        encode_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<RouterConfig> {
        self.validate_flag_formats()?;
        self.warn_ignored_companions(&prefill_urls, &encode_urls);

        let supplied_worker_urls = if self.routing.grand_central_address.is_some() {
            self.routing
                .worker_urls
                .iter()
                .chain(encode_urls.iter().map(|(url, _)| url))
                .chain(prefill_urls.iter().map(|(url, _)| url))
                .chain(self.workers.decode.iter())
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let mode = self.routing_mode(prefill_urls, encode_urls);
        let routing = self.routing_part(mode)?;
        let metrics = Some(MetricsConfig {
            port: self.serving.prometheus_port,
            host: self.metrics_host(),
        });
        let trace_config = Some(TraceConfig {
            enable_trace: self.integrations.enable_trace,
            otlp_traces_endpoint: self.integrations.otlp_traces_endpoint.clone(),
        });
        let history_backend = match self.model.history_backend.as_str() {
            "none" => HistoryBackend::None,
            "oracle" => HistoryBackend::Oracle,
            "postgres" => HistoryBackend::Postgres,
            "redis" => HistoryBackend::Redis,
            _ => HistoryBackend::Memory,
        };
        let schema = self.load_schema_config()?;
        let tenant_api_keys = self
            .integrations
            .tenant_api_keys
            .iter()
            .map(|k| parse_tenant_api_key(k))
            .collect::<ConfigResult<Vec<_>>>()?;
        let (oracle, postgres, redis) = match history_backend {
            HistoryBackend::Oracle => (Some(self.build_oracle_config(schema)?), None, None),
            HistoryBackend::Postgres => (None, Some(self.build_postgres_config(schema)?), None),
            HistoryBackend::Redis => (None, None, Some(self.build_redis_config(schema)?)),
            _ => (None, None, None),
        };
        let model_aliases = Self::model_aliases(&self.discovery.model_alias)?;

        let builder = routing
            .zmq_engine_count(self.routing.zmq_engine_count)
            .decode_zmq_engine_count(self.routing.decode_zmq_engine_count)
            .engine_count(self.routing.engine_count)
            .prefill_engine_count(self.routing.prefill_engine_count)
            .decode_engine_count(self.routing.decode_engine_count)
            .encode_engine_count(self.routing.encode_engine_count)
            .maybe_zmq_startup_timeout_secs(self.routing.zmq_startup_timeout_secs)
            .supplied_worker_urls(supplied_worker_urls)
            .host(&self.routing.host)
            .port(self.routing.port)
            .pd_readiness(self.pd_readiness_config())
            .health_check_port(self.routing.health_check_port)
            .admin_port(self.routing.admin_port)
            .admin_host(self.routing.admin_host.clone())
            .runtime_worker_threads(self.integrations.runtime_worker_threads)
            .max_payload_size(self.serving.max_payload_size)
            .max_buffered_request_bytes(self.serving.max_buffered_request_bytes)
            .stream_body_stall_timeout_secs(self.serving.stream_body_stall_timeout_secs)
            .header_read_timeout_secs(self.serving.header_read_timeout_secs)
            .idle_connection_timeout_secs(self.serving.idle_connection_timeout_secs)
            .http2_connection_window_bytes(self.serving.http2_connection_window_bytes)
            .max_connections(self.serving.max_connections)
            .enable_responses_websocket(self.serving.enable_responses_websocket)
            .admin_max_connections(self.serving.admin_max_connections)
            .request_timeout_secs(self.serving.request_timeout_secs)
            .grpc_request_timeout_secs(self.serving.grpc_request_timeout_secs)
            .sse_keepalive_secs(self.serving.sse_keepalive_secs)
            .upstream_pool_idle_timeout_secs(self.serving.upstream_pool_idle_timeout_secs)
            .worker_startup_timeout_secs(self.routing.worker_startup_timeout_secs)
            .worker_startup_delay_secs(self.routing.worker_startup_delay)
            .worker_startup_check_interval_secs(self.routing.worker_startup_check_interval)
            .prefill_dp_aware(self.routing.prefill_dp_aware)
            .decode_dp_aware(self.routing.decode_dp_aware)
            .encode_dp_aware(self.routing.encode_dp_aware)
            .job_queue_capacity(self.routing.job_queue_capacity)
            .job_queue_concurrency(self.routing.job_queue_concurrency)
            .load_monitor_interval_secs(self.workers.load_monitor_interval)
            .load_monitor_interval_ms(self.workers.load_monitor_interval_ms)
            .worker_stall_secs(self.workers.worker_stall_secs)
            .worker_wedge_secs(self.workers.worker_wedge_secs)
            .worker_stale_secs(self.workers.worker_stale_secs)
            .pd_admission_wait_secs(self.workers.pd_admission_wait_secs)
            .disable_pd_admission(self.workers.disable_pd_admission)
            .disable_load_monitoring(self.workers.disable_load_monitoring)
            .engine_metrics(self.workers.engine_metrics)
            .multimodal_tensor_transport(self.workers.multimodal_tensor_transport)
            .multimodal_shm_min_bytes(self.workers.multimodal_shm_min_bytes)
            .multimodal_max_inflight_bytes(self.workers.multimodal_max_inflight_bytes)
            .mm_per_request_image_limit(self.workers.mm_per_request_image_limit.map(|v| v as usize))
            .mm_processing(self.workers.mm_processing)
            .mm_pixel_cache_mb(self.workers.mm_pixel_cache_mb)
            .mm_pixel_rdma(self.workers.mm_pixel_rdma)
            .mm_allowed_media_domains(self.workers.mm_allowed_media_domains.clone())
            .mm_allow_private_media_hosts(self.workers.mm_allow_private_media_hosts)
            .mm_turbojpeg(self.workers.mm_turbojpeg)
            .mm_video_fetch_timeout_ms(self.workers.mm_video_fetch_timeout_ms)
            .mm_fetch_timeout_ms(self.workers.mm_fetch_timeout_ms)
            .mm_fetch_max_retries(self.workers.mm_fetch_max_retries)
            .mm_fetch_initial_backoff_ms(self.workers.mm_fetch_initial_backoff_ms)
            .mm_fetch_max_backoff_ms(self.workers.mm_fetch_max_backoff_ms)
            .rdma_listen_ip(self.workers.rdma_listen_ip.clone())
            .rdma_slot_ttl_s(self.workers.rdma_slot_ttl_s)
            .log_mm_timing(self.workers.log_mm_timing)
            .max_concurrent_requests(self.serving.max_concurrent_requests)
            .maybe_queue_size(self.serving.queue_size)
            .queue_timeout_secs(self.serving.queue_timeout_secs)
            .prefill_max_inflight_requests_per_worker(
                self.workers.prefill_max_inflight_requests_per_worker,
            )
            .prefill_queue_size(self.workers.prefill_queue_size)
            .prefill_queue_timeout_secs(self.workers.prefill_queue_timeout_secs)
            .priority_scheduler_enabled(self.serving.priority_scheduler_enabled)
            .priority_scheduler_tenant_metric_top_n(
                self.serving.priority_scheduler_tenant_metric_top_n,
            )
            .tenant_rate_limit_enabled(self.serving.tenant_rate_limit_enabled)
            .tenant_rate_limit_config(self.serving.tenant_rate_limit_config.clone())
            .tenant_token_metrics_enabled(self.serving.tenant_token_metrics_enabled)
            .cors_allowed_origins(self.serving.cors_allowed_origins.clone())
            .retry_config(RetryConfig {
                max_retries: self.serving.retry_max_retries,
                initial_backoff_ms: self.serving.retry_initial_backoff_ms,
                max_backoff_ms: self.serving.retry_max_backoff_ms,
                backoff_multiplier: self.serving.retry_backoff_multiplier,
                jitter_factor: self.serving.retry_jitter_factor,
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: self.serving.cb_failure_threshold,
                success_threshold: self.serving.cb_success_threshold,
                timeout_duration_secs: self.serving.cb_timeout_duration_secs,
                window_duration_secs: self.serving.cb_window_duration_secs,
            })
            .health_check_config(HealthCheckConfig {
                failure_threshold: self.serving.health_failure_threshold,
                success_threshold: self.serving.health_success_threshold,
                timeout_secs: self.serving.health_check_timeout_secs,
                check_interval_secs: self.serving.health_check_interval_secs,
                endpoint: self.serving.health_check_endpoint.clone(),
                disable_health_check: self.serving.disable_health_check,
                // Kept unresolved: the server resolves it against the
                // discovery the configuration selects.
                remove_unhealthy_workers: self.serving.remove_unhealthy_workers,
                drain_settle_secs: self.serving.drain_settle_secs,
            })
            .tokenizer_cache(TokenizerCacheConfig {
                enable_l0: self.model.tokenizer_cache_enable_l0,
                l0_max_entries: self.model.tokenizer_cache_l0_max_entries,
                l0_max_memory: self.model.tokenizer_cache_l0_max_memory,
                enable_l1: self.model.tokenizer_cache_enable_l1,
                l1_max_memory: self.model.tokenizer_cache_l1_max_memory,
            })
            .disable_tokenizer_autoload(self.model.disable_tokenizer_autoload)
            .history_backend(history_backend)
            .memory_config(MemoryConfig {
                max_responses: self.model.history_memory_max_responses,
                max_items: self.model.history_memory_max_items,
                retention_secs: (self.model.history_memory_retention_secs > 0)
                    .then_some(self.model.history_memory_retention_secs),
            })
            .log_level(&self.serving.log_level)
            .access_log_fields(self.serving.access_log_fields.clone())
            .debug_headers(self.serving.debug_headers)
            .maybe_api_key(self.integrations.api_key.as_ref())
            .tenant_api_keys(tenant_api_keys)
            .maybe_metrics(metrics)
            .maybe_trace(trace_config)
            .maybe_log_dir(self.serving.log_dir.as_ref())
            .maybe_jemalloc_prof_dir(self.serving.jemalloc_prof_dir.as_ref())
            .maybe_request_id_headers(
                (!self.serving.request_id_headers.is_empty())
                    .then(|| self.serving.request_id_headers.clone()),
            )
            .maybe_storage_context_headers(
                (!self.serving.storage_context_headers.is_empty())
                    .then(|| Self::parse_selector(&self.serving.storage_context_headers)),
            )
            .maybe_rate_limit_tokens_per_second(self.serving.rate_limit_tokens_per_second)
            .max_background_responses(self.serving.max_background_responses)
            .maybe_model_path(self.model.model_path.as_ref())
            .maybe_tokenizer_path(self.model.tokenizer_path.as_ref())
            .maybe_chat_template(self.model.chat_template.as_ref())
            .trust_remote_code(self.model.trust_remote_code)
            .model_aliases(model_aliases)
            .maybe_oracle(oracle)
            .maybe_postgres(postgres)
            .maybe_redis(redis)
            .maybe_reasoning_parser(self.model.reasoning_parser.as_ref())
            .maybe_tool_call_parser(self.model.tool_call_parser.as_ref())
            .maybe_mcp_config_path(self.model.mcp_config_path.as_ref())
            .maybe_grand_central_ca_cert_path(self.routing.grand_central_ca_cert_path.as_ref())
            .maybe_grand_central_client_cert_path(
                self.routing.grand_central_client_cert_path.as_ref(),
            )
            .maybe_grand_central_client_key_path(
                self.routing.grand_central_client_key_path.as_ref(),
            )
            .maybe_policy_spec_path(self.routing.policy_spec.as_ref())
            .retries(!self.serving.disable_retries)
            .upstream_http2(self.routing.upstream_http2)
            .circuit_breaker(!self.serving.disable_circuit_breaker)
            .enable_wasm(self.model.enable_wasm)
            .maybe_storage_hook_wasm_path(self.model.storage_hook_wasm_path.as_deref())
            .rl(smg_rl::RlConfig {
                enabled: self.workers.enable_rl,
                control_timeout_secs: self.workers.rl_control_timeout_secs,
                fanout_concurrency: self.workers.rl_fanout_concurrency,
            })
            .maybe_client_cert_and_key(
                self.integrations.client_cert_path.as_ref(),
                self.integrations.client_key_path.as_ref(),
            )
            .add_ca_certificates(self.integrations.ca_cert_paths.clone())
            .maybe_server_cert_and_key(
                self.integrations.tls_cert_path.as_ref(),
                self.integrations.tls_key_path.as_ref(),
            )
            .add_server_client_ca_paths(self.integrations.tls_client_ca_paths.clone())
            .maybe_server_client_auth(
                self.integrations
                    .tls_client_auth
                    .as_deref()
                    .map(str::parse)
                    .transpose()?,
            );
        #[cfg(feature = "gateway-api")]
        let builder = builder.gateway_api(self.gateway_api.to_config());

        builder.build()
    }

    pub(crate) fn to_server_config(
        &self,
        router_config: RouterConfig,
    ) -> ConfigResult<ServerConfig> {
        let service_discovery_config = router_config
            .discovery
            .as_ref()
            .map(|discovery| {
                RuntimeDiscoveryConfig::from_config(discovery, router_config.mode.discovery_roles())
            })
            .transpose()?;
        let mesh_discovery_config = router_config
            .discovery
            .as_ref()
            .and_then(MeshDiscoveryConfig::from_discovery);

        let prometheus_config = Some(PrometheusConfig {
            port: self.serving.prometheus_port,
            host: self.metrics_host(),
            duration_buckets: if self.serving.prometheus_duration_buckets.is_empty() {
                None
            } else {
                Some(self.serving.prometheus_duration_buckets.clone())
            },
        });

        let control_plane_auth = {
            let config = self.build_control_plane_auth_config()?;
            if config.is_enabled() {
                Some(config)
            } else {
                None
            }
        };

        let mesh_server_config = self.build_mesh_server_config()?;
        let mut mesh_peer_names = self.integrations.mesh_peer_urls.clone();
        mesh_peer_names.retain(|peer| crate::config::is_mesh_peer_name(peer));

        Ok(ServerConfig {
            router_config,
            log_dir: self.serving.log_dir.clone(),
            log_level: Some(self.serving.log_level.clone()),
            log_json: self.serving.log_json,
            service_discovery_config,
            mesh_discovery_config,
            prometheus_config,
            shutdown_grace_period_secs: self.serving.shutdown_grace_period_secs,
            shutdown_settle_secs: self.serving.shutdown_settle_secs,
            control_plane_auth,
            mesh_server_config,
            mesh_peer_names,
            webrtc_bind_addr: self.integrations.webrtc_bind_addr,
            webrtc_stun_server: self.integrations.webrtc_stun_server.clone(),
            secret_sources: self.integrations.secret_sources,
            secret_files: self.integrations.secret_files.clone(),
            secrets_auto_reload: self.integrations.secrets_auto_reload,
        })
    }

    fn banner_mode(&self, enable_igw: bool) -> String {
        if enable_igw {
            "IGW (Inference Gateway)".to_string()
        } else if matches!(self.model.backend, Some(Backend::Openai)) {
            "OpenAI Backend".to_string()
        } else if matches!(self.model.backend, Some(Backend::Anthropic)) {
            "Anthropic Backend".to_string()
        } else if self.workers.epd_disaggregation {
            "EPD Disaggregated".to_string()
        } else if self.workers.pd_disaggregation {
            "PD Disaggregated".to_string()
        } else if let Some(backend) = &self.model.backend {
            format!("Regular ({backend})")
        } else {
            "Regular".to_string()
        }
    }

    /// Phase 2: runs before the configuration is built, so an operator sees what was asked for even
    /// when it is refused.
    #[expect(
        clippy::print_stdout,
        reason = "pre-logger startup output: the banner and the flags' summary"
    )]
    pub(crate) fn announce(
        &self,
        prefill_urls: &[(String, Option<u16>)],
        encode_urls: &[(String, Option<u16>)],
    ) {
        let (enable_igw, automatic_reason) = self.igw_mode();
        if let Some(why) = automatic_reason {
            println!("INFO: IGW mode automatically enabled because {why}");
        }
        version::print_banner(
            &self.routing.host,
            self.routing.port,
            &self.banner_mode(enable_igw),
        );
        if enable_igw {
            return;
        }
        println!("{}", self.policy_line());
        for line in self.node_lines(prefill_urls, encode_urls) {
            println!("{line}");
        }
    }

    fn policy_line(&self) -> String {
        match &self.routing.policy_spec {
            Some(path) => format!("Policy: spec {path}"),
            None => format!("Policy: {}", self.routing_policy().name()),
        }
    }

    /// The banner's lines that name the worker nodes of the two
    /// disaggregated modes. Each address is written through
    /// [`Endpoint::redacted_url`]: one with no userinfo, query or fragment
    /// reads as it was given, byte for byte, a userinfo is masked whole and a
    /// query or fragment is cut, and one the address parser refuses reads as
    /// its marker. An address on the command line may carry a credential;
    /// what every start prints may not.
    pub(crate) fn node_lines(
        &self,
        prefill_urls: &[(String, Option<u16>)],
        encode_urls: &[(String, Option<u16>)],
    ) -> Vec<String> {
        let shown = |nodes: &[(String, Option<u16>)]| -> Vec<(String, Option<u16>)> {
            nodes
                .iter()
                .map(|(url, port)| (Endpoint::redacted_url(url), *port))
                .collect()
        };
        let decode: Vec<String> = self
            .workers
            .decode
            .iter()
            .map(|url| Endpoint::redacted_url(url))
            .collect();
        let mut lines = Vec::new();
        if self.workers.pd_disaggregation && !prefill_urls.is_empty() {
            lines.push(format!("Prefill nodes: {:?}", shown(prefill_urls)));
            lines.push(format!("Decode nodes: {decode:?}"));
        }
        if self.workers.epd_disaggregation {
            lines.push(format!("Encode nodes: {:?}", shown(encode_urls)));
            lines.push(format!("Prefill nodes: {:?}", shown(prefill_urls)));
            lines.push(format!("Decode nodes: {decode:?}"));
        }
        lines
    }

    pub(crate) fn configure(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
        encode_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<ServerConfig> {
        let router_config = self.to_router_config(prefill_urls, encode_urls)?;
        self.to_server_config(router_config)
    }

    fn routing_config(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
        encode_urls: Vec<(String, Option<u16>)>,
    ) -> ConfigResult<RouterConfig> {
        self.validate_flag_formats()?;
        self.routing_part(self.routing_mode(prefill_urls, encode_urls))?
            .build_routing()
    }

    pub(crate) fn policy_spec_print(
        &self,
        prefill_urls: Vec<(String, Option<u16>)>,
        encode_urls: Vec<(String, Option<u16>)>,
    ) -> PolicySpecPrint {
        PolicySpecPrint::of(self.routing_config(prefill_urls, encode_urls))
    }
}

impl PolicySpecPrint {
    pub(crate) fn of(routing: ConfigResult<RouterConfig>) -> Self {
        let config = match routing {
            Ok(config) => config,
            Err(refusal) => return PolicySpecPrint::Refused(refusal.to_string()),
        };
        let document = match config.policy_document_or_unread() {
            Ok(Ok(document)) => document,
            Ok(Err(refusal)) => return PolicySpecPrint::Refused(config.settings_refusal(&refusal)),
            Err(unread) => return PolicySpecPrint::Refused(unread.to_string()),
        };
        let yaml = match serde_yaml::to_string(&document) {
            Ok(yaml) => yaml,
            Err(refusal) => return PolicySpecPrint::Refused(refusal.to_string()),
        };
        // The reader of `--policy-spec` takes at most MAX_DOCUMENT_BYTES, so a larger print could
        // not be read back and is refused.
        let size = u64::try_from(yaml.len()).unwrap_or(u64::MAX);
        if size > MAX_DOCUMENT_BYTES {
            let entries = document.tenants.len();
            return PolicySpecPrint::Refused(format!(
                "the policy spec that this line means is {size} bytes, and `--policy-spec` reads a file of {MAX_DOCUMENT_BYTES} bytes at the most: it holds {entries} entries under `tenants`"
            ));
        }
        // A document this gateway's check refuses or that leaves a served family
        // unbound is still the one the flags mean: print it with the refusal.
        let stages = config.stage_table(None);
        let spec = match config.hosted_policy(&document, &stages) {
            Ok(spec) => spec,
            Err(refusal) => {
                return PolicySpecPrint::DocumentRefused {
                    document: yaml,
                    refusal: refusal.to_string(),
                };
            }
        };
        match config.left_out(&document, &stages) {
            Ok(left) if left.is_empty() => {
                PolicySpecPrint::Document(yaml, config.overload_warnings(&document, &spec))
            }
            Ok(left) => {
                let records: Vec<String> = left.iter().map(ToString::to_string).collect();
                let joined = records.join("; ");
                let refusal = if config.grand_central_address.is_some() {
                    format!(
                        "the policy spec these flags mean binds no plan for the requests that need these plans: {joined}; a start under a controller warns once and answers each such request 501 {NO_PLAN_BOUND_CODE} until the controller's first spec arrives"
                    )
                } else {
                    config.with_classic_way_back(format!(
                        "the policy spec these flags mean binds no plan for the requests that need these plans: {joined}; a start under `--grand-central on` refuses these flags"
                    ))
                };
                PolicySpecPrint::DocumentRefused {
                    document: yaml,
                    refusal,
                }
            }
            Err(refusal) => PolicySpecPrint::Refused(config.settings_refusal(&refusal)),
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum PolicySpecPrint {
    Document(String, Vec<String>),
    DocumentRefused { document: String, refusal: String },
    Refused(String),
}

impl PolicySpecPrint {
    pub(super) fn write_document(&self, mut out: impl io::Write) -> io::Result<()> {
        if let Some(document) = self.document() {
            out.write_all(document.as_bytes())?;
            out.flush()?;
        }
        Ok(())
    }

    pub(crate) fn document(&self) -> Option<&str> {
        match self {
            Self::Document(document, _) | Self::DocumentRefused { document, .. } => Some(document),
            Self::Refused(_) => None,
        }
    }

    pub(crate) fn warnings(&self) -> &[String] {
        match self {
            Self::Document(_, warnings) => warnings,
            Self::DocumentRefused { .. } | Self::Refused(_) => &[],
        }
    }

    pub(crate) fn refusal(&self) -> Option<&str> {
        match self {
            Self::Document(..) => None,
            Self::DocumentRefused { refusal, .. } | Self::Refused(refusal) => Some(refusal),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/cli/configure/tests.rs"]
mod tests;
