//! Opt-in CLI arguments and validated configuration for native Kubernetes
//! Gateway API mode.
//!
//! Compiled only when the `gateway-api` Cargo feature is enabled and inactive
//! unless `--gateway-api` (`enabled = true`) is set.

use std::{collections::HashSet, fmt, net::IpAddr};

use serde::{Deserialize, Serialize};
use smg_gateway_api::compiler::SelfEndpointPicker;
use xxhash_rust::xxh3::xxh3_64;

use crate::config::{ConfigError, ConfigResult};

/// Default Kubernetes `GatewayClass` name managed by SMG.
pub const DEFAULT_GATEWAY_CLASS_NAME: &str = "smg";

/// Default Gateway API `spec.controllerName` claimed by SMG.
pub const DEFAULT_GATEWAY_CONTROLLER_NAME: &str = "smg.ai/gateway-controller";

/// Prefix used to derive the default `coordination.k8s.io/v1` `Lease` name
/// (`smg-gateway-<namespace>.<gateway_name>`, truncated with a deterministic
/// hash suffix if needed to stay within DNS label/subdomain bounds) when
/// `--gateway-lease-name` is omitted.
pub const DEFAULT_LEASE_NAME_PREFIX: &str = "smg-gateway-";

/// Maximum number of `Gateway.status.addresses` entries permitted by the
/// Gateway API v1 CRD schema (`maxItems: 16`).
pub const MAX_GATEWAY_STATUS_ADDRESSES: usize = 16;

const MAX_DNS_LABEL_LEN: usize = 63;
const MAX_DNS_SUBDOMAIN_LEN: usize = 253;

/// Gateway API v1 address type reported in `Gateway.status.addresses`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GatewayAddressType {
    IpAddress,
    Hostname,
}

impl GatewayAddressType {
    /// Returns the Gateway API v1 wire value (`"IPAddress"` or `"Hostname"`).
    pub const fn as_gateway_api_str(self) -> &'static str {
        match self {
            Self::IpAddress => "IPAddress",
            Self::Hostname => "Hostname",
        }
    }
}

/// Validated address published in `Gateway.status.addresses`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GatewayAddress {
    pub kind: GatewayAddressType,
    pub value: String,
}

impl GatewayAddress {
    /// Parse a Gateway status address from an IPv4/IPv6 literal, a lowercase
    /// RFC 1123 DNS hostname, or an explicit `IPAddress:<ip>` /
    /// `Hostname:<host>` value.
    pub fn parse(raw: &str) -> ConfigResult<Self> {
        if raw.is_empty() {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_addresses",
                raw,
                "must be a non-empty IP address or DNS hostname",
            ));
        }

        if let Some(ip_str) = raw.strip_prefix("IPAddress:") {
            let ip: IpAddr = ip_str.parse().map_err(|_| {
                ConfigError::invalid_value(
                    "gateway_api.gateway_addresses",
                    raw,
                    "IPAddress value must be a valid IPv4 or IPv6 address",
                )
            })?;
            return Ok(Self {
                kind: GatewayAddressType::IpAddress,
                value: ip.to_string(),
            });
        }

        if let Some(host) = raw.strip_prefix("Hostname:") {
            if !is_valid_dns_hostname(host) {
                return Err(ConfigError::invalid_value(
                    "gateway_api.gateway_addresses",
                    raw,
                    format!(
                        "Hostname value must be a lowercase RFC 1123 DNS hostname (1..={MAX_DNS_SUBDOMAIN_LEN} chars, labels 1..={MAX_DNS_LABEL_LEN} chars, non-IP)"
                    ),
                ));
            }
            return Ok(Self {
                kind: GatewayAddressType::Hostname,
                value: host.to_string(),
            });
        }

        if let Ok(ip) = raw.parse::<IpAddr>() {
            return Ok(Self {
                kind: GatewayAddressType::IpAddress,
                value: ip.to_string(),
            });
        }

        if raw.contains(':') {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_addresses",
                raw,
                "must be an IPv4/IPv6 address, a lowercase RFC 1123 hostname, or prefixed with `IPAddress:` / `Hostname:` (without a port or scheme)",
            ));
        }

        if !is_valid_dns_hostname(raw) {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_addresses",
                raw,
                format!(
                    "must be a valid IPv4/IPv6 address or lowercase RFC 1123 DNS hostname (1..={MAX_DNS_SUBDOMAIN_LEN} chars, labels 1..={MAX_DNS_LABEL_LEN} chars)"
                ),
            ));
        }

        Ok(Self {
            kind: GatewayAddressType::Hostname,
            value: raw.to_string(),
        })
    }
}

impl fmt::Display for GatewayAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.kind.as_gateway_api_str(), self.value)
    }
}

/// Validated `<namespace>/<name>` reference to the target Kubernetes `Gateway`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GatewayRef {
    pub namespace: String,
    pub name: String,
}

impl GatewayRef {
    /// Parse and validate `<namespace>/<name>`: `namespace` must be a lowercase
    /// RFC 1123 DNS label (1..=63 chars), and `name` must be a lowercase
    /// RFC 1123 DNS subdomain (1..=253 chars, matching Kubernetes CR names).
    pub fn parse(raw: &str) -> ConfigResult<Self> {
        let Some((namespace, name)) = raw.split_once('/').filter(|(_, n)| !n.contains('/')) else {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_name",
                raw,
                "must be formatted as `<namespace>/<name>` with exactly one `/`",
            ));
        };
        if !is_rfc1123_label(namespace) {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_name",
                raw,
                format!(
                    "namespace {namespace:?} must be a lowercase RFC 1123 DNS label (1..={MAX_DNS_LABEL_LEN} chars, `[a-z0-9-]`, alphanumeric start/end)"
                ),
            ));
        }
        if !is_rfc1123_subdomain(name) {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_name",
                raw,
                format!(
                    "gateway name {name:?} must be a lowercase RFC 1123 DNS subdomain (1..={MAX_DNS_SUBDOMAIN_LEN} chars)"
                ),
            ));
        }
        Ok(Self {
            namespace: namespace.to_string(),
            name: name.to_string(),
        })
    }
}

impl fmt::Display for GatewayRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.name)
    }
}

/// Parse `--gateway-endpoint-picker` (`[namespace/]service[:port]`) into a
/// [`SelfEndpointPicker`].
///
/// Validates that `service` is a lowercase RFC 1035 DNS label (1..=63 chars),
/// optional `namespace` is a lowercase RFC 1123 DNS label (1..=63 chars),
/// optional `port` is in `1..=65535`, and no scheme or extra `:` / `/`
/// separators appear.
fn parse_endpoint_picker(raw: &str) -> ConfigResult<SelfEndpointPicker> {
    if raw.is_empty() {
        return Err(ConfigError::invalid_value(
            "gateway_api.endpoint_picker",
            raw,
            "must be formatted as `[namespace/]service[:port]`",
        ));
    }

    let (target, port) = if let Some((head, port_str)) = raw.split_once(':') {
        if port_str.contains(':') || port_str.contains('/') {
            return Err(ConfigError::invalid_value(
                "gateway_api.endpoint_picker",
                raw,
                "must be formatted as `[namespace/]service[:port]` without a scheme or extra `:`/`/`",
            ));
        }
        if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ConfigError::invalid_value(
                "gateway_api.endpoint_picker",
                raw,
                "port must be an integer in 1..=65535",
            ));
        }
        let parsed_port: u16 = port_str.parse().ok().filter(|&p| p != 0).ok_or_else(|| {
            ConfigError::invalid_value(
                "gateway_api.endpoint_picker",
                raw,
                "port must be an integer in 1..=65535",
            )
        })?;
        (head, Some(parsed_port))
    } else {
        (raw, None)
    };

    let (namespace, name) = if let Some((ns, svc)) = target.split_once('/') {
        if svc.contains('/') {
            return Err(ConfigError::invalid_value(
                "gateway_api.endpoint_picker",
                raw,
                "must contain at most one `/` (`[namespace/]service[:port]`)",
            ));
        }
        if !is_rfc1123_label(ns) {
            return Err(ConfigError::invalid_value(
                "gateway_api.endpoint_picker",
                raw,
                format!(
                    "namespace {ns:?} must be a lowercase RFC 1123 DNS label (1..={MAX_DNS_LABEL_LEN} chars, `[a-z0-9-]`, alphanumeric start/end)"
                ),
            ));
        }
        (Some(ns.to_string()), svc)
    } else {
        (None, target)
    };

    if !is_rfc1035_label(name) {
        return Err(ConfigError::invalid_value(
            "gateway_api.endpoint_picker",
            raw,
            format!(
                "service name {name:?} must be a lowercase RFC 1035 DNS label (1..={MAX_DNS_LABEL_LEN} chars, `[a-z0-9-]`, alphabetic start, alphanumeric end)"
            ),
        ));
    }

    Ok(SelfEndpointPicker {
        name: name.to_string(),
        namespace,
        port,
    })
}

/// CLI flags for native Kubernetes Gateway API mode (flattened into `CliArgs`
/// behind `#[cfg(feature = "gateway-api")]`).
#[derive(clap::Args, Debug, Clone, PartialEq, Eq)]
pub struct GatewayApiArgs {
    /// Enable native Kubernetes Gateway API & GAIE InferencePool gateway mode
    #[arg(
        long = "gateway-api",
        default_value_t = false,
        help_heading = "Gateway API"
    )]
    pub gateway_api: bool,

    /// Target Kubernetes Gateway resource as `<namespace>/<name>` (required when `--gateway-api` is enabled)
    #[arg(
        long = "gateway-name",
        value_name = "NAMESPACE/NAME",
        help_heading = "Gateway API"
    )]
    pub gateway_name: Option<String>,

    /// Kubernetes GatewayClass name managed by this controller
    #[arg(
        long = "gateway-class-name",
        default_value = DEFAULT_GATEWAY_CLASS_NAME,
        help_heading = "Gateway API"
    )]
    pub gateway_class_name: String,

    /// Gateway API `spec.controllerName` claimed by this controller
    #[arg(
        long = "gateway-controller-name",
        default_value = DEFAULT_GATEWAY_CONTROLLER_NAME,
        help_heading = "Gateway API"
    )]
    pub gateway_controller_name: String,

    /// Opt in to watching Kubernetes Secrets for Gateway TLS listener certificates and mTLS client identities
    #[arg(
        long = "gateway-watch-secrets",
        default_value_t = false,
        help_heading = "Gateway API"
    )]
    pub gateway_watch_secrets: bool,

    /// Opt in to watching BackendTLSPolicy and ConfigMap resources for upstream backend TLS verification and frontend client-certificate CA bundles (`Gateway.spec.tls.frontend`)
    #[arg(
        long = "gateway-watch-backend-tls",
        default_value_t = false,
        help_heading = "Gateway API"
    )]
    pub gateway_watch_backend_tls: bool,

    /// Override the coordination.k8s.io/v1 Lease name used for status-writer leader election (defaults to `smg-gateway-<namespace>.<gateway_name>`)
    #[arg(
        long = "gateway-lease-name",
        value_name = "NAME",
        help_heading = "Gateway API"
    )]
    pub gateway_lease_name: Option<String>,

    /// External IP or DNS hostname to publish in `Gateway.status.addresses` (repeatable; optional `IPAddress:` or `Hostname:` prefix)
    #[arg(
        long = "gateway-address",
        value_name = "ADDRESS",
        help_heading = "Gateway API"
    )]
    pub gateway_addresses: Vec<String>,

    /// SMG's own Kubernetes Service (`[namespace/]service[:port]`) accepted as `InferencePool.spec.endpointPickerRef` (for GAIE <=v1.5 pools where the field is required; `namespace` restricts acceptance to pools in that namespace, while omitting it accepts the name from pools in any namespace since each pool's ref resolves in its own namespace)
    #[arg(
        long = "gateway-endpoint-picker",
        value_name = "[NAMESPACE/]SERVICE[:PORT]",
        help_heading = "Gateway API"
    )]
    pub gateway_endpoint_picker: Option<String>,
}

impl GatewayApiArgs {
    /// Convert parsed CLI flags into a [`GatewayApiConfig`].
    pub fn to_config(&self) -> GatewayApiConfig {
        GatewayApiConfig {
            enabled: self.gateway_api,
            gateway_name: self.gateway_name.clone(),
            gateway_class_name: self.gateway_class_name.clone(),
            controller_name: self.gateway_controller_name.clone(),
            watch_secrets: self.gateway_watch_secrets,
            watch_backend_tls: self.gateway_watch_backend_tls,
            lease_name: self.gateway_lease_name.clone(),
            gateway_addresses: self.gateway_addresses.clone(),
            endpoint_picker: self.gateway_endpoint_picker.clone(),
        }
    }
}

/// Validated runtime configuration for native Kubernetes Gateway API mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayApiConfig {
    pub enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gateway_name: Option<String>,
    pub gateway_class_name: String,
    pub controller_name: String,
    pub watch_secrets: bool,
    pub watch_backend_tls: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lease_name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gateway_addresses: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_picker: Option<String>,
}

impl Default for GatewayApiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            gateway_name: None,
            gateway_class_name: DEFAULT_GATEWAY_CLASS_NAME.to_string(),
            controller_name: DEFAULT_GATEWAY_CONTROLLER_NAME.to_string(),
            watch_secrets: false,
            watch_backend_tls: false,
            lease_name: None,
            gateway_addresses: Vec::new(),
            endpoint_picker: None,
        }
    }
}

impl GatewayApiConfig {
    /// Parse `gateway_name` into a [`GatewayRef`] when set.
    pub fn parsed_gateway_name(&self) -> ConfigResult<Option<GatewayRef>> {
        self.gateway_name
            .as_deref()
            .map(GatewayRef::parse)
            .transpose()
    }

    /// Parse, validate, and deduplicate `gateway_addresses` in declaration order.
    pub fn parsed_gateway_addresses(&self) -> ConfigResult<Vec<GatewayAddress>> {
        let mut seen = HashSet::with_capacity(self.gateway_addresses.len());
        let mut out = Vec::with_capacity(self.gateway_addresses.len());
        for raw in &self.gateway_addresses {
            let parsed = GatewayAddress::parse(raw)?;
            if seen.insert(parsed.clone()) {
                out.push(parsed);
            }
        }
        if out.len() > MAX_GATEWAY_STATUS_ADDRESSES {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_addresses",
                out.len().to_string(),
                format!(
                    "at most {MAX_GATEWAY_STATUS_ADDRESSES} distinct Gateway status addresses are allowed"
                ),
            ));
        }
        Ok(out)
    }

    /// Parse `endpoint_picker` into a [`SelfEndpointPicker`] when set.
    pub fn parsed_endpoint_picker(&self) -> ConfigResult<Option<SelfEndpointPicker>> {
        self.endpoint_picker
            .as_deref()
            .map(parse_endpoint_picker)
            .transpose()
    }

    /// Resolve the `Lease` name used for leader-elected `.status` writes.
    ///
    /// Returns `Ok(None)` when Gateway API mode is disabled. When enabled,
    /// returns the explicit `lease_name` override if configured, otherwise
    /// `smg-gateway-<namespace>.<name>` derived from `gateway_name` (truncated
    /// with a deterministic 16-hex-char hash suffix when needed so the result
    /// is always a valid RFC 1123 DNS subdomain).
    pub fn effective_lease_name(&self) -> ConfigResult<Option<String>> {
        if !self.enabled {
            return Ok(None);
        }
        if let Some(lease_name) = &self.lease_name {
            validate_lease_name(lease_name)?;
            return Ok(Some(lease_name.clone()));
        }
        let gw = self.require_gateway_ref()?;
        Ok(Some(derive_default_lease_name(&gw)))
    }

    /// Validate Gateway API settings and listener isolation.
    ///
    /// Returns `Ok(())` immediately when `enabled` is `false`. When enabled:
    /// - requires a valid `<namespace>/<name>` (`--gateway-name`) where
    ///   `namespace` is a lowercase RFC 1123 DNS label and `name` is a
    ///   lowercase RFC 1123 DNS subdomain;
    /// - requires a valid RFC 1123 subdomain `gateway_class_name`, a valid
    ///   Gateway API `GatewayController` `controller_name`
    ///   (`<rfc1123-subdomain>/<path>`), and a valid RFC 1123 subdomain if
    ///   `lease_name` is explicitly provided;
    /// - enforces admin listener isolation by requiring `--admin-port` (which
    ///   moves admin/control-plane routes off `--port` and also serves probes
    ///   on the admin listener; note `/liveness`, `/readiness`, and `/health`
    ///   remain on `--port`, while Gateway API listeners bind their own
    ///   distinct ports) and verifying that `--admin-port` and any optional
    ///   `--health-check-port` are non-zero and distinct from `data_port`
    ///   (`--port`) and each other.
    pub fn validate(
        &self,
        data_port: u16,
        admin_port: Option<u16>,
        health_check_port: Option<u16>,
    ) -> ConfigResult<()> {
        if !self.enabled {
            return Ok(());
        }

        let _ = self.require_gateway_ref()?;

        if !is_rfc1123_subdomain(&self.gateway_class_name) {
            return Err(ConfigError::invalid_value(
                "gateway_api.gateway_class_name",
                &self.gateway_class_name,
                format!(
                    "must be a non-empty lowercase RFC 1123 DNS subdomain (at most {MAX_DNS_SUBDOMAIN_LEN} chars)"
                ),
            ));
        }

        if !is_valid_controller_name(&self.controller_name) {
            return Err(ConfigError::invalid_value(
                "gateway_api.controller_name",
                &self.controller_name,
                format!(
                    "must match Gateway API GatewayController format `<rfc1123-subdomain>/<path>` (at most {MAX_DNS_SUBDOMAIN_LEN} chars)"
                ),
            ));
        }

        if let Some(lease_name) = &self.lease_name {
            validate_lease_name(lease_name)?;
        }

        let _ = self.parsed_gateway_addresses()?;
        let _ = self.parsed_endpoint_picker()?;

        let Some(admin_port) = admin_port else {
            return Err(ConfigError::IncompatibleConfig {
                reason:
                    "Gateway API mode (--gateway-api) requires --admin-port so admin/control-plane \
                     routes are isolated from `--port` and probes are served on the admin listener \
                     (optionally also set --health-check-port for a dedicated probe listener)"
                        .to_string(),
            });
        };
        if admin_port == 0 {
            return Err(ConfigError::invalid_value(
                "admin_port",
                "0",
                "Gateway API mode requires a non-zero --admin-port",
            ));
        }
        if admin_port == data_port {
            return Err(ConfigError::IncompatibleConfig {
                reason: format!(
                    "Gateway API mode requires --admin-port ({admin_port}) to be distinct from data-plane --port ({data_port})"
                ),
            });
        }

        if let Some(health_port) = health_check_port {
            if health_port == 0 {
                return Err(ConfigError::invalid_value(
                    "health_check_port",
                    "0",
                    "Gateway API mode requires a non-zero --health-check-port",
                ));
            }
            if health_port == data_port {
                return Err(ConfigError::IncompatibleConfig {
                    reason: format!(
                        "Gateway API mode requires --health-check-port ({health_port}) to be distinct from data-plane --port ({data_port})"
                    ),
                });
            }
            if health_port == admin_port {
                return Err(ConfigError::IncompatibleConfig {
                    reason: format!(
                        "Gateway API mode requires --health-check-port ({health_port}) to be distinct from --admin-port ({admin_port})"
                    ),
                });
            }
        }

        Ok(())
    }

    fn require_gateway_ref(&self) -> ConfigResult<GatewayRef> {
        let raw = self
            .gateway_name
            .as_deref()
            .ok_or_else(|| ConfigError::MissingRequired {
                field: "gateway_api.gateway_name (--gateway-name)".to_string(),
            })?;
        GatewayRef::parse(raw)
    }
}

fn derive_default_lease_name(gw: &GatewayRef) -> String {
    // Separate `<namespace>` (an RFC 1123 label, so dot-free) from `<name>`
    // with `.` so `team/a-gw` and `team-a/gw` never collide.
    let candidate = format!("{DEFAULT_LEASE_NAME_PREFIX}{}.{}", gw.namespace, gw.name);
    if is_rfc1123_subdomain(&candidate) {
        return candidate;
    }
    // Hash `<namespace>/<name>` so different targets with long shared prefixes
    // still derive distinct, valid <= 63-char RFC 1123 DNS labels/subdomains.
    let digest = xxh3_64(format!("{}/{}", gw.namespace, gw.name).as_bytes());
    let hash_suffix = format!("-{digest:016x}");
    let max_prefix = MAX_DNS_LABEL_LEN - hash_suffix.len();
    let flattened: String = candidate
        .chars()
        .take(max_prefix)
        .map(|c| if c == '.' { '-' } else { c })
        .collect();
    let prefix = flattened.trim_end_matches('-');
    format!("{prefix}{hash_suffix}")
}

fn validate_lease_name(lease_name: &str) -> ConfigResult<()> {
    if !is_rfc1123_subdomain(lease_name) {
        return Err(ConfigError::invalid_value(
            "gateway_api.lease_name",
            lease_name,
            format!(
                "must be a non-empty lowercase RFC 1123 DNS subdomain (at most {MAX_DNS_SUBDOMAIN_LEN} chars)"
            ),
        ));
    }
    Ok(())
}

/// Validates Gateway API `GatewayController` format:
/// `^[a-z0-9]([-a-z0-9]*[a-z0-9])?(\.[a-z0-9]([-a-z0-9]*[a-z0-9])?)*\/[A-Za-z0-9\/\-._~%!$&'()*+,;=:]+$`
/// with total length at most 253 characters.
fn is_valid_controller_name(value: &str) -> bool {
    if value.is_empty() || value.len() > MAX_DNS_SUBDOMAIN_LEN {
        return false;
    }
    let Some((domain, path)) = value.split_once('/') else {
        return false;
    };
    is_rfc1123_subdomain(domain)
        && !path.is_empty()
        && path.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'/' | b'-'
                        | b'.'
                        | b'_'
                        | b'~'
                        | b'%'
                        | b'!'
                        | b'$'
                        | b'&'
                        | b'\''
                        | b'('
                        | b')'
                        | b'*'
                        | b'+'
                        | b','
                        | b';'
                        | b'='
                        | b':'
                )
        })
}

fn is_rfc1123_segment(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-')
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
}

fn is_rfc1123_label(value: &str) -> bool {
    value.len() <= MAX_DNS_LABEL_LEN && is_rfc1123_segment(value)
}

fn is_rfc1035_label(value: &str) -> bool {
    is_rfc1123_label(value) && value.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
}

/// Validates a lowercase Kubernetes `IsDNS1123Subdomain` value (at most 253
/// chars total, dot-separated `[a-z0-9-]` segments with alphanumeric start/end,
/// with no 63-char per-segment cap).
fn is_rfc1123_subdomain(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_DNS_SUBDOMAIN_LEN
        && value.split('.').all(is_rfc1123_segment)
}

/// Validates a lowercase RFC 1123 DNS hostname suitable for a Gateway API
/// `Hostname` address (1..=253 chars total, each dot-separated label 1..=63
/// chars, non-IP, and non-numeric final label).
fn is_valid_dns_hostname(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_DNS_SUBDOMAIN_LEN
        && value.parse::<IpAddr>().is_err()
        && value.split('.').all(is_rfc1123_label)
        && value
            .rsplit('.')
            .next()
            .is_some_and(|tld| !tld.bytes().all(|b| b.is_ascii_digit()))
}

#[cfg(test)]
#[path = "../../tests/unit/gateway_api/config/tests.rs"]
mod tests;
