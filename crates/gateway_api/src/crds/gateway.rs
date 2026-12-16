//! `Gateway` (`gateway.networking.k8s.io/v1`).

use std::collections::BTreeMap;

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{Condition, LabelSelector};
use kube::CustomResource;
use serde::{Deserialize, Serialize};

use super::common::{ObjectReference, RouteGroupKind, SecretObjectReference};

/// The spec of a `Gateway`: the class that implements it and the listeners
/// it serves.
#[derive(CustomResource, Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[kube(
    group = "gateway.networking.k8s.io",
    version = "v1",
    kind = "Gateway",
    namespaced,
    status = "GatewayStatus",
    schema = "disabled",
    derive = "Default",
    derive = "PartialEq"
)]
#[serde(rename_all = "camelCase")]
pub struct GatewaySpec {
    /// The name of the `GatewayClass` this Gateway belongs to.
    pub gateway_class_name: String,
    /// The logical endpoints the Gateway accepts traffic on.
    #[serde(default)]
    pub listeners: Vec<Listener>,
    /// Addresses requested for the Gateway.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addresses: Option<Vec<GatewaySpecAddress>>,
    /// TLS configuration of the Gateway as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<GatewayTlsConfig>,
}

/// One logical endpoint of a Gateway: a port, protocol and optional hostname.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Listener {
    /// The name of the listener, unique within the Gateway.
    pub name: String,
    /// The hostname the listener serves; a leading `*.` is a wildcard
    /// label. Every hostname when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// The network port.
    pub port: i32,
    /// The protocol: `HTTP`, `HTTPS`, `TLS`, `TCP`, `UDP` or a
    /// domain-prefixed implementation-specific protocol.
    pub protocol: String,
    /// TLS configuration, for the `HTTPS` and `TLS` protocols.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<ListenerTlsConfig>,
    /// The Routes that may attach to the listener.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_routes: Option<AllowedRoutes>,
}

/// TLS configuration of one listener (Gateway API `ListenerTLSConfig`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ListenerTlsConfig {
    /// `Terminate` (the default) or `Passthrough`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// The certificates the listener serves, normally Secrets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certificate_refs: Option<Vec<SecretObjectReference>>,
    /// Implementation-specific TLS options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<BTreeMap<String, String>>,
}

/// The Routes a listener admits (Gateway API `AllowedRoutes`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AllowedRoutes {
    /// The namespaces Routes may attach from; `Same` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespaces: Option<RouteNamespaces>,
    /// The kinds of Route that may attach; the protocol's kinds when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinds: Option<Vec<RouteGroupKind>>,
}

/// The namespaces Routes may attach from.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RouteNamespaces {
    /// `All`, `Same` (the default) or `Selector`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    /// The namespace selector, when `from` is `Selector`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<LabelSelector>,
}

/// An address requested in a Gateway's spec.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GatewaySpecAddress {
    /// `IPAddress` (the default), `Hostname` or a domain-prefixed type.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    /// The address, empty to let the implementation choose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

/// TLS configuration of a Gateway as a whole (Gateway API `GatewayTLSConfig`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GatewayTlsConfig {
    /// TLS the Gateway uses toward its backends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<GatewayBackendTls>,
    /// Client certificate validation (mTLS) for the Gateway's HTTPS listeners
    /// (GEP-91).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontend: Option<FrontendTLSConfig>,
}

/// Client-certificate validation settings for a Gateway's HTTPS listeners
/// (Gateway API `FrontendTLSConfig`, GEP-91).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct FrontendTLSConfig {
    /// Default TLS configuration applied to all HTTPS listeners unless
    /// overridden by an entry in [`Self::per_port`].
    #[serde(default, skip_serializing_if = "TLSConfig::is_empty")]
    pub default: TLSConfig,
    /// Per-port overrides of [`Self::default`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_port: Vec<TLSPortConfig>,
}

/// Port-scoped frontend TLS configuration (Gateway API `TLSPortConfig`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TLSPortConfig {
    /// The listener port this configuration applies to.
    pub port: i32,
    /// Frontend TLS configuration for listeners on [`Self::port`].
    #[serde(default)]
    pub tls: TLSConfig,
}

/// Frontend TLS settings applied globally or to a specific port (Gateway API
/// `TLSConfig`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TLSConfig {
    /// Client certificate validation settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation: Option<FrontendTLSValidation>,
}

impl TLSConfig {
    /// Whether no frontend TLS fields are set.
    pub fn is_empty(&self) -> bool {
        self.validation.is_none()
    }
}

/// Client certificate validation configuration (Gateway API
/// `FrontendTLSValidation`, GEP-91).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct FrontendTLSValidation {
    /// References to `ConfigMap` objects containing PEM-encoded CA
    /// certificates under the `ca.crt` key.
    #[serde(default)]
    pub ca_certificate_refs: Vec<ObjectReference>,
    /// Validation mode: `"AllowValidOnly"` (the default when unset) or
    /// `"AllowInsecureFallback"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

/// TLS the Gateway uses toward its backends (GEP-3155).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GatewayBackendTls {
    /// The client certificate the Gateway presents to backends that ask for
    /// one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_certificate_ref: Option<SecretObjectReference>,
}

/// The observed state of a `Gateway`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GatewayStatus {
    /// The addresses the Gateway is reachable at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addresses: Option<Vec<GatewayStatusAddress>>,
    /// `Accepted`, `Programmed` and implementation-specific conditions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditions: Option<Vec<Condition>>,
    /// The status of each listener.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listeners: Option<Vec<ListenerStatus>>,
    /// The number of `ListenerSet` resources attached to this Gateway.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attached_listener_sets: Option<i32>,
}

/// An address a Gateway is reachable at.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct GatewayStatusAddress {
    /// `IPAddress` (the default), `Hostname` or a domain-prefixed type.
    #[serde(default, rename = "type", skip_serializing_if = "Option::is_none")]
    pub type_: Option<String>,
    /// The address.
    pub value: String,
}

/// The observed state of one listener.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ListenerStatus {
    /// The name of the listener.
    pub name: String,
    /// The kinds of Route the listener supports.
    #[serde(default)]
    pub supported_kinds: Vec<RouteGroupKind>,
    /// The number of Routes attached to the listener.
    pub attached_routes: i32,
    /// `Accepted`, `Programmed`, `ResolvedRefs`, `Conflicted` and
    /// implementation-specific conditions.
    #[serde(default)]
    pub conditions: Vec<Condition>,
}
