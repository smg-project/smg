//! `InferencePool` (`inference.networking.k8s.io/v1`), from the Gateway API
//! Inference Extension.

use k8s_openapi::apimachinery::pkg::apis::meta::v1::{Condition, LabelSelector};
use kube::CustomResource;
use serde::{Deserialize, Serialize};

/// The application protocol of a pool's endpoints when it is unset.
pub const APP_PROTOCOL_HTTP: &str = "http";

/// The application protocol of endpoints that speak HTTP/2 over cleartext.
pub const APP_PROTOCOL_H2C: &str = "kubernetes.io/h2c";

/// The spec of an `InferencePool`: the model server Pods it groups, their
/// ports and protocol, and the endpoint picker that chooses among them.
#[derive(CustomResource, Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[kube(
    group = "inference.networking.k8s.io",
    version = "v1",
    kind = "InferencePool",
    namespaced,
    status = "InferencePoolStatus",
    schema = "disabled",
    derive = "Default",
    derive = "PartialEq"
)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolSpec {
    /// The Pods of the pool, in the pool's namespace.
    pub selector: LabelSelector,
    /// The ports the model servers listen on.
    #[serde(default)]
    pub target_ports: Vec<Port>,
    /// The protocol of every endpoint of the pool: `http` (the default) or
    /// `kubernetes.io/h2c`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_protocol: Option<String>,
    /// The endpoint picker extension that chooses an endpoint per request.
    /// Required through GAIE v1.5; optional from GAIE v1.6.0 on, where the
    /// gateway picks natively when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_picker_ref: Option<EndpointPickerRef>,
}

/// A port number.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct Port {
    /// The port number, 1 to 65535.
    pub number: u16,
}

/// What the gateway does when the endpoint picker cannot be reached.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub enum EndpointPickerFailureMode {
    /// Pick an endpoint without the extension.
    FailOpen,
    /// Fail the request (the default).
    #[default]
    FailClose,
    /// A mode this version does not know.
    #[serde(other)]
    Unknown,
}

/// A reference to the endpoint picker extension of a pool. The referent is
/// always in the pool's own namespace.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EndpointPickerRef {
    /// Group of the referent; the core group when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Kind of the referent; `Service` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Name of the referent.
    pub name: String,
    /// The port of the referent; required for a Service.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port: Option<Port>,
    /// What to do when the extension cannot be reached; `FailClose` when
    /// unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_mode: Option<EndpointPickerFailureMode>,
}

/// The observed state of an `InferencePool`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolStatus {
    /// One entry per parent Gateway that routes to the pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parents: Option<Vec<InferencePoolParentStatus>>,
}

/// The status of a pool with respect to one parent.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolParentStatus {
    /// The parent, normally a Gateway.
    pub parent_ref: InferencePoolParentReference,
    /// The controller that wrote this entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controller_name: Option<String>,
    /// `Accepted`, `ResolvedRefs` and implementation-specific conditions.
    #[serde(default)]
    pub conditions: Vec<Condition>,
}

/// A reference to a parent of a pool.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InferencePoolParentReference {
    /// Group of the parent; `gateway.networking.k8s.io` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// Kind of the parent; `Gateway` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Name of the parent.
    pub name: String,
    /// Namespace of the parent; the pool's namespace when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}
