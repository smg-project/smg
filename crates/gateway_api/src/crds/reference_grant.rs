//! `ReferenceGrant` (`gateway.networking.k8s.io/v1beta1`).

use kube::CustomResource;
use serde::{Deserialize, Serialize};

/// The spec of a `ReferenceGrant`: which cross-namespace references to objects
/// in this grant's namespace are permitted.
#[derive(CustomResource, Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[kube(
    group = "gateway.networking.k8s.io",
    version = "v1beta1",
    kind = "ReferenceGrant",
    plural = "referencegrants",
    namespaced,
    schema = "disabled",
    derive = "Default",
    derive = "PartialEq"
)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceGrantSpec {
    /// Referrers trusted to reference the resources listed in `to`.
    #[serde(default)]
    pub from: Vec<ReferenceGrantFrom>,
    /// Resources in this grant's namespace that `from` referrers may target.
    #[serde(default)]
    pub to: Vec<ReferenceGrantTo>,
}

/// A referrer permitted by a `ReferenceGrant`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceGrantFrom {
    /// API group of the referrer; `""` for the core group.
    pub group: String,
    /// Kind of the referrer (for example `Gateway` or `HTTPRoute`).
    pub kind: String,
    /// Namespace of the referrer.
    pub namespace: String,
}

/// A target resource type (and optional specific name) permitted by a
/// `ReferenceGrant`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ReferenceGrantTo {
    /// API group of the referent; `""` for the core group.
    pub group: String,
    /// Kind of the referent (for example `Secret`, `Service`, or
    /// `InferencePool`).
    pub kind: String,
    /// Specific object name in the grant's namespace; permits any object of
    /// `(group, kind)` in the namespace when unset or empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}
