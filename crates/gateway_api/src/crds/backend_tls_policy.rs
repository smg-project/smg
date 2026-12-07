//! `BackendTLSPolicy` (`gateway.networking.k8s.io/v1`, GEP-713).

use std::collections::BTreeMap;

use k8s_openapi::apimachinery::pkg::apis::meta::v1::Condition;
use kube::CustomResource;
use serde::{Deserialize, Serialize};

use super::common::ParentReference;

/// The spec of a `BackendTLSPolicy`: which backend Services or InferencePools
/// the gateway connects to over TLS, and how it verifies their server
/// certificates.
#[derive(CustomResource, Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[kube(
    group = "gateway.networking.k8s.io",
    version = "v1",
    kind = "BackendTLSPolicy",
    plural = "backendtlspolicies",
    namespaced,
    status = "PolicyStatus",
    schema = "disabled",
    derive = "Default",
    derive = "PartialEq"
)]
#[serde(rename_all = "camelCase")]
pub struct BackendTLSPolicySpec {
    /// The backends in this policy's namespace to which TLS validation applies.
    #[serde(default)]
    pub target_refs: Vec<LocalPolicyTargetReferenceWithSectionName>,
    /// How the gateway verifies the backend server's TLS certificate.
    pub validation: BackendTLSPolicyValidation,
    /// Implementation-specific TLS options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<BTreeMap<String, String>>,
}

/// A reference to a policy target in the policy's own namespace, optionally
/// scoped to one named section (port name).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LocalPolicyTargetReferenceWithSectionName {
    /// API group of the target; `""` for the core group.
    #[serde(default)]
    pub group: String,
    /// Kind of the target (`Service` or `InferencePool`).
    pub kind: String,
    /// Name of the target in the policy's namespace.
    pub name: String,
    /// Optional section (port) name on the target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_name: Option<String>,
}

/// A reference to a local object (such as a `ConfigMap` or `Secret`) in the
/// referrer's own namespace.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct LocalObjectReference {
    /// API group of the referent; `""` for the core group.
    #[serde(default)]
    pub group: String,
    /// Kind of the referent (`ConfigMap` or `Secret`).
    pub kind: String,
    /// Name of the referent in the policy's namespace.
    pub name: String,
}

/// Predefined trust stores for backend TLS validation.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub enum WellKnownCACertificatesType {
    /// Trust the system / well-known root CA bundle.
    System,
    /// A trust store name this version does not know.
    #[serde(other)]
    Unknown,
}

/// The kind of Subject Alternative Name matched against a backend certificate.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub enum SubjectAltNameType {
    /// DNS hostname SAN.
    Hostname,
    /// URI SAN.
    #[serde(rename = "URI")]
    Uri,
    /// A SAN type this version does not know.
    #[serde(other)]
    Unknown,
}

/// One Subject Alternative Name entry accepted on the backend's certificate.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SubjectAltName {
    /// The kind of SAN.
    #[serde(rename = "type")]
    pub type_: SubjectAltNameType,
    /// The DNS hostname when `type` is `Hostname`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// The URI when `type` is `URI`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
}

/// Server certificate validation settings for a `BackendTLSPolicy`.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BackendTLSPolicyValidation {
    /// References to local `ConfigMap` or `Secret` objects containing CA
    /// certificates under the `ca.crt` key. Mutually exclusive with
    /// `wellKnownCACertificates`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ca_certificate_refs: Option<Vec<LocalObjectReference>>,
    /// Well-known CA bundle to trust instead of explicit `caCertificateRefs`.
    #[serde(
        default,
        rename = "wellKnownCACertificates",
        skip_serializing_if = "Option::is_none"
    )]
    pub well_known_ca_certificates: Option<WellKnownCACertificatesType>,
    /// Server hostname used for TLS SNI and default certificate verification.
    pub hostname: String,
    /// Optional explicit Subject Alternative Names to verify against the peer
    /// certificate instead of `hostname`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_alt_names: Option<Vec<SubjectAltName>>,
}

/// The observed status of a policy resource (`PolicyStatus`).
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PolicyStatus {
    /// One entry per ancestor (typically a Gateway) and controller.
    #[serde(default)]
    pub ancestors: Vec<PolicyAncestorStatus>,
}

/// Status of a policy with respect to one ancestor resource.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PolicyAncestorStatus {
    /// The ancestor resource (typically a `Gateway`).
    pub ancestor_ref: ParentReference,
    /// The controller that wrote this entry.
    pub controller_name: String,
    /// `Accepted`, `ResolvedRefs`, and implementation-specific conditions.
    #[serde(default)]
    pub conditions: Vec<Condition>,
}
