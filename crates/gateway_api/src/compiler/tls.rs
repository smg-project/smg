//! TLS material and `BackendTLSPolicy` compilation (`gateway.networking.k8s.io/v1`, GEP-713).

use std::{
    cmp::Ordering,
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};

use k8s_openapi::{
    api::core::v1::{ConfigMap, Secret},
    apimachinery::pkg::apis::meta::v1::Time,
};
use kube::ResourceExt;
use rustls::{crypto::ring::default_provider, sign::CertifiedKey, RootCertStore};
use rustls_pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};

use super::conditions::{condition, reasons, types};
use crate::{
    crds::{
        BackendTLSPolicy, ParentReference, PolicyAncestorStatus, SubjectAltNameType,
        WellKnownCACertificatesType, CORE_GROUP, GATEWAY_API_GROUP, INFERENCE_API_GROUP,
    },
    ObjectKey,
};

/// Gateway API `PolicyStatus.ancestors` limit for `BackendTLSPolicy`.
pub(crate) const MAX_POLICY_STATUS_ANCESTORS: usize = 16;

const CERT_DIGEST_DOMAIN: &[u8] = b"smg-gateway-api/tls-cert/v1";
const CLIENT_VALIDATION_DIGEST_DOMAIN: &[u8] = b"smg-gateway-api/frontend-client-validation/v1";
const BACKEND_TLS_DIGEST_DOMAIN: &[u8] = b"smg-gateway-api/backend-tls/v1";

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hex_digest(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// TLS Secret material for listeners and Gateway clients.
#[derive(Clone, PartialEq, Eq)]
pub struct CompiledTlsCertificate {
    /// PEM-encoded certificate chain (`tls.crt`).
    pub cert_pem: Vec<u8>,
    /// PEM-encoded private key (`tls.key`).
    pub key_pem: Vec<u8>,
    /// BLAKE3 of both PEMs for cache keys and rotation detection.
    pub digest: [u8; 32],
}

fn compute_cert_digest(cert_pem: &[u8], key_pem: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hash_bytes(&mut hasher, CERT_DIGEST_DOMAIN);
    hash_bytes(&mut hasher, cert_pem);
    hash_bytes(&mut hasher, key_pem);
    *hasher.finalize().as_bytes()
}

impl CompiledTlsCertificate {
    pub fn new(cert_pem: Vec<u8>, key_pem: Vec<u8>) -> Self {
        let digest = compute_cert_digest(&cert_pem, &key_pem);
        Self {
            cert_pem,
            key_pem,
            digest,
        }
    }
}

impl fmt::Debug for CompiledTlsCertificate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledTlsCertificate")
            .field("cert_pem_len", &self.cert_pem.len())
            .field("key_pem_len", &self.key_pem.len())
            .field("digest", &hex_digest(&self.digest))
            .finish()
    }
}

/// Frontend client validation (GEP-91). The CA digest supports cross-listener agreement
/// checks and hot reload detection.
#[derive(Clone)]
pub struct CompiledClientValidation {
    /// Sorted, deduplicated PEM bundles from `caCertificateRefs`.
    pub ca_pems: Vec<Vec<u8>>,
    /// BLAKE3 of sorted unique DER certificates. Hash all raw PEMs instead on empty input,
    /// a decoding error or a bundle with no certificates.
    pub digest: [u8; 32],
}

impl PartialEq for CompiledClientValidation {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest
    }
}

impl Eq for CompiledClientValidation {}

fn compute_client_validation_digest(sorted_ca_pems: &[Vec<u8>]) -> [u8; 32] {
    let mut ders: Vec<Vec<u8>> = Vec::new();
    let mut all_parsed = !sorted_ca_pems.is_empty();
    for pem in sorted_ca_pems {
        let mut count = 0usize;
        for item in CertificateDer::pem_slice_iter(pem) {
            match item {
                Ok(cert) => {
                    ders.push(cert.as_ref().to_vec());
                    count += 1;
                }
                Err(_) => {
                    all_parsed = false;
                    break;
                }
            }
        }
        if count == 0 {
            all_parsed = false;
        }
        if !all_parsed {
            break;
        }
    }

    let mut hasher = blake3::Hasher::new();
    hash_bytes(&mut hasher, CLIENT_VALIDATION_DIGEST_DOMAIN);
    if all_parsed {
        ders.sort();
        ders.dedup();
        hasher.update(&(ders.len() as u64).to_le_bytes());
        for der in &ders {
            hash_bytes(&mut hasher, der);
        }
    } else {
        // A separate tag keeps the fallback digest distinct from a digest of parsed DER.
        hash_bytes(&mut hasher, b"raw-pem-fallback");
        hasher.update(&(sorted_ca_pems.len() as u64).to_le_bytes());
        for pem in sorted_ca_pems {
            hash_bytes(&mut hasher, pem);
        }
    }
    *hasher.finalize().as_bytes()
}

impl CompiledClientValidation {
    pub fn new(mut ca_pems: Vec<Vec<u8>>) -> Self {
        ca_pems.sort();
        ca_pems.dedup();
        let digest = compute_client_validation_digest(&ca_pems);
        Self { ca_pems, digest }
    }
}

impl fmt::Debug for CompiledClientValidation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledClientValidation")
            .field("ca_pems_count", &self.ca_pems.len())
            .field("digest", &hex_digest(&self.digest))
            .finish()
    }
}

/// A `BackendTLSPolicy` target, optionally scoped to a named port.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendTlsTargetKey {
    /// `""` for a core `Service`, `"inference.networking.k8s.io"` for an `InferencePool`.
    pub group: String,
    pub kind: String,
    pub namespace: String,
    pub name: String,
    /// Optional section (port) name.
    pub section_name: Option<String>,
}

impl BackendTlsTargetKey {
    pub fn service(
        namespace: impl Into<String>,
        name: impl Into<String>,
        section_name: Option<String>,
    ) -> Self {
        Self {
            group: CORE_GROUP.to_owned(),
            kind: "Service".to_owned(),
            namespace: namespace.into(),
            name: name.into(),
            section_name,
        }
    }

    pub fn inference_pool(
        namespace: impl Into<String>,
        name: impl Into<String>,
        section_name: Option<String>,
    ) -> Self {
        Self {
            group: INFERENCE_API_GROUP.to_owned(),
            kind: "InferencePool".to_owned(),
            namespace: namespace.into(),
            name: name.into(),
            section_name,
        }
    }
}

/// A `BackendTLSPolicy` matcher for a DNS hostname or URI Subject Alternative Name.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompiledSubjectAltName {
    Hostname(String),
    Uri(String),
}

/// Backend verification policy (GEP-713) with an optional Gateway mTLS identity.
#[derive(Clone, PartialEq, Eq)]
pub struct CompiledBackendTls {
    /// CA certificate PEM payloads resolved from `caCertificateRefs`.
    pub ca_certificates: Vec<Vec<u8>>,
    /// Whether `wellKnownCACertificates: System` is enabled.
    pub use_well_known_roots: bool,
    /// Server hostname for TLS SNI and default certificate verification.
    pub hostname: String,
    pub subject_alt_names: Vec<CompiledSubjectAltName>,
    /// Optional Gateway-level client certificate (GEP-3155) for mTLS.
    pub client_certificate: Option<CompiledTlsCertificate>,
    /// BLAKE3 of all TLS policy material for connection pool cache keys.
    pub digest: [u8; 32],
}

impl CompiledBackendTls {
    pub fn new(
        ca_certificates: Vec<Vec<u8>>,
        use_well_known_roots: bool,
        hostname: String,
        subject_alt_names: Vec<CompiledSubjectAltName>,
        client_certificate: Option<CompiledTlsCertificate>,
    ) -> Self {
        let client_certificate =
            client_certificate.map(|c| CompiledTlsCertificate::new(c.cert_pem, c.key_pem));
        let digest = compute_backend_tls_digest(
            &ca_certificates,
            use_well_known_roots,
            &hostname,
            &subject_alt_names,
            client_certificate.as_ref(),
        );
        Self {
            ca_certificates,
            use_well_known_roots,
            hostname,
            subject_alt_names,
            client_certificate,
            digest,
        }
    }

    /// Recompute the digest for the copy with the Gateway client certificate attached.
    pub fn with_client_certificate(&self, cert: CompiledTlsCertificate) -> Self {
        Self::new(
            self.ca_certificates.clone(),
            self.use_well_known_roots,
            self.hostname.clone(),
            self.subject_alt_names.clone(),
            Some(cert),
        )
    }
}

impl fmt::Debug for CompiledBackendTls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledBackendTls")
            .field("ca_certificates_count", &self.ca_certificates.len())
            .field("use_well_known_roots", &self.use_well_known_roots)
            .field("hostname", &self.hostname)
            .field("subject_alt_names", &self.subject_alt_names)
            .field("client_certificate", &self.client_certificate)
            .field("digest", &hex_digest(&self.digest))
            .finish()
    }
}

fn compute_backend_tls_digest(
    ca_certificates: &[Vec<u8>],
    use_well_known_roots: bool,
    hostname: &str,
    subject_alt_names: &[CompiledSubjectAltName],
    client_certificate: Option<&CompiledTlsCertificate>,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hash_bytes(&mut hasher, BACKEND_TLS_DIGEST_DOMAIN);
    hasher.update(&[u8::from(use_well_known_roots)]);
    hash_bytes(&mut hasher, hostname.as_bytes());
    hasher.update(&(ca_certificates.len() as u64).to_le_bytes());
    for ca in ca_certificates {
        hash_bytes(&mut hasher, ca);
    }
    hasher.update(&(subject_alt_names.len() as u64).to_le_bytes());
    for san in subject_alt_names {
        match san {
            CompiledSubjectAltName::Hostname(h) => {
                hasher.update(&[0]);
                hash_bytes(&mut hasher, h.as_bytes());
            }
            CompiledSubjectAltName::Uri(u) => {
                hasher.update(&[1]);
                hash_bytes(&mut hasher, u.as_bytes());
            }
        }
    }
    match client_certificate {
        Some(cert) => {
            hasher.update(&[1]);
            hasher.update(&cert.digest);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    *hasher.finalize().as_bytes()
}

/// As on Kubernetes Secret writes, `stringData` overrides `data` even when empty.
/// An empty value yields `None`.
pub(crate) fn secret_bytes(secret: &Secret, key: &str) -> Option<Vec<u8>> {
    secret
        .string_data
        .as_ref()
        .and_then(|d| d.get(key))
        .map(|s| s.as_bytes().to_vec())
        .or_else(|| {
            secret
                .data
                .as_ref()
                .and_then(|d| d.get(key))
                .map(|b| b.0.clone())
        })
        .filter(|b| !b.is_empty())
}

/// Look for `ca.crt` in `binaryData` only if absent from `data`.
pub(crate) fn config_map_ca_bytes(cm: &ConfigMap) -> Option<Vec<u8>> {
    cm.data
        .as_ref()
        .and_then(|d| d.get("ca.crt"))
        .map(|s| s.as_bytes().to_vec())
        .or_else(|| {
            cm.binary_data
                .as_ref()
                .and_then(|d| d.get("ca.crt"))
                .map(|b| b.0.clone())
        })
        .filter(|b| !b.is_empty())
}

/// Require at least one certificate and reject PEM decoding errors or any DER certificate
/// that `rustls::RootCertStore` rejects as invalid X.509.
pub(crate) fn parse_and_validate_certs(pem: &[u8]) -> Result<Vec<CertificateDer<'static>>, String> {
    let mut certs = Vec::new();
    let mut store = RootCertStore::empty();
    for item in CertificateDer::pem_slice_iter(pem) {
        let cert = item.map_err(|e| format!("invalid PEM certificate: {e}"))?;
        store
            .add(cert.clone())
            .map_err(|e| format!("invalid X.509 certificate DER: {e}"))?;
        certs.push(cert);
    }
    if certs.is_empty() {
        return Err("no PEM certificate block found".to_owned());
    }
    Ok(certs)
}

/// Validate every decoded certificate in `tls.crt` and require `ring` to load a private key
/// from `tls.key` that matches the leaf certificate.
pub(crate) fn extract_tls_certificate(
    secret: &Secret,
    key: &ObjectKey,
) -> Result<CompiledTlsCertificate, String> {
    let Some(cert_pem) = secret_bytes(secret, "tls.crt") else {
        return Err(format!("Secret {key} is missing non-empty tls.crt"));
    };
    let Some(key_pem) = secret_bytes(secret, "tls.key") else {
        return Err(format!("Secret {key} is missing non-empty tls.key"));
    };
    let certs = parse_and_validate_certs(&cert_pem)
        .map_err(|e| format!("Secret {key} tls.crt is malformed: {e}"))?;
    let private_key = PrivateKeyDer::from_pem_slice(&key_pem)
        .map_err(|e| format!("Secret {key} tls.key is malformed: {e}"))?;
    let certified = CertifiedKey::from_der(certs, private_key, &default_provider())
        .map_err(|e| format!("Secret {key} TLS key material is invalid: {e}"))?;
    certified.keys_match().map_err(|e| {
        format!("Secret {key} tls.key does not match tls.crt leaf certificate: {e}")
    })?;
    Ok(CompiledTlsCertificate::new(cert_pem, key_pem))
}

pub(crate) fn index_secrets(secrets: &[Arc<Secret>]) -> BTreeMap<ObjectKey, Arc<Secret>> {
    secrets
        .iter()
        .map(|s| {
            let key = ObjectKey::new(s.namespace().unwrap_or_default(), s.name_any());
            (key, s.clone())
        })
        .collect()
}

pub(crate) fn index_config_maps(
    config_maps: &[Arc<ConfigMap>],
) -> BTreeMap<ObjectKey, Arc<ConfigMap>> {
    config_maps
        .iter()
        .map(|cm| {
            let key = ObjectKey::new(cm.namespace().unwrap_or_default(), cm.name_any());
            (key, cm.clone())
        })
        .collect()
}

/// Backend TLS for a target reached through a Gateway. See
/// [`CompiledGatewayState::backend_tls_for`](super::CompiledGatewayState::backend_tls_for).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendTlsResolution {
    /// No `BackendTLSPolicy` applies.
    Plaintext,
    /// A valid policy with an optional Gateway client certificate. Sharing the compiled
    /// snapshot's policy avoids copying PEMs on a cache hit.
    Configured(Arc<CompiledBackendTls>),
    /// Fail closed with HTTP 5xx. Never downgrade to plaintext or one-way TLS.
    Invalid(String),
}

type BackendIdentity = (String, String, String, String);

pub(crate) struct BackendTlsCompileResult {
    /// An invalid or conflicted policy leaves an error for each target it owns.
    pub policies: BTreeMap<BackendTlsTargetKey, Result<Arc<CompiledBackendTls>, String>>,
    /// Fail closed for Gateway and target pairs beyond the ancestor limit.
    pub overflowed_gateways: BTreeMap<(ObjectKey, BackendTlsTargetKey), String>,
    pub statuses: BTreeMap<ObjectKey, Vec<PolicyAncestorStatus>>,
}

struct PolicyValidationError {
    condition_type: &'static str,
    reason: &'static str,
    message: String,
    /// For `ResolvedRefs` errors without a conflict, reject with `NoValidCACertificate`
    /// if no CA resolved. Partial resolution keeps `Accepted` true but still blocks traffic.
    no_valid_ca: bool,
}

/// Distinguish a disabled CA source watch from a missing object.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CaRefSources {
    pub secrets_watched: bool,
    pub config_maps_watched: bool,
}

fn valid_target_refs(policy: &BackendTLSPolicy, namespace: &str) -> Vec<BackendTlsTargetKey> {
    policy
        .spec
        .target_refs
        .iter()
        .filter(|target| {
            !target.name.is_empty()
                && ((target.group == CORE_GROUP && target.kind == "Service")
                    || (target.group == INFERENCE_API_GROUP && target.kind == "InferencePool"))
        })
        .map(|target| BackendTlsTargetKey {
            group: target.group.clone(),
            kind: target.kind.clone(),
            namespace: namespace.to_owned(),
            name: target.name.clone(),
            section_name: target.section_name.clone().filter(|s| !s.is_empty()),
        })
        .collect()
}

fn validate_policy(
    policy: &BackendTLSPolicy,
    namespace: &str,
    config_maps: &BTreeMap<ObjectKey, Arc<ConfigMap>>,
    secrets: &BTreeMap<ObjectKey, Arc<Secret>>,
    sources: CaRefSources,
) -> Result<(Vec<BackendTlsTargetKey>, CompiledBackendTls), PolicyValidationError> {
    let invalid = |message: String| PolicyValidationError {
        condition_type: types::ACCEPTED,
        reason: reasons::INVALID,
        message,
        no_valid_ca: false,
    };

    if policy.spec.target_refs.is_empty() {
        return Err(invalid(
            "BackendTLSPolicy must specify at least one targetRef".to_owned(),
        ));
    }

    let mut targets = Vec::with_capacity(policy.spec.target_refs.len());
    for target in &policy.spec.target_refs {
        let is_service = target.group == CORE_GROUP && target.kind == "Service";
        let is_pool = target.group == INFERENCE_API_GROUP && target.kind == "InferencePool";
        if !is_service && !is_pool {
            return Err(invalid(format!(
                "unsupported BackendTLSPolicy targetRef {}/{}",
                target.group, target.kind
            )));
        }
        if target.name.is_empty() {
            return Err(invalid("targetRef name must not be empty".to_owned()));
        }
        targets.push(BackendTlsTargetKey {
            group: target.group.clone(),
            kind: target.kind.clone(),
            namespace: namespace.to_owned(),
            name: target.name.clone(),
            section_name: target.section_name.clone().filter(|s| !s.is_empty()),
        });
    }

    if policy
        .spec
        .options
        .as_ref()
        .is_some_and(|opts| !opts.is_empty())
    {
        return Err(invalid(
            "BackendTLSPolicy spec.options is not supported".to_owned(),
        ));
    }

    let validation = &policy.spec.validation;
    let hostname = validation.hostname.trim().to_ascii_lowercase();
    if hostname.is_empty() {
        return Err(invalid("validation.hostname must not be empty".to_owned()));
    }

    let ca_refs = validation
        .ca_certificate_refs
        .as_deref()
        .unwrap_or_default();
    let well_known = validation.well_known_ca_certificates;
    let has_ca_refs = !ca_refs.is_empty();
    let use_well_known_roots = match well_known {
        Some(WellKnownCACertificatesType::System) => true,
        Some(WellKnownCACertificatesType::Unknown) => {
            return Err(invalid(
                "unsupported validation.wellKnownCACertificates value".to_owned(),
            ));
        }
        None => false,
    };
    if has_ca_refs == use_well_known_roots {
        return Err(invalid(
            "specify exactly one of validation.caCertificateRefs or validation.wellKnownCACertificates"
                .to_owned(),
        ));
    }

    if validation
        .subject_alt_names
        .as_ref()
        .is_some_and(Vec::is_empty)
    {
        return Err(invalid(
            "subjectAltNames must not be empty when specified".to_owned(),
        ));
    }

    let mut subject_alt_names = Vec::new();
    for san in validation.subject_alt_names.iter().flatten() {
        match san.type_ {
            SubjectAltNameType::Hostname => {
                let value = san.hostname.as_deref().map(str::trim).unwrap_or_default();
                if value.is_empty() {
                    return Err(invalid(
                        "subjectAltNames entry of type Hostname requires hostname".to_owned(),
                    ));
                }
                subject_alt_names
                    .push(CompiledSubjectAltName::Hostname(value.to_ascii_lowercase()));
            }
            SubjectAltNameType::Uri => {
                let value = san.uri.as_deref().map(str::trim).unwrap_or_default();
                if value.is_empty() {
                    return Err(invalid(
                        "subjectAltNames entry of type URI requires uri".to_owned(),
                    ));
                }
                subject_alt_names.push(CompiledSubjectAltName::Uri(value.to_owned()));
            }
            SubjectAltNameType::Unknown => {
                return Err(invalid("unsupported subjectAltNames type".to_owned()));
            }
        }
    }

    // Report every bad CA ref in `ResolvedRefs`. Never trust a partial CA set.
    let mut ca_certificates = Vec::new();
    let mut ref_errors = Vec::new();
    let mut bad_kind = false;
    for reference in ca_refs {
        if reference.group != CORE_GROUP
            || !matches!(reference.kind.as_str(), "ConfigMap" | "Secret")
        {
            bad_kind = true;
            ref_errors.push(format!(
                "CA certificate ref {}/{} {} must be a ConfigMap or Secret",
                reference.group, reference.kind, reference.name
            ));
            continue;
        }
        let ref_key = ObjectKey::new(namespace, &reference.name);
        let (pem, watched) = match reference.kind.as_str() {
            "ConfigMap" => (
                config_maps
                    .get(&ref_key)
                    .and_then(|cm| config_map_ca_bytes(cm)),
                sources.config_maps_watched,
            ),
            _ => (
                secrets
                    .get(&ref_key)
                    .and_then(|s| secret_bytes(s, "ca.crt")),
                sources.secrets_watched,
            ),
        };
        match pem {
            Some(pem) => match parse_and_validate_certs(&pem) {
                Ok(_) => ca_certificates.push(pem),
                Err(e) => ref_errors.push(format!(
                    "{} {ref_key} ca.crt is malformed: {e}",
                    reference.kind
                )),
            },
            None if !watched => ref_errors.push(format!(
                "{} {ref_key} cannot be resolved: the gateway does not watch {}s",
                reference.kind, reference.kind
            )),
            None => ref_errors.push(format!(
                "{} {ref_key} not found or missing non-empty ca.crt",
                reference.kind
            )),
        }
    }
    if !ref_errors.is_empty() {
        return Err(PolicyValidationError {
            condition_type: types::RESOLVED_REFS,
            reason: if bad_kind {
                reasons::INVALID_KIND
            } else {
                reasons::INVALID_CA_CERTIFICATE_REF
            },
            message: ref_errors.join("; "),
            no_valid_ca: ca_certificates.is_empty(),
        });
    }

    let compiled = CompiledBackendTls::new(
        ca_certificates,
        use_well_known_roots,
        hostname,
        subject_alt_names,
        None,
    );
    Ok((targets, compiled))
}

fn policy_order(a: &BackendTLSPolicy, b: &BackendTLSPolicy) -> Ordering {
    match (
        &a.metadata.creation_timestamp,
        &b.metadata.creation_timestamp,
    ) {
        (Some(ta), Some(tb)) => ta.cmp(tb),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
    .then_with(|| a.metadata.namespace.cmp(&b.metadata.namespace))
    .then_with(|| a.metadata.name.cmp(&b.metadata.name))
}

/// The oldest policy naming a target owns it even if invalid (GEP-713), so losing CA material
/// cannot transfer ownership. A policy that loses any target to an older policy applies to
/// none of its targets. Those it owns fail closed.
#[expect(clippy::too_many_arguments)]
pub(crate) fn compile_backend_tls_policies(
    policies: &[Arc<BackendTLSPolicy>],
    config_maps: &BTreeMap<ObjectKey, Arc<ConfigMap>>,
    secrets: &BTreeMap<ObjectKey, Arc<Secret>>,
    sources: CaRefSources,
    backend_gateways: &BTreeMap<BackendIdentity, BTreeSet<ObjectKey>>,
    gateway_order: &BTreeMap<ObjectKey, usize>,
    controller_name: &str,
    now: &Time,
) -> BackendTlsCompileResult {
    let mut ordered: Vec<&Arc<BackendTLSPolicy>> = policies.iter().collect();
    ordered.sort_by(|a, b| policy_order(a, b));

    let mut compiled_map: BTreeMap<BackendTlsTargetKey, Result<Arc<CompiledBackendTls>, String>> =
        BTreeMap::new();
    let mut overflowed_gateways: BTreeMap<(ObjectKey, BackendTlsTargetKey), String> =
        BTreeMap::new();
    let mut statuses: BTreeMap<ObjectKey, Vec<PolicyAncestorStatus>> = BTreeMap::new();

    for policy in ordered {
        let namespace = policy.namespace().unwrap_or_default();
        let policy_key = ObjectKey::new(&namespace, policy.name_any());
        let generation = policy.metadata.generation;

        let mut ancestors: BTreeSet<ObjectKey> = BTreeSet::new();
        for target in &policy.spec.target_refs {
            let ident = (
                target.group.clone(),
                target.kind.clone(),
                namespace.clone(),
                target.name.clone(),
            );
            if let Some(gws) = backend_gateways.get(&ident) {
                ancestors.extend(gws.iter().cloned());
            }
        }

        let mut owned_targets: Vec<BackendTlsTargetKey> = Vec::new();
        let conditions = match validate_policy(policy, &namespace, config_maps, secrets, sources) {
            Ok((targets, compiled)) => {
                let conflicted_target = targets
                    .iter()
                    .find(|target| compiled_map.contains_key(*target))
                    .cloned();
                if let Some(conflict) = conflicted_target {
                    let reason = format!("BackendTLSPolicy {policy_key} is Conflicted");
                    for target in targets {
                        if let Entry::Vacant(slot) = compiled_map.entry(target.clone()) {
                            slot.insert(Err(reason.clone()));
                            owned_targets.push(target);
                        }
                    }
                    vec![
                        condition(
                            types::ACCEPTED,
                            false,
                            reasons::CONFLICTED,
                            format!(
                                "target {}/{} {}/{} is already claimed by an older BackendTLSPolicy",
                                conflict.group, conflict.kind, conflict.namespace, conflict.name
                            ),
                            generation,
                            now,
                        ),
                        condition(
                            types::RESOLVED_REFS,
                            true,
                            reasons::RESOLVED_REFS,
                            "",
                            generation,
                            now,
                        ),
                    ]
                } else {
                    let compiled = Arc::new(compiled);
                    for target in &targets {
                        compiled_map.insert(target.clone(), Ok(compiled.clone()));
                    }
                    owned_targets = targets;
                    vec![
                        condition(
                            types::ACCEPTED,
                            true,
                            reasons::ACCEPTED,
                            "",
                            generation,
                            now,
                        ),
                        condition(
                            types::RESOLVED_REFS,
                            true,
                            reasons::RESOLVED_REFS,
                            "",
                            generation,
                            now,
                        ),
                    ]
                }
            }
            Err(err) => {
                let targets = valid_target_refs(policy, &namespace);
                let owned_by_older = targets
                    .iter()
                    .find(|target| compiled_map.contains_key(*target))
                    .cloned();
                for target in targets {
                    if let Entry::Vacant(slot) = compiled_map.entry(target.clone()) {
                        slot.insert(Err(err.message.clone()));
                        owned_targets.push(target);
                    }
                }
                if let Some(conflict) = owned_by_older {
                    let conflict_msg = format!(
                        "target {}/{} {}/{} is already claimed by an older BackendTLSPolicy",
                        conflict.group, conflict.kind, conflict.namespace, conflict.name
                    );
                    let resolved = if err.condition_type == types::RESOLVED_REFS {
                        condition(
                            types::RESOLVED_REFS,
                            false,
                            err.reason,
                            err.message.as_str(),
                            generation,
                            now,
                        )
                    } else {
                        condition(
                            types::RESOLVED_REFS,
                            true,
                            reasons::RESOLVED_REFS,
                            "",
                            generation,
                            now,
                        )
                    };
                    vec![
                        condition(
                            types::ACCEPTED,
                            false,
                            reasons::CONFLICTED,
                            conflict_msg,
                            generation,
                            now,
                        ),
                        resolved,
                    ]
                } else if err.condition_type == types::RESOLVED_REFS {
                    let accepted = if err.no_valid_ca {
                        condition(
                            types::ACCEPTED,
                            false,
                            reasons::NO_VALID_CA_CERTIFICATE,
                            err.message.as_str(),
                            generation,
                            now,
                        )
                    } else {
                        condition(
                            types::ACCEPTED,
                            true,
                            reasons::ACCEPTED,
                            "",
                            generation,
                            now,
                        )
                    };
                    vec![
                        accepted,
                        condition(
                            types::RESOLVED_REFS,
                            false,
                            err.reason,
                            err.message.as_str(),
                            generation,
                            now,
                        ),
                    ]
                } else {
                    vec![
                        condition(
                            types::ACCEPTED,
                            false,
                            err.reason,
                            err.message.as_str(),
                            generation,
                            now,
                        ),
                        condition(
                            types::RESOLVED_REFS,
                            true,
                            reasons::RESOLVED_REFS,
                            "",
                            generation,
                            now,
                        ),
                    ]
                }
            }
        };

        if !ancestors.is_empty() {
            // Match `compile`'s oldest-first port conflict order so a newer Gateway that sorts
            // earlier by name cannot take an older serving Gateway's ancestor slot.
            let mut ordered_ancestors: Vec<ObjectKey> = ancestors.into_iter().collect();
            ordered_ancestors.sort_by(|a, b| {
                gateway_order
                    .get(a)
                    .copied()
                    .unwrap_or(usize::MAX)
                    .cmp(&gateway_order.get(b).copied().unwrap_or(usize::MAX))
                    .then_with(|| a.cmp(b))
            });
            let mut ancestor_iter = ordered_ancestors.into_iter();
            let entries: Vec<PolicyAncestorStatus> = ancestor_iter
                .by_ref()
                .take(MAX_POLICY_STATUS_ANCESTORS)
                .map(|gw| PolicyAncestorStatus {
                    ancestor_ref: ParentReference {
                        group: Some(GATEWAY_API_GROUP.to_owned()),
                        kind: Some("Gateway".to_owned()),
                        namespace: Some(gw.namespace),
                        name: gw.name,
                        section_name: None,
                        port: None,
                    },
                    controller_name: controller_name.to_owned(),
                    conditions: conditions.clone(),
                })
                .collect();
            for excess_gw in ancestor_iter {
                let reason = format!(
                    "BackendTLSPolicy {policy_key} exceeded the {MAX_POLICY_STATUS_ANCESTORS}-ancestor status limit"
                );
                for target in &owned_targets {
                    overflowed_gateways
                        .entry((excess_gw.clone(), target.clone()))
                        .or_insert_with(|| reason.clone());
                }
            }
            statuses.insert(policy_key, entries);
        }
    }

    BackendTlsCompileResult {
        policies: compiled_map,
        overflowed_gateways,
        statuses,
    }
}
