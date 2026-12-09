//! Per-backend TLS and mTLS policy for worker-directed connections.
//!
//! Gateway API `BackendTLSPolicy` (GEP-1897) attaches CA roots and SNI /
//! Subject Alternative Name authentication rules to a specific backend rather
//! than the whole process, while Gateway-level backend mTLS (GEP-3155
//! `tls.backend.clientCertificateRef`) defines a Gateway's client identity for
//! upstream connections; both are carried together on
//! [`BackendTlsPolicyConfig`] so the client cache keys on the complete active
//! material.
//!
//! [`BackendTlsPolicyConfig`] carries that policy and hashes it with BLAKE3
//! ([`BackendTlsPolicyConfig::digest`]) so a client cache keys on the exact
//! active material: rotating a CA bundle, client certificate, SNI hostname, or
//! SAN allowlist produces a new digest and builds a fresh client without
//! dropping existing in-flight traffic.
//!
//! [`build_client_config`] turns the policy into a `rustls::ClientConfig`
//! enforcing TLS 1.2/1.3 and Gateway API authentication semantics:
//!
//! - every configured CA PEM bundle must parse and yield at least one valid
//!   X.509 certificate; an empty effective root store is rejected fail-closed;
//! - when `subject_alt_names` is non-empty, the verified peer certificate must
//!   match at least one `Hostname` (via `rustls-webpki` DNS/wildcard matching)
//!   or `Uri` (exact match against the certificate's RFC 5280
//!   `uniformResourceIdentifier` SANs); note that issuing CA chains carrying
//!   RFC 5280 URI name constraints are rejected by `rustls-webpki` during
//!   chain verification before exact URI matching runs (chain verification is
//!   preserved fail-closed without bypass);
//! - when `subject_alt_names` is empty and `sni_hostname` is set, the verified
//!   peer certificate must match `sni_hostname`, allowing direct Pod-IP / IPv6
//!   connections to authenticate a shared server hostname safely;
//! - when neither is set, standard WebPKI verification against the dialed
//!   server name applies;
//! - when `client_identity` is set, it must contain a certificate chain and
//!   exactly one private key, installed for mTLS.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
};

use arc_swap::ArcSwap;
use rustls::{
    client::{
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        verify_server_cert_signed_by_trust_anchor, verify_server_name, WebPkiServerVerifier,
    },
    crypto::{ring, CryptoProvider, WebPkiSupportedAlgorithms},
    pki_types::{pem::PemObject, CertificateDer, DnsName, PrivateKeyDer, ServerName, UnixTime},
    server::ParsedCertificate,
    version::{TLS12, TLS13},
    CertificateError, ClientConfig, DigitallySignedStruct, DistinguishedName, Error as RustlsError,
    RootCertStore, SignatureScheme,
};

use crate::{
    connection::client_factory::install_crypto_provider, inference_pool::InferencePoolKey,
};

/// RFC 5280 `id-ce-subjectAltName` (`2.5.29.17`) DER OID value bytes.
const SAN_OID_BYTES: &[u8] = &[0x55, 0x1D, 0x11];

/// One Gateway API `BackendTLSPolicy` `SubjectAltName` requirement.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BackendSan {
    /// A DNS hostname that must match a DNS SAN on the peer certificate
    /// (including wildcard DNS SANs on the certificate per RFC 6125).
    Hostname(String),
    /// A URI (for example `spiffe://cluster.local/ns/ml/sa/vllm`) that must
    /// match a `uniformResourceIdentifier` SAN on the peer certificate
    /// byte-for-byte.
    Uri(String),
}

/// Per-backend TLS and mTLS policy.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct BackendTlsPolicyConfig {
    /// PEM-encoded CA certificate bundles trusted for verifying the backend.
    pub ca_certificates: Vec<Vec<u8>>,
    /// Also trust Mozilla/WebPKI well-known root certificates (`webpki-roots`).
    ///
    /// Note that this uses the compiled-in `webpki-roots` bundle rather than
    /// the host OS trust store (`/etc/ssl/certs`, `SSL_CERT_FILE`); supply
    /// private or corporate CAs through [`Self::ca_certificates`].
    pub use_well_known_roots: bool,
    /// Expected backend DNS hostname (`BackendTLSPolicy.spec.validation.hostname`):
    /// used as the certificate authentication identity when `subject_alt_names`
    /// is empty, and as the wire TLS SNI hostname when dialing by hostname.
    ///
    /// Because `reqwest` derives wire SNI from the request URL host
    /// (`rustls::ClientConfig` cannot override it), IP-addressed backends must
    /// pair [`crate::connection::http_client::WorkerHttpClientCache::get_or_build_with_tls_for_addrs`]
    /// with [`Self::sni_origin`] so TCP dials the pinned Pod IP(s) while TLS
    /// presents `sni_hostname` on the wire. DNS URLs whose host already equals
    /// `sni_hostname` may use `get_or_build_with_tls` directly.
    pub sni_hostname: Option<String>,
    /// Optional explicit SAN allowlist
    /// (`BackendTLSPolicy.spec.validation.subjectAltNames`). When non-empty,
    /// the backend certificate must match at least one entry.
    pub subject_alt_names: Vec<BackendSan>,
    /// Optional PEM-encoded client certificate chain and private key for mTLS
    /// (GEP-3155 `tls.backend.clientCertificateRef`).
    pub client_identity: Option<Vec<u8>>,
}

impl fmt::Debug for BackendTlsPolicyConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendTlsPolicyConfig")
            .field("ca_certificates_count", &self.ca_certificates.len())
            .field("use_well_known_roots", &self.use_well_known_roots)
            .field("sni_hostname", &self.sni_hostname)
            .field("subject_alt_names", &self.subject_alt_names)
            .field(
                "client_identity",
                &self
                    .client_identity
                    .as_ref()
                    .map(|pem| format!("<redacted {} bytes>", pem.len())),
            )
            .finish()
    }
}

impl BackendTlsPolicyConfig {
    /// Build the `https://<sni_hostname>:<port>` origin to use with
    /// [`crate::connection::http_client::WorkerHttpClientCache::get_or_build_with_tls_for_addrs`]
    /// so IP-addressed endpoints receive `sni_hostname` as wire TLS SNI.
    /// Returns `None` when [`Self::sni_hostname`] is not set.
    pub fn sni_origin(&self, port: u16) -> Option<String> {
        self.sni_hostname
            .as_deref()
            .map(|host| format!("https://{host}:{port}"))
    }

    /// A deterministic, collision-resistant BLAKE3 digest of the full policy.
    ///
    /// Every field is written with an explicit presence/tag marker and length
    /// prefix so no two distinct policies can forge the same byte stream.
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"smg-backend-tls-policy/v1");

        hash_u64(&mut hasher, self.ca_certificates.len() as u64);
        for cert in &self.ca_certificates {
            hash_bytes(&mut hasher, cert);
        }

        hasher.update(&[u8::from(self.use_well_known_roots)]);

        match &self.sni_hostname {
            None => {
                hasher.update(&[0]);
            }
            Some(sni) => {
                hasher.update(&[1]);
                hash_bytes(&mut hasher, sni.as_bytes());
            }
        }

        hash_u64(&mut hasher, self.subject_alt_names.len() as u64);
        for san in &self.subject_alt_names {
            match san {
                BackendSan::Hostname(host) => {
                    hasher.update(b"H");
                    hash_bytes(&mut hasher, host.as_bytes());
                }
                BackendSan::Uri(uri) => {
                    hasher.update(b"U");
                    hash_bytes(&mut hasher, uri.as_bytes());
                }
            }
        }

        match &self.client_identity {
            None => {
                hasher.update(&[0]);
            }
            Some(identity) => {
                hasher.update(&[1]);
                hash_bytes(&mut hasher, identity);
            }
        }

        *hasher.finalize().as_bytes()
    }
}

fn hash_u64(hasher: &mut blake3::Hasher, value: u64) {
    hasher.update(&value.to_le_bytes());
}

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hash_u64(hasher, bytes.len() as u64);
    hasher.update(bytes);
}

#[derive(Clone)]
enum PoolTlsEntry {
    Plaintext,
    Configured {
        policy: Arc<BackendTlsPolicyConfig>,
        digest: [u8; 32],
    },
}

/// Process-local registry mapping Gateway API [`InferencePoolKey`]s to their
/// active transport state: either explicitly plaintext or configured with a
/// [`BackendTlsPolicyConfig`] and cached 32-byte BLAKE3 digest.
///
/// Policies stay out of [`crate::worker::WorkerSpec`] (which travels over mesh
/// sync and the admin API) so TLS key material never leaves the process.
/// Readers take lock-free snapshots via [`ArcSwap`]; reconcilers publish
/// complete snapshots atomically via [`Self::replace_snapshot`] (or
/// [`Self::replace`]), precomputing each policy's digest once on publish so
/// [`PoolTlsPolicyGuard::is_current`] is an O(1) snapshot lookup and 32-byte
/// compare. Any pool absent from the snapshot — whether invalid, unsupported,
/// or omitted after its last route is removed — fails closed for both TLS and
/// plaintext guards.
#[derive(Default)]
pub struct PoolBackendTlsRegistry {
    entries: ArcSwap<HashMap<InferencePoolKey, PoolTlsEntry>>,
}

impl fmt::Debug for PoolBackendTlsRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let snapshot = self.entries.load();
        let pool_count = snapshot
            .values()
            .filter(|entry| matches!(entry, PoolTlsEntry::Configured { .. }))
            .count();
        f.debug_struct("PoolBackendTlsRegistry")
            .field("pool_count", &pool_count)
            .finish()
    }
}

impl PoolBackendTlsRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the active TLS policy for `key`, if any.
    pub fn get(&self, key: &InferencePoolKey) -> Option<Arc<BackendTlsPolicyConfig>> {
        match self.entries.load().get(key) {
            Some(PoolTlsEntry::Configured { policy, .. }) => Some(Arc::clone(policy)),
            Some(PoolTlsEntry::Plaintext) | None => None,
        }
    }

    /// Return the active TLS policy and its precomputed BLAKE3 digest for
    /// `key`, if any.
    pub fn get_with_digest(
        &self,
        key: &InferencePoolKey,
    ) -> Option<(Arc<BackendTlsPolicyConfig>, [u8; 32])> {
        match self.entries.load().get(key) {
            Some(PoolTlsEntry::Configured { policy, digest }) => {
                Some((Arc::clone(policy), *digest))
            }
            Some(PoolTlsEntry::Plaintext) | None => None,
        }
    }

    /// Return the precomputed BLAKE3 digest of the active TLS policy for `key`,
    /// if any, without recomputing BLAKE3.
    pub fn get_digest(&self, key: &InferencePoolKey) -> Option<[u8; 32]> {
        match self.entries.load().get(key) {
            Some(PoolTlsEntry::Configured { digest, .. }) => Some(*digest),
            Some(PoolTlsEntry::Plaintext) | None => None,
        }
    }

    /// Whether `key` is explicitly permitted to use plaintext transport in the
    /// latest published snapshot (fail-closed for missing, blocked, invalid,
    /// or TLS-configured pools).
    pub fn is_plaintext(&self, key: &InferencePoolKey) -> bool {
        matches!(self.entries.load().get(key), Some(PoolTlsEntry::Plaintext))
    }

    /// Atomically replace the entire policy map with `policies` (with no
    /// explicitly plaintext pools).
    ///
    /// Already-registered `InferencePool` workers carrying a
    /// [`PoolTlsPolicyGuard`] observe policy transitions and removals
    /// immediately on subsequent probe, load-read, metrics, RL, and outbound
    /// client lookups so superseded credentials or disallowed plaintext paths
    /// are never reused if replacement fails.
    pub fn replace(&self, policies: HashMap<InferencePoolKey, Arc<BackendTlsPolicyConfig>>) {
        self.replace_snapshot(policies, HashSet::new());
    }

    /// Atomically replace the registry snapshot with active TLS `policies` and
    /// explicitly allowed `plaintext_pools`.
    ///
    /// Any pool present in neither set (for example, invalid/unsupported
    /// `BackendTLSPolicy`, gRPC+TLS, or a pool dropped after its last route is
    /// removed) is omitted and fails closed for both TLS and plaintext guards.
    pub fn replace_snapshot(
        &self,
        policies: HashMap<InferencePoolKey, Arc<BackendTlsPolicyConfig>>,
        plaintext_pools: HashSet<InferencePoolKey>,
    ) {
        let mut next = HashMap::with_capacity(policies.len() + plaintext_pools.len());
        for (key, policy) in policies {
            let digest = policy.digest();
            next.insert(key, PoolTlsEntry::Configured { policy, digest });
        }
        for key in plaintext_pools {
            next.entry(key).or_insert(PoolTlsEntry::Plaintext);
        }
        self.entries.store(Arc::new(next));
    }
}

/// Live policy-freshness guard attached to a discovery-owned `InferencePool`
/// worker (HTTP or gRPC) registered against [`PoolBackendTlsRegistry`].
///
/// - For `https://` TLS pool workers (`expected_digest = Some(d)`),
///   [`Self::is_current`] returns `true` only while the pool resolves to the
///   exact cached digest `d`.
/// - For plaintext `http://` / `grpc://` pool workers (`expected_digest = None`),
///   [`Self::is_current`] returns `true` only while the pool is explicitly
///   recorded as plaintext in the latest snapshot (never when requiring TLS,
///   invalid/blocked, or omitted after losing its last route).
#[derive(Clone, Debug)]
pub struct PoolTlsPolicyGuard {
    registry: Arc<PoolBackendTlsRegistry>,
    pool_key: InferencePoolKey,
    expected_digest: Option<[u8; 32]>,
}

impl PoolTlsPolicyGuard {
    /// Create a TLS guard asserting that `pool_key` in `registry` still
    /// resolves to `expected_digest`.
    pub fn new(
        registry: Arc<PoolBackendTlsRegistry>,
        pool_key: InferencePoolKey,
        expected_digest: [u8; 32],
    ) -> Self {
        Self {
            registry,
            pool_key,
            expected_digest: Some(expected_digest),
        }
    }

    /// Create a plaintext guard asserting that `pool_key` in `registry` is
    /// explicitly permitted to use plaintext transport.
    pub fn plaintext(registry: Arc<PoolBackendTlsRegistry>, pool_key: InferencePoolKey) -> Self {
        Self {
            registry,
            pool_key,
            expected_digest: None,
        }
    }

    /// Whether `registry` still matches the transport/policy state this
    /// worker's client was built against (O(1) snapshot lookup).
    pub fn is_current(&self) -> bool {
        let snapshot = self.registry.entries.load();
        match (self.expected_digest, snapshot.get(&self.pool_key)) {
            (Some(expected), Some(PoolTlsEntry::Configured { digest, .. })) => *digest == expected,
            (None, Some(PoolTlsEntry::Plaintext)) => true,
            _ => false,
        }
    }

    /// The `InferencePool` guarded by this instance.
    pub fn pool_key(&self) -> &InferencePoolKey {
        &self.pool_key
    }

    /// The TLS policy digest this worker's client was built with, or `None` for
    /// a plaintext `InferencePool` guard.
    pub fn expected_digest(&self) -> Option<[u8; 32]> {
        self.expected_digest
    }
}

/// Why a [`BackendTlsPolicyConfig`] failed validation or could not build a
/// `rustls::ClientConfig`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendTlsError {
    /// Neither custom CA certificates nor well-known roots were configured.
    EmptyRootStore,
    /// A CA PEM bundle was empty, malformed, or contained an invalid X.509 cert.
    InvalidCaPem(String),
    /// The mTLS client identity PEM was missing a cert chain, missing a key,
    /// contained multiple keys, or failed to parse.
    InvalidClientIdentity(String),
    /// `sni_hostname` was empty, an IP address, or not a valid DNS name.
    InvalidSniHostname(String),
    /// A `subject_alt_names` entry was malformed.
    InvalidSan(String),
    /// `rustls` rejected the assembled TLS configuration.
    RustlsConfig(String),
}

impl fmt::Display for BackendTlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyRootStore => f.write_str(
                "backend TLS policy has no trusted CA roots (set ca_certificates or use_well_known_roots)",
            ),
            Self::InvalidCaPem(reason) => write!(f, "invalid backend CA certificate PEM: {reason}"),
            Self::InvalidClientIdentity(reason) => {
                write!(f, "invalid backend client identity PEM: {reason}")
            }
            Self::InvalidSniHostname(host) => {
                write!(f, "invalid backend TLS SNI hostname {host:?}")
            }
            Self::InvalidSan(reason) => write!(f, "invalid backend TLS SAN: {reason}"),
            Self::RustlsConfig(reason) => write!(f, "rustls configuration error: {reason}"),
        }
    }
}

impl std::error::Error for BackendTlsError {}

#[derive(Debug, Clone)]
enum CompiledSan {
    Hostname(DnsName<'static>),
    Uri(String),
}

/// Build a `rustls::ClientConfig` enforcing `policy` over TLS 1.2 and TLS 1.3.
///
/// Sets ALPN to `["h2"]` when `http2` is `true` (prior-knowledge / h2-pinned)
/// and `["h2", "http/1.1"]` otherwise so preconfigured `reqwest` clients keep
/// HTTP/2 negotiation intact.
pub fn build_client_config(
    policy: &BackendTlsPolicyConfig,
    http2: bool,
) -> Result<ClientConfig, BackendTlsError> {
    install_crypto_provider();
    let provider = CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(ring::default_provider()));

    let roots = Arc::new(build_root_store(policy)?);
    let sni_hostname = policy
        .sni_hostname
        .as_deref()
        .map(parse_sni_hostname)
        .transpose()
        .map_err(|host| BackendTlsError::InvalidSniHostname(host.to_string()))?;
    let subject_alt_names = compile_sans(&policy.subject_alt_names)?;

    let inner =
        WebPkiServerVerifier::builder_with_provider(Arc::clone(&roots), Arc::clone(&provider))
            .build()
            .map_err(|err| BackendTlsError::RustlsConfig(err.to_string()))?;

    let verifier = Arc::new(BackendServerCertVerifier {
        inner,
        roots,
        supported_algs: provider.signature_verification_algorithms,
        sni_hostname,
        subject_alt_names,
    });

    let builder = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&TLS13, &TLS12])
        .map_err(|err| BackendTlsError::RustlsConfig(err.to_string()))?
        .dangerous()
        .with_custom_certificate_verifier(verifier);

    let mut config = match policy.client_identity.as_deref() {
        Some(pem) => {
            let (certs, key) = parse_client_identity(pem)?;
            builder
                .with_client_auth_cert(certs, key)
                .map_err(|err| BackendTlsError::RustlsConfig(err.to_string()))?
        }
        None => builder.with_no_client_auth(),
    };

    config.enable_sni = true;
    config.alpn_protocols = if http2 {
        vec![b"h2".to_vec()]
    } else {
        vec![b"h2".to_vec(), b"http/1.1".to_vec()]
    };
    Ok(config)
}

fn build_root_store(policy: &BackendTlsPolicyConfig) -> Result<RootCertStore, BackendTlsError> {
    let mut roots = RootCertStore::empty();
    for (index, pem) in policy.ca_certificates.iter().enumerate() {
        validate_pem_framing(pem).map_err(|reason| {
            BackendTlsError::InvalidCaPem(format!("bundle #{index}: {reason}"))
        })?;
        let mut count = 0usize;
        for cert in CertificateDer::pem_slice_iter(pem) {
            let cert = cert
                .map_err(|err| BackendTlsError::InvalidCaPem(format!("bundle #{index}: {err}")))?;
            roots
                .add(cert)
                .map_err(|err| BackendTlsError::InvalidCaPem(format!("bundle #{index}: {err}")))?;
            count += 1;
        }
        if count == 0 {
            return Err(BackendTlsError::InvalidCaPem(format!(
                "bundle #{index} contained no CERTIFICATE PEM blocks"
            )));
        }
    }
    if policy.use_well_known_roots {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }
    if roots.is_empty() {
        return Err(BackendTlsError::EmptyRootStore);
    }
    Ok(roots)
}

/// Reject malformed PEM framing (nested or unclosed `-----BEGIN ...-----`
/// blocks) that `rustls-pki-types` would otherwise silently recover from by
/// replacing the open section.
pub(crate) fn validate_pem_framing(pem: &[u8]) -> Result<(), &'static str> {
    let text = std::str::from_utf8(pem).map_err(|_| "PEM bundle is not valid UTF-8")?;
    let mut open_label: Option<&str> = None;
    // Split on both CR and LF to match RFC 7468 and `rustls-pki-types` PEM
    // line endings (including bare CR). Reject leading whitespace before PEM
    // boundaries so framing checks never accept blocks the decoder skips.
    for raw_line in text.split(['\r', '\n']) {
        let line = raw_line.trim_end();
        let trimmed = line.trim_start();
        if trimmed.starts_with("-----BEGIN ") && !line.starts_with("-----BEGIN ") {
            return Err("indented PEM BEGIN boundary");
        }
        if trimmed.starts_with("-----END ") && !line.starts_with("-----END ") {
            return Err("indented PEM END boundary");
        }
        if let Some(rest) = line.strip_prefix("-----BEGIN ") {
            let Some(label) = rest.strip_suffix("-----") else {
                return Err("malformed PEM BEGIN boundary");
            };
            if label.is_empty() || open_label.is_some() {
                return Err("unclosed or nested PEM BEGIN block");
            }
            open_label = Some(label);
        } else if let Some(rest) = line.strip_prefix("-----END ") {
            let Some(label) = rest.strip_suffix("-----") else {
                return Err("malformed PEM END boundary");
            };
            if open_label != Some(label) {
                return Err("mismatched or unexpected PEM END block");
            }
            open_label = None;
        }
    }
    if open_label.is_some() {
        return Err("unclosed PEM block");
    }
    Ok(())
}

/// Walk the top-level DER Certificate and TBSCertificate shape, returning the
/// raw DER contents of the `[3] EXPLICIT` extensions SEQUENCE when present.
///
/// Shared by intermediate client-chain validation (which checks TBSCertificate
/// shape without webpki's end-entity extension restrictions) and URI SAN
/// extraction so both enforce identical version/tag ordering rules:
/// - outer Certificate SEQUENCE containing TBS SEQUENCE, signatureAlgorithm
///   SEQUENCE, and non-empty signatureValue BIT STRING with no trailing bytes;
/// - optional `[0] EXPLICIT` INTEGER version (v1 = 0, v2 = 1, v3 = 2);
/// - required serialNumber, signature, issuer, validity, subject, SPKI tags;
/// - strictly ordered, non-duplicate optional `[1]`/`[2]` (v2/v3 only) and
///   `[3]` extensions SEQUENCE (v3 only).
pub(crate) fn tbs_extensions(cert_der: &[u8]) -> Result<Option<&[u8]>, ()> {
    let (cert_body, trailing) = expect_der_tag(cert_der, 0x30)?;
    if !trailing.is_empty() {
        return Err(());
    }
    let (tbs, rest) = expect_der_tag(cert_body, 0x30)?;
    let (_sig_alg, rest) = expect_der_tag(rest, 0x30)?;
    let (sig_bits, rest) = expect_der_tag(rest, 0x03)?;
    if !rest.is_empty() || sig_bits.is_empty() {
        return Err(());
    }

    // Optional `[0] EXPLICIT Version` (INTEGER: 0 = v1, 1 = v2, 2 = v3).
    let (first_tag, first_body, after_first) = parse_der_tlv(tbs)?;
    let (version, mut cursor) = if first_tag == 0xA0 {
        let (ver_bytes, ver_tail) = expect_der_tag(first_body, 0x02)?;
        if !ver_tail.is_empty() || ver_bytes.len() != 1 || ver_bytes[0] > 2 {
            return Err(());
        }
        (ver_bytes[0], after_first)
    } else {
        (0u8, tbs)
    };

    // serialNumber (INTEGER), signature (SEQUENCE), issuer (SEQUENCE),
    // validity (SEQUENCE), subject (SEQUENCE), subjectPublicKeyInfo (SEQUENCE).
    for expected_tag in [0x02u8, 0x30, 0x30, 0x30, 0x30, 0x30] {
        let (_, rest) = expect_der_tag(cursor, expected_tag)?;
        cursor = rest;
    }

    // Optional issuerUniqueID [1] (v2+), subjectUniqueID [2] (v2+), extensions [3] (v3).
    // Tags must appear in strictly increasing order without duplicates.
    let mut last_opt_rank = 0u8;
    let mut extensions_der = None;
    while !cursor.is_empty() {
        let (tag, body, rest) = parse_der_tlv(cursor)?;
        cursor = rest;
        let rank = match tag {
            0x81 if version >= 1 => 1,
            0x82 if version >= 1 => 2,
            0xA3 if version >= 2 => 3,
            _ => return Err(()),
        };
        if rank <= last_opt_rank {
            return Err(());
        }
        last_opt_rank = rank;
        if tag == 0xA3 {
            let (exts, exts_tail) = expect_der_tag(body, 0x30)?;
            if !exts_tail.is_empty() {
                return Err(());
            }
            extensions_der = Some(exts);
        }
    }
    Ok(extensions_der)
}

pub(crate) fn parse_client_identity(
    pem: &[u8],
) -> Result<(Vec<CertificateDer<'static>>, PrivateKeyDer<'static>), BackendTlsError> {
    // Never include raw PEM parser error text in returned diagnostics because
    // `rustls_pki_types::pem::Error::IllegalSectionStart` embeds the offending
    // line bytes, which could expose private-key material.
    validate_pem_framing(pem).map_err(|_| {
        BackendTlsError::InvalidClientIdentity(
            "malformed PEM in client identity bundle".to_string(),
        )
    })?;
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| {
            BackendTlsError::InvalidClientIdentity(
                "malformed PEM in client identity bundle".to_string(),
            )
        })?;
    if certs.is_empty() {
        return Err(BackendTlsError::InvalidClientIdentity(
            "no CERTIFICATE PEM block found".to_string(),
        ));
    }
    // Validate the leaf strictly with webpki, and perform a TBSCertificate DER
    // shape check on any intermediate certificates without webpki's end-entity
    // extension restrictions (intermediates may carry critical CA-only
    // extensions such as policyConstraints or inhibitAnyPolicy).
    ParsedCertificate::try_from(&certs[0]).map_err(|err| {
        BackendTlsError::InvalidClientIdentity(format!(
            "leaf certificate is not valid X.509 DER: {err}"
        ))
    })?;
    for (idx, cert) in certs.iter().enumerate().skip(1) {
        if tbs_extensions(cert.as_ref()).is_err() {
            return Err(BackendTlsError::InvalidClientIdentity(format!(
                "certificate #{idx} is not a DER-encoded X.509 certificate"
            )));
        }
    }

    let mut keys = PrivateKeyDer::pem_slice_iter(pem);
    let key = match keys.next() {
        Some(Ok(key)) => key,
        Some(Err(_)) => {
            return Err(BackendTlsError::InvalidClientIdentity(
                "malformed private key PEM block".to_string(),
            ))
        }
        None => {
            return Err(BackendTlsError::InvalidClientIdentity(
                "no private key PEM block found".to_string(),
            ))
        }
    };
    if let Some(extra) = keys.next() {
        return Err(BackendTlsError::InvalidClientIdentity(match extra {
            Ok(_) => "multiple private key PEM blocks found; expected exactly one".to_string(),
            Err(_) => "malformed trailing private key PEM block".to_string(),
        }));
    }
    Ok((certs, key))
}

fn parse_dns_name(host: &str) -> Result<DnsName<'static>, &str> {
    DnsName::try_from(host.to_owned()).map_err(|_| host)
}

/// Validate `sni_hostname` as both a valid rustls DNS name and a valid URL
/// domain host (rejecting invalid punycode labels such as `xn--a.internal` and
/// numeric/hex IPv4 forms such as `0x7f000001` or `127.0.0.0x1` that WHATWG
/// URL parsing converts into an IP literal, which would bypass
/// `resolve_to_addrs` pinning and omit wire SNI).
fn parse_sni_hostname(host: &str) -> Result<DnsName<'static>, &str> {
    let dns = parse_dns_name(host)?;
    let url = reqwest::Url::parse(&format!("https://{host}:443")).map_err(|_| host)?;
    let Some(parsed_host) = url.host_str() else {
        return Err(host);
    };
    if parsed_host.starts_with('[') || parsed_host.parse::<std::net::IpAddr>().is_ok() {
        return Err(host);
    }
    Ok(dns)
}

fn compile_sans(sans: &[BackendSan]) -> Result<Vec<CompiledSan>, BackendTlsError> {
    let mut compiled = Vec::with_capacity(sans.len());
    for san in sans {
        match san {
            BackendSan::Hostname(host) => {
                let dns = parse_dns_name(host)
                    .map_err(|h| BackendTlsError::InvalidSan(format!("hostname {h:?}")))?;
                compiled.push(CompiledSan::Hostname(dns));
            }
            BackendSan::Uri(uri) => {
                if !is_valid_uri_san(uri) {
                    return Err(BackendTlsError::InvalidSan(format!("uri {uri:?}")));
                }
                compiled.push(CompiledSan::Uri(uri.clone()));
            }
        }
    }
    Ok(compiled)
}

/// Validate RFC 3986 URI syntax for a `BackendSan::Uri` entry while keeping
/// the caller's exact byte sequence for verbatim matching.
///
/// Unlike WHATWG `url::Url::parse`, RFC 3986 allows any number of digits in an
/// authority port (e.g. `backend-id://backend.example:65536/worker`), so we
/// check RFC 3986 grammar directly.
fn is_valid_uri_san(uri: &str) -> bool {
    if uri.is_empty() || uri.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
        return false;
    }
    let Some((scheme, rest)) = uri.split_once(':') else {
        return false;
    };
    let mut scheme_bytes = scheme.bytes();
    let Some(first) = scheme_bytes.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic()
        || !scheme_bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        return false;
    }
    if rest.is_empty() {
        return false;
    }

    // Validate all characters and percent-encoding in the scheme-specific part.
    let bytes = rest.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            if i + 2 >= bytes.len()
                || !bytes[i + 1].is_ascii_hexdigit()
                || !bytes[i + 2].is_ascii_hexdigit()
            {
                return false;
            }
            i += 3;
            continue;
        }
        let allowed = b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'-' | b'.'
                    | b'_'
                    | b'~'
                    | b':'
                    | b'/'
                    | b'?'
                    | b'#'
                    | b'['
                    | b']'
                    | b'@'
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
            );
        if !allowed {
            return false;
        }
        i += 1;
    }

    if let Some(after_slashes) = rest.strip_prefix("//") {
        let authority = after_slashes.split(['/', '?', '#']).next().unwrap_or("");
        if authority.is_empty() {
            return false;
        }
        let hostport = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
        if let Some(rest_bracket) = hostport.strip_prefix('[') {
            let Some((ip_lit, after_bracket)) = rest_bracket.split_once(']') else {
                return false;
            };
            if ip_lit.is_empty() {
                return false;
            }
            if let Some(port) = after_bracket.strip_prefix(':') {
                if !port.bytes().all(|b| b.is_ascii_digit()) {
                    return false;
                }
            } else if !after_bracket.is_empty() {
                return false;
            }
        } else if let Some((host, port)) = hostport.rsplit_once(':') {
            if host.is_empty() || host.contains(':') || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
    }
    true
}

struct BackendServerCertVerifier {
    inner: Arc<WebPkiServerVerifier>,
    roots: Arc<RootCertStore>,
    supported_algs: WebPkiSupportedAlgorithms,
    sni_hostname: Option<DnsName<'static>>,
    subject_alt_names: Vec<CompiledSan>,
}

impl fmt::Debug for BackendServerCertVerifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackendServerCertVerifier")
            .field("sni_hostname", &self.sni_hostname)
            .field("subject_alt_names", &self.subject_alt_names)
            .finish_non_exhaustive()
    }
}

impl ServerCertVerifier for BackendServerCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let cert = ParsedCertificate::try_from(end_entity)?;
        verify_server_cert_signed_by_trust_anchor(
            &cert,
            &self.roots,
            intermediates,
            now,
            self.supported_algs.all,
        )?;

        if !self.subject_alt_names.is_empty() {
            // Pre-extract URI SANs whenever any URI entry is configured so a
            // malformed SAN extension always fails closed identically,
            // regardless of the order of entries in `subject_alt_names`.
            let extracted_uris =
                if self
                    .subject_alt_names
                    .iter()
                    .any(|san| matches!(san, CompiledSan::Uri(_)))
                {
                    Some(extract_uri_sans(end_entity.as_ref()).map_err(|()| {
                        RustlsError::InvalidCertificate(CertificateError::BadEncoding)
                    })?)
                } else {
                    None
                };

            for san in &self.subject_alt_names {
                match san {
                    CompiledSan::Hostname(dns) => {
                        if verify_server_name(&cert, &ServerName::DnsName(dns.clone())).is_ok() {
                            return Ok(ServerCertVerified::assertion());
                        }
                    }
                    CompiledSan::Uri(expected_uri) => {
                        if extracted_uris.as_deref().is_some_and(|uris| {
                            uris.iter().any(|candidate| *candidate == expected_uri)
                        }) {
                            return Ok(ServerCertVerified::assertion());
                        }
                    }
                }
            }
            return Err(RustlsError::InvalidCertificate(
                CertificateError::NotValidForName,
            ));
        }

        if let Some(sni) = &self.sni_hostname {
            verify_server_name(&cert, &ServerName::DnsName(sni.clone()))?;
        } else {
            verify_server_name(&cert, server_name)?;
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        self.inner.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        self.inner.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.inner.supported_verify_schemes()
    }

    fn root_hint_subjects(&self) -> Option<&[DistinguishedName]> {
        self.inner.root_hint_subjects()
    }
}

/// Extract RFC 5280 `uniformResourceIdentifier` (`[6] IMPLICIT IA5String`)
/// entries from the `SubjectAlternativeName` extension (OID `2.5.29.17`) of a
/// DER-encoded X.509 certificate.
fn extract_uri_sans(cert_der: &[u8]) -> Result<Vec<&str>, ()> {
    let Some(mut exts) = tbs_extensions(cert_der)? else {
        return Ok(Vec::new());
    };

    let mut uris = Vec::new();
    let mut saw_san_ext = false;
    while !exts.is_empty() {
        let (ext_body, rest) = expect_der_tag(exts, 0x30)?;
        exts = rest;

        let (oid, mut ext_rest) = expect_der_tag(ext_body, 0x06)?;
        if ext_rest.first() == Some(&0x01) {
            let (_, after_critical) = expect_der_tag(ext_rest, 0x01)?;
            ext_rest = after_critical;
        }
        let (ext_value, ext_tail) = expect_der_tag(ext_rest, 0x04)?;
        if !ext_tail.is_empty() {
            return Err(());
        }
        if oid != SAN_OID_BYTES {
            continue;
        }
        if saw_san_ext {
            // RFC 5280 §4.2 forbids duplicate extensions.
            return Err(());
        }
        saw_san_ext = true;

        let (mut names, names_tail) = expect_der_tag(ext_value, 0x30)?;
        if !names_tail.is_empty() {
            return Err(());
        }
        while !names.is_empty() {
            let (tag, body, rest) = parse_der_tlv(names)?;
            names = rest;
            if tag == 0x86 {
                if !body.is_ascii() || body.contains(&0) {
                    return Err(());
                }
                let uri = std::str::from_utf8(body).map_err(|_| ())?;
                uris.push(uri);
            }
        }
    }
    Ok(uris)
}

fn expect_der_tag(input: &[u8], expected: u8) -> Result<(&[u8], &[u8]), ()> {
    let (tag, body, rest) = parse_der_tlv(input)?;
    if tag != expected {
        return Err(());
    }
    Ok((body, rest))
}

/// Parse one strict DER Tag-Length-Value tuple, returning `(tag, value, rest)`.
fn parse_der_tlv(input: &[u8]) -> Result<(u8, &[u8], &[u8]), ()> {
    let (&tag, rest) = input.split_first().ok_or(())?;
    let (&len_byte, rest) = rest.split_first().ok_or(())?;
    let (len, body_start) = if len_byte < 0x80 {
        (usize::from(len_byte), rest)
    } else {
        let count = usize::from(len_byte & 0x7F);
        if count == 0 || count > 4 || rest.len() < count {
            return Err(());
        }
        let (len_bytes, after_len) = rest.split_at(count);
        if len_bytes[0] == 0 {
            return Err(());
        }
        let mut len = 0usize;
        for &byte in len_bytes {
            len = (len << 8) | usize::from(byte);
        }
        if len < 0x80 {
            return Err(());
        }
        (len, after_len)
    };
    if body_start.len() < len {
        return Err(());
    }
    let (body, tail) = body_start.split_at(len);
    Ok((tag, body, tail))
}

#[cfg(test)]
mod tests {
    use std::{
        net::SocketAddr,
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    use openssl::{
        asn1::Asn1Time,
        bn::BigNum,
        hash::MessageDigest,
        pkey::{PKey, Private},
        rsa::Rsa,
        x509::{
            extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
            X509Builder, X509NameBuilder, X509,
        },
    };
    use rustls::{
        pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
        server::WebPkiClientVerifier,
        RootCertStore, ServerConfig,
    };
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
        sync::mpsc,
    };
    use tokio_rustls::TlsAcceptor;

    use super::*;
    use crate::{
        connection::http_client::{WorkerHttpClientCache, WorkerHttpClientSettings},
        worker::HttpPoolConfig,
    };

    fn find_rustls_error<'a>(
        err: &'a (dyn std::error::Error + 'static),
    ) -> Option<&'a RustlsError> {
        let mut cur: Option<&'a (dyn std::error::Error + 'static)> = Some(err);
        while let Some(e) = cur {
            if let Some(rustls_err) = e.downcast_ref::<RustlsError>() {
                return Some(rustls_err);
            }
            if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
                if let Some(inner) = io_err.get_ref() {
                    if let Some(found) = find_rustls_error(inner) {
                        return Some(found);
                    }
                }
            }
            cur = e.source();
        }
        None
    }

    #[derive(Debug)]
    enum ServerHandshakeEvent {
        Accepted { sni: Option<String> },
        RejectedSni { sni: Option<String> },
        HandshakeFailed(std::io::Error),
    }

    struct TestTlsServer {
        addr: SocketAddr,
        events: mpsc::UnboundedReceiver<ServerHandshakeEvent>,
    }

    impl TestTlsServer {
        async fn next_event(&mut self) -> ServerHandshakeEvent {
            tokio::time::timeout(Duration::from_secs(5), self.events.recv())
                .await
                .expect("timed out waiting for TLS server handshake event")
                .expect("TLS server event channel closed before delivering an event")
        }
    }

    struct TestPki {
        ca_cert: X509,
        ca_key: PKey<Private>,
        ca_pem: Vec<u8>,
    }

    impl TestPki {
        fn new(cn: &str) -> Self {
            let ca_key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
            let mut name = X509NameBuilder::new().unwrap();
            name.append_entry_by_text("CN", cn).unwrap();
            let name = name.build();

            let mut builder = X509Builder::new().unwrap();
            builder.set_version(2).unwrap();
            let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
            builder.set_serial_number(&serial).unwrap();
            builder.set_subject_name(&name).unwrap();
            builder.set_issuer_name(&name).unwrap();
            builder.set_pubkey(&ca_key).unwrap();
            builder
                .set_not_before(&Asn1Time::days_from_now(0).unwrap())
                .unwrap();
            builder
                .set_not_after(&Asn1Time::days_from_now(7).unwrap())
                .unwrap();
            builder
                .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
                .unwrap();
            builder
                .append_extension(
                    KeyUsage::new()
                        .critical()
                        .key_cert_sign()
                        .crl_sign()
                        .build()
                        .unwrap(),
                )
                .unwrap();
            builder.sign(&ca_key, MessageDigest::sha256()).unwrap();
            let ca_cert = builder.build();
            let ca_pem = ca_cert.to_pem().unwrap();
            Self {
                ca_cert,
                ca_key,
                ca_pem,
            }
        }

        fn issue_server_cert(
            &self,
            cn: &str,
            dns_sans: &[&str],
            uri_sans: &[&str],
            ip_sans: &[&str],
        ) -> (Vec<CertificateDer<'static>>, PrivateKeyDer<'static>) {
            let (cert, key) = self.issue_leaf(cn, true, dns_sans, uri_sans, ip_sans);
            let cert_der = CertificateDer::from(cert.to_der().unwrap());
            let key_der =
                PrivateKeyDer::from_pem_slice(&key.private_key_to_pem_pkcs8().unwrap()).unwrap();
            (vec![cert_der], key_der)
        }

        fn issue_client_identity_pem(&self, cn: &str) -> Vec<u8> {
            let (cert, key) = self.issue_leaf(cn, false, &[], &[], &[]);
            let mut pem = cert.to_pem().unwrap();
            pem.extend(key.private_key_to_pem_pkcs8().unwrap());
            pem
        }

        fn issue_leaf(
            &self,
            cn: &str,
            server: bool,
            dns_sans: &[&str],
            uri_sans: &[&str],
            ip_sans: &[&str],
        ) -> (X509, PKey<Private>) {
            let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
            let mut name = X509NameBuilder::new().unwrap();
            name.append_entry_by_text("CN", cn).unwrap();
            let name = name.build();

            let mut builder = X509Builder::new().unwrap();
            builder.set_version(2).unwrap();
            let serial = BigNum::from_u32(2).unwrap().to_asn1_integer().unwrap();
            builder.set_serial_number(&serial).unwrap();
            builder.set_subject_name(&name).unwrap();
            builder
                .set_issuer_name(self.ca_cert.subject_name())
                .unwrap();
            builder.set_pubkey(&key).unwrap();
            builder
                .set_not_before(&Asn1Time::days_from_now(0).unwrap())
                .unwrap();
            builder
                .set_not_after(&Asn1Time::days_from_now(7).unwrap())
                .unwrap();
            builder
                .append_extension(BasicConstraints::new().build().unwrap())
                .unwrap();
            builder
                .append_extension(
                    KeyUsage::new()
                        .critical()
                        .digital_signature()
                        .key_encipherment()
                        .build()
                        .unwrap(),
                )
                .unwrap();
            let mut eku = ExtendedKeyUsage::new();
            if server {
                eku.server_auth();
            } else {
                eku.client_auth();
            }
            builder.append_extension(eku.build().unwrap()).unwrap();

            if !dns_sans.is_empty() || !uri_sans.is_empty() || !ip_sans.is_empty() {
                let mut san = SubjectAlternativeName::new();
                for dns in dns_sans {
                    san.dns(dns);
                }
                for uri in uri_sans {
                    san.uri(uri);
                }
                for ip in ip_sans {
                    san.ip(ip);
                }
                let ext = san
                    .build(&builder.x509v3_context(Some(&self.ca_cert), None))
                    .unwrap();
                builder.append_extension(ext).unwrap();
            }

            builder.sign(&self.ca_key, MessageDigest::sha256()).unwrap();
            (builder.build(), key)
        }
    }

    async fn spawn_tls_http_server(
        bind_addr: &str,
        cert_chain: Vec<CertificateDer<'static>>,
        key: PrivateKeyDer<'static>,
        require_client_ca: Option<&[u8]>,
    ) -> TestTlsServer {
        spawn_tls_http_server_with_options(
            bind_addr,
            cert_chain,
            key,
            require_client_ca,
            None,
            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok".to_vec(),
        )
        .await
    }

    async fn spawn_tls_http_server_with_options(
        bind_addr: &str,
        cert_chain: Vec<CertificateDer<'static>>,
        key: PrivateKeyDer<'static>,
        require_client_ca: Option<&[u8]>,
        required_sni: Option<String>,
        response: Vec<u8>,
    ) -> TestTlsServer {
        install_crypto_provider();
        let provider = Arc::new(ring::default_provider());
        let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_protocol_versions(&[&TLS13, &TLS12])
            .unwrap();
        let mut server_config = match require_client_ca {
            Some(ca_pem) => {
                let mut client_roots = RootCertStore::empty();
                for cert in CertificateDer::pem_slice_iter(ca_pem) {
                    client_roots.add(cert.unwrap()).unwrap();
                }
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(client_roots), provider)
                        .build()
                        .unwrap();
                builder
                    .with_client_cert_verifier(verifier)
                    .with_single_cert(cert_chain, key)
                    .unwrap()
            }
            None => builder
                .with_no_client_auth()
                .with_single_cert(cert_chain, key)
                .unwrap(),
        };
        server_config.alpn_protocols = vec![b"http/1.1".to_vec()];
        let acceptor = TlsAcceptor::from(Arc::new(server_config));
        let listener = TcpListener::bind(bind_addr).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let required_sni = Arc::new(required_sni);
        let response = Arc::new(response);

        #[expect(
            clippy::disallowed_methods,
            reason = "test TLS stub server lives for the duration of the test case"
        )]
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let acceptor = acceptor.clone();
                let events_tx = events_tx.clone();
                let required_sni = Arc::clone(&required_sni);
                let response = Arc::clone(&response);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "per-connection handler in test TLS stub server"
                )]
                tokio::spawn(async move {
                    match acceptor.accept(stream).await {
                        Ok(mut tls_stream) => {
                            let sni = tls_stream.get_ref().1.server_name().map(str::to_owned);
                            if required_sni
                                .as_deref()
                                .is_some_and(|expected| sni.as_deref() != Some(expected))
                            {
                                let _ = events_tx.send(ServerHandshakeEvent::RejectedSni { sni });
                                let _ = tls_stream.shutdown().await;
                                return;
                            }
                            let _ = events_tx.send(ServerHandshakeEvent::Accepted { sni });
                            let mut buf = [0u8; 2048];
                            let _ = tls_stream.read(&mut buf).await;
                            let _ = tls_stream.write_all(&response).await;
                            let _ = tls_stream.shutdown().await;
                        }
                        Err(err) => {
                            let _ = events_tx.send(ServerHandshakeEvent::HandshakeFailed(err));
                        }
                    }
                });
            }
        });
        TestTlsServer {
            addr,
            events: events_rx,
        }
    }

    fn cache() -> WorkerHttpClientCache {
        WorkerHttpClientCache::new(WorkerHttpClientSettings {
            client_identity: None,
            ca_certificates: Vec::new(),
            upstream_http2: false,
            request_timeout_secs: 10,
            pool_idle_timeout_secs: 60,
        })
    }

    #[test]
    fn digest_is_stable_and_rotates_on_every_policy_field() {
        let pki_a = TestPki::new("ca-a");
        let pki_b = TestPki::new("ca-b");

        let base = BackendTlsPolicyConfig {
            ca_certificates: vec![pki_a.ca_pem.clone()],
            use_well_known_roots: false,
            sni_hostname: Some("llm.internal".to_string()),
            subject_alt_names: vec![BackendSan::Hostname("llm.internal".to_string())],
            client_identity: None,
        };
        assert_eq!(base.digest(), base.clone().digest());

        let rotated_ca = BackendTlsPolicyConfig {
            ca_certificates: vec![pki_b.ca_pem.clone()],
            ..base.clone()
        };
        let with_roots = BackendTlsPolicyConfig {
            use_well_known_roots: true,
            ..base.clone()
        };
        let other_sni = BackendTlsPolicyConfig {
            sni_hostname: Some("other.internal".to_string()),
            ..base.clone()
        };
        let uri_san = BackendTlsPolicyConfig {
            subject_alt_names: vec![BackendSan::Uri(
                "spiffe://cluster.local/ns/ml/sa/vllm".to_string(),
            )],
            ..base.clone()
        };
        let with_client = BackendTlsPolicyConfig {
            client_identity: Some(pki_a.issue_client_identity_pem("client-a")),
            ..base.clone()
        };

        let digests = [
            base.digest(),
            rotated_ca.digest(),
            with_roots.digest(),
            other_sni.digest(),
            uri_san.digest(),
            with_client.digest(),
        ];
        for (i, left) in digests.iter().enumerate() {
            for (j, right) in digests.iter().enumerate() {
                if i != j {
                    assert_ne!(left, right, "digest collision between indices {i} and {j}");
                }
            }
        }
    }

    #[test]
    fn cache_reuses_client_for_same_policy_and_rotates_on_cert_change() {
        let pki_a = TestPki::new("ca-a");
        let pki_b = TestPki::new("ca-b");
        let cache = cache();
        let pool = HttpPoolConfig::default();

        let policy_a = BackendTlsPolicyConfig {
            ca_certificates: vec![pki_a.ca_pem.clone()],
            sni_hostname: Some("llm.internal".to_string()),
            ..Default::default()
        };
        let policy_b = BackendTlsPolicyConfig {
            ca_certificates: vec![pki_b.ca_pem.clone()],
            sni_hostname: Some("llm.internal".to_string()),
            ..Default::default()
        };

        let c1 = cache
            .get_or_build_with_tls(&pool, false, &policy_a)
            .unwrap();
        let c2 = cache
            .get_or_build_with_tls(&pool, false, &policy_a)
            .unwrap();
        assert!(Arc::ptr_eq(&c1, &c2));

        let c3 = cache
            .get_or_build_with_tls(&pool, false, &policy_b)
            .unwrap();
        assert!(!Arc::ptr_eq(&c1, &c3));

        // Unscoped `get` stays in its own `tls_digest: None` bucket.
        let unscoped = cache.get(&pool, false).unwrap();
        assert!(!Arc::ptr_eq(&c1, &unscoped));
    }

    #[test]
    fn invalid_policies_fail_closed() {
        assert_eq!(
            build_client_config(&BackendTlsPolicyConfig::default(), false).unwrap_err(),
            BackendTlsError::EmptyRootStore
        );

        let bad_ca = BackendTlsPolicyConfig {
            ca_certificates: vec![b"not a pem".to_vec()],
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&bad_ca, false),
            Err(BackendTlsError::InvalidCaPem(_))
        ));

        let bad_sni = BackendTlsPolicyConfig {
            use_well_known_roots: true,
            sni_hostname: Some("127.0.0.1".to_string()),
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&bad_sni, false),
            Err(BackendTlsError::InvalidSniHostname(_))
        ));

        let bad_san_host = BackendTlsPolicyConfig {
            use_well_known_roots: true,
            subject_alt_names: vec![BackendSan::Hostname("not valid host!".to_string())],
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&bad_san_host, false),
            Err(BackendTlsError::InvalidSan(_))
        ));

        for bad_uri in [
            "missing-scheme",
            ":backend",
            "1bad://host",
            "http://",
            "spiffe://",
            "urn:",
            "spiffe://cluster.local/has space",
        ] {
            let bad_san_uri = BackendTlsPolicyConfig {
                use_well_known_roots: true,
                subject_alt_names: vec![BackendSan::Uri(bad_uri.to_string())],
                ..Default::default()
            };
            assert!(
                matches!(
                    build_client_config(&bad_san_uri, false),
                    Err(BackendTlsError::InvalidSan(_))
                ),
                "expected malformed URI SAN {bad_uri:?} to be rejected"
            );
        }

        // Valid SPIFFE, URN, HTTPS, and RFC 3986 >65535-port URI SANs are
        // accepted with original bytes intact.
        let valid_uris = BackendTlsPolicyConfig {
            use_well_known_roots: true,
            subject_alt_names: vec![
                BackendSan::Uri("spiffe://cluster.local/ns/ml/sa/vllm".to_string()),
                BackendSan::Uri("urn:example:backend:vllm".to_string()),
                BackendSan::Uri("https://backend.internal/v1".to_string()),
                BackendSan::Uri("backend-id://backend.example:65536/worker".to_string()),
            ],
            ..Default::default()
        };
        assert!(build_client_config(&valid_uris, false).is_ok());

        // Invalid punycode and hex/numeric IPv4 notations that rustls accepts
        // as DNS names but WHATWG URL parsing rejects or turns into IP literals
        // must fail at policy construction so `sni_origin` stays a pinned DNS host.
        for bad_sni_host in ["xn--a.internal", "0x7f000001", "127.0.0.0x1"] {
            let bad_sni_policy = BackendTlsPolicyConfig {
                use_well_known_roots: true,
                sni_hostname: Some(bad_sni_host.to_string()),
                ..Default::default()
            };
            assert!(
                matches!(
                    build_client_config(&bad_sni_policy, false),
                    Err(BackendTlsError::InvalidSniHostname(_))
                ),
                "expected {bad_sni_host:?} to be rejected as InvalidSniHostname"
            );
        }

        let pki = TestPki::new("ca");
        // Valid bare-CR PEM line endings (RFC 7468) are accepted.
        let cr_only_ca: Vec<u8> = pki
            .ca_pem
            .iter()
            .map(|&b| if b == b'\n' { b'\r' } else { b })
            .collect();
        let cr_ca_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![cr_only_ca],
            ..Default::default()
        };
        assert!(build_client_config(&cr_ca_policy, false).is_ok());

        // An unclosed BEGIN CERTIFICATE block preceding a valid block (even
        // with bare CR line ending) must be rejected.
        let mut unclosed_ca = b"-----BEGIN CERTIFICATE-----\r".to_vec();
        unclosed_ca.extend_from_slice(&pki.ca_pem);
        let unclosed_ca_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![unclosed_ca],
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&unclosed_ca_policy, false),
            Err(BackendTlsError::InvalidCaPem(_))
        ));

        // Indented PEM boundaries that `rustls-pki-types` would silently skip
        // must be rejected so malformed blocks beside a valid CA never slip by.
        let mut indented_ca = pki.ca_pem.clone();
        indented_ca.extend_from_slice(
            b"\n  -----BEGIN CERTIFICATE-----\n!!!not-base64!!!\n  -----END CERTIFICATE-----\n",
        );
        let indented_ca_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![indented_ca],
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&indented_ca_policy, false),
            Err(BackendTlsError::InvalidCaPem(_))
        ));

        // Malformed PEM missing the newline after the BEGIN boundary must return
        // the fixed sanitized diagnostic (never forwarding PEM parser bytes).
        let secret_key_line = "SUPER_SECRET_INLINE_KEY_BYTES";
        let begin_key = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let end_key = concat!("-----END ", "PRIVATE KEY-----");
        let mut bad_key_pem = pki.ca_pem.clone();
        bad_key_pem
            .extend_from_slice(format!("\n{begin_key}{secret_key_line}\n{end_key}\n").as_bytes());
        let bad_key_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            client_identity: Some(bad_key_pem),
            ..Default::default()
        };
        let err = build_client_config(&bad_key_policy, false).unwrap_err();
        assert_eq!(
            err,
            BackendTlsError::InvalidClientIdentity(
                "malformed PEM in client identity bundle".to_string()
            ),
            "client identity error must carry fixed sanitized text, got: {err}"
        );

        // Matching PEM boundaries with invalid Base64 exercise the PEM decoder
        // path itself and must also return the fixed sanitized diagnostic.
        let bad_b64_identity = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            client_identity: Some(
                b"-----BEGIN CERTIFICATE-----\n!!!not-base64!!!\n-----END CERTIFICATE-----\n"
                    .to_vec(),
            ),
            ..Default::default()
        };
        assert_eq!(
            build_client_config(&bad_b64_identity, false).unwrap_err(),
            BackendTlsError::InvalidClientIdentity(
                "malformed PEM in client identity bundle".to_string()
            )
        );

        // Unclosed BEGIN CERTIFICATE preceding a valid client identity is rejected.
        let mut unclosed_id = b"-----BEGIN CERTIFICATE-----\n".to_vec();
        unclosed_id.extend_from_slice(&pki.issue_client_identity_pem("c-unclosed"));
        let unclosed_id_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            client_identity: Some(unclosed_id),
            ..Default::default()
        };
        assert_eq!(
            build_client_config(&unclosed_id_policy, false).unwrap_err(),
            BackendTlsError::InvalidClientIdentity(
                "malformed PEM in client identity bundle".to_string()
            )
        );

        let cert_only_identity = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            client_identity: Some(pki.ca_pem.clone()),
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&cert_only_identity, false),
            Err(BackendTlsError::InvalidClientIdentity(_))
        ));

        // A valid leaf + valid intermediate carrying an unknown critical
        // extension (e.g. CA-only policyConstraints) is accepted because only
        // the leaf uses webpki's end-entity parser while intermediates are
        // validated for X.509 DER framing.
        let inter_key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut inter_name = X509NameBuilder::new().unwrap();
        inter_name.append_entry_by_text("CN", "inter-ca").unwrap();
        let inter_name = inter_name.build();
        let mut inter_builder = X509Builder::new().unwrap();
        inter_builder.set_version(2).unwrap();
        let inter_serial = BigNum::from_u32(99).unwrap().to_asn1_integer().unwrap();
        inter_builder.set_serial_number(&inter_serial).unwrap();
        inter_builder.set_subject_name(&inter_name).unwrap();
        inter_builder
            .set_issuer_name(pki.ca_cert.subject_name())
            .unwrap();
        inter_builder.set_pubkey(&inter_key).unwrap();
        inter_builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        inter_builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        inter_builder
            .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
            .unwrap();
        // Critical `inhibitAnyPolicy` (OID 2.5.29.54 = INTEGER 0) which
        // webpki's EndEntityCert::try_from rejects as an unknown critical ext.
        let inhibit_any = openssl::x509::X509Extension::new_from_der(
            &openssl::asn1::Asn1Object::from_str("2.5.29.54").unwrap(),
            true,
            &openssl::asn1::Asn1OctetString::new_from_bytes(&[0x02, 0x01, 0x00]).unwrap(),
        )
        .unwrap();
        inter_builder.append_extension(inhibit_any).unwrap();
        inter_builder
            .sign(&pki.ca_key, MessageDigest::sha256())
            .unwrap();
        let inter_pem = inter_builder.build().to_pem().unwrap();

        let mut valid_chain = pki.issue_client_identity_pem("c-chain");
        valid_chain.extend(&inter_pem);
        let valid_chain_identity = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            client_identity: Some(valid_chain),
            ..Default::default()
        };
        assert!(build_client_config(&valid_chain_identity, false).is_ok());

        // A valid leaf followed by a corrupted CERTIFICATE PEM block (including
        // minimal nested-sequence DER `30 02 30 00`) is rejected eagerly at
        // policy construction instead of failing later at handshake.
        for bad_b64 in ["AQIDBA==", "MAIwAA=="] {
            let mut bad_chain = pki.issue_client_identity_pem("c-bad-chain");
            bad_chain.extend_from_slice(
                format!("\n-----BEGIN CERTIFICATE-----\n{bad_b64}\n-----END CERTIFICATE-----\n")
                    .as_bytes(),
            );
            let bad_chain_identity = BackendTlsPolicyConfig {
                ca_certificates: vec![pki.ca_pem.clone()],
                client_identity: Some(bad_chain),
                ..Default::default()
            };
            assert!(
                matches!(
                    build_client_config(&bad_chain_identity, false),
                    Err(BackendTlsError::InvalidClientIdentity(_))
                ),
                "expected malformed intermediate ({bad_b64}) to fail eagerly"
            );
        }

        let mut two_keys = pki.issue_client_identity_pem("c1");
        two_keys.extend(pki.issue_client_identity_pem("c2"));
        let dup_key_identity = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem],
            client_identity: Some(two_keys),
            ..Default::default()
        };
        assert!(matches!(
            build_client_config(&dup_key_identity, false),
            Err(BackendTlsError::InvalidClientIdentity(_))
        ));
    }

    #[test]
    fn rustls_config_error_prefix_is_not_duplicated() {
        let inner = BackendTlsError::RustlsConfig("bad cert chain".to_string()).to_string();
        assert!(!inner
            .to_ascii_lowercase()
            .contains("failed to build backend tls config"));

        let cache = cache();
        let err = cache
            .get_or_build_with_tls(
                &HttpPoolConfig::default(),
                false,
                &BackendTlsPolicyConfig::default(),
            )
            .unwrap_err();
        assert_eq!(
            err.to_ascii_lowercase()
                .matches("failed to build backend tls config")
                .count(),
            1,
            "unexpected error string: {err}"
        );
    }

    #[test]
    fn alpn_reflects_http2_prior_knowledge_flag() {
        let pki = TestPki::new("ca");
        let policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem],
            ..Default::default()
        };
        let h2_only = build_client_config(&policy, true).unwrap();
        assert_eq!(h2_only.alpn_protocols, vec![b"h2".to_vec()]);
        let negotiated = build_client_config(&policy, false).unwrap();
        assert_eq!(
            negotiated.alpn_protocols,
            vec![b"h2".to_vec(), b"http/1.1".to_vec()]
        );
    }

    #[tokio::test]
    async fn ipv4_and_ipv6_backends_authenticate_via_sni_and_reject_mismatch() {
        let pki = TestPki::new("backend-ca");
        let (chain, key) = pki.issue_server_cert("llm.internal", &["llm.internal"], &[], &[]);

        let server_v4 =
            spawn_tls_http_server("127.0.0.1:0", chain.clone(), key.clone_key(), None).await;
        let cache = cache();
        let pool = HttpPoolConfig::default();

        // Matching sni_hostname succeeds when dialing 127.0.0.1 directly.
        let matching = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            sni_hostname: Some("llm.internal".to_string()),
            ..Default::default()
        };
        let client = cache
            .get_or_build_with_tls(&pool, false, &matching)
            .unwrap();
        let resp = client
            .get(format!("https://{}/", server_v4.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.text().await.unwrap(), "ok");

        // Mismatched sni_hostname is rejected fail-closed with NotValidForName.
        let mismatched = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            sni_hostname: Some("wrong.internal".to_string()),
            ..Default::default()
        };
        let bad_client = cache
            .get_or_build_with_tls(&pool, false, &mismatched)
            .unwrap();
        let err = bad_client
            .get(format!("https://{}/", server_v4.addr))
            .send()
            .await
            .unwrap_err();
        let rustls_err = find_rustls_error(&err);
        assert!(
            matches!(
                rustls_err,
                Some(RustlsError::InvalidCertificate(
                    CertificateError::NotValidForName
                        | CertificateError::NotValidForNameContext { .. }
                ))
            ),
            "expected NotValidForName, got {rustls_err:?} (full err: {err:?})"
        );

        // IPv6 loopback (`[::1]`) works identically when IPv6 loopback is available.
        if let Ok(listener) = TcpListener::bind("[::1]:0").await {
            drop(listener);
            let server_v6 = spawn_tls_http_server("[::1]:0", chain, key, None).await;
            let resp = client
                .get(format!("https://{}/", server_v6.addr))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200);
        }
    }

    #[tokio::test]
    async fn subject_alt_names_support_hostname_wildcard_and_uri_and_reject_mismatch() {
        let pki = TestPki::new("san-ca");
        let spiffe = "spiffe://cluster.local/ns/ml/sa/vllm";
        let (chain, key) =
            pki.issue_server_cert("worker", &["*.inference.internal"], &[spiffe], &[]);
        let server = spawn_tls_http_server("127.0.0.1:0", chain, key, None).await;
        let cache = cache();
        let pool = HttpPoolConfig::default();

        // Hostname SAN matching certificate wildcard succeeds.
        let host_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            subject_alt_names: vec![BackendSan::Hostname(
                "llama3.inference.internal".to_string(),
            )],
            ..Default::default()
        };
        let resp = cache
            .get_or_build_with_tls(&pool, false, &host_policy)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);

        // URI SAN exact match succeeds.
        let uri_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            subject_alt_names: vec![BackendSan::Uri(spiffe.to_string())],
            ..Default::default()
        };
        let resp = cache
            .get_or_build_with_tls(&pool, false, &uri_policy)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);

        // Mismatched URI + mismatched Hostname SAN fails closed with NotValidForName
        // even if sni_hostname matched.
        let bad_san_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem.clone()],
            sni_hostname: Some("llama3.inference.internal".to_string()),
            subject_alt_names: vec![
                BackendSan::Hostname("other.example.com".to_string()),
                BackendSan::Uri("spiffe://cluster.local/ns/other/sa/vllm".to_string()),
            ],
            ..Default::default()
        };
        let err = cache
            .get_or_build_with_tls(&pool, false, &bad_san_policy)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .unwrap_err();
        let rustls_err = find_rustls_error(&err);
        assert!(
            matches!(
                rustls_err,
                Some(RustlsError::InvalidCertificate(
                    CertificateError::NotValidForName
                        | CertificateError::NotValidForNameContext { .. }
                ))
            ),
            "expected NotValidForName, got {rustls_err:?} (full err: {err:?})"
        );

        // A certificate carrying ONLY a URI SAN (no DNS/IP SAN) authenticates via URI SAN.
        let (uri_only_chain, uri_only_key) = pki.issue_server_cert("uri-only", &[], &[spiffe], &[]);
        let uri_only_server =
            spawn_tls_http_server("127.0.0.1:0", uri_only_chain, uri_only_key, None).await;
        let uri_only_policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem],
            subject_alt_names: vec![BackendSan::Uri(spiffe.to_string())],
            ..Default::default()
        };
        let resp = cache
            .get_or_build_with_tls(&pool, false, &uri_only_policy)
            .unwrap()
            .get(format!("https://{}/", uri_only_server.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }

    #[tokio::test]
    async fn mtls_accepts_valid_client_cert_and_rejects_missing_or_untrusted_client_cert() {
        let server_pki = TestPki::new("server-ca");
        let client_pki = TestPki::new("client-ca");
        let untrusted_pki = TestPki::new("other-client-ca");

        let (chain, key) =
            server_pki.issue_server_cert("llm.internal", &["llm.internal"], &[], &[]);
        let mut server =
            spawn_tls_http_server("127.0.0.1:0", chain, key, Some(&client_pki.ca_pem)).await;
        let cache = cache();
        let pool = HttpPoolConfig::default();

        // Valid mTLS client identity succeeds.
        let mtls_ok = BackendTlsPolicyConfig {
            ca_certificates: vec![server_pki.ca_pem.clone()],
            sni_hostname: Some("llm.internal".to_string()),
            client_identity: Some(client_pki.issue_client_identity_pem("gateway")),
            ..Default::default()
        };
        let resp = cache
            .get_or_build_with_tls(&pool, false, &mtls_ok)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert!(matches!(
            server.next_event().await,
            ServerHandshakeEvent::Accepted { .. }
        ));

        // Missing client identity is rejected by the mTLS server.
        let no_client_cert = BackendTlsPolicyConfig {
            ca_certificates: vec![server_pki.ca_pem.clone()],
            sni_hostname: Some("llm.internal".to_string()),
            client_identity: None,
            ..Default::default()
        };
        assert!(cache
            .get_or_build_with_tls(&pool, false, &no_client_cert)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .is_err());
        match server.next_event().await {
            ServerHandshakeEvent::HandshakeFailed(io_err) => {
                let rustls_err = find_rustls_error(&io_err);
                assert!(
                    matches!(rustls_err, Some(RustlsError::NoCertificatesPresented)),
                    "expected server NoCertificatesPresented, got {rustls_err:?} ({io_err})"
                );
            }
            other => panic!("expected HandshakeFailed for missing client cert, got {other:?}"),
        }

        // Client identity signed by an untrusted CA is also rejected.
        let untrusted_client = BackendTlsPolicyConfig {
            ca_certificates: vec![server_pki.ca_pem],
            sni_hostname: Some("llm.internal".to_string()),
            client_identity: Some(untrusted_pki.issue_client_identity_pem("rogue")),
            ..Default::default()
        };
        assert!(cache
            .get_or_build_with_tls(&pool, false, &untrusted_client)
            .unwrap()
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .is_err());
        match server.next_event().await {
            ServerHandshakeEvent::HandshakeFailed(io_err) => {
                let rustls_err = find_rustls_error(&io_err);
                assert!(
                    matches!(
                        rustls_err,
                        Some(RustlsError::InvalidCertificate(
                            CertificateError::UnknownIssuer
                        ))
                    ),
                    "expected server UnknownIssuer, got {rustls_err:?} ({io_err})"
                );
            }
            other => panic!("expected HandshakeFailed for untrusted client cert, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn pinned_addrs_client_presents_wire_sni_to_ip_backend() {
        let pki = TestPki::new("sni-ca");
        let (chain, key) = pki.issue_server_cert("llm.internal", &["llm.internal"], &[], &[]);

        let mut server = spawn_tls_http_server_with_options(
            "127.0.0.1:0",
            chain,
            key,
            None,
            Some("llm.internal".to_string()),
            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok".to_vec(),
        )
        .await;
        let cache = cache();
        let pool = HttpPoolConfig::default();

        let policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem],
            sni_hostname: Some("llm.internal".to_string()),
            ..Default::default()
        };
        assert_eq!(
            policy.sni_origin(server.addr.port()).as_deref(),
            Some(format!("https://llm.internal:{}", server.addr.port()).as_str())
        );
        assert_eq!(BackendTlsPolicyConfig::default().sni_origin(8443), None);

        // Empty pinned address list is rejected fail-closed.
        assert!(cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[])
            .is_err());

        // Pinning without an SNI hostname is rejected fail-closed: there is
        // no name for the addresses to resolve.
        let no_sni = BackendTlsPolicyConfig {
            sni_hostname: None,
            ..policy.clone()
        };
        let err = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &no_sni, &[server.addr])
            .unwrap_err();
        assert!(err.contains("requires sni_hostname"), "{err}");

        // Port 0 and mixed-port address slices are rejected fail-closed so the
        // request URL port always matches the single pinned port.
        let zero_port: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let err = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[zero_port])
            .unwrap_err();
        assert!(err.contains("non-zero"), "{err}");

        let mixed_a: SocketAddr = "127.0.0.1:8443".parse().unwrap();
        let mixed_b: SocketAddr = "127.0.0.2:9443".parse().unwrap();
        let err = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[mixed_a, mixed_b])
            .unwrap_err();
        assert!(err.contains("share one port"), "{err}");

        // Pinned address entries are cached per address slice.
        let pinned = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[server.addr])
            .unwrap();
        let pinned_again = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[server.addr])
            .unwrap();
        assert!(Arc::ptr_eq(&pinned, &pinned_again));

        let other_addr: SocketAddr = "127.0.0.2:8443".parse().unwrap();
        let pinned_other = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[other_addr])
            .unwrap();
        assert!(!Arc::ptr_eq(&pinned, &pinned_other));

        // Requesting the SNI origin dials 127.0.0.1:<port> directly and sends
        // `llm.internal` as the wire TLS SNI.
        let origin = policy.sni_origin(server.addr.port()).unwrap();
        let resp = pinned.get(format!("{origin}/")).send().await.unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.text().await.unwrap(), "ok");
        match server.next_event().await {
            ServerHandshakeEvent::Accepted { sni } => {
                assert_eq!(sni.as_deref(), Some("llm.internal"));
            }
            other => panic!("expected server to accept SNI llm.internal, got {other:?}"),
        }

        // Control: dialing the bare IP via unpinned get_or_build_with_tls sends
        // no wire SNI, so the SNI-enforcing server rejects the connection.
        let unpinned = cache.get_or_build_with_tls(&pool, false, &policy).unwrap();
        assert!(unpinned
            .get(format!("https://{}/", server.addr))
            .send()
            .await
            .is_err());
        match server.next_event().await {
            ServerHandshakeEvent::RejectedSni { sni } => {
                assert_eq!(sni, None);
            }
            other => panic!("expected server to reject missing SNI, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn policy_client_rejects_direct_http_and_does_not_follow_downgrade_redirects() {
        // Plaintext HTTP listener counting any request that reaches it.
        let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http_addr = http_listener.local_addr().unwrap();
        let http_hits = Arc::new(AtomicUsize::new(0));
        let http_hits_bg = Arc::clone(&http_hits);
        #[expect(
            clippy::disallowed_methods,
            reason = "test plaintext HTTP listener lives for the duration of the test case"
        )]
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = http_listener.accept().await {
                http_hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf).await;
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-length: 5\r\nconnection: close\r\n\r\nplain",
                    )
                    .await;
                let _ = stream.shutdown().await;
            }
        });

        let pki = TestPki::new("redirect-ca");
        let (chain, key) = pki.issue_server_cert("llm.internal", &["llm.internal"], &[], &[]);
        let redirect_location = format!("http://{http_addr}/downgraded");
        let redirect_response = format!(
            "HTTP/1.1 307 Temporary Redirect\r\nlocation: {redirect_location}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        )
        .into_bytes();
        let https_server = spawn_tls_http_server_with_options(
            "127.0.0.1:0",
            chain,
            key,
            None,
            None,
            redirect_response,
        )
        .await;

        let policy = BackendTlsPolicyConfig {
            ca_certificates: vec![pki.ca_pem],
            sni_hostname: Some("llm.internal".to_string()),
            ..Default::default()
        };
        let cache = cache();
        let pool = HttpPoolConfig::default();

        // (a) Direct http:// requests through both policy client variants fail
        // without touching the plaintext listener.
        let unpinned = cache.get_or_build_with_tls(&pool, false, &policy).unwrap();
        let pinned = cache
            .get_or_build_with_tls_for_addrs(&pool, false, &policy, &[https_server.addr])
            .unwrap();
        for client in [&unpinned, &pinned] {
            let err = client
                .get(format!("http://{http_addr}/"))
                .send()
                .await
                .unwrap_err();
            assert!(
                err.is_builder(),
                "expected https_only scheme rejection (builder error), got {err:?}"
            );
        }
        assert_eq!(http_hits.load(Ordering::SeqCst), 0);

        // (b) HTTPS -> HTTP 307 redirect is returned verbatim and never followed.
        let resp = unpinned
            .get(format!("https://{}/", https_server.addr))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 307);
        assert_eq!(
            resp.headers().get("location").and_then(|v| v.to_str().ok()),
            Some(redirect_location.as_str())
        );
        assert_eq!(http_hits.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn san_allowlist_order_does_not_change_malformed_uri_san_outcome() {
        let pki = TestPki::new("order-ca");
        // Issue a chain-valid leaf with a matching DNS SAN and a non-ASCII URI
        // SAN (which violates IA5String and makes `extract_uri_sans` fail).
        let (chain, _key) = pki.issue_server_cert(
            "llm.internal",
            &["llm.internal"],
            &["spiffe://cluster.local/\u{00e9}"],
            &[],
        );
        let leaf = &chain[0];
        let now = UnixTime::now();
        let server_name = ServerName::try_from("llm.internal").unwrap();

        let orders = [
            vec![
                BackendSan::Hostname("llm.internal".to_string()),
                BackendSan::Uri("spiffe://cluster.local/ns/ml/sa/vllm".to_string()),
            ],
            vec![
                BackendSan::Uri("spiffe://cluster.local/ns/ml/sa/vllm".to_string()),
                BackendSan::Hostname("llm.internal".to_string()),
            ],
        ];

        for sans in orders {
            let policy = BackendTlsPolicyConfig {
                ca_certificates: vec![pki.ca_pem.clone()],
                subject_alt_names: sans,
                ..Default::default()
            };
            let roots = Arc::new(build_root_store(&policy).unwrap());
            let provider = Arc::new(ring::default_provider());
            let inner = WebPkiServerVerifier::builder_with_provider(
                Arc::clone(&roots),
                Arc::clone(&provider),
            )
            .build()
            .unwrap();
            let verifier = BackendServerCertVerifier {
                inner,
                roots,
                supported_algs: provider.signature_verification_algorithms,
                sni_hostname: None,
                subject_alt_names: compile_sans(&policy.subject_alt_names).unwrap(),
            };
            let err = verifier
                .verify_server_cert(leaf, &[], &server_name, &[], now)
                .unwrap_err();
            assert_eq!(
                err,
                RustlsError::InvalidCertificate(CertificateError::BadEncoding),
                "malformed URI SAN must fail closed with BadEncoding regardless of allowlist order"
            );
        }
    }

    #[test]
    fn debug_redacts_client_identity_private_key() {
        let secret_marker = "SUPER_SECRET_PRIVATE_KEY_MATERIAL";
        let policy = BackendTlsPolicyConfig {
            use_well_known_roots: true,
            sni_hostname: Some("llm.internal".to_string()),
            client_identity: Some(secret_marker.as_bytes().to_vec()),
            ..Default::default()
        };
        let rendered = format!("{policy:?}");
        assert!(!rendered.contains(secret_marker));
        assert!(rendered.contains("redacted"));
    }

    #[test]
    fn tbs_extensions_enforces_version_gating_and_optional_field_order() {
        fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
            assert!(body.len() < 128);
            let mut out = Vec::with_capacity(2 + body.len());
            out.push(tag);
            out.push(body.len() as u8);
            out.extend_from_slice(body);
            out
        }

        fn build_cert(version: Option<u8>, optional_fields: &[&[u8]]) -> Vec<u8> {
            let mut tbs = Vec::new();
            if let Some(v) = version {
                tbs.extend_from_slice(&der_tlv(0xA0, &der_tlv(0x02, &[v])));
            }
            tbs.extend_from_slice(&der_tlv(0x02, &[1]));
            for _ in 0..5 {
                tbs.extend_from_slice(&der_tlv(0x30, &[]));
            }
            for field in optional_fields {
                tbs.extend_from_slice(field);
            }
            let mut cert_body = der_tlv(0x30, &tbs);
            cert_body.extend_from_slice(&der_tlv(0x30, &[]));
            cert_body.extend_from_slice(&der_tlv(0x03, &[0]));
            der_tlv(0x30, &cert_body)
        }

        let issuer_uid = der_tlv(0x81, &[0, 1]);
        let subject_uid = der_tlv(0x82, &[0, 2]);
        let exts = der_tlv(0xA3, &der_tlv(0x30, &[]));

        assert_eq!(tbs_extensions(&build_cert(None, &[])), Ok(None));
        assert_eq!(
            tbs_extensions(&build_cert(Some(1), &[&issuer_uid, &subject_uid])),
            Ok(None)
        );
        assert_eq!(
            tbs_extensions(&build_cert(Some(2), &[&issuer_uid, &subject_uid, &exts])),
            Ok(Some(&[][..]))
        );

        assert!(tbs_extensions(&build_cert(Some(3), &[])).is_err());
        assert!(tbs_extensions(&build_cert(None, &[&issuer_uid])).is_err());
        assert!(tbs_extensions(&build_cert(Some(0), &[&subject_uid])).is_err());
        assert!(tbs_extensions(&build_cert(Some(1), &[&exts])).is_err());
        assert!(tbs_extensions(&build_cert(Some(2), &[&subject_uid, &issuer_uid])).is_err());
        assert!(tbs_extensions(&build_cert(Some(2), &[&exts, &subject_uid])).is_err());
        assert!(tbs_extensions(&build_cert(Some(2), &[&issuer_uid, &issuer_uid])).is_err());
    }

    #[test]
    fn pool_backend_tls_registry_get_replace_and_redacted_debug() {
        let registry = PoolBackendTlsRegistry::new();
        let pool_a = InferencePoolKey::new("ml", "pool-a").unwrap();
        let pool_b = InferencePoolKey::new("ml", "pool-b").unwrap();

        assert!(registry.get(&pool_a).is_none());
        assert!(format!("{registry:?}").contains("pool_count: 0"));

        let policy_a = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-a".to_vec()],
            sni_hostname: Some("pool-a.internal".to_string()),
            client_identity: Some(b"SECRET-KEY-MATERIAL".to_vec()),
            ..BackendTlsPolicyConfig::default()
        });
        let policy_b = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-b".to_vec()],
            sni_hostname: Some("pool-b.internal".to_string()),
            ..BackendTlsPolicyConfig::default()
        });

        registry.replace(HashMap::from([
            (pool_a.clone(), Arc::clone(&policy_a)),
            (pool_b.clone(), Arc::clone(&policy_b)),
        ]));
        assert!(Arc::ptr_eq(&registry.get(&pool_a).unwrap(), &policy_a));
        assert!(Arc::ptr_eq(&registry.get(&pool_b).unwrap(), &policy_b));
        let dbg = format!("{registry:?}");
        assert!(dbg.contains("pool_count: 2"), "{dbg}");
        assert!(!dbg.contains("SECRET-KEY-MATERIAL"), "{dbg}");

        // Atomic replace rotates pool_a and drops pool_b.
        let policy_a_v2 = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-a-v2".to_vec()],
            sni_hostname: Some("pool-a.internal".to_string()),
            ..BackendTlsPolicyConfig::default()
        });
        registry.replace(HashMap::from([(pool_a.clone(), Arc::clone(&policy_a_v2))]));
        assert!(Arc::ptr_eq(&registry.get(&pool_a).unwrap(), &policy_a_v2));
        assert!(registry.get(&pool_b).is_none());
    }

    #[test]
    fn pool_tls_policy_guard_invalidates_lazy_http_client_on_rotation_and_removal() {
        use crate::connection::{
            client_factory::worker_client_builder,
            http_client::{LazyHttpClient, STALE_POOL_TLS_POLICY},
        };

        let registry = Arc::new(PoolBackendTlsRegistry::new());
        let pool_a = InferencePoolKey::new("ml", "pool-a").unwrap();
        let policy_v1 = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-v1".to_vec()],
            sni_hostname: Some("pool-a.internal".to_string()),
            ..BackendTlsPolicyConfig::default()
        });
        let policy_v2 = Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-v2".to_vec()],
            sni_hostname: Some("pool-a.internal".to_string()),
            ..BackendTlsPolicyConfig::default()
        });

        registry.replace(HashMap::from([(pool_a.clone(), Arc::clone(&policy_v1))]));
        let guard =
            PoolTlsPolicyGuard::new(Arc::clone(&registry), pool_a.clone(), policy_v1.digest());
        let lazy = LazyHttpClient::ready_with_policy_guard(
            Arc::new(worker_client_builder().build().unwrap()),
            guard.clone(),
        );

        assert!(guard.is_current());
        assert!(lazy.is_policy_current());
        assert!(lazy.try_client().is_ok());

        // Rotation immediately invalidates the guard and client handle.
        registry.replace(HashMap::from([(pool_a.clone(), Arc::clone(&policy_v2))]));
        assert!(!guard.is_current());
        assert!(!lazy.is_policy_current());
        assert_eq!(lazy.try_client().unwrap_err(), STALE_POOL_TLS_POLICY);

        // Policy removal keeps it invalidated.
        registry.replace(HashMap::new());
        assert!(!guard.is_current());
        assert_eq!(lazy.try_client().unwrap_err(), STALE_POOL_TLS_POLICY);

        // Plaintext guard is current only when the pool is explicitly recorded
        // as plaintext, and fails closed on TLS transition OR missing entry
        // (blocked/invalid/last-route-removed).
        let plain_guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool_a.clone());
        let plain_lazy = LazyHttpClient::ready_with_policy_guard(
            Arc::new(worker_client_builder().build().unwrap()),
            plain_guard.clone(),
        );
        assert!(
            !plain_guard.is_current(),
            "missing entry must fail closed for plaintext guard"
        );
        assert_eq!(plain_lazy.try_client().unwrap_err(), STALE_POOL_TLS_POLICY);

        registry.replace_snapshot(HashMap::new(), HashSet::from([pool_a.clone()]));
        assert!(registry.is_plaintext(&pool_a));
        assert!(plain_guard.is_current());
        assert!(plain_lazy.try_client().is_ok());

        registry.replace(HashMap::from([(pool_a.clone(), Arc::clone(&policy_v1))]));
        assert!(!plain_guard.is_current());
        assert_eq!(plain_lazy.try_client().unwrap_err(), STALE_POOL_TLS_POLICY);
        assert_eq!(registry.get_digest(&pool_a), Some(policy_v1.digest()));

        // Omitting the pool (invalid policy or last HTTPRoute removed) keeps
        // plaintext blocked fail-closed.
        registry.replace_snapshot(HashMap::new(), HashSet::new());
        assert!(registry.get(&pool_a).is_none());
        assert!(registry.get_digest(&pool_a).is_none());
        assert!(!registry.is_plaintext(&pool_a));
        assert!(!plain_guard.is_current());
        assert_eq!(plain_lazy.try_client().unwrap_err(), STALE_POOL_TLS_POLICY);
    }
}
