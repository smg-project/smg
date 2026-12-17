//! JSON Web Key Set (JWKS) discovery and caching. Lookups try to refresh missing or
//! expired sets and may request a refresh for an unknown `kid` to pick up rotated keys.

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, Ipv6Addr},
    sync::Arc,
    time::{Duration, Instant},
};

use jsonwebtoken::{
    jwk::{AlgorithmParameters, Jwk, JwkSet},
    Algorithm, DecodingKey,
};
use parking_lot::{Mutex, RwLock};
use rustls::crypto::{ring, CryptoProvider};
use tracing::{debug, info, warn};
use url::Url;

use crate::jwt::JwtValidatorError;

/// Limit response bodies to 1 MiB to prevent resource exhaustion.
const MAX_JWKS_RESPONSE_SIZE: u64 = 1024 * 1024;

/// Rate-limit rotation checks because the caller controls the unauthenticated `kid`.
/// Otherwise each invented ID could cost the issuer a request.
const UNKNOWN_KID_REFRESH_INTERVAL: Duration = Duration::from_secs(60);

/// Consecutive fetch failures double the retry delay up to [`RETRY_WAIT_CAP`].
/// A successful fetch resets it.
const FIRST_RETRY_WAIT: Duration = Duration::from_secs(1);
const RETRY_WAIT_CAP: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, thiserror::Error)]
pub enum JwksError {
    #[error("Failed to fetch OIDC discovery document: {0}")]
    DiscoveryFetch(String),

    #[error("Failed to parse OIDC discovery document: {0}")]
    DiscoveryParse(String),

    #[error("OIDC discovery document is for the issuer {discovered:?}, not the configured issuer {configured:?} (OpenID Connect Discovery 1.0 requires the two to be identical)")]
    IssuerMismatch {
        configured: String,
        discovered: String,
    },

    #[error("JWKS URI not found in discovery document")]
    JwksUriNotFound,

    #[error("Failed to fetch JWKS: {0}")]
    JwksFetch(String),

    #[error("Failed to parse JWKS: {0}")]
    JwksParse(String),

    #[error("Key not found for kid: {0}")]
    KeyNotFound(String),

    #[error("Invalid URL: {0}")]
    InvalidUrl(String),

    #[error("SSRF protection: {0}")]
    SsrfBlocked(String),

    #[error("Response too large: {0} bytes (max: {1})")]
    ResponseTooLarge(u64, u64),

    #[error("Failed to create HTTP client: {0}")]
    HttpClientError(String),
}

fn is_private_ip(ip: &IpAddr) -> bool {
    // IPv4-mapped IPv6 reaches the same destination as its embedded IPv4.
    match &ip.to_canonical() {
        IpAddr::V4(ipv4) => {
            ipv4.is_private()                           // 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16
                || ipv4.is_loopback()                   // 127.0.0.0/8
                || ipv4.is_link_local()                 // 169.254.0.0/16
                || ipv4.is_broadcast()                  // 255.255.255.255
                || ipv4.is_unspecified()                // 0.0.0.0
                || is_shared_address(*ipv4)              // 100.64.0.0/10 (CGNAT)
                || is_documentation_v4(*ipv4)            // TEST-NET-1 through TEST-NET-3
                || is_cloud_metadata(*ipv4) // 169.254.169.254
        }
        IpAddr::V6(ipv6) => {
            ipv6.is_loopback()                          // ::1
                || ipv6.is_unspecified()                // ::
                || is_unique_local(ipv6)                // fc00::/7
                || is_link_local_v6(ipv6) // fe80::/10
        }
    }
}

fn is_shared_address(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    octets[0] == 100 && (octets[1] & 0xC0) == 64
}

fn is_documentation_v4(ip: Ipv4Addr) -> bool {
    let octets = ip.octets();
    // 192.0.2.0/24 (TEST-NET-1)
    (octets[0] == 192 && octets[1] == 0 && octets[2] == 2)
    // 198.51.100.0/24 (TEST-NET-2)
    || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
    // 203.0.113.0/24 (TEST-NET-3)
    || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113)
}

fn is_cloud_metadata(ip: Ipv4Addr) -> bool {
    ip.octets() == [169, 254, 169, 254]
}

fn is_unique_local(ip: &Ipv6Addr) -> bool {
    let segments = ip.segments();
    (segments[0] & 0xfe00) == 0xfc00
}

fn is_link_local_v6(ip: &Ipv6Addr) -> bool {
    let segments = ip.segments();
    (segments[0] & 0xffc0) == 0xfe80
}

/// Require HTTPS, checking IP literals and common internal names for SSRF.
/// For testing, allow HTTP only on `localhost`, `127.0.0.1` and `::1`, skipping host checks.
/// Use HTTPS in production.
pub(crate) fn validate_url(url_str: &str) -> Result<Url, JwksError> {
    let url = Url::parse(url_str)
        .map_err(|e| JwksError::InvalidUrl(format!("Failed to parse URL: {e}")))?;

    let is_localhost = match url.host_str() {
        Some("localhost") | Some("127.0.0.1") => true,
        Some(host) => host == "::1" || host == "[::1]",
        None => false,
    };

    match url.scheme() {
        "https" => {}
        "http" => {
            if !is_localhost {
                return Err(JwksError::SsrfBlocked(
                    "Only HTTPS URLs are allowed for JWKS endpoints".to_string(),
                ));
            }
            return Ok(url);
        }
        scheme => {
            return Err(JwksError::SsrfBlocked(format!(
                "Invalid URL scheme '{scheme}'. Only HTTPS is allowed"
            )));
        }
    }

    if let Some(host) = url.host() {
        match host {
            url::Host::Ipv4(ip) => {
                if is_private_ip(&IpAddr::V4(ip)) {
                    return Err(JwksError::SsrfBlocked(format!(
                        "Private/internal IP addresses are not allowed: {ip}"
                    )));
                }
            }
            url::Host::Ipv6(ip) => {
                if is_private_ip(&IpAddr::V6(ip)) {
                    return Err(JwksError::SsrfBlocked(format!(
                        "Private/internal IP addresses are not allowed: {ip}"
                    )));
                }
            }
            url::Host::Domain(domain) => {
                let lower = domain.to_lowercase();
                if lower == "metadata"
                    || lower == "metadata.google.internal"
                    || lower.ends_with(".internal")
                    || lower.ends_with(".local")
                {
                    return Err(JwksError::SsrfBlocked(format!(
                        "Internal hostnames are not allowed: {domain}"
                    )));
                }
            }
        }
    }

    Ok(url)
}

#[derive(Debug, serde::Deserialize)]
struct OidcDiscovery {
    jwks_uri: String,
    issuer: String,
}

/// Keep the first key for each `kid`. Lookups share the entry without copying the set,
/// the JWK or its parsed form.
struct CachedJwks {
    keys: HashMap<String, Arc<SigningKey>>,
    fetched_at: Instant,
    ttl: Duration,
}

impl CachedJwks {
    fn new(jwks: JwkSet, ttl: Duration) -> Self {
        let mut keys = HashMap::with_capacity(jwks.keys.len());
        for jwk in jwks.keys {
            let Some(kid) = jwk.common.key_id.clone() else {
                continue;
            };
            keys.entry(kid)
                .or_insert_with(|| Arc::new(SigningKey::new(jwk)));
        }
        Self {
            keys,
            fetched_at: Instant::now(),
            ttl,
        }
    }

    fn is_expired(&self) -> bool {
        self.fetched_at.elapsed() > self.ttl
    }
}

/// Parse each usable cached key once per fetch. Keep the original JWK so validation
/// can report why an unusable key failed.
#[derive(Debug)]
pub(crate) struct SigningKey {
    pub(crate) jwk: Jwk,
    pub(crate) parsed: Option<ParsedKey>,
}

#[derive(Debug)]
pub(crate) struct ParsedKey {
    pub(crate) algorithm: Algorithm,
    pub(crate) decoding_key: DecodingKey,
}

impl SigningKey {
    fn new(jwk: Jwk) -> Self {
        let parsed = match (key_algorithm(&jwk), decoding_key(&jwk)) {
            (Ok(algorithm), Ok(decoding_key)) => Some(ParsedKey {
                algorithm,
                decoding_key,
            }),
            _ => None,
        };
        Self { jwk, parsed }
    }
}

/// The algorithm a JWK's tokens must carry.
pub(crate) fn key_algorithm(jwk: &Jwk) -> Result<Algorithm, JwtValidatorError> {
    if let Some(alg) = &jwk.common.key_algorithm {
        return Ok(match alg {
            jsonwebtoken::jwk::KeyAlgorithm::RS256 => Algorithm::RS256,
            jsonwebtoken::jwk::KeyAlgorithm::RS384 => Algorithm::RS384,
            jsonwebtoken::jwk::KeyAlgorithm::RS512 => Algorithm::RS512,
            jsonwebtoken::jwk::KeyAlgorithm::ES256 => Algorithm::ES256,
            jsonwebtoken::jwk::KeyAlgorithm::ES384 => Algorithm::ES384,
            other => {
                return Err(JwtValidatorError::ValidationFailed(format!(
                    "Unsupported key algorithm: {other:?}"
                )))
            }
        });
    }

    match &jwk.algorithm {
        AlgorithmParameters::RSA(_) => Ok(Algorithm::RS256), // Default RSA to RS256
        AlgorithmParameters::EllipticCurve(ec) => {
            use jsonwebtoken::jwk::EllipticCurve;
            match ec.curve {
                EllipticCurve::P256 => Ok(Algorithm::ES256),
                EllipticCurve::P384 => Ok(Algorithm::ES384),
                _ => Err(JwtValidatorError::ValidationFailed(format!(
                    "Unsupported EC curve: {:?}",
                    ec.curve
                ))),
            }
        }
        _ => Err(JwtValidatorError::ValidationFailed(
            "Cannot determine algorithm from key".to_string(),
        )),
    }
}

pub(crate) fn decoding_key(jwk: &Jwk) -> Result<DecodingKey, JwtValidatorError> {
    match &jwk.algorithm {
        AlgorithmParameters::RSA(rsa) => Ok(DecodingKey::from_rsa_components(&rsa.n, &rsa.e)?),
        AlgorithmParameters::EllipticCurve(ec) => {
            Ok(DecodingKey::from_ec_components(&ec.x, &ec.y)?)
        }
        AlgorithmParameters::OctetKey(_) => {
            Err(JwtValidatorError::UnsupportedAlgorithm(Algorithm::HS256))
        }
        AlgorithmParameters::OctetKeyPair(_) => {
            Err(JwtValidatorError::UnsupportedAlgorithm(Algorithm::EdDSA))
        }
        AlgorithmParameters::Other(other) => {
            let kty = other
                .fields
                .get("kty")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("<missing>");
            Err(JwtValidatorError::ValidationFailed(format!(
                "Unsupported or malformed JWK (kty: {kty})"
            )))
        }
        _ => Err(JwtValidatorError::ValidationFailed(
            "Unsupported JWK key type".to_string(),
        )),
    }
}

pub(crate) struct JwksProvider {
    client: reqwest::Client,
    /// JWKS endpoint URL (validated)
    jwks_uri: String,
    cache: RwLock<Option<CachedJwks>>,
    ttl: Duration,
    /// Runtime timestamp of the last fetch attempt (even a failure) or refresh reservation.
    /// Both limit refreshes for unknown key IDs (`kid`).
    last_fetch_attempt: Mutex<Option<tokio::time::Instant>>,
    /// Serialize fetches so waiters can reuse the result. Keep the most recent failure
    /// until a fetch succeeds.
    renewal: tokio::sync::Mutex<Option<FailedFetch>>,
}

/// While the delay lasts, lookups needing a fresh set return this error without retrying.
struct FailedFetch {
    at: tokio::time::Instant,
    wait: Duration,
    error: JwksError,
}

impl FailedFetch {
    fn next_wait(last: Option<&Self>) -> Duration {
        last.map_or(FIRST_RETRY_WAIT, |last| {
            last.wait.saturating_mul(2).min(RETRY_WAIT_CAP)
        })
    }
}

/// With `rustls-no-provider`, building the reqwest client without a process TLS provider panics.
/// Install `ring` first unless the embedding process already chose a provider.
fn install_crypto_provider() {
    if CryptoProvider::get_default().is_none() {
        // An error means another thread installed a provider first.
        let _ = ring::default_provider().install_default();
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the crate's one direct client construction; the process TLS crypto provider is installed first"
)]
fn http_client() -> Result<reqwest::Client, JwksError> {
    install_crypto_provider();
    reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none()) // Prevent SSRF via redirects
        .default_headers(default_request_headers())
        .build()
        .map_err(|e| JwksError::HttpClientError(e.to_string()))
}

/// The client lacks decoders for encoded discovery documents and key sets.
/// Servers honoring `Accept-Encoding: identity` send uncoded bodies (RFC 9110).
fn default_request_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT_ENCODING,
        reqwest::header::HeaderValue::from_static("identity"),
    );
    headers
}

/// Reject oversized declared lengths before reading. Even without a length, reject the
/// first chunk that would push the buffered body over [`MAX_JWKS_RESPONSE_SIZE`].
/// Use the caller's `fetch_error` variant for transport failures.
async fn bounded_body(
    mut response: reqwest::Response,
    fetch_error: fn(String) -> JwksError,
) -> Result<Vec<u8>, JwksError> {
    if let Some(content_length) = response.content_length() {
        if content_length > MAX_JWKS_RESPONSE_SIZE {
            return Err(JwksError::ResponseTooLarge(
                content_length,
                MAX_JWKS_RESPONSE_SIZE,
            ));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| fetch_error(e.to_string()))?
    {
        let read = body.len() as u64 + chunk.len() as u64;
        if read > MAX_JWKS_RESPONSE_SIZE {
            return Err(JwksError::ResponseTooLarge(read, MAX_JWKS_RESPONSE_SIZE));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

impl JwksProvider {
    /// Checks the explicit JWKS URI with [`validate_url`].
    pub fn new(jwks_uri: impl Into<String>, ttl: Duration) -> Result<Self, JwksError> {
        let jwks_uri = jwks_uri.into();

        validate_url(&jwks_uri)?;

        let client = http_client()?;

        Ok(Self {
            client,
            jwks_uri,
            cache: RwLock::new(None),
            ttl,
            last_fetch_attempt: Mutex::new(None),
            renewal: tokio::sync::Mutex::new(None),
        })
    }

    /// Check both the discovery URL and the discovered JWKS URI with [`validate_url`].
    /// Trim trailing slashes only to build the URL. OpenID Connect Discovery 1.0 requires
    /// the exact [`crate::config::JwtConfig::issuer`] match to avoid another issuer's keys.
    pub async fn from_issuer(issuer: &str, ttl: Duration) -> Result<Self, JwksError> {
        let discovery_url = format!(
            "{}/.well-known/openid-configuration",
            issuer.trim_end_matches('/')
        );

        validate_url(&discovery_url)?;

        let client = http_client()?;

        info!("Fetching OIDC discovery from: {}", discovery_url);

        let response = client
            .get(&discovery_url)
            .send()
            .await
            .map_err(|e| JwksError::DiscoveryFetch(e.to_string()))?;

        if !response.status().is_success() {
            return Err(JwksError::DiscoveryFetch(format!(
                "HTTP {}",
                response.status()
            )));
        }

        let body = bounded_body(response, JwksError::DiscoveryFetch).await?;
        let discovery: OidcDiscovery =
            serde_json::from_slice(&body).map_err(|e| JwksError::DiscoveryParse(e.to_string()))?;

        if discovery.issuer != issuer {
            return Err(JwksError::IssuerMismatch {
                configured: issuer.to_string(),
                discovered: discovery.issuer,
            });
        }

        validate_url(&discovery.jwks_uri)?;

        info!("Discovered JWKS URI: {}", discovery.jwks_uri);

        Ok(Self {
            client,
            jwks_uri: discovery.jwks_uri,
            cache: RwLock::new(None),
            ttl,
            last_fetch_attempt: Mutex::new(None),
            renewal: tokio::sync::Mutex::new(None),
        })
    }

    async fn fetch_jwks(&self) -> Result<JwkSet, JwksError> {
        debug!("Fetching JWKS from: {}", self.jwks_uri);
        *self.last_fetch_attempt.lock() = Some(tokio::time::Instant::now());

        let response = self
            .client
            .get(&self.jwks_uri)
            .send()
            .await
            .map_err(|e| JwksError::JwksFetch(e.to_string()))?;

        if !response.status().is_success() {
            return Err(JwksError::JwksFetch(format!("HTTP {}", response.status())));
        }

        let bytes = bounded_body(response, JwksError::JwksFetch).await?;
        let jwks: JwkSet =
            serde_json::from_slice(&bytes).map_err(|e| JwksError::JwksParse(e.to_string()))?;

        debug!("Fetched JWKS with {} keys", jwks.keys.len());
        Ok(jwks)
    }

    /// Hold `renewal` for both expiry and unknown-`kid` refreshes.
    async fn refresh(&self, failed: &mut Option<FailedFetch>) -> Result<(), JwksError> {
        match self.fetch_jwks().await {
            Ok(jwks) => {
                *self.cache.write() = Some(CachedJwks::new(jwks, self.ttl));
                *failed = None;
                Ok(())
            }
            Err(error) => {
                *failed = Some(FailedFetch {
                    at: tokio::time::Instant::now(),
                    wait: FailedFetch::next_wait(failed.as_ref()),
                    error: error.clone(),
                });
                Err(error)
            }
        }
    }

    fn has_fresh_set(&self) -> bool {
        self.cache
            .read()
            .as_ref()
            .is_some_and(|cached| !cached.is_expired())
    }

    async fn ensure_fresh(&self) -> Result<(), JwksError> {
        if self.has_fresh_set() {
            return Ok(());
        }
        let mut failed = self.renewal.lock().await;
        // A fetch that ran while this lookup waited for the lock settles it.
        if self.has_fresh_set() {
            return Ok(());
        }
        if let Some(last) = failed.as_ref().filter(|last| last.at.elapsed() < last.wait) {
            return Err(last.error.clone());
        }
        self.refresh(&mut failed).await
    }

    fn cached_key(&self, kid: &str) -> Option<Arc<SigningKey>> {
        self.cache
            .read()
            .as_ref()
            .and_then(|cached| cached.keys.get(kid))
            .cloned()
    }

    /// Share the cached [`SigningKey`]. Once the set is fresh, an unknown `kid` within
    /// the refresh interval returns `KeyNotFound` without another fetch.
    pub async fn get_key(&self, kid: &str) -> Result<Arc<SigningKey>, JwksError> {
        self.ensure_fresh().await?;
        if let Some(key) = self.cached_key(kid) {
            return Ok(key);
        }

        if !self.unknown_kid_refresh_due() {
            debug!(
                "Key {} not found in cached JWKS; last fetch less than {:?} ago, not refreshing",
                kid, UNKNOWN_KID_REFRESH_INTERVAL
            );
            return Err(JwksError::KeyNotFound(kid.to_string()));
        }
        warn!("Key {} not found in cached JWKS, refreshing...", kid);
        self.refresh(&mut *self.renewal.lock().await).await?;
        self.cached_key(kid)
            .ok_or_else(|| JwksError::KeyNotFound(kid.to_string()))
    }

    /// Reserve the refresh under the lock so concurrent misses share the interval.
    /// Any fetch attempt within [`UNKNOWN_KID_REFRESH_INTERVAL`] blocks this refresh.
    fn unknown_kid_refresh_due(&self) -> bool {
        let mut last_attempt = self.last_fetch_attempt.lock();
        if last_attempt.is_some_and(|at| at.elapsed() < UNKNOWN_KID_REFRESH_INTERVAL) {
            return false;
        }
        *last_attempt = Some(tokio::time::Instant::now());
        true
    }
}

/// Loopback discovery endpoint shared by provider and validator tests.
#[cfg(test)]
#[path = "../tests/unit/jwks/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../tests/unit/jwks/tests.rs"]
mod tests;
