use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use rustls::pki_types::{pem::PemObject, CertificateDer};
use tracing::{debug, error, warn};

use crate::{
    connection::{
        backend_tls::{
            build_client_config, parse_client_identity, tbs_extensions, validate_pem_framing,
            BackendTlsPolicyConfig, PoolTlsPolicyGuard,
        },
        client_factory::worker_client_builder,
    },
    worker::HttpPoolConfig,
};

/// Error returned when an `https://` `InferencePool` worker's `BackendTLSPolicy` has rotated or
/// been removed since the worker's TLS client was built.
pub const STALE_POOL_TLS_POLICY: &str =
    "InferencePool BackendTLSPolicy rotated or removed; stale worker TLS client invalidated";

const DEFAULT_POOL_MAX_IDLE_PER_HOST: usize = 500;
/// The connect timeout every gateway HTTP client starts from (worker clients and the shared
/// external-provider client), clamped below the request timeout by [`connect_timeout_secs_below`].
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;

/// Clamped to one second below the request timeout but not under one second: a total timeout
/// during connect reads as terminal for the retry layer, so a dead host must fail as a connect
/// timeout first.
pub const fn connect_timeout_secs_below(
    connect_timeout_secs: u64,
    request_timeout_secs: u64,
) -> u64 {
    let below = request_timeout_secs.saturating_sub(1);
    let floor = if below < 1 { 1 } else { below };
    if connect_timeout_secs < floor {
        connect_timeout_secs
    } else {
        floor
    }
}

/// The pool's idle sweeper adds the timeout to the clock, and a sum the clock cannot hold panics
/// the sweeper's task.
const MAX_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

/// The idle timeout a pool is built with for `secs`: zero keeps idle connections indefinitely, and
/// a timeout longer than thirty years is thirty years.
pub fn pool_idle_timeout(secs: u64) -> Option<Duration> {
    (secs != 0).then(|| Duration::from_secs(secs).min(MAX_POOL_IDLE_TIMEOUT))
}

/// The default 64KB flow-control windows would let concurrent token streams on one connection
/// throttle each other; PING keepalives detect dead peers.
fn tune_http2(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    builder
        .http2_initial_stream_window_size(2 * 1024 * 1024)
        .http2_initial_connection_window_size(16 * 1024 * 1024)
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Duration::from_secs(30))
        .http2_keep_alive_timeout(Duration::from_secs(20))
        .http2_keep_alive_while_idle(true)
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ClientKey {
    connect_timeout_secs: u64,
    pool_max_idle_per_host: usize,
    pool_idle_timeout_secs: u64,
    timeout_secs: u64,
    http2: bool,
    tls_digest: [u8; 32],
    /// `Some(generation)` for host-TLS clients, `None` for per-backend policies; prevents an
    /// A -> B -> A rollback from upgrading a still-draining retired pool from an earlier one.
    tls_generation: Option<u64>,
    backend_tls_policy: bool,
    pinned_addrs: Vec<SocketAddr>,
}

struct HostTlsState {
    generation: u64,
    digest: [u8; 32],
    client_identity: Option<Vec<u8>>,
    ca_certificates: Vec<Vec<u8>>,
}

impl HostTlsState {
    fn new(
        generation: u64,
        client_identity: Option<Vec<u8>>,
        ca_certificates: Vec<Vec<u8>>,
    ) -> Self {
        let digest = host_tls_digest(client_identity.as_deref(), &ca_certificates);
        Self {
            generation,
            digest,
            client_identity,
            ca_certificates,
        }
    }
}

fn host_tls_digest(client_identity: Option<&[u8]>, ca_certificates: &[Vec<u8>]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg-worker-host-tls-v1\0");
    match client_identity {
        Some(pem) => {
            hasher.update(&[1]);
            hasher.update(&(pem.len() as u64).to_le_bytes());
            hasher.update(pem);
        }
        None => {
            hasher.update(&[0]);
        }
    }
    hasher.update(&(ca_certificates.len() as u64).to_le_bytes());
    for ca in ca_certificates {
        hasher.update(&(ca.len() as u64).to_le_bytes());
        hasher.update(ca);
    }
    *hasher.finalize().as_bytes()
}

fn validate_host_tls(tls: &HostTlsState) -> Result<(), String> {
    if let Some(pem) = tls.client_identity.as_deref() {
        parse_client_identity(pem)
            .map_err(|err| format!("Failed to create client identity: {err}"))?;
    }
    for (index, pem) in tls.ca_certificates.iter().enumerate() {
        validate_pem_framing(pem)
            .map_err(|reason| format!("Failed to add CA certificate: bundle #{index}: {reason}"))?;
        let mut count = 0usize;
        for cert in CertificateDer::pem_slice_iter(pem) {
            let cert = cert
                .map_err(|err| format!("Failed to add CA certificate: bundle #{index}: {err}"))?;
            if tbs_extensions(cert.as_ref()).is_err() {
                return Err(format!(
                    "Failed to add CA certificate: bundle #{index} certificate #{count} is not valid X.509 DER"
                ));
            }
            count += 1;
        }
        if count == 0 {
            return Err(format!(
                "Failed to add CA certificate: bundle #{index} holds no certificate"
            ));
        }
    }
    Ok(())
}

fn parse_ca_certificates(ca_certificates: &[Vec<u8>]) -> Result<Vec<reqwest::Certificate>, String> {
    let mut parsed = Vec::new();
    for pem in ca_certificates {
        let bundle = reqwest::Certificate::from_pem_bundle(pem)
            .map_err(|e| format!("Failed to add CA certificate: {e}"))?;
        if bundle.is_empty() {
            return Err(
                "Failed to add CA certificate: PEM bundle holds no certificate".to_string(),
            );
        }
        parsed.extend(bundle);
    }
    Ok(parsed)
}

/// The settings the host sets once for every worker-directed HTTP client.
pub struct WorkerHttpClientSettings {
    pub client_identity: Option<Vec<u8>>,
    pub ca_certificates: Vec<Vec<u8>>,
    pub upstream_http2: bool,
    pub request_timeout_secs: u64,
    pub pool_idle_timeout_secs: u64,
}

struct WorkerHttpClientCacheInner {
    upstream_http2: bool,
    request_timeout_secs: u64,
    pool_idle_timeout_secs: u64,
    tls: ArcSwap<HostTlsState>,
    tls_generation: AtomicU64,
    reload_lock: Mutex<()>,
    clients: Mutex<HashMap<ClientKey, Weak<reqwest::Client>>>,
}

impl WorkerHttpClientCacheInner {
    fn get_with_generation(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
    ) -> Result<(u64, Arc<reqwest::Client>), String> {
        let tls = self.tls.load();
        let key = self.key(pool_config, http2, tls.digest, Some(tls.generation), false);
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key).and_then(Weak::upgrade) {
            return Ok((tls.generation, client));
        }
        let client = Arc::new(self.build_with_host_tls(&key, &tls)?);
        clients.retain(|_, entry| entry.strong_count() > 0);
        debug!(
            ?key,
            generation = tls.generation,
            "built shared worker HTTP client"
        );
        clients.insert(key, Arc::downgrade(&client));
        Ok((tls.generation, client))
    }

    fn get_or_insert_with_tls(
        &self,
        key: ClientKey,
        tls: &BackendTlsPolicyConfig,
        pinned_addrs: &[SocketAddr],
    ) -> Result<Arc<reqwest::Client>, String> {
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key).and_then(Weak::upgrade) {
            return Ok(client);
        }
        let client = Arc::new(self.build_with_tls(&key, tls, pinned_addrs)?);
        clients.retain(|_, entry| entry.strong_count() > 0);
        debug!(
            ?key,
            "built shared worker HTTP client with backend TLS policy"
        );
        clients.insert(key, Arc::downgrade(&client));
        Ok(client)
    }

    fn key(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
        tls_digest: [u8; 32],
        tls_generation: Option<u64>,
        backend_tls_policy: bool,
    ) -> ClientKey {
        let timeout_secs = pool_config
            .timeout_secs
            .unwrap_or(self.request_timeout_secs);
        let connect_timeout_secs = connect_timeout_secs_below(
            pool_config
                .connect_timeout_secs
                .unwrap_or(DEFAULT_CONNECT_TIMEOUT_SECS),
            timeout_secs,
        );
        ClientKey {
            connect_timeout_secs,
            pool_max_idle_per_host: pool_config
                .pool_max_idle_per_host
                .unwrap_or(DEFAULT_POOL_MAX_IDLE_PER_HOST),
            pool_idle_timeout_secs: pool_config
                .pool_idle_timeout_secs
                .unwrap_or(self.pool_idle_timeout_secs),
            timeout_secs,
            http2,
            tls_digest,
            tls_generation,
            backend_tls_policy,
            pinned_addrs: Vec::new(),
        }
    }

    fn base_builder(&self, key: &ClientKey) -> reqwest::ClientBuilder {
        // Idle pooled connections must expire before the backend's keep-alive closes them, or
        // checkout races the server's FIN and non-idempotent sends fail.
        let pool_idle_timeout = pool_idle_timeout(key.pool_idle_timeout_secs);
        let mut builder = worker_client_builder()
            .pool_max_idle_per_host(key.pool_max_idle_per_host)
            .pool_idle_timeout(pool_idle_timeout)
            .timeout(Duration::from_secs(key.timeout_secs))
            .connect_timeout(Duration::from_secs(key.connect_timeout_secs))
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)));

        if self.upstream_http2 {
            builder = tune_http2(builder);
        }
        if key.http2 {
            builder = builder.http2_prior_knowledge();
        }
        builder
    }

    fn build_with_host_tls(
        &self,
        key: &ClientKey,
        tls: &HostTlsState,
    ) -> Result<reqwest::Client, String> {
        let has_tls = tls.client_identity.is_some() || !tls.ca_certificates.is_empty();

        let identity = tls
            .client_identity
            .as_deref()
            .map(reqwest::Identity::from_pem)
            .transpose()
            .map_err(|e| format!("Failed to create client identity: {e}"))?;
        let ca_certificates = parse_ca_certificates(&tls.ca_certificates)?;

        let make_builder = || {
            let mut builder = self.base_builder(key);

            if has_tls {
                builder = builder.use_rustls_tls();
            }
            if let Some(identity) = &identity {
                builder = builder.identity(identity.clone());
            }
            for cert in &ca_certificates {
                builder = builder.add_root_certificate(cert.clone());
            }
            builder
        };
        build_client(make_builder, has_tls, "worker HTTP client")
    }

    fn build_with_tls(
        &self,
        key: &ClientKey,
        tls: &BackendTlsPolicyConfig,
        pinned_addrs: &[SocketAddr],
    ) -> Result<reqwest::Client, String> {
        let rustls_config = build_client_config(tls, key.http2)
            .map_err(|err| format!("Failed to build backend TLS config: {err}"))?;

        // No system proxy: reqwest clones the rustls config onto HTTPS proxy connections, exposing
        // the backend mTLS identity, and a proxy resolves the pinned name itself, bypassing the
        // pin.
        let mut builder = self
            .base_builder(key)
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .tls_backend_preconfigured(rustls_config)
            .no_proxy();

        if !pinned_addrs.is_empty() {
            if let Some(host) = tls.sni_hostname.as_deref() {
                builder = builder.resolve_to_addrs(host, pinned_addrs);
            }
        }

        builder
            .build()
            .map_err(|err| format!("Failed to create worker HTTP client: {}", describe(&err)))
    }
}

#[derive(Default)]
struct DefaultSlotState {
    pool_config: HttpPoolConfig,
    slot: Option<Arc<LazyHttpClient>>,
    pinned: bool,
}

/// Cache of worker-directed HTTP clients, keyed by effective client-level config (including the
/// active TLS digest).
#[derive(Clone)]
pub struct WorkerHttpClientCache {
    inner: Arc<WorkerHttpClientCacheInner>,
    /// Kept outside [`WorkerHttpClientCacheInner`] so the slot's strong reference to `inner` cannot
    /// form an `Arc` cycle that leaks pools and TLS key material.
    default_slot: Arc<Mutex<DefaultSlotState>>,
}

impl WorkerHttpClientCache {
    pub fn new(settings: WorkerHttpClientSettings) -> Self {
        let tls = HostTlsState::new(0, settings.client_identity, settings.ca_certificates);
        Self {
            inner: Arc::new(WorkerHttpClientCacheInner {
                upstream_http2: settings.upstream_http2,
                request_timeout_secs: settings.request_timeout_secs,
                pool_idle_timeout_secs: settings.pool_idle_timeout_secs,
                tls: ArcSwap::from_pointee(tls),
                tls_generation: AtomicU64::new(0),
                reload_lock: Mutex::new(()),
                clients: Mutex::new(HashMap::new()),
            }),
            default_slot: Arc::new(Mutex::new(DefaultSlotState::default())),
        }
    }

    /// Whether the host built this cache for HTTP/2 upstreams
    /// ([`WorkerHttpClientSettings::upstream_http2`]).
    pub fn upstream_http2(&self) -> bool {
        self.inner.upstream_http2
    }

    /// Current host-level TLS generation, incremented on each accepted [`Self::reload_tls`] that
    /// changes the active identity or CA bundles.
    pub fn tls_generation(&self) -> u64 {
        self.inner.tls_generation.load(Ordering::Acquire)
    }

    /// Returns `Ok(false)` if the validated material is identical to what is active; on error the
    /// previous TLS config and pools remain in force.
    pub fn reload_tls(
        &self,
        client_identity: Option<Vec<u8>>,
        ca_certificates: Vec<Vec<u8>>,
    ) -> Result<bool, String> {
        let _guard = self
            .inner
            .reload_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.inner.tls.load();
        let next_gen = current.generation.saturating_add(1);
        let candidate = HostTlsState::new(next_gen, client_identity, ca_certificates);

        validate_host_tls(&candidate)?;
        let probe_key = self.inner.key(
            &HttpPoolConfig::default(),
            false,
            candidate.digest,
            Some(candidate.generation),
            false,
        );
        let _probe = self.inner.build_with_host_tls(&probe_key, &candidate)?;

        if candidate.digest == current.digest {
            return Ok(false);
        }

        self.inner.tls.store(Arc::new(candidate));
        self.inner.tls_generation.store(next_gen, Ordering::Release);

        let mut clients = self
            .inner
            .clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        clients.retain(|_, entry| entry.strong_count() > 0);
        debug!(
            generation = next_gen,
            "reloaded host worker TLS settings; live workers will refresh lazily on next use"
        );
        Ok(true)
    }

    /// The shared client for a worker's effective pool config and HTTP version under the active
    /// host TLS; a new one is built when no live holder keeps the previous one.
    pub fn get(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
    ) -> Result<Arc<reqwest::Client>, String> {
        self.inner
            .get_with_generation(pool_config, http2)
            .map(|(_, client)| client)
    }

    /// A hot-reloadable [`LazyHttpClient`] bound to this cache for a worker's effective pool config
    /// and HTTP version.
    pub fn slot(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
    ) -> Result<LazyHttpClient, String> {
        let (generation, client) = self.inner.get_with_generation(pool_config, http2)?;
        Ok(LazyHttpClient::cached(
            Arc::clone(&self.inner),
            pool_config.clone(),
            http2,
            generation,
            client,
        ))
    }

    /// Lazily cached default hot-reloadable slot (HTTP/1.1) for non-worker-bound gateway probes
    /// (`/v1/models`, worker classification).
    pub fn default_slot(&self) -> Result<Arc<LazyHttpClient>, String> {
        let mut guard = self
            .default_slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = guard.slot.as_ref() {
            return Ok(Arc::clone(slot));
        }
        let slot = Arc::new(self.slot(&guard.pool_config, false)?);
        guard.slot = Some(Arc::clone(&slot));
        Ok(slot)
    }

    /// Override the request timeout used by [`Self::default_slot`], without altering worker-client
    /// defaults or pinned custom clients.
    pub fn set_default_request_timeout_secs(&self, timeout_secs: u64) {
        let mut guard = self
            .default_slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.pool_config.timeout_secs = Some(timeout_secs);
        if !guard.pinned {
            guard.slot = None;
        }
    }

    /// Pin an explicitly supplied `reqwest::Client` as the default probe slot, bypassing
    /// config-driven TLS hot reloads on [`Self::default_slot`].
    pub fn pin_default_client(&self, client: Arc<reqwest::Client>) {
        let mut guard = self
            .default_slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.slot = Some(Arc::new(LazyHttpClient::ready(client)));
        guard.pinned = true;
    }

    /// reqwest takes wire SNI from the URL host; IP-addressed endpoints that need wire SNI must use
    /// [`Self::get_or_build_with_tls_for_addrs`].
    pub fn get_or_build_with_tls(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
        tls: &BackendTlsPolicyConfig,
    ) -> Result<Arc<reqwest::Client>, String> {
        let key = self.inner.key(pool_config, http2, tls.digest(), None, true);
        self.inner.get_or_insert_with_tls(key, tls, &[])
    }

    /// Every pinned address must share one non-zero port, and callers must pass `addrs[0].port()`
    /// to [`BackendTlsPolicyConfig::sni_origin`].
    pub fn get_or_build_with_tls_for_addrs(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
        tls: &BackendTlsPolicyConfig,
        addrs: &[SocketAddr],
    ) -> Result<Arc<reqwest::Client>, String> {
        if addrs.is_empty() {
            return Err(
                "Failed to build backend TLS config: pinned endpoint address list must not be empty"
                    .to_string(),
            );
        }
        if tls.sni_hostname.is_none() {
            return Err(
                "Failed to build backend TLS config: pinning endpoint addresses requires sni_hostname"
                    .to_string(),
            );
        }
        let port = addrs[0].port();
        if port == 0 {
            return Err(
                "Failed to build backend TLS config: pinned endpoint port must be non-zero"
                    .to_string(),
            );
        }
        if addrs.iter().any(|addr| addr.port() != port) {
            return Err(
                "Failed to build backend TLS config: pinned endpoint addresses must all share one port"
                    .to_string(),
            );
        }
        let mut key = self.inner.key(pool_config, http2, tls.digest(), None, true);
        key.pinned_addrs = addrs.to_vec();
        self.inner.get_or_insert_with_tls(key, tls, addrs)
    }

    #[cfg(test)]
    fn key(&self, pool_config: &HttpPoolConfig, http2: bool) -> ClientKey {
        let tls = self.inner.tls.load();
        self.inner
            .key(pool_config, http2, tls.digest, Some(tls.generation), false)
    }

    #[cfg(test)]
    fn cached_len(&self) -> usize {
        self.inner
            .clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

/// A gRPC server answers an unserved path with HTTP 200 and states its refusal in these headers, so
/// the HTTP status alone reads its port as an HTTP worker's.
pub(crate) fn answers_grpc(headers: &reqwest::header::HeaderMap) -> bool {
    const GRPC_CONTENT_TYPE: &[u8] = b"application/grpc";
    headers
        .get(reqwest::header::CONTENT_TYPE)
        .is_some_and(|content| {
            content
                .as_bytes()
                .get(..GRPC_CONTENT_TYPE.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(GRPC_CONTENT_TYPE))
        })
        || headers.contains_key("grpc-status")
}

/// Build a `reqwest` client, tolerating a host without a native CA root store when the gateway has
/// no TLS configuration of its own.
pub fn build_client(
    make_builder: impl Fn() -> reqwest::ClientBuilder,
    tls_configured: bool,
    purpose: &str,
) -> Result<reqwest::Client, String> {
    build_with(
        make_builder,
        tls_configured,
        purpose,
        reqwest::ClientBuilder::build,
    )
}

/// Finish a client with `build` from `make_builder()`, retrying once without the platform root
/// store when the first try fails and `tls_configured` is false.
pub fn build_with<T, E: std::error::Error + 'static>(
    make_builder: impl Fn() -> reqwest::ClientBuilder,
    tls_configured: bool,
    purpose: &str,
    build: impl Fn(reqwest::ClientBuilder) -> Result<T, E>,
) -> Result<T, String> {
    let (client, without_roots) = two_tries(make_builder, tls_configured, purpose, build)?;
    if let Some(error) = without_roots {
        warn!(
            "Failed to create {purpose} with the platform's root certificates ({}); no TLS \
             client identity or CA bundle is configured, so it runs without a root store: \
             plaintext upstreams work, HTTPS upstreams fail until the ca-certificates \
             package is installed or SSL_CERT_FILE/SSL_CERT_DIR names a PEM bundle",
            describe(&error)
        );
    }
    Ok(client)
}

fn two_tries<T, E: std::error::Error + 'static>(
    make_builder: impl Fn() -> reqwest::ClientBuilder,
    tls_configured: bool,
    purpose: &str,
    build: impl Fn(reqwest::ClientBuilder) -> Result<T, E>,
) -> Result<(T, Option<E>), String> {
    let error = match build(make_builder()) {
        Ok(client) => return Ok((client, None)),
        Err(error) => error,
    };
    if tls_configured {
        return Err(format!("Failed to create {purpose}: {}", describe(&error)));
    }
    match build(make_builder().tls_certs_only(std::iter::empty())) {
        Ok(client) => Ok((client, Some(error))),
        Err(retry_error) => Err(format!(
            "Failed to create {purpose}: {}",
            describe(&retry_error)
        )),
    }
}

fn describe(error: &(dyn std::error::Error + 'static)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    if text.contains("No CA certificates were loaded") {
        text.push_str(
            " (no native CA root store: install the ca-certificates package or point \
             SSL_CERT_FILE/SSL_CERT_DIR at a PEM bundle)",
        );
    }
    text
}

const FALLBACK: &str = "the fallback worker HTTP client";

#[cfg(test)]
pub(crate) const NO_CLIENT: &str = "no client builds in this case";

fn fallback_client() -> Result<reqwest::Client, String> {
    static WARNED: AtomicBool = AtomicBool::new(false);
    let (client, without_roots) = two_tries(
        worker_client_builder,
        false,
        FALLBACK,
        reqwest::ClientBuilder::build,
    )?;
    if let Some(error) = without_roots {
        if !WARNED.swap(true, Ordering::Relaxed) {
            warn!(
                "Failed to create {FALLBACK} with the platform's root certificates ({}). It is \
                 the client of a worker built with none and carries no TLS setting, so it runs \
                 without a root store: the plaintext workers that use it are reached and the \
                 HTTPS ones fail at the handshake. A worker keeps the client it built: give \
                 the host root certificates and restart the process",
                describe(&error)
            );
        }
    }
    Ok(client)
}

fn say_unbuilt(cause: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        error!(
            "{cause}; an HTTP worker built with no client is not reached without it, and a \
             build that failed is not tried again: cure the cause and restart the process"
        );
    }
}

const REFRESH_FAILURE_BACKOFF: Duration = Duration::from_secs(5);

struct VersionedClient {
    generation: u64,
    client: Arc<reqwest::Client>,
}

struct RefreshBackoff {
    failed_generation: u64,
    retry_after: Instant,
}

struct CachedSlot {
    cache: Arc<WorkerHttpClientCacheInner>,
    pool_config: HttpPoolConfig,
    http2: bool,
    current: ArcSwap<VersionedClient>,
    refresh_state: Mutex<Option<RefreshBackoff>>,
}

impl CachedSlot {
    fn client(&self) -> Arc<reqwest::Client> {
        let live_gen = self.cache.tls_generation.load(Ordering::Acquire);
        let current = self.current.load();
        if current.generation == live_gen {
            return Arc::clone(&current.client);
        }
        self.refresh_with_clock(Instant::now, REFRESH_FAILURE_BACKOFF)
    }

    fn refresh_with_clock(
        &self,
        mut clock: impl FnMut() -> Instant,
        backoff: Duration,
    ) -> Arc<reqwest::Client> {
        let mut state = self
            .refresh_state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let live_gen = self.cache.tls_generation.load(Ordering::Acquire);
        let current = self.current.load();
        if current.generation >= live_gen {
            return Arc::clone(&current.client);
        }
        if let Some(prev) = state.as_ref() {
            if prev.failed_generation == live_gen && clock() < prev.retry_after {
                return Arc::clone(&current.client);
            }
        }
        match self
            .cache
            .get_with_generation(&self.pool_config, self.http2)
        {
            Ok((generation, client)) => {
                *state = None;
                self.current.store(Arc::new(VersionedClient {
                    generation,
                    client: Arc::clone(&client),
                }));
                client
            }
            Err(error) => {
                warn!(
                    %error,
                    generation = live_gen,
                    retry_after_secs = backoff.as_secs(),
                    "failed to rebuild worker HTTP client after TLS reload; keeping previous client"
                );
                // Measure retry_after after the failed build returns, so a slow build cannot expire
                // its own backoff window.
                *state = Some(RefreshBackoff {
                    failed_generation: live_gen,
                    retry_after: clock() + backoff,
                });
                Arc::clone(&current.client)
            }
        }
    }
}

struct StaticSlot {
    cell: OnceLock<Arc<reqwest::Client>>,
    fallback: OnceLock<Result<Arc<reqwest::Client>, String>>,
}

impl StaticSlot {
    fn fallback(
        &self,
        build: impl FnOnce() -> Result<reqwest::Client, String>,
    ) -> Result<&Arc<reqwest::Client>, &str> {
        self.fallback
            .get_or_init(|| {
                build()
                    .map(Arc::new)
                    .inspect_err(|cause| say_unbuilt(cause))
            })
            .as_ref()
            .map_err(String::as_str)
    }
}

enum LazyHttpClientInner {
    Cached(CachedSlot),
    Static(StaticSlot),
}

/// A worker's HTTP client handle, materialized on first use or backed by a hot-reloadable
/// [`WorkerHttpClientCache`] slot.
pub struct LazyHttpClient {
    inner: LazyHttpClientInner,
    policy_guard: Option<PoolTlsPolicyGuard>,
}

impl std::fmt::Debug for LazyHttpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            LazyHttpClientInner::Cached(slot) => f
                .debug_struct("LazyHttpClient::Cached")
                .field("http2", &slot.http2)
                .field("generation", &slot.current.load().generation)
                .field("has_policy_guard", &self.policy_guard.is_some())
                .finish(),
            LazyHttpClientInner::Static(slot) => f
                .debug_struct("LazyHttpClient::Static")
                .field("initialized", &slot.cell.get().is_some())
                .field("has_policy_guard", &self.policy_guard.is_some())
                .finish(),
        }
    }
}

impl LazyHttpClient {
    fn cached(
        cache: Arc<WorkerHttpClientCacheInner>,
        pool_config: HttpPoolConfig,
        http2: bool,
        generation: u64,
        client: Arc<reqwest::Client>,
    ) -> Self {
        Self {
            inner: LazyHttpClientInner::Cached(CachedSlot {
                cache,
                pool_config,
                http2,
                current: ArcSwap::from_pointee(VersionedClient { generation, client }),
                refresh_state: Mutex::new(None),
            }),
            policy_guard: None,
        }
    }

    /// Wrap an already-built fixed client.
    pub fn ready(client: Arc<reqwest::Client>) -> Self {
        let cell = OnceLock::new();
        let _ = cell.set(client);
        Self {
            inner: LazyHttpClientInner::Static(StaticSlot {
                cell,
                fallback: OnceLock::new(),
            }),
            policy_guard: None,
        }
    }

    /// Wrap an already-built `InferencePool` TLS client with a live [`PoolTlsPolicyGuard`] that
    /// invalidates `Self::try_client` as soon as the pool's policy rotates or is removed.
    pub fn ready_with_policy_guard(
        client: Arc<reqwest::Client>,
        guard: PoolTlsPolicyGuard,
    ) -> Self {
        let mut slot = Self::ready(client);
        slot.policy_guard = Some(guard);
        slot
    }

    /// Defer construction until a caller first asks for the client.
    pub fn deferred() -> Self {
        Self {
            inner: LazyHttpClientInner::Static(StaticSlot {
                cell: OnceLock::new(),
                fallback: OnceLock::new(),
            }),
            policy_guard: None,
        }
    }

    /// Defer HTTP client construction while carrying a live [`PoolTlsPolicyGuard`] (for example on
    /// a gRPC `InferencePool` worker whose policy freshness still gates engine connections).
    pub fn deferred_with_policy_guard(guard: PoolTlsPolicyGuard) -> Self {
        Self {
            inner: LazyHttpClientInner::Static(StaticSlot {
                cell: OnceLock::new(),
                fallback: OnceLock::new(),
            }),
            policy_guard: Some(guard),
        }
    }

    pub(crate) fn set_policy_guard(&mut self, guard: PoolTlsPolicyGuard) {
        self.policy_guard = Some(guard);
    }

    pub(crate) fn with_policy_guard(&self, guard: PoolTlsPolicyGuard) -> Self {
        let inner = match &self.inner {
            LazyHttpClientInner::Cached(slot) => {
                let current = slot.current.load_full();
                LazyHttpClientInner::Cached(CachedSlot {
                    cache: Arc::clone(&slot.cache),
                    pool_config: slot.pool_config.clone(),
                    http2: slot.http2,
                    current: ArcSwap::new(current),
                    refresh_state: Mutex::new(None),
                })
            }
            LazyHttpClientInner::Static(slot) => {
                let cell = OnceLock::new();
                if let Some(client) = slot.cell.get() {
                    let _ = cell.set(Arc::clone(client));
                }
                let fallback = OnceLock::new();
                if let Some(res) = slot.fallback.get() {
                    let _ = fallback.set(res.clone());
                }
                LazyHttpClientInner::Static(StaticSlot { cell, fallback })
            }
        };
        Self {
            inner,
            policy_guard: Some(guard),
        }
    }

    /// Live `InferencePool` TLS policy guard attached to this slot, if any.
    pub fn policy_guard(&self) -> Option<&PoolTlsPolicyGuard> {
        self.policy_guard.as_ref()
    }

    /// Whether this slot's attached `InferencePool` TLS policy (if any) still matches the active
    /// policy in [`PoolBackendTlsRegistry`](super::backend_tls::PoolBackendTlsRegistry).
    pub fn is_policy_current(&self) -> bool {
        self.policy_guard
            .as_ref()
            .is_none_or(PoolTlsPolicyGuard::is_current)
    }

    pub(crate) fn same_transport(&self, other: &Self) -> bool {
        use LazyHttpClientInner as I;
        match (&self.inner, &other.inner) {
            (I::Cached(a), I::Cached(b)) => {
                a.http2 == b.http2
                    && Arc::ptr_eq(&a.current.load().client, &b.current.load().client)
            }
            (I::Static(a), I::Static(b)) => {
                let a = a.cell.get().filter(|_| a.fallback.get().is_none());
                let b = b.cell.get().filter(|_| b.fallback.get().is_none());
                (a.is_none() && b.is_none()) || a.zip(b).is_some_and(|(a, b)| Arc::ptr_eq(a, b))
            }
            _ => false,
        }
    }

    #[cfg(test)]
    pub(crate) fn unbuildable() -> Self {
        let slot = StaticSlot {
            cell: OnceLock::new(),
            fallback: OnceLock::new(),
        };
        let _ = slot.fallback(|| Err(NO_CLIENT.to_string()));
        Self {
            inner: LazyHttpClientInner::Static(slot),
            policy_guard: None,
        }
    }

    /// Whether a client has been materialized in this slot (cache-backed or already built).
    pub fn is_initialized(&self) -> bool {
        match &self.inner {
            LazyHttpClientInner::Cached(_) => true,
            LazyHttpClientInner::Static(slot) => slot.cell.get().is_some(),
        }
    }

    /// Whether the client is still unbuilt (test-only observation of laziness).
    #[cfg(any(test, feature = "test-util"))]
    pub fn cell_is_empty(&self) -> bool {
        !self.is_initialized()
    }

    /// Panics: where no fallback client builds at all, at every ask, with the cause the slot kept
    /// from its one build.
    pub fn client(&self) -> Arc<reqwest::Client> {
        self.init(fallback_client)
    }

    /// An ask inside a loop, and an ask whose answer already names a failure, take this one, so a
    /// slot that cannot build ends no loop and fails no call by a panic.
    pub(crate) fn try_client(&self) -> Result<Arc<reqwest::Client>, &str> {
        if !self.is_policy_current() {
            return Err(STALE_POOL_TLS_POLICY);
        }
        self.try_init(fallback_client)
    }

    /// A strong handle to the client if one was materialized, for a replacement worker or caller to
    /// adopt.
    pub fn handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        match &self.inner {
            LazyHttpClientInner::Cached(slot) => Some(slot.client()),
            LazyHttpClientInner::Static(slot) => slot.cell.get().map(Arc::clone),
        }
    }

    #[expect(
        clippy::panic,
        reason = "the accessor's form admits no error: where no client builds at all it panics, as its doc says"
    )]
    fn init(
        &self,
        build: impl FnOnce() -> Result<reqwest::Client, String>,
    ) -> Arc<reqwest::Client> {
        match &self.inner {
            LazyHttpClientInner::Cached(slot) => slot.client(),
            LazyHttpClientInner::Static(slot) => {
                Arc::clone(slot.cell.get_or_init(|| match slot.fallback(build) {
                    Ok(client) => Arc::clone(client),
                    Err(cause) => panic!("{cause}"),
                }))
            }
        }
    }

    fn try_init(
        &self,
        build: impl FnOnce() -> Result<reqwest::Client, String>,
    ) -> Result<Arc<reqwest::Client>, &str> {
        match &self.inner {
            LazyHttpClientInner::Cached(slot) => Ok(slot.client()),
            LazyHttpClientInner::Static(slot) => {
                if let Some(client) = slot.cell.get() {
                    return Ok(Arc::clone(client));
                }
                let client = slot.fallback(build)?;
                Ok(Arc::clone(slot.cell.get_or_init(|| Arc::clone(client))))
            }
        }
    }
}

/// Only removes native roots on platforms using the file-based verifier; Apple, Windows and Android
/// ignore `SSL_CERT_FILE` and `SSL_CERT_DIR`.
#[cfg(any(test, feature = "test-util"))]
pub mod no_root_store {
    use std::process::Command;

    /// Names the case a child-body test runs; unset in the parent process, where the child-body
    /// tests return at once.
    pub const CASE: &str = "SMG_TEST_NO_ROOT_STORE_CASE";

    /// The libtest name of `test` in `module` (a `module_path!()`, which carries the crate name
    /// libtest leaves out).
    pub fn test_name(module: &str, test: &str) -> String {
        let module = module.split_once("::").map_or(module, |(_, rest)| rest);
        format!("{module}::{test}")
    }

    /// Run `test` in a child process whose platform verifier finds no root certificate, and assert
    /// that it ran and passed.
    #[expect(
        clippy::expect_used,
        reason = "test support: a setup that fails must fail the test that called it"
    )]
    pub fn run(test: &str, case: &str) {
        let dir =
            std::env::temp_dir().join(format!("smg-no-root-store-{}-{case}", std::process::id()));
        let empty_dir = dir.join("certs");
        std::fs::create_dir_all(&empty_dir).expect("temp dir");
        let empty_bundle = dir.join("empty.pem");
        std::fs::write(&empty_bundle, b"").expect("empty bundle");

        let output = Command::new(std::env::current_exe().expect("test binary"))
            .args([test, "--exact", "--test-threads=1"])
            .env(CASE, case)
            .env("SSL_CERT_FILE", &empty_bundle)
            .env("SSL_CERT_DIR", &empty_dir)
            .output()
            .expect("run the child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "child test {test} ({case}) failed:\n{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // A name that matches no test also exits with success: the child must have run the one
        // case it was sent for.
        assert!(
            stdout.contains("test result: ok. 1 passed;"),
            "child test {test} ({case}) ran no test:\n{stdout}"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::connection::client_factory::http_client_builder;

    fn settings() -> WorkerHttpClientSettings {
        WorkerHttpClientSettings {
            client_identity: None,
            ca_certificates: Vec::new(),
            upstream_http2: false,
            request_timeout_secs: 1800,
            pool_idle_timeout_secs: 3,
        }
    }

    fn cache(settings: WorkerHttpClientSettings) -> WorkerHttpClientCache {
        WorkerHttpClientCache::new(settings)
    }

    fn http2_cache() -> WorkerHttpClientCache {
        cache(WorkerHttpClientSettings {
            upstream_http2: true,
            ..settings()
        })
    }

    fn self_signed_identity_pem() -> Vec<u8> {
        use openssl::{
            asn1::Asn1Time,
            hash::MessageDigest,
            pkey::PKey,
            rsa::Rsa,
            x509::{X509NameBuilder, X509},
        };

        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", "test-client").unwrap();
        let name = name.build();
        let mut builder = X509::builder().unwrap();
        builder.set_version(2).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(&name).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(1).unwrap())
            .unwrap();
        builder.sign(&key, MessageDigest::sha256()).unwrap();
        let mut pem = builder.build().to_pem().unwrap();
        pem.extend(key.private_key_to_pem_pkcs8().unwrap());
        pem
    }

    fn said_once(lines: &[&str], text: &str) -> Result<String, String> {
        let said: Vec<&str> = lines
            .iter()
            .copied()
            .filter(|line| line.contains(text))
            .collect();
        match said.as_slice() {
            [line] => Ok((*line).to_string()),
            _ => Err(format!("{} lines hold {text:?}: {said:#?}", said.len())),
        }
    }

    #[test]
    #[tracing_test::traced_test]
    fn child_builds_without_native_roots() {
        let Ok(case) = std::env::var(no_root_store::CASE) else {
            return;
        };
        match case.as_str() {
            "fallback" => {
                let asked = LazyHttpClient::deferred();
                asked
                    .try_client()
                    .expect("the crate's own ask builds a client with no root store");
                let handed = LazyHttpClient::deferred();
                let client = handed.client();
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("a runtime");
                runtime.block_on(async {
                    let url = spawn_echo_server().await;
                    for client in [asked.client(), client] {
                        let answer = client.get(&url).send().await.expect("a plaintext answer");
                        assert_eq!(answer.text().await.expect("body"), "ok");
                    }
                });
                logs_assert(|lines: &[&str]| {
                    let warning = said_once(lines, "runs without a root store")?;
                    for part in [
                        "WARN",
                        FALLBACK,
                        "No CA certificates were loaded",
                        "carries no TLS setting",
                        "restart the process",
                    ] {
                        if !warning.contains(part) {
                            return Err(format!("{part:?} missing: {warning}"));
                        }
                    }
                    Ok(())
                });
            }
            "unbuilt" => {
                use rustls::crypto::{ring, CryptoProvider};

                // The provider is the process's: the arm runs in a child that runs this one case.
                assert!(
                    std::env::args().any(|argument| argument == "--exact"),
                    "this arm installs a TLS provider: it runs in a child of its own"
                );
                let no_suite = CryptoProvider {
                    cipher_suites: Vec::new(),
                    ..ring::default_provider()
                };
                assert!(
                    no_suite.install_default().is_ok(),
                    "the child's first provider"
                );
                http_client_builder()
                    .build()
                    .expect_err("the first try builds no client with no cipher suite");
                let second = http_client_builder()
                    .tls_certs_only(std::iter::empty())
                    .build()
                    .expect_err("the second try builds none either");
                let expected = format!("Failed to create {FALLBACK}: {}", describe(&second));

                let own_first = LazyHttpClient::deferred();
                assert_eq!(own_first.try_client().err(), Some(expected.as_str()));
                assert_eq!(own_first.try_client().err(), Some(expected.as_str()));
                assert_eq!(panic_of(|| own_first.client()), expected);

                let public_first = LazyHttpClient::deferred();
                let panicked = panic_of(|| public_first.client());
                assert!(panicked.contains(FALLBACK), "{panicked}");
                assert_eq!(panic_of(|| public_first.client()), panicked);
                assert_eq!(public_first.try_client().err(), Some(panicked.as_str()));

                for slot in [&own_first, &public_first] {
                    assert!(slot.cell_is_empty());
                    assert!(slot.handle_if_initialized().is_none());
                }
                logs_assert(|lines: &[&str]| {
                    let error = said_once(lines, "is not tried again")?;
                    if ["ERROR", expected.as_str(), "restart the process"]
                        .iter()
                        .all(|part| error.contains(part))
                    {
                        Ok(())
                    } else {
                        Err(format!("no error with the cause: {error}"))
                    }
                });
            }
            "handed" => {
                let client = build_client(http_client_builder, false, "the case's client")
                    .expect("a client with no root store");
                let slot = LazyHttpClient::ready(Arc::new(client));
                let read = slot.client();
                let asked = slot.try_client().expect("the client it was handed");
                assert!(Arc::ptr_eq(&read, &asked));
                logs_assert(|lines: &[&str]| {
                    said_once(lines, "the case's client")?;
                    match lines.iter().find(|line| line.contains(FALLBACK)) {
                        None => Ok(()),
                        Some(line) => Err(format!("a fallback client was built: {line}")),
                    }
                });
            }
            "plaintext" => {
                cache(settings())
                    .get(&HttpPoolConfig::default(), false)
                    .expect("a plaintext worker client needs no root store");
            }
            "tls" => {
                let error = cache(WorkerHttpClientSettings {
                    client_identity: Some(self_signed_identity_pem()),
                    ..settings()
                })
                .get(&HttpPoolConfig::default(), false)
                .expect_err("a client identity needs a root store");
                assert!(
                    error.contains("No CA certificates were loaded"),
                    "cause missing: {error}"
                );
                assert!(error.contains("SSL_CERT_FILE"), "hint missing: {error}");
            }
            other => panic!("unknown case {other}"),
        }
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn plaintext_worker_clients_build_without_a_native_root_store() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "plaintext",
        );
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn a_missing_root_store_is_named_when_tls_is_configured() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "tls",
        );
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn a_fallback_client_builds_without_a_native_root_store_and_warns_once() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "fallback",
        );
    }

    #[test]
    fn slots_that_cannot_build_write_one_error_a_process() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "unbuilt",
        );
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn a_slot_handed_a_client_builds_no_fallback_client() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "handed",
        );
    }

    fn panic_of<T: std::fmt::Debug>(ask: impl FnOnce() -> T) -> String {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ask));
        let payload = caught.expect_err("the ask panics where no client builds");
        payload
            .downcast_ref::<String>()
            .expect("a panic with a formatted text")
            .clone()
    }

    #[test]
    fn a_slot_that_cannot_build_keeps_the_cause_of_its_one_build() {
        use std::sync::atomic::AtomicUsize;

        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        fn counted() -> Result<reqwest::Client, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            Err(NO_CLIENT.to_string())
        }

        let asked_first = LazyHttpClient::deferred();
        assert_eq!(asked_first.try_init(counted).err(), Some(NO_CLIENT));
        assert_eq!(asked_first.try_init(counted).err(), Some(NO_CLIENT));
        assert_eq!(panic_of(|| asked_first.init(counted)), NO_CLIENT);
        assert_eq!(asked_first.try_client().err(), Some(NO_CLIENT));
        assert_eq!(panic_of(|| asked_first.client()), NO_CLIENT);
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1, "five asks, one build");

        let handed_first = LazyHttpClient::deferred();
        assert_eq!(panic_of(|| handed_first.init(counted)), NO_CLIENT);
        assert_eq!(panic_of(|| handed_first.init(counted)), NO_CLIENT);
        assert_eq!(handed_first.try_init(counted).err(), Some(NO_CLIENT));
        assert_eq!(panic_of(|| handed_first.client()), NO_CLIENT);
        assert_eq!(handed_first.try_client().err(), Some(NO_CLIENT));
        assert_eq!(
            BUILDS.load(Ordering::SeqCst),
            2,
            "the second slot's one build"
        );

        for slot in [&asked_first, &handed_first] {
            assert!(slot.cell_is_empty());
            assert!(slot.handle_if_initialized().is_none());
        }
    }

    #[test]
    fn a_slot_built_by_the_crates_own_ask_hands_its_client_on() {
        let slot = LazyHttpClient::deferred();
        assert!(slot.handle_if_initialized().is_none());
        let asked = slot.try_client().expect("a client");
        assert!(!slot.cell_is_empty());
        let adopted = slot.handle_if_initialized().expect("the slot's client");
        assert!(Arc::ptr_eq(&asked, &adopted));
        assert!(Arc::ptr_eq(&asked, &slot.client()));

        let handed = LazyHttpClient::ready(Arc::clone(&adopted));
        let read = handed.try_client().expect("the client it was handed");
        assert!(Arc::ptr_eq(&read, &adopted));
    }

    #[tokio::test]
    async fn the_fallback_client_sends_the_factorys_headers() {
        let url = spawn_echo_server().await.replace("/probe", "/coding");
        let slot = LazyHttpClient::deferred();
        let answer = slot.client().get(&url).send().await.expect("an answer");
        assert_eq!(answer.text().await.expect("body"), "identity");
    }

    async fn spawn_redirect_target() -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let reached = Arc::new(AtomicUsize::new(0));
        let keyed = Arc::new(AtomicUsize::new(0));
        let (counted, keys) = (Arc::clone(&reached), Arc::clone(&keyed));
        let app = axum::Router::new().fallback(move |headers: http::HeaderMap| {
            let (counted, keys) = (Arc::clone(&counted), Arc::clone(&keys));
            async move {
                counted.fetch_add(1, Ordering::SeqCst);
                if headers.contains_key("x-api-key") {
                    keys.fetch_add(1, Ordering::SeqCst);
                }
                "reached"
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the redirect target");
        let addr = listener.local_addr().expect("redirect target address");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("redirect target serve");
        });
        (format!("http://{addr}/target"), reached, keyed)
    }

    async fn spawn_redirect(status: http::StatusCode, target: String) -> String {
        let app = axum::Router::new().fallback(move || {
            let target = target.clone();
            async move { (status, [(http::header::LOCATION, target)]) }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the redirecting server");
        let addr = listener.local_addr().expect("redirecting server address");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("redirecting serve");
        });
        format!("http://{addr}/moved")
    }

    #[tokio::test]
    async fn a_redirect_answer_reaches_the_caller_and_is_not_followed() {
        let (target, reached, _) = spawn_redirect_target().await;
        let moved = spawn_redirect(http::StatusCode::TEMPORARY_REDIRECT, target).await;
        let cached = cache(settings())
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let slot = LazyHttpClient::deferred();
        for client in [cached, slot.client()] {
            let answer = client.get(&moved).send().await.expect("an answer");
            assert_eq!(answer.status(), http::StatusCode::TEMPORARY_REDIRECT);
        }
        assert_eq!(reached.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_key_header_does_not_reach_the_address_a_redirect_names() {
        let (target, _, keyed) = spawn_redirect_target().await;
        let moved = spawn_redirect(http::StatusCode::PERMANENT_REDIRECT, target).await;
        let client = cache(settings())
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let answer = client
            .post(&moved)
            .header("x-api-key", "the gateway key")
            .body("{}")
            .send()
            .await
            .expect("an answer");
        assert_eq!(answer.status(), http::StatusCode::PERMANENT_REDIRECT);
        assert_eq!(keyed.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn the_builder_for_workers_and_upstreams_follows_no_redirect() {
        let (target, reached, _) = spawn_redirect_target().await;
        let moved = spawn_redirect(http::StatusCode::FOUND, target).await;
        let client = worker_client_builder().build().expect("client");
        let answer = client.get(&moved).send().await.expect("an answer");
        assert_eq!(answer.status(), http::StatusCode::FOUND);
        assert_eq!(reached.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn first_asks_at_once_run_one_build() {
        use std::sync::atomic::AtomicUsize;

        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        static RELEASED: (Mutex<bool>, std::sync::Condvar) =
            (Mutex::new(false), std::sync::Condvar::new());
        fn held() -> Result<reqwest::Client, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            let (released, wake) = &RELEASED;
            let released = released.lock().expect("the release flag");
            drop(
                wake.wait_while(released, |released| !*released)
                    .expect("the release flag"),
            );
            fallback_client()
        }

        let slot = LazyHttpClient::deferred();
        let asking = AtomicUsize::new(0);
        let clients: Vec<usize> = std::thread::scope(|scope| {
            let asks = [true, false, false].map(|handed| {
                let (slot, asking) = (&slot, &asking);
                scope.spawn(move || {
                    asking.fetch_add(1, Ordering::SeqCst);
                    let client: Arc<reqwest::Client> = if handed {
                        slot.init(held)
                    } else {
                        slot.try_init(held)
                            .expect("the held build ends with a client")
                    };
                    Arc::as_ptr(&client) as usize
                })
            });
            while asking.load(Ordering::SeqCst) < 3 || BUILDS.load(Ordering::SeqCst) == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            std::thread::sleep(Duration::from_millis(100));
            *RELEASED.0.lock().expect("the release flag") = true;
            RELEASED.1.notify_all();
            asks.map(|ask| ask.join().expect("an ask")).to_vec()
        });
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
        assert!(clients.iter().all(|client| *client == clients[0]));
        let kept = slot.handle_if_initialized().expect("the slot holds it");
        assert_eq!(Arc::as_ptr(&kept) as usize, clients[0]);
    }

    #[test]
    fn the_two_tries_hand_the_first_error_on_unspelled() {
        use std::{fmt, sync::atomic::AtomicUsize};

        static SPELLED: AtomicUsize = AtomicUsize::new(0);
        #[derive(Debug)]
        struct NoRoots;
        impl fmt::Display for NoRoots {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                SPELLED.fetch_add(1, Ordering::SeqCst);
                f.write_str("no roots")
            }
        }
        impl std::error::Error for NoRoots {}

        let tries = AtomicUsize::new(0);
        let build = |_: reqwest::ClientBuilder| match tries.fetch_add(1, Ordering::SeqCst) {
            0 => Err(NoRoots),
            second => Ok(second),
        };
        let (built, first) = two_tries(http_client_builder, false, "a client of the case", build)
            .expect("the second try builds");
        assert_eq!(built, 1, "the second try's answer");
        assert!(first.is_some(), "the first try's error comes with it");
        assert_eq!(SPELLED.load(Ordering::SeqCst), 0, "nobody spelled it out");
    }

    async fn spawn_echo_server() -> String {
        let app = axum::Router::new()
            .route("/probe", axum::routing::get(|| async { "ok" }))
            .route(
                "/coding",
                axum::routing::get(|headers: http::HeaderMap| async move {
                    let accepted = headers.get(http::header::ACCEPT_ENCODING);
                    accepted.map_or_else(String::new, |coding| {
                        String::from_utf8_lossy(coding.as_bytes()).into_owned()
                    })
                }),
            )
            .route(
                "/hang",
                axum::routing::get(|| async {
                    std::future::pending::<()>().await;
                    "late"
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind echo server");
        let addr = listener.local_addr().expect("echo server address");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("echo serve");
        });
        format!("http://{addr}/probe")
    }

    #[test]
    fn connect_timeout_stays_below_the_request_timeout() {
        assert_eq!(connect_timeout_secs_below(10, 1800), 10);
        assert_eq!(connect_timeout_secs_below(10, 2), 1);
        assert_eq!(connect_timeout_secs_below(3, 2), 1);
        assert_eq!(connect_timeout_secs_below(10, 1), 1, "the floor");
        assert_eq!(connect_timeout_secs_below(10, 0), 1, "the floor");
        assert_eq!(connect_timeout_secs_below(10, 11), 10);
        assert_eq!(connect_timeout_secs_below(10, 10), 9);
        let floor = cache(WorkerHttpClientSettings {
            request_timeout_secs: 1,
            ..settings()
        });
        assert_eq!(
            floor
                .key(
                    &HttpPoolConfig {
                        timeout_secs: Some(1),
                        ..Default::default()
                    },
                    false
                )
                .connect_timeout_secs,
            1
        );
        let short = cache(WorkerHttpClientSettings {
            request_timeout_secs: 2,
            ..settings()
        });
        assert_eq!(
            short
                .key(&HttpPoolConfig::default(), false)
                .connect_timeout_secs,
            1
        );
        assert_eq!(
            short
                .key(
                    &HttpPoolConfig {
                        timeout_secs: Some(30),
                        ..Default::default()
                    },
                    false
                )
                .connect_timeout_secs,
            DEFAULT_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(
            short
                .key(
                    &HttpPoolConfig {
                        connect_timeout_secs: Some(3),
                        ..Default::default()
                    },
                    false
                )
                .connect_timeout_secs,
            1
        );
        let long = cache(WorkerHttpClientSettings {
            request_timeout_secs: 1800,
            ..settings()
        });
        let key = long.key(&HttpPoolConfig::default(), false);
        assert_eq!(
            (key.connect_timeout_secs, key.timeout_secs),
            (DEFAULT_CONNECT_TIMEOUT_SECS, 1800)
        );
    }

    #[test]
    fn pool_idle_timeout_keeps_zero_unbounded_and_caps_the_rest() {
        assert_eq!(pool_idle_timeout(0), None, "zero keeps idle connections");
        assert_eq!(pool_idle_timeout(5), Some(Duration::from_secs(5)));
        assert_eq!(pool_idle_timeout(u64::MAX), Some(MAX_POOL_IDLE_TIMEOUT));
    }

    #[test]
    fn same_effective_config_shares_one_client() {
        let cache = cache(settings());
        let a = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let b = cache
            .get(
                &HttpPoolConfig {
                    connect_timeout_secs: Some(DEFAULT_CONNECT_TIMEOUT_SECS),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn client_level_override_gets_its_own_client() {
        let cache = cache(settings());
        let default = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let overridden = cache
            .get(
                &HttpPoolConfig {
                    connect_timeout_secs: Some(3),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert!(!Arc::ptr_eq(&default, &overridden));
        let again = cache
            .get(
                &HttpPoolConfig {
                    connect_timeout_secs: Some(3),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert!(Arc::ptr_eq(&overridden, &again));
    }

    #[test]
    fn pool_defaults_follow_router_upstream_settings() {
        let cache = cache(WorkerHttpClientSettings {
            pool_idle_timeout_secs: 7,
            request_timeout_secs: 90,
            ..settings()
        });
        let default = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let explicit = cache
            .get(
                &HttpPoolConfig {
                    pool_idle_timeout_secs: Some(7),
                    timeout_secs: Some(90),
                    pool_max_idle_per_host: Some(DEFAULT_POOL_MAX_IDLE_PER_HOST),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert!(Arc::ptr_eq(&default, &explicit));
        let other_timeout = cache
            .get(
                &HttpPoolConfig {
                    timeout_secs: Some(91),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert!(!Arc::ptr_eq(&default, &other_timeout));
    }

    #[test]
    fn http_version_buckets_are_distinct_clients() {
        let cache = http2_cache();
        let h1 = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let h2 = cache.get(&HttpPoolConfig::default(), true).expect("client");
        assert!(!Arc::ptr_eq(&h1, &h2));
        let h2_again = cache.get(&HttpPoolConfig::default(), true).expect("client");
        assert!(Arc::ptr_eq(&h2, &h2_again));
    }

    #[test]
    fn entry_lives_exactly_as_long_as_worker_handles() {
        let cache = cache(settings());
        let handle = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let probe = Arc::downgrade(&handle);
        let worker_a = LazyHttpClient::ready(handle.clone());
        let worker_b = LazyHttpClient::ready(handle);

        drop(worker_a);
        assert!(
            probe.upgrade().is_some(),
            "entry survives while another worker holds it"
        );

        drop(worker_b);
        assert!(
            probe.upgrade().is_none(),
            "last worker drop releases the entry"
        );

        let rebuilt = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        assert!(probe.upgrade().is_none());
        assert_eq!(cache.cached_len(), 1);
        drop(rebuilt);
    }

    #[test]
    fn dead_entries_are_pruned_on_insert() {
        let cache = cache(settings());
        let dropped = cache
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        drop(dropped);

        let _live = cache
            .get(
                &HttpPoolConfig {
                    connect_timeout_secs: Some(3),
                    ..Default::default()
                },
                false,
            )
            .expect("client");
        assert_eq!(cache.cached_len(), 1);
    }

    #[tokio::test]
    async fn the_largest_idle_timeout_leaves_the_pools_sweeper_running() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static PANICS_ON_THIS_THREAD: AtomicUsize = AtomicUsize::new(0);
        let url = spawn_echo_server().await;
        let this_thread = std::thread::current().id();
        // The runtime catches a task's panic, so count panics in the hook: a current-thread
        // runtime polls the sweeper on this thread.
        let previous = Arc::new(std::panic::take_hook());
        let forward = Arc::clone(&previous);
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().id() == this_thread {
                PANICS_ON_THIS_THREAD.fetch_add(1, Ordering::SeqCst);
            }
            forward(info);
        }));

        let client = cache(settings())
            .get(
                &HttpPoolConfig {
                    pool_idle_timeout_secs: Some(u64::MAX),
                    ..HttpPoolConfig::default()
                },
                false,
            )
            .expect("client");
        let resp = client.get(&url).send().await.expect("response");
        assert_eq!(resp.text().await.expect("body"), "ok");
        tokio::time::sleep(Duration::from_millis(100)).await;

        std::panic::set_hook(Box::new(move |info| previous(info)));
        assert_eq!(
            PANICS_ON_THIS_THREAD.load(Ordering::SeqCst),
            0,
            "a task of this client panicked"
        );
    }

    #[tokio::test]
    async fn per_request_timeout_overrides_client_default() {
        let url = spawn_echo_server().await;
        // Aim at the hanging route: a fast local response can otherwise win the race against a
        // zero-duration timer.
        let hang_url = url.replace("/probe", "/hang");
        let client = cache(WorkerHttpClientSettings {
            request_timeout_secs: 0,
            ..settings()
        })
        .get(&HttpPoolConfig::default(), false)
        .expect("client");
        let err = client
            .get(&hang_url)
            .send()
            .await
            .expect_err("default applies");
        assert!(err.is_timeout());
        let resp = client
            .get(&url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .expect("per-request timeout wins");
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    #[tokio::test]
    async fn http2_bucket_speaks_h2c_prior_knowledge() {
        let url = spawn_echo_server().await;
        let client = http2_cache()
            .get(&HttpPoolConfig::default(), true)
            .expect("client");
        let resp = client.get(&url).send().await.expect("h2c request");
        assert_eq!(resp.version(), http::Version::HTTP_2);
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    #[tokio::test]
    async fn http1_bucket_stays_http1_under_upstream_http2() {
        let url = spawn_echo_server().await;
        let client = http2_cache()
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let resp = client.get(&url).send().await.expect("h1 request");
        assert_eq!(resp.version(), http::Version::HTTP_11);
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    #[tokio::test]
    async fn default_worker_client_stays_http1() {
        let url = spawn_echo_server().await;
        let client = cache(settings())
            .get(&HttpPoolConfig::default(), false)
            .expect("client");
        let resp = client.get(&url).send().await.expect("h1 request");
        assert_eq!(resp.version(), http::Version::HTTP_11);
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    fn self_signed_cert_and_key(cn: &str) -> (Vec<u8>, Vec<u8>) {
        use openssl::{
            asn1::Asn1Time,
            hash::MessageDigest,
            pkey::PKey,
            rsa::Rsa,
            x509::{X509NameBuilder, X509},
        };

        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509::builder().unwrap();
        builder.set_version(2).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(&name).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(1).unwrap())
            .unwrap();
        builder.sign(&key, MessageDigest::sha256()).unwrap();
        let cert_pem = builder.build().to_pem().unwrap();
        let key_pem = key.private_key_to_pem_pkcs8().unwrap();
        (cert_pem, key_pem)
    }

    fn combine_pem(mut cert: Vec<u8>, key: &[u8]) -> Vec<u8> {
        if !cert.ends_with(b"\n") {
            cert.push(b'\n');
        }
        cert.extend_from_slice(key);
        cert
    }

    #[test]
    fn reload_tls_bumps_generation_refreshes_slots_and_drains_old_pool() {
        use crate::{
            connection::engine::NoConnector,
            identity::{basic::Worker, builder::BasicWorkerBuilder},
        };

        let (cert_a, key_a) = self_signed_cert_and_key("client-a");
        let (cert_b, key_b) = self_signed_cert_and_key("client-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let id_b = combine_pem(cert_b.clone(), &key_b);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a.clone()),
            ca_certificates: vec![cert_a.clone()],
            ..settings()
        });
        assert_eq!(cache.tls_generation(), 0);

        let slot_1 = Arc::new(
            cache
                .slot(&HttpPoolConfig::default(), false)
                .expect("slot 1"),
        );
        let slot_2 = cache
            .slot(&HttpPoolConfig::default(), false)
            .expect("slot 2");
        let worker_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::<NoConnector>::new("https://worker-a:8000")
                .http_client_slot(Arc::clone(&slot_1))
                .build(),
        );
        let carried: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::<NoConnector>::carrying(&worker_a).build());

        let old_client = worker_a.http_client();
        assert!(Arc::ptr_eq(&old_client, &slot_2.client()));
        assert!(Arc::ptr_eq(&old_client, &carried.http_client()));
        let old_probe = Arc::downgrade(&old_client);

        let changed = cache
            .reload_tls(Some(id_a), vec![cert_a])
            .expect("unchanged reload");
        assert!(!changed);
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&old_client, &worker_a.http_client()));

        let changed = cache
            .reload_tls(Some(id_b), vec![cert_b])
            .expect("rotated reload");
        assert!(changed);
        assert_eq!(cache.tls_generation(), 1);

        let new_a = worker_a.http_client();
        let new_carried = carried.http_client();
        let new_slot_2 = slot_2.client();
        assert!(!Arc::ptr_eq(&old_client, &new_a));
        assert!(Arc::ptr_eq(&new_a, &new_carried));
        assert!(Arc::ptr_eq(&new_a, &new_slot_2));

        drop(old_client);
        assert!(
            old_probe.upgrade().is_none(),
            "old client pool must drain once every slot refreshes"
        );
        let _other = cache
            .get(
                &HttpPoolConfig {
                    connect_timeout_secs: Some(3),
                    ..Default::default()
                },
                false,
            )
            .expect("other client");
        assert_eq!(
            cache.cached_len(),
            2,
            "dead gen-0 entry must be pruned on next insert"
        );
    }

    #[test]
    fn reload_tls_rejects_invalid_and_mismatched_pem_fail_safe() {
        let (cert_a, key_a) = self_signed_cert_and_key("client-a");
        let (cert_b, _key_b) = self_signed_cert_and_key("client-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let mismatched = combine_pem(cert_b, &key_a);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a.clone()),
            ca_certificates: vec![cert_a.clone()],
            ..settings()
        });
        let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
        let initial = slot.client();

        assert!(cache
            .reload_tls(Some(b"not a pem".to_vec()), vec![cert_a.clone()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        assert!(cache
            .reload_tls(Some(mismatched), vec![cert_a.clone()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        assert!(cache
            .reload_tls(Some(id_a.clone()), vec![b"not a ca cert".to_vec()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        assert!(cache
            .reload_tls(Some(id_a), vec![b"   \n".to_vec()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));
    }

    #[test]
    fn reload_tls_accepts_multi_cert_ca_bundle() {
        let (cert_a, key_a) = self_signed_cert_and_key("ca-a");
        let (cert_b, _key_b) = self_signed_cert_and_key("ca-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let mut combined_ca = cert_a;
        combined_ca.push(b'\n');
        combined_ca.extend_from_slice(&cert_b);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a.clone()),
            ca_certificates: Vec::new(),
            ..settings()
        });
        let changed = cache
            .reload_tls(Some(id_a), vec![combined_ca])
            .expect("multi-cert CA bundle should load cleanly");
        assert!(changed);
        assert_eq!(cache.tls_generation(), 1);
    }

    #[test]
    fn reload_tls_rollback_a_b_a_does_not_reuse_retired_pool() {
        let (cert_a, key_a) = self_signed_cert_and_key("rollback-a");
        let (cert_b, key_b) = self_signed_cert_and_key("rollback-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let id_b = combine_pem(cert_b.clone(), &key_b);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a.clone()),
            ca_certificates: vec![cert_a.clone()],
            ..settings()
        });
        let slot_1 = cache
            .slot(&HttpPoolConfig::default(), false)
            .expect("slot 1");
        let slot_2 = cache
            .slot(&HttpPoolConfig::default(), false)
            .expect("slot 2");
        let gen0_client = slot_1.client();
        assert!(Arc::ptr_eq(&gen0_client, &slot_2.client()));

        assert!(cache
            .reload_tls(Some(id_b), vec![cert_b])
            .expect("rotate to B"));
        assert_eq!(cache.tls_generation(), 1);

        assert!(cache
            .reload_tls(Some(id_a), vec![cert_a])
            .expect("rollback to A"));
        assert_eq!(cache.tls_generation(), 2);

        let gen2_client = slot_2.client();
        assert!(
            !Arc::ptr_eq(&gen0_client, &gen2_client),
            "A->B->A rollback must not upgrade a still-draining retired pool"
        );
        assert!(Arc::ptr_eq(&gen2_client, &slot_1.client()));
    }

    #[test]
    fn reload_tls_rejects_corrupt_intermediate_cert_in_identity_chain() {
        let (cert_a, key_a) = self_signed_cert_and_key("chain-leaf");
        let id_a = combine_pem(cert_a.clone(), &key_a);

        let mut corrupt_chain = cert_a.clone();
        corrupt_chain.extend_from_slice(
            b"\n-----BEGIN CERTIFICATE-----\nZm9vYmFy\n-----END CERTIFICATE-----\n",
        );
        corrupt_chain.extend_from_slice(&key_a);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a),
            ca_certificates: vec![cert_a.clone()],
            ..settings()
        });
        let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
        let initial = slot.client();

        let err = cache
            .reload_tls(Some(corrupt_chain), vec![cert_a])
            .expect_err("corrupt intermediate cert must be rejected fail-closed");
        assert!(
            err.contains("certificate #1") || err.contains("client identity"),
            "unexpected error: {err}"
        );
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));
    }

    #[test]
    fn cached_slot_retries_after_transient_refresh_failure_backoff() {
        let (cert_a, key_a) = self_signed_cert_and_key("backoff-a");
        let (cert_b, key_b) = self_signed_cert_and_key("backoff-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let id_b = combine_pem(cert_b.clone(), &key_b);

        let cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a),
            ca_certificates: vec![cert_a],
            ..settings()
        });
        let slot = cache.slot(&HttpPoolConfig::default(), false).expect("slot");
        let gen0_client = slot.client();

        cache.inner.tls.store(Arc::new(HostTlsState::new(
            1,
            Some(b"not a valid pem".to_vec()),
            vec![],
        )));
        cache.inner.tls_generation.store(1, Ordering::Release);

        let LazyHttpClientInner::Cached(cached) = &slot.inner else {
            panic!("expected cached slot");
        };
        let t0 = Instant::now();
        let backoff = Duration::from_secs(5);
        let during_fault = cached.refresh_with_clock(|| t0, backoff);
        assert!(Arc::ptr_eq(&gen0_client, &during_fault));
        assert_eq!(
            cached.current.load().generation,
            0,
            "failed refresh must not advance installed client generation"
        );

        let t1 = t0 + backoff;
        let t2 = t1 + Duration::from_secs(6);
        let mut ticks = [t1, t2].into_iter();
        let slow_fault = cached.refresh_with_clock(
            || {
                ticks
                    .next()
                    .expect("expected pre-build and post-build clock reads")
            },
            backoff,
        );
        assert!(Arc::ptr_eq(&gen0_client, &slow_fault));
        assert!(
            ticks.next().is_none(),
            "failed retry must sample the clock both before and after the build"
        );

        cache
            .inner
            .tls
            .store(Arc::new(HostTlsState::new(1, Some(id_b), vec![cert_b])));

        let after_pre_build_window = cached.refresh_with_clock(|| t1 + backoff, backoff);
        assert!(Arc::ptr_eq(&gen0_client, &after_pre_build_window));
        assert_eq!(cached.current.load().generation, 0);

        let before_expiry =
            cached.refresh_with_clock(|| t2 + backoff - Duration::from_nanos(1), backoff);
        assert!(Arc::ptr_eq(&gen0_client, &before_expiry));
        assert_eq!(cached.current.load().generation, 0);

        let recovered = cached.refresh_with_clock(|| t2 + backoff, backoff);
        assert!(
            !Arc::ptr_eq(&gen0_client, &recovered),
            "slot must retry and install the generation-1 client once backoff elapses"
        );
        assert_eq!(cached.current.load().generation, 1);
        assert!(Arc::ptr_eq(&recovered, &slot.client()));
    }

    #[test]
    fn default_slot_does_not_create_arc_cycle_on_drop() {
        let (cert_a, key_a) = self_signed_cert_and_key("drop-a");
        let (cert_b, key_b) = self_signed_cert_and_key("drop-b");
        let id_a = combine_pem(cert_a.clone(), &key_a);
        let id_b = combine_pem(cert_b.clone(), &key_b);

        let client_cache = cache(WorkerHttpClientSettings {
            client_identity: Some(id_a),
            ca_certificates: vec![cert_a],
            ..settings()
        });
        let weak_inner = Arc::downgrade(&client_cache.inner);
        let slot = client_cache.default_slot().expect("build default slot");
        let weak_slot = Arc::downgrade(&slot);
        let client0 = slot.client();
        let weak_client0 = Arc::downgrade(&client0);

        assert!(client_cache
            .reload_tls(Some(id_b), vec![cert_b])
            .expect("reload_tls"));
        let client1 = slot.client();
        assert!(!Arc::ptr_eq(&client0, &client1));
        let weak_client1 = Arc::downgrade(&client1);

        drop(client0);
        drop(client1);
        drop(slot);
        drop(client_cache);

        assert!(
            weak_slot.upgrade().is_none(),
            "default_slot must be dropped when cache is dropped"
        );
        assert!(
            weak_inner.upgrade().is_none(),
            "WorkerHttpClientCacheInner must not leak via Arc cycle with default_slot"
        );
        assert!(
            weak_client0.upgrade().is_none(),
            "previous generation client must be dropped"
        );
        assert!(
            weak_client1.upgrade().is_none(),
            "latest generation client must be dropped"
        );
    }

    #[test]
    fn set_default_request_timeout_preserves_pinned_default_client() {
        let client_cache = cache(settings());
        let custom = cache(settings())
            .get(&HttpPoolConfig::default(), false)
            .expect("custom client");
        client_cache.pin_default_client(Arc::clone(&custom));

        client_cache.set_default_request_timeout_secs(42);
        let slot = client_cache.default_slot().expect("default slot");
        assert!(
            Arc::ptr_eq(&slot.client(), &custom),
            "pinned default client must be preserved across set_default_request_timeout_secs"
        );

        let unpinned = cache(settings());
        let before = unpinned.default_slot().expect("initial slot").client();
        unpinned.set_default_request_timeout_secs(42);
        let after = unpinned.default_slot().expect("rebuilt slot").client();
        assert!(
            !Arc::ptr_eq(&before, &after),
            "unpinned default slot should rebuild with updated timeout"
        );
    }
}
