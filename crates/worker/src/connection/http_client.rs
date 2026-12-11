//! Shared worker-directed HTTP clients.
//!
//! One `reqwest::Client` per distinct effective connection config instead of
//! one per worker: a uniform fleet shares a single connector, pool, and DNS
//! cache regardless of worker count.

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

/// Error message returned when an `https://` `InferencePool` worker's
/// `BackendTLSPolicy` has rotated or been removed since the worker's TLS client
/// was built.
pub const STALE_POOL_TLS_POLICY: &str =
    "InferencePool BackendTLSPolicy rotated or removed; stale worker TLS client invalidated";

/// Default pool settings for worker-directed HTTP clients.
const DEFAULT_POOL_MAX_IDLE_PER_HOST: usize = 500;
/// The connect timeout every gateway HTTP client starts from (the worker
/// clients and the shared external-provider client), clamped below the
/// request timeout by [`connect_timeout_secs_below`].
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 10;

/// The connect timeout a client may use under `request_timeout_secs`: the
/// requested `connect_timeout_secs`, clamped to one second below the request
/// timeout. A total timeout that runs out while the connect is still pending
/// reads as the request's own (`retry::is_request_timeout`: terminal for the
/// retry layer), so a host that has gone dark must fail as a connect timeout
/// first, which the retry layer routes around; with the defaults (10 s
/// against 1800 s) nothing changes. Whole seconds cannot go below one: a
/// request timeout of 1 s (or 0) keeps a 1 s connect timeout, and the two
/// timers race there. Every client the gateway builds with a request timeout
/// takes its connect timeout from here (the worker clients through
/// [`WorkerHttpClientCache`], the shared client for external providers in
/// the gateway's `AppContext::with_client`), so the two cannot drift.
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

/// Longest idle timeout a pool is given: thirty years, which no process
/// outlives. The pool's idle sweeper adds the timeout to the clock, and a sum
/// the clock cannot hold panics the sweeper's task.
const MAX_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

/// The idle timeout a pool is built with for a configured number of seconds:
/// zero keeps idle connections indefinitely, and a timeout longer than thirty
/// years is thirty years. Every client the gateway builds with an idle
/// timeout takes it from here (the worker clients through
/// [`WorkerHttpClientCache`], the shared client for external providers in
/// the gateway's `AppContext::with_client`), so the bound stands in one place.
pub fn pool_idle_timeout(secs: u64) -> Option<Duration> {
    (secs != 0).then(|| Duration::from_secs(secs).min(MAX_POOL_IDLE_TIMEOUT))
}

/// HTTP/2 tuning for the gateway's `--upstream-http2`, applied to every worker
/// client under the flag; only the prior-knowledge bucket forces h2 on
/// cleartext.
///
/// Multiplex everything to a worker over one HTTP/2 connection. The default
/// 64KB flow-control windows would let concurrent token streams throttle each
/// other, so start large and let the adaptive window take over; h2 PING
/// keepalives replace idle-connection churn and detect dead peers under
/// long-lived streams.
fn tune_http2(builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
    builder
        .http2_initial_stream_window_size(2 * 1024 * 1024)
        .http2_initial_connection_window_size(16 * 1024 * 1024)
        .http2_adaptive_window(true)
        .http2_keep_alive_interval(Duration::from_secs(30))
        .http2_keep_alive_timeout(Duration::from_secs(20))
        .http2_keep_alive_while_idle(true)
}

/// The `HttpPoolConfig` settings reqwest only honors client-wide, with the
/// host's defaults applied, plus the HTTP version spoken to the worker and the
/// active TLS digest.
#[derive(Debug, PartialEq, Eq, Hash)]
struct ClientKey {
    /// Below `timeout_secs` where whole seconds allow it
    /// ([`connect_timeout_secs_below`]): the connect phase times out as a
    /// connect failure, not as the request's own timeout, except under a 1 s
    /// request timeout, where the two timers race.
    connect_timeout_secs: u64,
    pool_max_idle_per_host: usize,
    /// `0` keeps idle connections indefinitely.
    pool_idle_timeout_secs: u64,
    /// Client default; a call site's `RequestBuilder::timeout` overrides it.
    timeout_secs: u64,
    /// HTTP/2 prior knowledge (h2c on cleartext, ALPN pinned to h2 on TLS).
    http2: bool,
    /// BLAKE3 digest of the TLS configuration in force: either a per-backend
    /// [`BackendTlsPolicyConfig::digest`] when `backend_tls_policy` is `true`,
    /// or the host-level TLS digest (`host_tls_digest`) when `false`.
    tls_digest: [u8; 32],
    /// Host-level TLS generation (`Some(generation)` for host-TLS clients,
    /// `None` for per-backend policies), preventing an A -> B -> A rollback
    /// from upgrading a still-draining retired pool from an earlier generation.
    tls_generation: Option<u64>,
    /// Distinguishes per-backend [`BackendTlsPolicyConfig`] entries (`true`)
    /// from host-level entries (`false`).
    backend_tls_policy: bool,
    /// Pinned backend socket addresses for `resolve_to_addrs` SNI dialing;
    /// empty for unpinned clients.
    pinned_addrs: Vec<SocketAddr>,
}

/// Host-level client identity and CA certificates for worker-directed HTTP
/// clients, replaced atomically on TLS hot reload.
struct HostTlsState {
    /// Monotonically increasing generation bumped on every accepted reload.
    generation: u64,
    /// Domain-separated BLAKE3 digest of `(client_identity, ca_certificates)`.
    digest: [u8; 32],
    /// PEM client certificate and key presented to workers, when set.
    client_identity: Option<Vec<u8>>,
    /// PEM CA certificate bundles trusted for worker connections.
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

/// Domain-separated BLAKE3 digest over the host's worker TLS identity and CA
/// bundles. Included in [`ClientKey`] so rotating certs/CAs builds a fresh
/// shared `reqwest::Client` while old pools drain.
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

/// What the host fixes for every worker-directed client, filled from its own
/// configuration. A worker's pool settings may replace the two timeouts.
pub struct WorkerHttpClientSettings {
    /// PEM client certificate and key presented to workers, when set.
    pub client_identity: Option<Vec<u8>>,
    /// PEM CA certificates trusted for worker connections.
    pub ca_certificates: Vec<Vec<u8>>,
    /// Whether every client is tuned for HTTP/2 upstreams.
    pub upstream_http2: bool,
    /// Total request timeout of a client, in seconds.
    pub request_timeout_secs: u64,
    /// Idle timeout of a pooled connection, in seconds; zero keeps idle
    /// connections indefinitely.
    pub pool_idle_timeout_secs: u64,
}

struct WorkerHttpClientCacheInner {
    upstream_http2: bool,
    request_timeout_secs: u64,
    pool_idle_timeout_secs: u64,
    tls: ArcSwap<HostTlsState>,
    /// Fast atomic mirror of `tls.generation` so live [`LazyHttpClient`] slots
    /// can detect a rotation with a single atomic load on the hot path.
    tls_generation: AtomicU64,
    /// Serializes [`WorkerHttpClientCache::reload_tls`] so concurrent reloads
    /// never race on generation bumps.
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

    /// Shared pool, timeout, TCP, and HTTP/2 settings applied to every client
    /// built by this cache.
    fn base_builder(&self, key: &ClientKey) -> reqwest::ClientBuilder {
        // Idle pooled connections must expire before the backend server's
        // keep-alive closes them (a common engine default: 5s), or checkout races
        // the server's FIN and non-idempotent sends fail.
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

        // Disable system proxies for all policy clients:
        // - reqwest clones the preconfigured rustls ClientConfig onto HTTPS
        //   proxy connections, which would present a backend mTLS identity and
        //   custom verifier during the proxy TLS handshake;
        // - for pinned clients, a proxy would receive `CONNECT <sni>:<port>`
        //   and resolve the name itself, bypassing the pin.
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

/// Cache of worker-directed HTTP clients, keyed by effective client-level
/// config (including the active TLS digest). Entries are weak: pool settings
/// can be worker-supplied, so a client lives exactly as long as some worker
/// holds its handle, dead entries are pruned on the next build, and
/// cardinality is bounded by live distinct configs — a churning fleet cannot
/// grow the map.
///
/// Host-level client identity and CA certificates can be rotated at runtime
/// via [`Self::reload_tls`]; workers created from [`Self::slot`] lazily
/// re-fetch shared clients on their next use while existing pools drain.
#[derive(Default)]
struct DefaultSlotState {
    pool_config: HttpPoolConfig,
    slot: Option<Arc<LazyHttpClient>>,
    pinned: bool,
}

#[derive(Clone)]
pub struct WorkerHttpClientCache {
    inner: Arc<WorkerHttpClientCacheInner>,
    /// Lazily materialized default probe slot (HTTP/1.1) shared by
    /// gateway-initiated probes so callers do not need to hold a separate slot
    /// field on `AppContext`. Kept outside [`WorkerHttpClientCacheInner`] so
    /// the cached slot's strong reference to `inner` cannot form an `Arc` cycle
    /// that leaks pools and TLS key material on drop.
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

    /// Current host-level TLS generation, incremented on each accepted
    /// [`Self::reload_tls`] that changes the active identity or CA bundles.
    pub fn tls_generation(&self) -> u64 {
        self.inner.tls_generation.load(Ordering::Acquire)
    }

    /// Validate and atomically replace the host-level worker TLS identity and
    /// CA certificates.
    ///
    /// Fails closed before mutating any state if the client identity PEM, any
    /// CA bundle PEM, or the resulting rustls client config is invalid
    /// (including mismatched cert/key pairs or empty CA bundles): the previous
    /// TLS config and live client pools remain in force.
    ///
    /// Returns `Ok(true)` if the TLS material changed and the generation was
    /// bumped, or `Ok(false)` if the validated material is byte-for-byte
    /// identical to what is already active.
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

        // Always validate every certificate PEM block (leaf, intermediates,
        // and CA bundles) and build a probe client (which checks cert/key
        // pairing in rustls) before swapping so invalid or mismatched files
        // never replace a working config.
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

        // Opportunistically drop already-dead entries from earlier generations.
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

    /// The shared client for a worker's effective pool config and HTTP
    /// version, rebuilt when no live worker holds it anymore.
    pub fn get(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
    ) -> Result<Arc<reqwest::Client>, String> {
        self.inner
            .get_with_generation(pool_config, http2)
            .map(|(_, client)| client)
    }

    /// A hot-reloadable [`LazyHttpClient`] bound to this cache for a worker's
    /// effective pool config and HTTP version.
    ///
    /// Materializes the initial shared client eagerly so configuration errors
    /// surface during registration, and lazily re-fetches from this cache on
    /// the next use whenever [`Self::reload_tls`] advances the generation.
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

    /// Lazily cached default hot-reloadable slot (HTTP/1.1) for
    /// non-worker-bound gateway probes (`/v1/models`, worker classification).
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

    /// Override the request timeout used by [`Self::default_slot`] (for
    /// example, when `AppContext::from_config` receives an explicit
    /// `request_timeout_secs` that differs from `RouterConfig::request_timeout_secs`),
    /// without altering worker-client defaults or pinned custom clients.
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

    /// Pin an explicitly supplied `reqwest::Client` as the default probe slot
    /// (for example, when an embedding caller passes a custom client via
    /// `AppContextBuilder::client`), bypassing config-driven TLS hot reloads
    /// on [`Self::default_slot`].
    pub fn pin_default_client(&self, client: Arc<reqwest::Client>) {
        let mut guard = self
            .default_slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.slot = Some(Arc::new(LazyHttpClient::ready(client)));
        guard.pinned = true;
    }

    /// The shared client for a worker's effective pool config, HTTP version,
    /// and per-backend TLS/mTLS policy, keyed by [`BackendTlsPolicyConfig::digest`].
    ///
    /// The returned client enforces HTTPS-only (`https_only(true)`), disables
    /// redirects (`Policy::none()`), and disables system proxies (`no_proxy()`),
    /// so direct `http://` URLs, HTTPS-to-HTTP downgrade redirects, and HTTPS
    /// proxy handshakes can never bypass the TLS policy or expose a backend
    /// mTLS client identity to an egress proxy.
    ///
    /// `reqwest` derives wire TLS SNI from the request URL host
    /// (`rustls::ClientConfig` cannot override it). Callers with DNS URLs whose
    /// host already matches [`BackendTlsPolicyConfig::sni_hostname`] (or
    /// policies without an SNI requirement) may use this method directly.
    /// Callers dialing IP-addressed endpoints (such as Kubernetes Pod IPs) that
    /// require wire SNI must use [`Self::get_or_build_with_tls_for_addrs`]
    /// together with [`BackendTlsPolicyConfig::sni_origin`].
    ///
    /// Rotating a CA bundle, client identity, SNI hostname, or SAN allowlist
    /// changes the digest and builds a new client without disrupting callers
    /// still holding the previous `Arc<reqwest::Client>`.
    pub fn get_or_build_with_tls(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
        tls: &BackendTlsPolicyConfig,
    ) -> Result<Arc<reqwest::Client>, String> {
        let key = self.inner.key(pool_config, http2, tls.digest(), None, true);
        self.inner.get_or_insert_with_tls(key, tls, &[])
    }

    /// The shared client for a worker's effective pool config, HTTP version,
    /// per-backend TLS/mTLS policy, and pinned backend socket address(es).
    ///
    /// Keyed by `(pool/http2 settings, tls.digest(), addrs)` so each pinned
    /// endpoint set has its own cache entry. Rejects, fail-closed:
    /// - an empty `addrs` slice,
    /// - a policy without [`BackendTlsPolicyConfig::sni_hostname`] (there is no
    ///   name to pin the addresses to, so the pin could never take effect),
    /// - a pinned address with port `0` or an `addrs` slice containing mixed
    ///   ports (`reqwest::ClientBuilder::resolve_to_addrs` uses the request
    ///   URL's explicit non-default port when present and otherwise keeps the
    ///   non-zero port from the pinned address, so every pinned address must
    ///   share one non-zero port and callers should pass `addrs[0].port()` to
    ///   [`BackendTlsPolicyConfig::sni_origin`]).
    ///
    /// This configures `reqwest::ClientBuilder::resolve_to_addrs(sni_hostname,
    /// addrs)` with system proxies disabled, so requests sent to
    /// [`BackendTlsPolicyConfig::sni_origin`] (`https://<sni_hostname>:<port>/...`)
    /// dial the pinned Pod IP(s) directly over TCP while presenting
    /// `sni_hostname` as the wire TLS SNI, even when `HTTPS_PROXY` is set.
    ///
    /// Like [`Self::get_or_build_with_tls`], the returned client enforces
    /// HTTPS-only, disables redirects, and disables system proxies.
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

    /// Effective cache key for test inspection.
    #[cfg(test)]
    fn key(&self, pool_config: &HttpPoolConfig, http2: bool) -> ClientKey {
        let tls = self.inner.tls.load();
        self.inner
            .key(pool_config, http2, tls.digest, Some(tls.generation), false)
    }

    /// Live + not-yet-pruned dead entries (test observation of bounds).
    #[cfg(test)]
    fn cached_len(&self) -> usize {
        self.inner
            .clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

/// Build a `reqwest` client, tolerating a host without a native CA root store
/// when the gateway has no TLS configuration of its own.
///
/// `reqwest`'s rustls backend loads the platform's root certificates while the
/// client is built and refuses to build when it finds none (a minimal
/// container image without the `ca-certificates` package, for example). A
/// gateway whose workers are plaintext does not need them: with no client
/// identity or CA bundle configured, the client is rebuilt without the
/// platform store (HTTPS upstreams then fail at the handshake with an unknown
/// issuer, which the warning explains) instead of refusing to start. With TLS
/// configured the error is returned with its full cause chain, which
/// `reqwest`'s top-level message ("builder error") omits.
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

/// [`build_client`] for a client that `build` finishes from the builder (a
/// library that completes the client it fetches with), with the same
/// tolerance of a host without a root store: `build` is tried on the
/// builder, then, with no TLS configured, on the builder without the
/// platform store. An error of `build`'s own (not the client's) fails the
/// same way both times and is reported as it is.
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

/// The two tries of [`build_with`], which the fallback client of a worker's
/// slot takes too ([`fallback_client`]): `build` on the builder, then, with
/// no TLS configured, on the builder without the platform store. A client of
/// the second try comes with the first try's error. What such a client is to
/// its host, and how often the warning is written, is its caller's to say.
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

/// `reqwest::Error` displays its kind alone ("builder error"); the cause is in
/// its source chain. Spell the chain out and, when it is the missing platform
/// root store, say what to do about it.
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

/// What the fallback client is called in its log lines and in its failure.
const FALLBACK: &str = "the fallback worker HTTP client";

/// Why the slot of [`LazyHttpClient::unbuildable`] has no client.
#[cfg(test)]
pub(crate) const NO_CLIENT: &str = "no client builds in this case";

/// The fallback client of a worker built with none: the factory's builder for
/// a worker as it stands (the factory's headers, no redirect followed, no
/// total timeout, no TLS setting and nothing of the cache's host settings),
/// finished by the two tries the cache's clients take ([`two_tries`]). So a
/// host with no root certificate gets a client with no root store. Its
/// warning is written once a process: every slot builds the same client, and
/// a fleet of them on one host is one fact.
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

/// Says once a process that a fallback client did not build, with why. A
/// fleet of slots on one host is one fact, and each worker's own state says
/// the rest: its failed probes, its load reads that bring no report.
fn say_unbuilt(cause: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        error!(
            "{cause}; an HTTP worker built with no client is not reached without it, and a \
             build that failed is not tried again: cure the cause and restart the process"
        );
    }
}

/// Bounded backoff after a failed [`CachedSlot`] refresh so transient build
/// errors (such as a briefly unavailable native CA store) can recover without
/// causing a per-request retry storm.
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
                // Keep the installed client's true generation unchanged so a
                // transient build error (e.g. native CA store momentarily
                // unavailable) retries after the backoff expires or on the
                // next reload generation. Measure retry_after after the failed
                // build returns so a slow build cannot immediately expire its
                // own backoff window.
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
    /// How the slot's one build of the fallback client ended: the client, or
    /// why none built. It stands beside the cell, which holds a client alone,
    /// so the read of a built slot is the cell's one test.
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
    /// Cache-backed hot-reloadable slot: checks the cache's TLS generation on
    /// each access and lazily swaps to a newly shared client after rotation.
    Cached(CachedSlot),
    /// Deferred fallback or fixed pre-built slot.
    Static(StaticSlot),
}

/// A worker's HTTP client handle, materialized on first use or backed by a
/// hot-reloadable [`WorkerHttpClientCache`] slot.
///
/// Registration hands in a cache-backed slot from the worker client cache so
/// rotating `--client-cert-path`, `--client-key-path`, or `--ca-cert-paths`
/// refreshes live workers lazily on their next use while old pools drain. A
/// worker built without one whose connection mode never speaks HTTP (ZMQ:
/// local health check, admin ops rejected up front) would otherwise pay for a
/// connector and idle pool it can never use, so the fallback client is built
/// only when a caller actually asks for it.
///
/// The fallback client is built as the cache's clients are on a host with no
/// TLS of its own ([`build_client`]): where the environment holds no root
/// certificate it has no root store, and reaches plaintext workers alone. A
/// slot builds once. Where no client builds at all the slot keeps the cause:
/// its worker's health probe, load monitor reads and admin posts answer it
/// as their failure, [`Self::client`] panics with it, and no ask builds
/// again.
pub struct LazyHttpClient {
    inner: LazyHttpClientInner,
    /// Live freshness guard for `https://` `InferencePool` workers built from
    /// `PoolBackendTlsRegistry`. When the guard reports stale,
    /// [`Self::try_client`] refuses to hand out the superseded TLS client.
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

    /// Wrap an already-built fixed client. The strong handle keeps the
    /// client's shared cache entry alive for the worker's lifetime.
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

    /// Wrap an already-built `InferencePool` TLS client with a live
    /// [`PoolTlsPolicyGuard`] that invalidates `Self::try_client` as soon as
    /// the pool's policy rotates or is removed.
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

    /// Defer HTTP client construction while carrying a live
    /// [`PoolTlsPolicyGuard`] (for example on a gRPC `InferencePool` worker
    /// whose policy freshness still gates engine connections).
    pub fn deferred_with_policy_guard(guard: PoolTlsPolicyGuard) -> Self {
        Self {
            inner: LazyHttpClientInner::Static(StaticSlot {
                cell: OnceLock::new(),
                fallback: OnceLock::new(),
            }),
            policy_guard: Some(guard),
        }
    }

    /// Attach (or replace) this slot's live `InferencePool` TLS policy guard.
    pub(crate) fn set_policy_guard(&mut self, guard: PoolTlsPolicyGuard) {
        self.policy_guard = Some(guard);
    }

    /// Return a slot backed by the same client/cache with `guard` attached.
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

    /// Whether this slot's attached `InferencePool` TLS policy (if any) still
    /// matches the active policy in [`PoolBackendTlsRegistry`](super::backend_tls::PoolBackendTlsRegistry).
    pub fn is_policy_current(&self) -> bool {
        self.policy_guard
            .as_ref()
            .is_none_or(PoolTlsPolicyGuard::is_current)
    }

    /// A deferred slot no client builds for: its one build has run and
    /// failed with [`NO_CLIENT`], through the function every ask of a slot
    /// builds through ([`StaticSlot::fallback`]). So an ask of it runs what an
    /// ask behind a real failure runs, and reads the cause the slot kept.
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

    /// Whether a client has been materialized in this slot (cache-backed or
    /// already built). Never forces a deferred slot.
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

    /// The client, building the fallback one on first use or lazily
    /// refreshing from the cache when host TLS settings rotated.
    ///
    /// # Panics
    ///
    /// Where no fallback client builds at all: at every ask, with the cause
    /// the slot kept from its one build.
    pub fn client(&self) -> Arc<reqwest::Client> {
        self.init(fallback_client)
    }

    /// [`Self::client`] for an ask that can answer a failure: the client, or
    /// why the slot's one build ended with none.
    ///
    /// Who takes which ask: an ask inside a loop, and an ask whose answer
    /// already names a failure, take this one, so a slot that cannot build
    /// ends no loop and fails no call by a panic. They are the health probe,
    /// the load monitor's HTTP reads and the admin posts of the worker that
    /// holds the slot. An ask that hands the client back to its caller keeps
    /// [`Self::client`]. So does the metrics fan-out, a request's own task
    /// whose answer holds the HTTP library's error alone. The crate asks
    /// another implementation of the trait by that implementation's own
    /// accessor, never by this function. One that forwards its accessor to
    /// a worker that holds this slot reaches [`Self::client`] there, and one
    /// that holds a client of its own reaches neither.
    pub(crate) fn try_client(&self) -> Result<Arc<reqwest::Client>, &str> {
        if !self.is_policy_current() {
            return Err(STALE_POOL_TLS_POLICY);
        }
        self.try_init(fallback_client)
    }

    /// A strong handle to the client if one was materialized, for a
    /// replacement worker or caller to adopt. Never forces a deferred slot:
    /// a worker that never spoke HTTP hands its replacement a still-deferred
    /// slot.
    pub fn handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        match &self.inner {
            LazyHttpClientInner::Cached(slot) => Some(slot.client()),
            LazyHttpClientInner::Static(slot) => slot.cell.get().map(Arc::clone),
        }
    }

    /// [`Self::client`] with `build` making the fallback client. The slot's
    /// two accessors hand [`fallback_client`]. A case hands a build of its
    /// own, and the slot keeps how that one ended as it keeps a real one's
    /// end.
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

    /// [`Self::try_client`] with `build` making the fallback client, as
    /// [`Self::init`] takes it.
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
                // The cell takes the client the build left, so every later ask and a
                // replacement's adoption read the cell alone. The build's once is
                // left by now: no ask waits on the cell while it holds the build.
                Ok(Arc::clone(slot.cell.get_or_init(|| Arc::clone(client))))
            }
        }
    }
}

/// Test support: run one `#[test]` of this binary in a child process whose
/// certificate environment names no root certificate at all. This only removes
/// native roots on platforms using the file-based verifier; Apple, Windows and
/// Android use their system trust APIs instead and ignore these variables.
#[cfg(any(test, feature = "test-util"))]
pub mod no_root_store {
    use std::process::Command;

    /// Names the case a child-body test runs; unset in the parent process,
    /// where the child-body tests return at once.
    pub const CASE: &str = "SMG_TEST_NO_ROOT_STORE_CASE";

    /// The libtest name of `test` in `module` (a `module_path!()`, which
    /// carries the crate name libtest leaves out).
    pub fn test_name(module: &str, test: &str) -> String {
        let module = module.split_once("::").map_or(module, |(_, rest)| rest);
        format!("{module}::{test}")
    }

    /// Run `test` in a child process with `SSL_CERT_FILE` naming an empty
    /// bundle and `SSL_CERT_DIR` an empty directory, so the platform
    /// verifier finds no root certificate, and assert that it ran and passed.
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
        // A name that matches no test also exits with success: the child
        // must have run the one case it was sent for.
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

    /// A host's settings with no TLS, HTTP/1 and the gateway's default
    /// timeouts; a case replaces the fields it is about.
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

    /// A throwaway self-signed certificate with its key, as a client identity.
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

    /// The one line of this process's log that holds `text`, a line said
    /// once a process, or how many lines hold it.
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

    /// Child-process body of the root-store tests below (see
    /// `no_root_store`); a no-op unless the case variable is set. The child
    /// is a process of its own, so a line written once a process is counted
    /// here.
    #[test]
    #[tracing_test::traced_test]
    fn child_builds_without_native_roots() {
        let Ok(case) = std::env::var(no_root_store::CASE) else {
            return;
        };
        match case.as_str() {
            // Two slots, one asked by the crate's own ask and one by the
            // public accessor: each builds a client with no root store, a
            // plaintext listener answers it, and the two write one warning.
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
            // A process whose TLS provider offers no cipher suite: the
            // factory's builder builds no client there, by either try, which
            // the arm asks of the builder first. Two slots nothing stands in
            // for: the first is asked by the crate's own ask ahead of the
            // public accessor, the second the other way. Each keeps the
            // cause of its own build: the ask answers it and the accessor
            // panics with it. The cause is the second try's error spelled
            // whole, and the two slots write one error.
            "unbuilt" => {
                use rustls::crypto::{ring, CryptoProvider};

                // The provider is the process's: the arm runs in a child
                // that runs this one case, never beside the other cases.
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
            // A slot handed a client, on a host with no root certificate:
            // neither ask of it builds a fallback client, so the fallback
            // client's warning is not written. The case's own client says
            // that the host holds no root certificate: it took the second
            // try, and its warning stands in the log.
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

    /// A worker built with no client reaches a plaintext worker on a host
    /// with no root certificate, by the crate's own ask and by the public
    /// accessor alike, and the process says so once.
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

    /// A process where the fallback client does not build: its TLS provider
    /// offers no cipher suite, so both tries of the factory's builder fail,
    /// and nothing stands in for a slot's build. A slot nothing asked yet
    /// answers the cause to the crate's own ask, and the public accessor
    /// panics with it, whichever asks first. The slots write one error a
    /// process: the child is a process of its own, whatever its
    /// certificates.
    #[test]
    fn slots_that_cannot_build_write_one_error_a_process() {
        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_builds_without_native_roots"),
            "unbuilt",
        );
    }

    /// A slot handed a client builds no fallback client, whichever ask
    /// reads it: on a host with no root certificate the fallback client's
    /// warning is not written.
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

    /// The text a panic of `ask` carries, where it was made with a format.
    fn panic_of<T: std::fmt::Debug>(ask: impl FnOnce() -> T) -> String {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(ask));
        let payload = caught.expect_err("the ask panics where no client builds");
        payload
            .downcast_ref::<String>()
            .expect("a panic with a formatted text")
            .clone()
    }

    /// A slot that cannot build is asked again and builds once: it keeps
    /// the cause. The crate's own ask answers it, and the public accessor
    /// panics with it, whichever asks first. The first asks of each slot
    /// are the functions its accessors run, handed the case's build, which
    /// fails and counts itself. The last ones are the accessors themselves:
    /// they answer the case's cause, not one of their own builder's. The
    /// slot stays empty, so a replacement adopts nothing.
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

    /// A slot the crate's own ask built holds its client as one the public
    /// accessor built does: both asks read the one client, and a
    /// replacement adopts it. A slot handed a client answers that client to
    /// the crate's own ask.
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

    /// The fallback client is the factory's: it names `identity` as the one
    /// content coding it accepts, as every client of the factory does.
    #[tokio::test]
    async fn the_fallback_client_sends_the_factorys_headers() {
        let url = spawn_echo_server().await.replace("/probe", "/coding");
        let slot = LazyHttpClient::deferred();
        let answer = slot.client().get(&url).send().await.expect("an answer");
        assert_eq!(answer.text().await.expect("body"), "identity");
    }

    /// The address a redirect case names: it answers 200 and counts the
    /// requests that reach it, and of those the ones that carry `x-api-key`.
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

    /// An address that answers every request with `status` and a `Location`
    /// naming `target`.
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

    /// A worker client follows no redirect, the cache's client and a slot's
    /// fallback client alike: a redirect answer reaches the caller as that
    /// answer, and nothing reaches the address its `Location` names.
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

    /// A key header a request carries through a worker client never reaches
    /// the address a redirect names: a 308 keeps the method, the body and
    /// every header but the authorization ones on a hop to another address.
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

    /// The builder the gateway's shared client and its upstream model listing
    /// take is the one the worker clients take: it follows no redirect.
    #[tokio::test]
    async fn the_builder_for_workers_and_upstreams_follows_no_redirect() {
        let (target, reached, _) = spawn_redirect_target().await;
        let moved = spawn_redirect(http::StatusCode::FOUND, target).await;
        let client = worker_client_builder().build().expect("client");
        let answer = client.get(&moved).send().await.expect("an answer");
        assert_eq!(answer.status(), http::StatusCode::FOUND);
        assert_eq!(reached.load(Ordering::SeqCst), 0);
    }

    /// First asks of one slot at once run one build. One ask is the function
    /// the public accessor runs and two are the function the crate's own
    /// ask runs, each handed the case's held build: so a request, the health
    /// loop and the load monitor meet at a worker's first round. The build
    /// is held until the three askers have started and for a tenth of a
    /// second more, so one that reaches the slot meanwhile waits in the
    /// once. Each reads the one client. The case does not pin where an
    /// asker stood when the build ended: with the build outside the once,
    /// an asker that reached the slot in time builds for itself.
    #[test]
    fn first_asks_at_once_run_one_build() {
        use std::sync::atomic::AtomicUsize;

        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        static RELEASED: AtomicBool = AtomicBool::new(false);
        fn held() -> Result<reqwest::Client, String> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            while !RELEASED.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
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
            // Every asker has started: the two beside the builder get the
            // time to reach the once before the build ends.
            std::thread::sleep(Duration::from_millis(100));
            RELEASED.store(true, Ordering::SeqCst);
            asks.map(|ask| ask.join().expect("an ask")).to_vec()
        });
        assert_eq!(BUILDS.load(Ordering::SeqCst), 1);
        assert!(clients.iter().all(|client| *client == clients[0]));
        let kept = slot.handle_if_initialized().expect("the slot holds it");
        assert_eq!(Arc::as_ptr(&kept) as usize, clients[0]);
    }

    /// The two tries hand the caller of a second try the first try's error
    /// as it stands: nothing spells it out but the caller. So a slot behind
    /// the first of a process, which writes no warning, spells none.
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

    /// Loopback echo server; axum::serve accepts HTTP/1.1 and prior-knowledge
    /// h2c on the same listener, mirroring a dual-protocol engine. `/coding`
    /// answers the content codings the request accepts.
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
                    tokio::time::sleep(Duration::from_secs(3600)).await;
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

    /// The connect timeout never reaches the request timeout where whole
    /// seconds allow it: a request timeout of 2 s clamps the default 10 s
    /// connect timeout to 1 s, a worker's own 30 s request timeout leaves it
    /// at 10 s, and an explicit connect timeout above the request timeout is
    /// clamped the same way, so a host that has gone dark fails as a connect
    /// timeout (routed around) before the request's own timeout (terminal)
    /// can fire; a 1 s request timeout keeps the 1 s floor (the two timers
    /// race there), as the helper's doc says.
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
        // Explicit values equal to the defaults are the same effective config.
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
        // The override bucket is itself cached.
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

        // The dead entry cannot be upgraded, so the next get rebuilds.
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

    /// The pool's idle sweeper is a task the client starts when its first
    /// connection goes back to the pool, and it adds the idle timeout to the
    /// clock. The largest number of seconds a worker's pool settings can
    /// carry is capped where the client is built, so the sum holds and the
    /// sweeper runs; before the cap the sweeper panicked on it. The runtime
    /// catches a task's panic, so the test counts panics in the panic hook: a
    /// current-thread runtime polls the sweeper on this thread.
    #[tokio::test]
    async fn the_largest_idle_timeout_leaves_the_pools_sweeper_running() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static PANICS_ON_THIS_THREAD: AtomicUsize = AtomicUsize::new(0);
        let url = spawn_echo_server().await;
        let this_thread = std::thread::current().id();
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
        // The connection is idle now: give the sweeper it started its first poll.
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
        // A zero client-level total timeout fails every request that relies
        // on the client default. Aim it at the hanging route: a fast local
        // response can otherwise win the race against a zero-duration timer.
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
        // ...while a per-request timeout replaces it entirely.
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

    /// Generate a self-signed `(cert_pem, key_pem)` pair with the given CN.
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
        // `carrying` must preserve the hot-reloadable slot, not downgrade to a fixed client.
        let carried: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::<NoConnector>::carrying(&worker_a).build());

        let old_client = worker_a.http_client();
        assert!(Arc::ptr_eq(&old_client, &slot_2.client()));
        assert!(Arc::ptr_eq(&old_client, &carried.http_client()));
        let old_probe = Arc::downgrade(&old_client);

        // Reloading byte-for-byte identical material is a no-op (no generation bump).
        let changed = cache
            .reload_tls(Some(id_a), vec![cert_a])
            .expect("unchanged reload");
        assert!(!changed);
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&old_client, &worker_a.http_client()));

        // Reloading rotated material bumps generation and swaps lazily on next use.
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

        // Dropping our local handle releases the old pool cleanly; the next
        // cache insert prunes its dead weak entry.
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

        // 1. Corrupt/truncated client identity PEM.
        assert!(cache
            .reload_tls(Some(b"not a pem".to_vec()), vec![cert_a.clone()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        // 2. Mismatched client cert + key pair.
        assert!(cache
            .reload_tls(Some(mismatched), vec![cert_a.clone()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        // 3. Corrupt CA PEM.
        assert!(cache
            .reload_tls(Some(id_a.clone()), vec![b"not a ca cert".to_vec()])
            .is_err());
        assert_eq!(cache.tls_generation(), 0);
        assert!(Arc::ptr_eq(&initial, &slot.client()));

        // 4. Empty CA PEM bundle.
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

        // Rotate A -> B (gen 1) while slot_1 is still holding gen 0 (draining).
        assert!(cache
            .reload_tls(Some(id_b), vec![cert_b])
            .expect("rotate to B"));
        assert_eq!(cache.tls_generation(), 1);

        // Roll back B -> A (gen 2) while gen0_client is still strongly referenced.
        assert!(cache
            .reload_tls(Some(id_a), vec![cert_a])
            .expect("rollback to A"));
        assert_eq!(cache.tls_generation(), 2);

        // slot_2 at gen 2 must get a fresh client, not reuse the retired gen-0 pool.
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

        // Append a corrupt intermediate CERTIFICATE block after the valid leaf.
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

        // Simulate a transient build failure at generation 1 by temporarily
        // installing an unbuildable HostTlsState (bypassing reload_tls's probe).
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
        // First refresh fails at t0: installed client and generation stay at 0.
        let during_fault = cached.refresh_with_clock(|| t0, backoff);
        assert!(Arc::ptr_eq(&gen0_client, &during_fault));
        assert_eq!(
            cached.current.load().generation,
            0,
            "failed refresh must not advance installed client generation"
        );

        // Retry at t1 = t0 + backoff while still broken, simulating a slow 6s
        // build (pre-build check sees t1, post-build failure sees t2 = t1 + 6s).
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

        // Now heal generation 1 with valid TLS material.
        cache
            .inner
            .tls
            .store(Arc::new(HostTlsState::new(1, Some(id_b), vec![cert_b])));

        // At t1 + backoff (which would have expired if retry_after were taken
        // before the slow build) and just before t2 + backoff, the slot stays
        // in backoff without rebuilding.
        let after_pre_build_window = cached.refresh_with_clock(|| t1 + backoff, backoff);
        assert!(Arc::ptr_eq(&gen0_client, &after_pre_build_window));
        assert_eq!(cached.current.load().generation, 0);

        let before_expiry =
            cached.refresh_with_clock(|| t2 + backoff - Duration::from_nanos(1), backoff);
        assert!(Arc::ptr_eq(&gen0_client, &before_expiry));
        assert_eq!(cached.current.load().generation, 0);

        // Once the post-failure backoff expires, the slot retries and installs generation 1.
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

        // Changing the default timeout after pinning must NOT discard the
        // caller's pinned custom client.
        client_cache.set_default_request_timeout_secs(42);
        let slot = client_cache.default_slot().expect("default slot");
        assert!(
            Arc::ptr_eq(&slot.client(), &custom),
            "pinned default client must be preserved across set_default_request_timeout_secs"
        );

        // On an unpinned cache, set_default_request_timeout_secs resets the
        // cached default slot so the next access rebuilds with the new timeout.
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
