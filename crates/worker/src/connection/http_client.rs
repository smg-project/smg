//! Shared worker-directed HTTP clients.
//!
//! One `reqwest::Client` per distinct effective connection config instead of
//! one per worker: a uniform fleet shares a single connector, pool, and DNS
//! cache regardless of worker count.

use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, PoisonError, Weak,
    },
    time::Duration,
};

use tracing::{debug, error, warn};

use crate::{
    connection::{
        backend_tls::{build_client_config, BackendTlsPolicyConfig, PoolTlsPolicyGuard},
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
/// host's defaults applied, plus the HTTP version spoken to the worker.
///
/// The host's TLS identity/roots and the h2 tuning are also client-level but
/// process-constant, so they apply to every entry instead of keying it.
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
    /// BLAKE3 digest of a per-backend TLS/mTLS policy when set; `None` selects
    /// the host-level settings on [`WorkerHttpClientSettings`].
    tls_digest: Option<[u8; 32]>,
    /// Pinned backend socket addresses for `resolve_to_addrs` SNI dialing;
    /// empty for unpinned clients.
    pinned_addrs: Vec<SocketAddr>,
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

/// Cache of worker-directed HTTP clients, keyed by effective client-level
/// config. Entries are weak: pool settings can be worker-supplied, so a
/// client lives exactly as long as some worker holds its handle, dead entries
/// are pruned on the next build, and cardinality is bounded by live distinct
/// configs — a churning fleet cannot grow the map.
pub struct WorkerHttpClientCache {
    settings: WorkerHttpClientSettings,
    clients: Mutex<HashMap<ClientKey, Weak<reqwest::Client>>>,
}

impl WorkerHttpClientCache {
    pub fn new(settings: WorkerHttpClientSettings) -> Self {
        Self {
            settings,
            clients: Mutex::new(HashMap::new()),
        }
    }

    /// Whether the host built this cache for HTTP/2 upstreams
    /// ([`WorkerHttpClientSettings::upstream_http2`]).
    pub fn upstream_http2(&self) -> bool {
        self.settings.upstream_http2
    }

    /// The shared client for a worker's effective pool config and HTTP
    /// version, rebuilt when no live worker holds it anymore.
    pub fn get(
        &self,
        pool_config: &HttpPoolConfig,
        http2: bool,
    ) -> Result<Arc<reqwest::Client>, String> {
        let key = self.key(pool_config, http2);
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(&key).and_then(Weak::upgrade) {
            return Ok(client);
        }
        let client = Arc::new(self.build(&key)?);
        clients.retain(|_, entry| entry.strong_count() > 0);
        debug!(?key, "built shared worker HTTP client");
        clients.insert(key, Arc::downgrade(&client));
        Ok(client)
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
        let mut key = self.key(pool_config, http2);
        key.tls_digest = Some(tls.digest());
        self.get_or_insert_with_tls(key, tls, &[])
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
        let mut key = self.key(pool_config, http2);
        key.tls_digest = Some(tls.digest());
        key.pinned_addrs = addrs.to_vec();
        self.get_or_insert_with_tls(key, tls, addrs)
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

    fn key(&self, pool_config: &HttpPoolConfig, http2: bool) -> ClientKey {
        let timeout_secs = pool_config
            .timeout_secs
            .unwrap_or(self.settings.request_timeout_secs);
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
                .unwrap_or(self.settings.pool_idle_timeout_secs),
            timeout_secs,
            http2,
            tls_digest: None,
            pinned_addrs: Vec::new(),
        }
    }

    /// Live + not-yet-pruned dead entries (test observation of bounds).
    #[cfg(test)]
    fn cached_len(&self) -> usize {
        self.clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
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

        if self.settings.upstream_http2 {
            builder = tune_http2(builder);
        }
        if key.http2 {
            builder = builder.http2_prior_knowledge();
        }
        builder
    }

    fn build(&self, key: &ClientKey) -> Result<reqwest::Client, String> {
        let has_tls =
            self.settings.client_identity.is_some() || !self.settings.ca_certificates.is_empty();

        let identity = self
            .settings
            .client_identity
            .as_deref()
            .map(reqwest::Identity::from_pem)
            .transpose()
            .map_err(|e| format!("Failed to create client identity: {e}"))?;
        let ca_certificates = self
            .settings
            .ca_certificates
            .iter()
            .map(|pem| reqwest::Certificate::from_pem(pem))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Failed to add CA certificate: {e}"))?;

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

/// A worker's HTTP client handle, materialized on first use.
///
/// Registration hands in a shared client from the worker client cache. A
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
    cell: OnceLock<Arc<reqwest::Client>>,
    /// How the slot's one build of the fallback client ended: the client, or
    /// why none built. It stands beside the cell, which holds a client alone,
    /// so the read of a built slot is the cell's one test.
    fallback: OnceLock<Result<Arc<reqwest::Client>, String>>,
    /// Live freshness guard for `https://` `InferencePool` workers built from
    /// `PoolBackendTlsRegistry`. When the guard reports stale,
    /// [`Self::try_client`] refuses to hand out the superseded TLS client.
    policy_guard: Option<PoolTlsPolicyGuard>,
}

impl LazyHttpClient {
    /// Wrap an already-built client (the registration paths hand one in).
    /// The strong handle is what keeps the client's cache entry alive.
    pub fn ready(client: Arc<reqwest::Client>) -> Self {
        let slot = Self::deferred();
        let _ = slot.cell.set(client);
        slot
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
            cell: OnceLock::new(),
            fallback: OnceLock::new(),
            policy_guard: None,
        }
    }

    /// Defer HTTP client construction while carrying a live
    /// [`PoolTlsPolicyGuard`] (for example on a gRPC `InferencePool` worker
    /// whose policy freshness still gates engine connections).
    pub fn deferred_with_policy_guard(guard: PoolTlsPolicyGuard) -> Self {
        Self {
            cell: OnceLock::new(),
            fallback: OnceLock::new(),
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
    /// builds through ([`Self::fallback`]). So an ask of it runs what an
    /// ask behind a real failure runs, and reads the cause the slot kept.
    #[cfg(test)]
    pub(crate) fn unbuildable() -> Self {
        let slot = Self::deferred();
        let _ = slot.fallback(|| Err(NO_CLIENT.to_string()));
        slot
    }

    /// Whether the client is still unbuilt (test-only observation of laziness).
    #[cfg(any(test, feature = "test-util"))]
    pub fn cell_is_empty(&self) -> bool {
        self.cell.get().is_none()
    }

    /// The client, building the fallback one on first use. The fallback sets
    /// no total timeout: dispatch deadlines come from the host's settings via
    /// the client cache, and every health/admin call site sets its own. On a
    /// host with no root certificate it is built with no root store.
    ///
    /// # Panics
    ///
    /// Where no fallback client builds at all: at every ask, with the cause
    /// the slot kept from its one build.
    pub fn client(&self) -> &reqwest::Client {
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
    pub(crate) fn try_client(&self) -> Result<&reqwest::Client, &str> {
        if !self.is_policy_current() {
            return Err(STALE_POOL_TLS_POLICY);
        }
        self.try_init(fallback_client)
    }

    /// A strong handle to the client if one was materialized, for a
    /// replacement worker to adopt. Never forces the lazy cell: a worker
    /// that never spoke HTTP hands its replacement a still-deferred slot.
    pub fn handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.cell.get().map(Arc::clone)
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
    ) -> &Arc<reqwest::Client> {
        self.cell.get_or_init(|| match self.fallback(build) {
            Ok(client) => Arc::clone(client),
            Err(cause) => panic!("{cause}"),
        })
    }

    /// [`Self::try_client`] with `build` making the fallback client, as
    /// [`Self::init`] takes it.
    fn try_init(
        &self,
        build: impl FnOnce() -> Result<reqwest::Client, String>,
    ) -> Result<&reqwest::Client, &str> {
        if let Some(client) = self.cell.get() {
            return Ok(client);
        }
        let client = self.fallback(build)?;
        // The cell takes the client the build left, so every later ask and a
        // replacement's adoption read the cell alone. The build's once is
        // left by now: no ask waits on the cell while it holds the build.
        Ok(self.cell.get_or_init(|| Arc::clone(client)))
    }

    /// The slot's one build of the fallback client by `build`, which the
    /// first ask of either kind runs: an asker beside it waits in the once,
    /// and every later one reads how the build ended, whatever it hands. A
    /// build that fails is said once a process ([`say_unbuilt`]) and kept,
    /// so no ask builds again.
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
                let read = std::ptr::from_ref(slot.client());
                let asked = slot.try_client().expect("the client it was handed");
                assert!(std::ptr::eq(read, asked));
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
        let asked = std::ptr::from_ref(slot.try_client().expect("a client"));
        assert!(!slot.cell_is_empty());
        let adopted = slot.handle_if_initialized().expect("the slot's client");
        assert!(std::ptr::eq(asked, Arc::as_ptr(&adopted)));
        assert!(std::ptr::eq(asked, slot.client()));

        let handed = LazyHttpClient::ready(Arc::clone(&adopted));
        let read = handed.try_client().expect("the client it was handed");
        assert!(std::ptr::eq(read, Arc::as_ptr(&adopted)));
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
        for client in [cached.as_ref(), slot.client()] {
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
                    let client: &reqwest::Client = if handed {
                        slot.init(held)
                    } else {
                        slot.try_init(held)
                            .expect("the held build ends with a client")
                    };
                    std::ptr::from_ref(client) as usize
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
}
