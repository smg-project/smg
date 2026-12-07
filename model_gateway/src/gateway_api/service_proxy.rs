//! Generic streaming L7 HTTP/1.1 & HTTP/2 reverse proxy for Gateway API
//! `kind: Service` backends and HTTP passthrough routes.
//!
//! Request and response bodies are streamed verbatim without JSON parsing,
//! supporting arbitrary binary payloads, chunked transfers, Server-Sent Events
//! (SSE), and bidirectional HTTP trailers (such as gRPC `grpc-status`).

use std::{
    borrow::Cow,
    collections::HashMap,
    error::Error as StdError,
    fmt, io,
    net::{IpAddr, SocketAddr},
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{
        header::{
            HeaderName, HeaderValue, CONNECTION, CONTENT_LENGTH, HOST, PROXY_AUTHENTICATE,
            PROXY_AUTHORIZATION, TE, TRANSFER_ENCODING, UPGRADE,
        },
        uri::Authority,
        HeaderMap, Request, Response, StatusCode, Uri, Version,
    },
};
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use hyper::{
    body::Incoming,
    client::conn::{http1, http2},
    rt::Executor,
};
use hyper_rustls::{
    builderstates::WantsSchemes, DefaultServerNameResolver, FixedServerNameResolver,
    HttpsConnector, HttpsConnectorBuilder, ResolveServerName,
};
use hyper_util::{
    client::legacy::connect::{Connection, HttpConnector},
    rt::{TokioExecutor, TokioTimer},
};
use rustls::{pki_types::ServerName, ClientConfig};
use smg_external_router::header_utils::is_smg_owned_error_code_header;
use tokio::sync::watch;
use tower::Service;
use tracing::{debug, warn};
use url::Url;

use crate::{routers::error::attach_gateway_error_code, server::install_crypto_provider};

/// Maximum number of distinct physical origins retained in a
/// [`ServiceProxyClient`] connection pool before least-recently-used eviction.
const MAX_CACHED_ORIGINS: usize = 1024;

/// Default cap on idle HTTP/1.1 keep-alive connections retained per physical
/// origin when [`ServiceProxyConfig::pool_max_idle_per_host`] is `None`.
const DEFAULT_MAX_IDLE_PER_HOST: usize = 32;

const KEEP_ALIVE: HeaderName = HeaderName::from_static("keep-alive");
const PROXY_CONNECTION: HeaderName = HeaderName::from_static("proxy-connection");
const TRAILERS_PLURAL: HeaderName = HeaderName::from_static("trailers");
const X_FORWARDED_FOR: HeaderName = HeaderName::from_static("x-forwarded-for");
const X_FORWARDED_PROTO: HeaderName = HeaderName::from_static("x-forwarded-proto");
const X_FORWARDED_HOST: HeaderName = HeaderName::from_static("x-forwarded-host");

/// Static RFC 9110 hop-by-hop headers stripped unconditionally on every proxy hop.
///
/// Note: `TE` is handled separately on requests per RFC 9110 §7.6.1 / RFC 9113
/// §8.2.2 (`TE: trailers` is preserved, all other codings are stripped), and
/// `Trailer` (singular) is an end-to-end header per RFC 9110 §6.5 required for
/// HTTP/1.1 chunked trailers so it is preserved unless listed in `Connection`.
const HOP_BY_HOP_HEADERS: [HeaderName; 8] = [
    CONNECTION,
    KEEP_ALIVE,
    PROXY_AUTHENTICATE,
    PROXY_AUTHORIZATION,
    PROXY_CONNECTION,
    TRAILERS_PLURAL,
    TRANSFER_ENCODING,
    UPGRADE,
];

/// Transport scheme of the downstream gateway listener that accepted the client
/// connection.
///
/// Origin-form HTTP/1.1 requests (`GET /path HTTP/1.1`) carry no URI scheme
/// even when the gateway terminated TLS, and absolute-form requests carry a
/// client-supplied scheme. Always pass the listener's trusted transport scheme
/// so `X-Forwarded-Proto` reflects how the client actually connected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ListenerScheme {
    /// Plaintext HTTP listener.
    #[default]
    Http,
    /// TLS-terminating HTTPS listener.
    Https,
}

impl ListenerScheme {
    /// Returns `"http"` or `"https"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
        }
    }
}

/// Header add/set/remove mutations matching Gateway API `HTTPHeaderFilter`.
///
/// Applied in deterministic order: `set`, then `add`, then `remove`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderMutations {
    /// Replace any existing header values for each `(name, value)`.
    pub set: Vec<(HeaderName, HeaderValue)>,
    /// Append `(name, value)` without clearing existing values.
    pub add: Vec<(HeaderName, HeaderValue)>,
    /// Remove all occurrences of each header name.
    pub remove: Vec<HeaderName>,
}

impl HeaderMutations {
    /// Applies `set`, then `add`, then `remove` to `headers`.
    pub fn apply(&self, headers: &mut HeaderMap) {
        for (name, value) in &self.set {
            headers.insert(name.clone(), value.clone());
        }
        for (name, value) in &self.add {
            headers.append(name.clone(), value.clone());
        }
        for name in &self.remove {
            headers.remove(name);
        }
    }
}

/// Configuration for [`ServiceProxy`] and [`ServiceProxyClient`].
#[derive(Clone, Debug)]
pub struct ServiceProxyConfig {
    /// Fallback total request timeout (for establishing the connection and
    /// receiving upstream response headers) when [`ProxyTarget::timeout`] is
    /// `None`.
    pub default_timeout: Option<Duration>,
    /// Connect timeout bounding TCP connect, TLS handshake, and HTTP/1.1 or
    /// HTTP/2 handshake when dialing upstream targets.
    pub connect_timeout: Duration,
    /// Optional idle keep-alive timeout for pooled upstream connections.
    pub pool_idle_timeout: Option<Duration>,
    /// Optional maximum idle HTTP/1.1 keep-alive connections retained per
    /// physical upstream origin. `None` uses a default of 32; `Some(0)`
    /// disables connection reuse entirely (including HTTP/2 multiplexing).
    pub pool_max_idle_per_host: Option<usize>,
    /// Whether incoming `X-Forwarded-Proto` and `X-Forwarded-Host` headers are
    /// trusted from an upstream load balancer or proxy.
    ///
    /// Defaults to `false` (edge mode): client-supplied `X-Forwarded-Proto` and
    /// `X-Forwarded-Host` headers are overwritten from [`ProxyTarget::listener_scheme`]
    /// and the incoming request's host/authority so clients cannot spoof them.
    pub trust_forwarded_headers: bool,
    /// Whether to fall back to bundled Mozilla WebPKI root certificates when
    /// loading the host's native CA store fails (for example, in a minimal
    /// container with no system CA bundle installed).
    ///
    /// Defaults to `false` (fail closed): client construction returns an error
    /// instead of silently replacing an unreadable configured CA bundle
    /// (`SSL_CERT_FILE` / `SSL_CERT_DIR`) with public WebPKI roots.
    pub fallback_to_webpki_roots: bool,
}

impl Default for ServiceProxyConfig {
    fn default() -> Self {
        Self {
            default_timeout: None,
            connect_timeout: Duration::from_secs(10),
            pool_idle_timeout: Some(Duration::from_secs(90)),
            pool_max_idle_per_host: None,
            trust_forwarded_headers: false,
            fallback_to_webpki_roots: false,
        }
    }
}

/// Physical upstream target and per-route forwarding options.
#[derive(Clone, Debug)]
pub struct ProxyTarget {
    /// Physical target URL to dial (IPv4, bracketed IPv6, or FQDN).
    ///
    /// When the URL carries only the root path `"/"` and no query string, the
    /// incoming request's raw encoded path and query are preserved verbatim
    /// without WHATWG dot-segment normalization. When it carries an explicit
    /// path (or query), those take precedence while still inheriting the
    /// incoming query if `upstream_url` has none.
    pub upstream_url: Url,
    /// Trusted transport scheme of the downstream listener that accepted the
    /// client connection.
    pub listener_scheme: ListenerScheme,
    /// Optional logical `Host` header sent to the upstream while still dialing
    /// `upstream_url`'s physical address.
    pub host_override: Option<String>,
    /// Mutations applied to forwarded request headers.
    pub request_headers: HeaderMutations,
    /// Mutations applied to upstream response headers.
    pub response_headers: HeaderMutations,
    /// Optional per-request timeout overriding [`ServiceProxyConfig::default_timeout`].
    ///
    /// `Some(Duration::ZERO)` explicitly disables the timeout (matching Gateway
    /// API `HTTPRoute` `timeouts` where `0s` means no timeout), even when
    /// [`ServiceProxyConfig::default_timeout`] is set.
    pub timeout: Option<Duration>,
}

impl ProxyTarget {
    /// Creates a target with default (no-op) header mutations, HTTP listener
    /// scheme, and no overrides.
    pub fn new(upstream_url: Url) -> Self {
        Self {
            upstream_url,
            listener_scheme: ListenerScheme::Http,
            host_override: None,
            request_headers: HeaderMutations::default(),
            response_headers: HeaderMutations::default(),
            timeout: None,
        }
    }

    /// Sets the trusted downstream [`ListenerScheme`] for this target.
    pub fn with_listener_scheme(mut self, scheme: ListenerScheme) -> Self {
        self.listener_scheme = scheme;
        self
    }
}

type ConnectorError = <HttpsConnector<HttpConnector> as Service<Uri>>::Error;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PhysicalOriginKey {
    scheme: String,
    authority: String,
}

struct H1Pooled {
    sender: http1::SendRequest<Body>,
    idle_since: Instant,
}

struct H2Pooled {
    id: u64,
    sender: http2::SendRequest<Body>,
    last_used: Instant,
}

struct OriginPool {
    h2: Option<H2Pooled>,
    h1_idle: Vec<H1Pooled>,
    known_h1: bool,
    last_used: Instant,
}

#[derive(Clone, Debug)]
enum DialOutcome {
    H2,
    H1,
    Failed { is_timeout: bool, message: Arc<str> },
    Cancelled,
}

struct DialGuard {
    pool: Arc<Mutex<PoolState>>,
    key: PhysicalOriginKey,
    tx: Arc<watch::Sender<Option<DialOutcome>>>,
    finished: bool,
}

impl DialGuard {
    fn clear_connecting(&self) {
        let mut state = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(current) = state.connecting.get(&self.key) {
            if Arc::ptr_eq(current, &self.tx) {
                state.connecting.remove(&self.key);
            }
        }
    }

    fn finish(mut self, outcome: DialOutcome) {
        self.finished = true;
        self.clear_connecting();
        let _ = self.tx.send(Some(outcome));
    }
}

impl Drop for DialGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.clear_connecting();
            let _ = self.tx.send(Some(DialOutcome::Cancelled));
        }
    }
}

enum DialClaim {
    Dial(Option<DialGuard>),
    Wait(watch::Receiver<Option<DialOutcome>>),
    RetryPooledH2,
}

struct PoolState {
    origins: HashMap<PhysicalOriginKey, OriginPool>,
    connecting: HashMap<PhysicalOriginKey, Arc<watch::Sender<Option<DialOutcome>>>>,
    next_h2_id: u64,
    pool_idle_timeout: Option<Duration>,
    max_idle_per_host: usize,
    reaper_armed: bool,
}

impl PoolState {
    fn new(pool_idle_timeout: Option<Duration>, max_idle_per_host: usize) -> Self {
        Self {
            origins: HashMap::new(),
            connecting: HashMap::new(),
            next_h2_id: 0,
            pool_idle_timeout,
            max_idle_per_host,
            reaper_armed: false,
        }
    }

    fn claim_dial_or_wait(
        pool: &Arc<Mutex<Self>>,
        key: &PhysicalOriginKey,
        coalesce_h2: bool,
        http2_only: bool,
    ) -> DialClaim {
        if !coalesce_h2 {
            return DialClaim::Dial(None);
        }
        let now = Instant::now();
        let mut state = pool.lock().unwrap_or_else(|p| p.into_inner());
        if !state.caching_enabled() {
            return DialClaim::Dial(None);
        }
        if state.checkout_h2(key, now).is_some() {
            return DialClaim::RetryPooledH2;
        }
        if !http2_only && state.is_known_h1(key, now) {
            return DialClaim::Dial(None);
        }
        if let Some(tx) = state.connecting.get(key) {
            return DialClaim::Wait(tx.subscribe());
        }
        let (tx, _rx) = watch::channel(None);
        let tx = Arc::new(tx);
        state.connecting.insert(key.clone(), Arc::clone(&tx));
        DialClaim::Dial(Some(DialGuard {
            pool: Arc::clone(pool),
            key: key.clone(),
            tx,
            finished: false,
        }))
    }

    fn is_known_h1(&mut self, key: &PhysicalOriginKey, now: Instant) -> bool {
        let ttl = self.pool_idle_timeout;
        let Some(origin) = self.origins.get_mut(key) else {
            return false;
        };
        if !origin.known_h1 {
            return false;
        }
        if ttl.is_some_and(|d| now.saturating_duration_since(origin.last_used) >= d) {
            origin.known_h1 = false;
            if origin.h1_idle.is_empty() && origin.h2.is_none() {
                self.origins.remove(key);
            }
            return false;
        }
        origin.last_used = now;
        true
    }

    fn mark_h1(pool: &Arc<Mutex<Self>>, key: PhysicalOriginKey) {
        let now = Instant::now();
        let mut state = pool.lock().unwrap_or_else(|p| p.into_inner());
        if !state.caching_enabled() {
            return;
        }
        state.ensure_capacity(&key, now);
        let origin = state.origins.entry(key).or_insert_with(|| OriginPool {
            h2: None,
            h1_idle: Vec::new(),
            known_h1: false,
            last_used: now,
        });
        if origin.h2.is_none() {
            origin.known_h1 = true;
        }
        origin.last_used = now;
        arm_idle_reaper(pool, &mut state);
    }

    fn caching_enabled(&self) -> bool {
        self.max_idle_per_host > 0 && self.pool_idle_timeout != Some(Duration::ZERO)
    }

    fn prune_expired(&mut self, now: Instant) {
        let ttl = self.pool_idle_timeout;
        self.origins.retain(|_, origin| {
            origin.h1_idle.retain(|c| {
                !c.sender.is_closed()
                    && ttl.is_none_or(|d| now.saturating_duration_since(c.idle_since) < d)
            });
            if origin.h2.as_ref().is_some_and(|c| {
                c.sender.is_closed()
                    || ttl.is_some_and(|d| now.saturating_duration_since(c.last_used) >= d)
            }) {
                origin.h2 = None;
            }
            if origin.known_h1
                && ttl.is_some_and(|d| now.saturating_duration_since(origin.last_used) >= d)
            {
                origin.known_h1 = false;
            }
            !origin.h1_idle.is_empty() || origin.h2.is_some() || origin.known_h1
        });
    }

    fn ensure_capacity(&mut self, key: &PhysicalOriginKey, now: Instant) {
        if self.origins.contains_key(key) {
            return;
        }
        if self.origins.len() >= MAX_CACHED_ORIGINS {
            self.prune_expired(now);
        }
        if self.origins.len() >= MAX_CACHED_ORIGINS {
            if let Some(oldest_key) = self
                .origins
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
            {
                self.origins.remove(&oldest_key);
            }
        }
    }

    fn checkout_h2(
        &mut self,
        key: &PhysicalOriginKey,
        now: Instant,
    ) -> Option<(u64, http2::SendRequest<Body>)> {
        let ttl = self.pool_idle_timeout;
        let origin = self.origins.get_mut(key)?;
        let stale = origin.h2.as_ref().is_some_and(|c| {
            c.sender.is_closed()
                || ttl.is_some_and(|d| now.saturating_duration_since(c.last_used) >= d)
        });
        if stale {
            origin.h2 = None;
            if origin.h1_idle.is_empty() && !origin.known_h1 {
                self.origins.remove(key);
            }
            return None;
        }
        let h2 = origin.h2.as_mut()?;
        h2.last_used = now;
        origin.last_used = now;
        Some((h2.id, h2.sender.clone()))
    }

    fn checkout_h1(
        &mut self,
        key: &PhysicalOriginKey,
        now: Instant,
    ) -> Option<http1::SendRequest<Body>> {
        let ttl = self.pool_idle_timeout;
        let origin = self.origins.get_mut(key)?;
        while let Some(pooled) = origin.h1_idle.pop() {
            if !pooled.sender.is_closed()
                && ttl.is_none_or(|d| now.saturating_duration_since(pooled.idle_since) < d)
            {
                origin.last_used = now;
                return Some(pooled.sender);
            }
        }
        if origin.h2.is_none() && !origin.known_h1 {
            self.origins.remove(key);
        }
        None
    }

    fn store_h2(pool: &Arc<Mutex<Self>>, key: PhysicalOriginKey, sender: http2::SendRequest<Body>) {
        let now = Instant::now();
        let mut state = pool.lock().unwrap_or_else(|p| p.into_inner());
        if !state.caching_enabled() || sender.is_closed() {
            return;
        }
        state.ensure_capacity(&key, now);
        let id = state.next_h2_id;
        state.next_h2_id = state.next_h2_id.wrapping_add(1);
        let origin = state.origins.entry(key).or_insert_with(|| OriginPool {
            h2: None,
            h1_idle: Vec::new(),
            known_h1: false,
            last_used: now,
        });
        origin.known_h1 = false;
        // Preserve an already-cached live HTTP/2 sender rather than overwriting it
        // if two fallback dials complete concurrently.
        let keep_existing = origin
            .h2
            .as_ref()
            .is_some_and(|existing| !existing.sender.is_closed());
        if !keep_existing {
            origin.h2 = Some(H2Pooled {
                id,
                sender,
                last_used: now,
            });
        }
        origin.last_used = now;
        arm_idle_reaper(pool, &mut state);
    }

    fn evict_h2(&mut self, key: &PhysicalOriginKey, id: u64) {
        if let Some(origin) = self.origins.get_mut(key) {
            if origin
                .h2
                .as_ref()
                .is_some_and(|c| c.id == id || c.sender.is_closed())
            {
                origin.h2 = None;
                if origin.h1_idle.is_empty() && !origin.known_h1 {
                    self.origins.remove(key);
                }
            }
        }
    }

    fn return_h1(
        pool: &Arc<Mutex<Self>>,
        key: PhysicalOriginKey,
        sender: http1::SendRequest<Body>,
    ) {
        let now = Instant::now();
        let mut state = pool.lock().unwrap_or_else(|p| p.into_inner());
        if !state.caching_enabled() || sender.is_closed() {
            return;
        }
        state.ensure_capacity(&key, now);
        let max_idle = state.max_idle_per_host;
        let ttl = state.pool_idle_timeout;
        let origin = state.origins.entry(key).or_insert_with(|| OriginPool {
            h2: None,
            h1_idle: Vec::new(),
            known_h1: false,
            last_used: now,
        });
        origin.h1_idle.retain(|c| {
            !c.sender.is_closed()
                && ttl.is_none_or(|d| now.saturating_duration_since(c.idle_since) < d)
        });
        if origin.h1_idle.len() < max_idle {
            origin.h1_idle.push(H1Pooled {
                sender,
                idle_since: now,
            });
            origin.last_used = now;
            arm_idle_reaper(pool, &mut state);
        }
    }
}

fn arm_idle_reaper(pool: &Arc<Mutex<PoolState>>, state: &mut PoolState) {
    let Some(ttl) = state.pool_idle_timeout else {
        return;
    };
    if ttl.is_zero() || state.reaper_armed || state.origins.is_empty() {
        return;
    }
    state.reaper_armed = true;
    let weak = Arc::downgrade(pool);
    TokioExecutor::new().execute(async move {
        loop {
            tokio::time::sleep(ttl).await;
            let Some(pool) = weak.upgrade() else {
                return;
            };
            let mut guard = pool.lock().unwrap_or_else(|p| p.into_inner());
            guard.prune_expired(Instant::now());
            if guard.origins.is_empty() {
                guard.reaper_armed = false;
                return;
            }
        }
    });
}

struct H1Release {
    pool: Arc<Mutex<PoolState>>,
    key: PhysicalOriginKey,
    sender: http1::SendRequest<Body>,
}

impl H1Release {
    fn release(self) {
        if self.sender.is_ready() {
            PoolState::return_h1(&self.pool, self.key, self.sender);
            return;
        }
        if !self.sender.is_closed() {
            let pool = self.pool;
            let key = self.key;
            let mut sender = self.sender;
            TokioExecutor::new().execute(async move {
                if sender.ready().await.is_ok() {
                    PoolState::return_h1(&pool, key, sender);
                }
            });
        }
    }
}

/// Response body wrapper for HTTP/1.1 keep-alive connections that returns the
/// underlying `SendRequest` to the physical-origin pool once the response body
/// (including any chunked trailers) finishes cleanly.
struct H1PooledBody {
    inner: Incoming,
    release: Option<H1Release>,
}

impl HttpBody for H1PooledBody {
    type Data = Bytes;
    type Error = hyper::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let poll = Pin::new(&mut self.inner).poll_frame(cx);
        if matches!(poll, Poll::Ready(None | Some(Err(_)))) {
            if let Some(release) = self.release.take() {
                release.release();
            }
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for H1PooledBody {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release.release();
        }
    }
}

enum EstablishedConn {
    H1(http1::SendRequest<Body>),
    H2(http2::SendRequest<Body>),
}

struct PreparedTargets {
    physical_key: PhysicalOriginKey,
    physical_origin: Uri,
    origin_form_uri: Uri,
    h2_uri: Uri,
    logical_host: HeaderValue,
}

/// Reusable hyper HTTP/1.1 & HTTP/2 client for [`ServiceProxy`].
///
/// Drives `hyper::client::conn::{http1, http2}` directly over `hyper-rustls`:
/// - Never follows HTTP redirects (3xx responses are always returned verbatim).
/// - Forwards `http::Uri` raw encoded paths without WHATWG normalization.
/// - Pools connections strictly by physical origin `(scheme, host[:port])` so
///   varying client `Host` values share a bounded pool per backend pod while
///   each request carries its own HTTP/2 `:authority` or HTTP/1.1 `Host`.
/// - Preserves bidirectional HTTP body frames including trailers.
/// - Always applies `connect_timeout` (across TCP + TLS + HTTP handshake),
///   `pool_idle_timeout`, and `pool_max_idle_per_host` from
///   [`ServiceProxyConfig`].
#[derive(Clone)]
pub struct ServiceProxyClient {
    connector: HttpsConnector<HttpConnector>,
    connect_timeout: Duration,
    pool_idle_timeout: Option<Duration>,
    pool_max_idle_per_host: Option<usize>,
    http2_only: bool,
    can_negotiate_h2: bool,
    pool: Arc<Mutex<PoolState>>,
}

impl fmt::Debug for ServiceProxyClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceProxyClient")
            .field("connect_timeout", &self.connect_timeout)
            .field("pool_idle_timeout", &self.pool_idle_timeout)
            .field("pool_max_idle_per_host", &self.pool_max_idle_per_host)
            .field("http2_only", &self.http2_only)
            .field("can_negotiate_h2", &self.can_negotiate_h2)
            .finish_non_exhaustive()
    }
}

impl ServiceProxyClient {
    /// Builds a default HTTP/1.1 + HTTPS (HTTP/1.1 & HTTP/2 via ALPN) client
    /// honoring `config`.
    ///
    /// Fails closed if loading native root CA certificates fails, unless
    /// [`ServiceProxyConfig::fallback_to_webpki_roots`] is explicitly enabled.
    pub fn new(config: &ServiceProxyConfig) -> io::Result<Self> {
        let connector = build_default_connector(config)?;
        Ok(build_proxy_client(config, connector, false, true))
    }

    /// Builds an HTTP/2 prior-knowledge (`h2c` / `h2`) client honoring `config`,
    /// suitable for cleartext HTTP/2 and gRPC upstream services.
    ///
    /// Fails closed if loading native root CA certificates fails, unless
    /// [`ServiceProxyConfig::fallback_to_webpki_roots`] is explicitly enabled.
    pub fn http2_prior_knowledge(config: &ServiceProxyConfig) -> io::Result<Self> {
        let connector = build_default_connector(config)?;
        Ok(build_proxy_client(config, connector, true, true))
    }

    /// Builds a client with a per-backend rustls [`ClientConfig`] (for example,
    /// from Gateway API `BackendTLSPolicy` or mTLS) and an optional fixed TLS
    /// `ServerName` (verified via [`FixedServerNameResolver`] even when dialing
    /// a physical pod IP).
    ///
    /// The client is HTTPS-only: `http://` targets fail closed with a 502
    /// rather than being dialed in plaintext.
    pub fn with_tls_config(
        config: &ServiceProxyConfig,
        tls_config: Arc<ClientConfig>,
        server_name: Option<ServerName<'static>>,
    ) -> Self {
        let can_negotiate_h2 = tls_config.alpn_protocols.is_empty()
            || tls_config.alpn_protocols.iter().any(|p| p == b"h2");
        let connector = build_tls_connector(config, tls_config, server_name);
        build_proxy_client(config, connector, false, can_negotiate_h2)
    }

    async fn send_request(
        &self,
        req: Request<Body>,
        targets: &PreparedTargets,
    ) -> Result<Response<Body>, ConnectorError> {
        let req = match self.try_send_pooled_h2(req, targets).await? {
            Ok(resp) => return Ok(resp),
            Err(unsent) => unsent,
        };
        let mut req = if self.http2_only {
            req
        } else {
            match self.try_send_pooled_h1(req, targets).await? {
                Ok(resp) => return Ok(resp),
                Err(unsent) => unsent,
            }
        };

        // Coalesce concurrent cold dials that may negotiate HTTP/2 (`h2c` or
        // HTTPS ALPN with `h2` offered) so a burst of concurrent requests shares
        // one connection. Waiters re-enter coordination if the active dialer is
        // cancelled or if the freshly pooled H2 sender closes before send, and
        // receive real dial errors directly without paying a second
        // `connect_timeout`.
        let connect_deadline = Instant::now() + self.connect_timeout;
        let coalesce_h2 =
            self.http2_only || (self.can_negotiate_h2 && targets.physical_key.scheme == "https");
        let (dial_guard, waited) = {
            let mut waited = false;
            loop {
                let remaining = connect_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(connect_timeout_error());
                }
                match PoolState::claim_dial_or_wait(
                    &self.pool,
                    &targets.physical_key,
                    coalesce_h2,
                    self.http2_only,
                ) {
                    DialClaim::Dial(guard) => break (guard, waited),
                    DialClaim::RetryPooledH2 => {
                        match self.try_send_pooled_h2(req, targets).await? {
                            Ok(resp) => return Ok(resp),
                            Err(unsent) => {
                                req = unsent;
                                waited = true;
                            }
                        }
                    }
                    DialClaim::Wait(mut rx) => {
                        waited = true;
                        let outcome =
                            match tokio::time::timeout(remaining, rx.wait_for(|v| v.is_some()))
                                .await
                            {
                                Ok(Ok(val)) => val.clone(),
                                Ok(Err(_)) => Some(DialOutcome::Cancelled),
                                Err(_) => return Err(connect_timeout_error()),
                            };
                        match outcome {
                            Some(DialOutcome::H2) => {
                                match self.try_send_pooled_h2(req, targets).await? {
                                    Ok(resp) => return Ok(resp),
                                    Err(unsent) => req = unsent,
                                }
                                // Pooled H2 sender became unusable before we
                                // could send; loop back into coordination so
                                // only one caller redials.
                            }
                            Some(DialOutcome::H1) => break (None, waited),
                            Some(DialOutcome::Failed {
                                is_timeout,
                                message,
                            }) => {
                                let kind = if is_timeout {
                                    io::ErrorKind::TimedOut
                                } else {
                                    io::ErrorKind::Other
                                };
                                return Err(Box::new(io::Error::new(kind, message.as_ref())));
                            }
                            Some(DialOutcome::Cancelled) | None => {
                                // Previous dialer was cancelled before finishing;
                                // loop back so one surviving waiter becomes leader.
                            }
                        }
                    }
                }
            }
        };

        // Dial a fresh TCP/TLS + HTTP/1.1 or HTTP/2 connection bounded by
        // `connect_timeout` (and by this caller's remaining connect budget if
        // it waited on an earlier dialer).
        let dial_res = if waited {
            let remaining = connect_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                // Dropping `dial_guard` without `finish` broadcasts `Cancelled`
                // so any younger waiter can take over.
                return Err(connect_timeout_error());
            }
            match tokio::time::timeout(
                remaining,
                dial_and_handshake(
                    self.connector.clone(),
                    targets.physical_origin.clone(),
                    self.connect_timeout,
                    self.http2_only,
                ),
            )
            .await
            {
                Ok(res) => res,
                Err(_) => return Err(connect_timeout_error()),
            }
        } else {
            dial_and_handshake(
                self.connector.clone(),
                targets.physical_origin.clone(),
                self.connect_timeout,
                self.http2_only,
            )
            .await
        };

        let conn = match dial_res {
            Ok(conn) => conn,
            Err(err) => {
                if let Some(guard) = dial_guard {
                    guard.finish(DialOutcome::Failed {
                        is_timeout: is_timeout_error(err.as_ref()),
                        message: Arc::from(err.to_string()),
                    });
                }
                return Err(err);
            }
        };

        match conn {
            EstablishedConn::H2(mut sender) => {
                PoolState::store_h2(&self.pool, targets.physical_key.clone(), sender.clone());
                if let Some(guard) = dial_guard {
                    guard.finish(DialOutcome::H2);
                }
                sender.ready().await?;
                prepare_request_for_h2(&mut req, &targets.h2_uri);
                let resp = sender.send_request(req).await?;
                Ok(resp.map(Body::new))
            }
            EstablishedConn::H1(mut sender) => {
                if targets.physical_key.scheme == "https" {
                    PoolState::mark_h1(&self.pool, targets.physical_key.clone());
                }
                if let Some(guard) = dial_guard {
                    guard.finish(DialOutcome::H1);
                }
                sender.ready().await?;
                prepare_request_for_h1(&mut req, &targets.origin_form_uri, &targets.logical_host);
                let resp = sender.send_request(req).await?;
                Ok(self.wrap_h1_response(resp, targets.physical_key.clone(), sender))
            }
        }
    }

    async fn try_send_pooled_h2(
        &self,
        mut req: Request<Body>,
        targets: &PreparedTargets,
    ) -> Result<Result<Response<Body>, Request<Body>>, ConnectorError> {
        let cached = self
            .pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .checkout_h2(&targets.physical_key, Instant::now());
        let Some((id, mut sender)) = cached else {
            return Ok(Err(req));
        };
        if sender.ready().await.is_err() {
            self.pool
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .evict_h2(&targets.physical_key, id);
            return Ok(Err(req));
        }
        prepare_request_for_h2(&mut req, &targets.h2_uri);
        match sender.try_send_request(req).await {
            Ok(resp) => Ok(Ok(resp.map(Body::new))),
            Err(mut err) => {
                self.pool
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .evict_h2(&targets.physical_key, id);
                match err.take_message() {
                    Some(unsent) => Ok(Err(unsent)),
                    None => Err(Box::new(err.into_error())),
                }
            }
        }
    }

    async fn try_send_pooled_h1(
        &self,
        mut req: Request<Body>,
        targets: &PreparedTargets,
    ) -> Result<Result<Response<Body>, Request<Body>>, ConnectorError> {
        loop {
            let cached = self
                .pool
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .checkout_h1(&targets.physical_key, Instant::now());
            let Some(mut sender) = cached else {
                return Ok(Err(req));
            };
            if sender.ready().await.is_err() {
                continue;
            }
            prepare_request_for_h1(&mut req, &targets.origin_form_uri, &targets.logical_host);
            return match sender.try_send_request(req).await {
                Ok(resp) => Ok(Ok(self.wrap_h1_response(
                    resp,
                    targets.physical_key.clone(),
                    sender,
                ))),
                Err(mut err) => match err.take_message() {
                    Some(unsent) => Ok(Err(unsent)),
                    None => Err(Box::new(err.into_error())),
                },
            };
        }
    }

    fn wrap_h1_response(
        &self,
        resp: Response<Incoming>,
        key: PhysicalOriginKey,
        sender: http1::SendRequest<Body>,
    ) -> Response<Body> {
        let caching_enabled = self
            .pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .caching_enabled();
        if !caching_enabled {
            return resp.map(Body::new);
        }
        let release = H1Release {
            pool: Arc::clone(&self.pool),
            key,
            sender,
        };
        let (parts, body) = resp.into_parts();
        let body = Body::new(H1PooledBody {
            inner: body,
            release: Some(release),
        });
        Response::from_parts(parts, body)
    }
}

fn prepare_request_for_h1(
    req: &mut Request<Body>,
    origin_form_uri: &Uri,
    logical_host: &HeaderValue,
) {
    *req.version_mut() = Version::HTTP_11;
    *req.uri_mut() = origin_form_uri.clone();
    req.headers_mut().insert(HOST, logical_host.clone());
}

fn prepare_request_for_h2(req: &mut Request<Body>, h2_uri: &Uri) {
    *req.version_mut() = Version::HTTP_2;
    *req.uri_mut() = h2_uri.clone();
    req.headers_mut().remove(HOST);
}

async fn dial_and_handshake(
    mut connector: HttpsConnector<HttpConnector>,
    physical_origin: Uri,
    connect_timeout: Duration,
    http2_only: bool,
) -> Result<EstablishedConn, ConnectorError> {
    let fut = async move {
        let stream = connector.call(physical_origin).await?;
        let use_h2 = http2_only || stream.connected().is_negotiated_h2();
        if use_h2 {
            let (sender, conn) = http2::Builder::new(TokioExecutor::new())
                .timer(TokioTimer::new())
                .handshake(stream)
                .await?;
            TokioExecutor::new().execute(async move {
                if let Err(err) = conn.await {
                    debug!(error = %err, "upstream HTTP/2 connection closed");
                }
            });
            Ok(EstablishedConn::H2(sender))
        } else {
            let (sender, conn) = http1::Builder::new().handshake(stream).await?;
            TokioExecutor::new().execute(async move {
                if let Err(err) = conn.await {
                    debug!(error = %err, "upstream HTTP/1.1 connection closed");
                }
            });
            Ok(EstablishedConn::H1(sender))
        }
    };

    match tokio::time::timeout(connect_timeout, fut).await {
        Ok(res) => res,
        Err(_) => Err(connect_timeout_error()),
    }
}

fn connect_timeout_error() -> ConnectorError {
    Box::new(io::Error::new(
        io::ErrorKind::TimedOut,
        "upstream TCP/TLS connect timed out",
    ))
}

/// Streaming L7 reverse proxy for generic HTTP/1.1 & HTTP/2 upstream services.
#[derive(Clone, Debug)]
pub struct ServiceProxy {
    client: ServiceProxyClient,
    config: ServiceProxyConfig,
}

impl ServiceProxy {
    /// Builds a [`ServiceProxy`] using the default hyper/rustls client configured
    /// from `config`.
    ///
    /// Fails closed if loading native root CA certificates fails, unless
    /// [`ServiceProxyConfig::fallback_to_webpki_roots`] is explicitly enabled.
    pub fn new(config: ServiceProxyConfig) -> io::Result<Self> {
        let client = ServiceProxyClient::new(&config)?;
        Ok(Self { client, config })
    }

    /// Builds a [`ServiceProxy`] backed by a caller-provided [`ServiceProxyClient`].
    pub fn with_client(client: ServiceProxyClient, config: ServiceProxyConfig) -> Self {
        Self { client, config }
    }

    /// Builds a [`ServiceProxy`] configured with a custom rustls [`ClientConfig`]
    /// and optional fixed TLS [`ServerName`].
    pub fn with_tls_config(
        config: ServiceProxyConfig,
        tls_config: Arc<ClientConfig>,
        server_name: Option<ServerName<'static>>,
    ) -> Self {
        let client = ServiceProxyClient::with_tls_config(&config, tls_config, server_name);
        Self { client, config }
    }

    /// Builds a reusable per-backend TLS [`ServiceProxyClient`] inheriting this
    /// proxy's connect timeout and connection-pool settings.
    pub fn build_tls_client(
        &self,
        tls_config: Arc<ClientConfig>,
        server_name: Option<ServerName<'static>>,
    ) -> ServiceProxyClient {
        ServiceProxyClient::with_tls_config(&self.config, tls_config, server_name)
    }

    /// Forwards `req` verbatim to `target` using this proxy's default client.
    pub async fn forward(&self, req: Request<Body>, target: &ProxyTarget) -> Response<Body> {
        self.forward_with_client(&self.client, req, target).await
    }

    /// Forwards `req` verbatim to `target` using an explicit [`ServiceProxyClient`]
    /// (for example, a per-backend TLS/mTLS or HTTP/2 prior-knowledge client).
    pub async fn forward_with_client(
        &self,
        client: &ServiceProxyClient,
        req: Request<Body>,
        target: &ProxyTarget,
    ) -> Response<Body> {
        let Some((physical_key, physical_origin)) = resolve_physical_origin(&target.upstream_url)
        else {
            warn!(url = %target.upstream_url, "rejecting invalid upstream target URL");
            return error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_upstream_target",
                "invalid upstream target URL",
            );
        };

        let client_ip = req
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map(|ConnectInfo(addr)| addr.ip());
        let incoming_host = extract_incoming_host(&req);

        let (mut parts, body) = req.into_parts();
        strip_request_hop_by_hop_headers_in_place(&mut parts.headers);
        let out_headers = &mut parts.headers;
        apply_forwarded_headers(
            out_headers,
            client_ip,
            target.listener_scheme,
            incoming_host.as_deref(),
            self.config.trust_forwarded_headers,
        );
        target.request_headers.apply(out_headers);

        let logical_authority = match resolve_logical_authority(
            target,
            out_headers,
            incoming_host.as_deref(),
            &physical_key.authority,
        ) {
            Ok(authority) => authority,
            Err(resp) => return resp,
        };
        let Ok(logical_host) = HeaderValue::from_str(&logical_authority) else {
            warn!("invalid logical Host header");
            return error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_host_override",
                "invalid Host header",
            );
        };
        out_headers.remove(HOST);

        let Some(origin_form_uri) = build_origin_form_uri(&target.upstream_url, &parts.uri) else {
            warn!(url = %target.upstream_url, "rejecting invalid upstream target URL");
            return error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_upstream_target",
                "invalid upstream target URL",
            );
        };
        let Some(h2_uri) = build_upstream_uri_with_authority(
            &target.upstream_url,
            &parts.uri,
            Some(&logical_authority),
        ) else {
            warn!(url = %target.upstream_url, "rejecting invalid upstream target URL");
            return error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_upstream_target",
                "invalid upstream target URL",
            );
        };

        let mut req_builder = Request::builder()
            .method(parts.method)
            .uri(origin_form_uri.clone());
        let Some(headers_mut) = req_builder.headers_mut() else {
            return error_response(
                StatusCode::BAD_GATEWAY,
                "invalid_upstream_request",
                "failed to construct upstream request",
            );
        };
        *headers_mut = parts.headers;
        let upstream_req = match req_builder.body(body) {
            Ok(req) => req,
            Err(err) => {
                warn!(error = %err, "failed to construct upstream request");
                return error_response(
                    StatusCode::BAD_GATEWAY,
                    "invalid_upstream_request",
                    "failed to construct upstream request",
                );
            }
        };

        let prepared = PreparedTargets {
            physical_key,
            physical_origin,
            origin_form_uri,
            h2_uri,
            logical_host,
        };
        let send_fut = client.send_request(upstream_req, &prepared);
        let upstream_resp = match effective_timeout(target.timeout, self.config.default_timeout) {
            Some(timeout) => match tokio::time::timeout(timeout, send_fut).await {
                Ok(Ok(resp)) => resp,
                Ok(Err(err)) if is_timeout_error(err.as_ref()) => {
                    warn!(error = %err, "upstream request timed out");
                    return error_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "upstream_timeout",
                        "upstream request timed out",
                    );
                }
                Ok(Err(err)) => {
                    warn!(error = %err, "upstream request failed");
                    return error_response(
                        StatusCode::BAD_GATEWAY,
                        "upstream_unreachable",
                        "upstream request failed",
                    );
                }
                Err(_) => {
                    warn!(
                        timeout_ms = timeout.as_millis(),
                        "upstream request timed out"
                    );
                    return error_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "upstream_timeout",
                        "upstream request timed out",
                    );
                }
            },
            None => match send_fut.await {
                Ok(resp) => resp,
                Err(err) if is_timeout_error(err.as_ref()) => {
                    warn!(error = %err, "upstream request timed out");
                    return error_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "upstream_timeout",
                        "upstream request timed out",
                    );
                }
                Err(err) => {
                    warn!(error = %err, "upstream request failed");
                    return error_response(
                        StatusCode::BAD_GATEWAY,
                        "upstream_unreachable",
                        "upstream request failed",
                    );
                }
            },
        };

        let (mut resp_parts, resp_body) = upstream_resp.into_parts();
        strip_response_hop_by_hop_headers_in_place(&mut resp_parts.headers);
        target.response_headers.apply(&mut resp_parts.headers);

        let mut response = Response::new(resp_body);
        *response.status_mut() = resp_parts.status;
        *response.headers_mut() = resp_parts.headers;
        response
    }
}

fn build_http_connector(config: &ServiceProxyConfig) -> HttpConnector {
    let mut http = HttpConnector::new();
    http.enforce_http(false);
    http.set_connect_timeout(Some(config.connect_timeout));
    http.set_nodelay(true);
    http
}

fn build_default_connector(
    config: &ServiceProxyConfig,
) -> io::Result<HttpsConnector<HttpConnector>> {
    build_default_connector_with(config, || HttpsConnectorBuilder::new().with_native_roots())
}

pub(crate) fn build_default_connector_with<F>(
    config: &ServiceProxyConfig,
    load_native: F,
) -> io::Result<HttpsConnector<HttpConnector>>
where
    F: FnOnce() -> io::Result<HttpsConnectorBuilder<WantsSchemes>>,
{
    install_crypto_provider();
    let http = build_http_connector(config);
    let wants_schemes = match load_native() {
        Ok(builder) => builder,
        Err(err) if config.fallback_to_webpki_roots => {
            warn!(
                error = %err,
                "failed to load native root CA certificates; falling back to bundled WebPKI roots"
            );
            HttpsConnectorBuilder::new().with_webpki_roots()
        }
        Err(err) => return Err(err),
    };
    Ok(wants_schemes
        .https_or_http()
        .enable_all_versions()
        .wrap_connector(http))
}

fn build_tls_connector(
    config: &ServiceProxyConfig,
    tls_config: Arc<ClientConfig>,
    server_name: Option<ServerName<'static>>,
) -> HttpsConnector<HttpConnector> {
    install_crypto_provider();
    let http = build_http_connector(config);
    let tls_config = if tls_config.alpn_protocols.is_empty() {
        let mut cloned = (*tls_config).clone();
        cloned.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        Arc::new(cloned)
    } else {
        tls_config
    };
    let resolver: Arc<dyn ResolveServerName + Send + Sync> = match server_name {
        Some(name) => Arc::new(FixedServerNameResolver::new(name)),
        None => Arc::new(DefaultServerNameResolver::default()),
    };
    // `force_https = true`: a TLS-configured (BackendTLSPolicy / mTLS) client
    // must fail closed on `http://` targets instead of dialing plaintext.
    HttpsConnector::new(http, tls_config, true, resolver)
}

fn build_proxy_client(
    config: &ServiceProxyConfig,
    connector: HttpsConnector<HttpConnector>,
    http2_only: bool,
    can_negotiate_h2: bool,
) -> ServiceProxyClient {
    let max_idle = config
        .pool_max_idle_per_host
        .unwrap_or(DEFAULT_MAX_IDLE_PER_HOST);
    ServiceProxyClient {
        connector,
        connect_timeout: config.connect_timeout,
        pool_idle_timeout: config.pool_idle_timeout,
        pool_max_idle_per_host: config.pool_max_idle_per_host,
        http2_only,
        can_negotiate_h2,
        pool: Arc::new(Mutex::new(PoolState::new(
            config.pool_idle_timeout,
            max_idle,
        ))),
    }
}

fn resolve_physical_origin(base: &Url) -> Option<(PhysicalOriginKey, Uri)> {
    if !matches!(base.scheme(), "http" | "https")
        || !base.username().is_empty()
        || base.password().is_some()
    {
        return None;
    }
    let host = base.host_str()?;
    let authority = match base.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    };
    let origin_uri = Uri::builder()
        .scheme(base.scheme())
        .authority(authority.as_str())
        .path_and_query("/")
        .build()
        .ok()?;
    let key = PhysicalOriginKey {
        scheme: base.scheme().to_owned(),
        authority,
    };
    Some((key, origin_uri))
}

fn parse_host_authority(raw: &str) -> Option<Authority> {
    if raw.is_empty() || raw.contains('@') || HeaderValue::from_str(raw).is_err() {
        return None;
    }
    let authority: Authority = raw.parse().ok()?;
    if authority.host().is_empty() {
        return None;
    }
    Some(authority)
}

fn resolve_logical_authority(
    target: &ProxyTarget,
    out_headers: &HeaderMap,
    incoming_host: Option<&str>,
    physical_authority: &str,
) -> Result<String, Response<Body>> {
    if let Some(host_override) = target.host_override.as_deref() {
        return parse_host_authority(host_override)
            .map(|a| a.as_str().to_owned())
            .ok_or_else(|| {
                warn!("invalid Host header override");
                error_response(
                    StatusCode::BAD_GATEWAY,
                    "invalid_host_override",
                    "invalid Host header override",
                )
            });
    }

    let host_set_by_route_filter = target
        .request_headers
        .set
        .iter()
        .chain(&target.request_headers.add)
        .any(|(name, _)| name == HOST);
    let bad_host_response = |msg: &'static str| {
        if host_set_by_route_filter {
            error_response(StatusCode::BAD_GATEWAY, "invalid_host_override", msg)
        } else {
            error_response(StatusCode::BAD_REQUEST, "invalid_host_header", msg)
        }
    };

    let mut host_headers = out_headers.get_all(HOST).iter();
    if let Some(first) = host_headers.next() {
        if host_headers.next().is_some() {
            warn!("multiple Host headers in request");
            return Err(bad_host_response("multiple Host headers"));
        }
        // RFC 9112 §3.2 permits an empty `Host:` header on authority-less
        // requests; treat a client-sent empty `Host:` as absent and fall back
        // to the physical target authority.
        if first.is_empty() && !host_set_by_route_filter {
            return Ok(physical_authority.to_owned());
        }
        return first
            .to_str()
            .ok()
            .and_then(parse_host_authority)
            .map(|a| a.as_str().to_owned())
            .ok_or_else(|| {
                warn!("invalid Host header");
                bad_host_response("invalid Host header")
            });
    }

    if !target.request_headers.remove.contains(&HOST) {
        if let Some(host) = incoming_host {
            return parse_host_authority(host)
                .map(|a| a.as_str().to_owned())
                .ok_or_else(|| {
                    warn!("invalid incoming Host authority");
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_host_header",
                        "invalid Host header",
                    )
                });
        }
    }

    Ok(physical_authority.to_owned())
}

fn build_raw_path_and_query<'a>(base: &'a Url, incoming: &'a Uri) -> Cow<'a, str> {
    if base.path() == "/" && base.query().is_none() {
        match incoming.path_and_query() {
            Some(pq) if pq.as_str().starts_with('/') => Cow::Borrowed(pq.as_str()),
            _ => match incoming.query() {
                Some(q) => Cow::Owned(format!("/?{q}")),
                None => Cow::Borrowed("/"),
            },
        }
    } else {
        let base_path = base.path();
        match base.query().or_else(|| incoming.query()) {
            Some(q) => Cow::Owned(format!("{base_path}?{q}")),
            None => Cow::Borrowed(base_path),
        }
    }
}

fn build_origin_form_uri(base: &Url, incoming: &Uri) -> Option<Uri> {
    let path_and_query = build_raw_path_and_query(base, incoming);
    Uri::builder()
        .path_and_query(path_and_query.as_ref())
        .build()
        .ok()
}

/// Validates `base` as an HTTP(S) URL with a host and builds an [`Uri`] combining
/// `base`'s scheme/authority with `incoming`'s raw encoded path and query without
/// WHATWG dot-segment normalization.
#[cfg(test)]
pub(crate) fn build_upstream_uri(base: &Url, incoming: &Uri) -> Option<Uri> {
    build_upstream_uri_with_authority(base, incoming, None)
}

pub(crate) fn build_upstream_uri_with_authority(
    base: &Url,
    incoming: &Uri,
    logical_authority: Option<&str>,
) -> Option<Uri> {
    let (physical_key, _) = resolve_physical_origin(base)?;
    let authority = logical_authority.unwrap_or(physical_key.authority.as_str());
    let path_and_query = build_raw_path_and_query(base, incoming);

    Uri::builder()
        .scheme(base.scheme())
        .authority(authority)
        .path_and_query(path_and_query.as_ref())
        .build()
        .ok()
}

fn extract_incoming_host(req: &Request<Body>) -> Option<String> {
    if let Some(host) = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
    {
        return Some(host.to_owned());
    }
    req.uri()
        .authority()
        .map(|authority| authority.as_str().to_owned())
}

fn collect_connection_tokens(headers: &HeaderMap) -> Vec<HeaderName> {
    let mut connection_tokens = Vec::new();
    for value in headers.get_all(CONNECTION) {
        if let Ok(raw) = value.to_str() {
            for token in raw.split(',') {
                let trimmed = token.trim();
                if !trimmed.is_empty() {
                    if let Ok(name) = HeaderName::from_bytes(trimmed.as_bytes()) {
                        connection_tokens.push(name);
                    }
                }
            }
        }
    }
    connection_tokens
}

/// Filters request headers in place for proxying (zero `HeaderMap` or
/// `HeaderValue` cloning): removes static hop-by-hop headers and any headers
/// nominated in `Connection`, strips `Content-Length` if `Transfer-Encoding` is
/// also present (RFC 9112 §6.3), and preserves `TE: trailers` while stripping
/// all other `TE` tokens (RFC 9110 §7.6.1).
pub(crate) fn strip_request_hop_by_hop_headers_in_place(headers: &mut HeaderMap) {
    let connection_tokens = collect_connection_tokens(headers);
    let framed_by_transfer_coding = headers.contains_key(TRANSFER_ENCODING);
    let preserve_te_trailers = if headers.contains_key(TE) {
        let keep = headers.get_all(TE).iter().any(|value| {
            value.to_str().is_ok_and(|raw| {
                raw.split(',')
                    .any(|token| token.trim().eq_ignore_ascii_case("trailers"))
            })
        });
        headers.remove(TE);
        keep
    } else {
        false
    };

    for name in &HOP_BY_HOP_HEADERS {
        headers.remove(name);
    }
    for name in &connection_tokens {
        headers.remove(name);
    }
    if framed_by_transfer_coding {
        headers.remove(CONTENT_LENGTH);
    }
    if preserve_te_trailers {
        headers.insert(TE, HeaderValue::from_static("trailers"));
    }
}

/// Filters request headers for proxying, returning a sanitized copy.
#[cfg(test)]
pub(crate) fn strip_request_hop_by_hop_headers(headers: &HeaderMap) -> HeaderMap {
    let mut filtered = headers.clone();
    strip_request_hop_by_hop_headers_in_place(&mut filtered);
    filtered
}

/// Filters upstream response headers in place for proxying (zero `HeaderMap` or
/// `HeaderValue` cloning): removes static hop-by-hop headers (including `TE`),
/// headers nominated in `Connection`, `Content-Length` whenever
/// `Transfer-Encoding` was also present (RFC 9112 §6.3 smuggling guard), and
/// SMG's internal `X-SMG-Error-Code` marker so upstream backends cannot spoof
/// gateway error codes.
pub(crate) fn strip_response_hop_by_hop_headers_in_place(headers: &mut HeaderMap) {
    let connection_tokens = collect_connection_tokens(headers);
    let framed_by_transfer_coding = headers.contains_key(TRANSFER_ENCODING);
    let smg_owned: Vec<HeaderName> = headers
        .keys()
        .filter(|name| is_smg_owned_error_code_header(name.as_str()))
        .cloned()
        .collect();

    headers.remove(TE);
    for name in &HOP_BY_HOP_HEADERS {
        headers.remove(name);
    }
    for name in &connection_tokens {
        headers.remove(name);
    }
    if framed_by_transfer_coding {
        headers.remove(CONTENT_LENGTH);
    }
    for name in &smg_owned {
        headers.remove(name);
    }
}

/// Filters upstream response headers for proxying, returning a sanitized copy.
#[cfg(test)]
pub(crate) fn strip_response_hop_by_hop_headers(headers: &HeaderMap) -> HeaderMap {
    let mut filtered = headers.clone();
    strip_response_hop_by_hop_headers_in_place(&mut filtered);
    filtered
}

fn apply_forwarded_headers(
    headers: &mut HeaderMap,
    client_ip: Option<IpAddr>,
    listener_scheme: ListenerScheme,
    incoming_host: Option<&str>,
    trust_forwarded_headers: bool,
) {
    if let Some(ip) = client_ip {
        let mut combined = String::new();
        for val in headers.get_all(&X_FORWARDED_FOR) {
            if let Ok(raw) = val.to_str() {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    if !combined.is_empty() {
                        combined.push_str(", ");
                    }
                    combined.push_str(trimmed);
                }
            }
        }
        if combined.is_empty() {
            use std::fmt::Write;
            let _ = write!(&mut combined, "{ip}");
        } else {
            use std::fmt::Write;
            let _ = write!(&mut combined, ", {ip}");
        }
        if let Ok(val) = HeaderValue::from_str(&combined) {
            headers.insert(X_FORWARDED_FOR, val);
        }
    }

    let preserve_proto = trust_forwarded_headers
        && headers
            .get(&X_FORWARDED_PROTO)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| !s.trim().is_empty());
    if !preserve_proto {
        headers.insert(
            X_FORWARDED_PROTO,
            HeaderValue::from_static(listener_scheme.as_str()),
        );
    }

    let preserve_host = trust_forwarded_headers
        && headers
            .get(&X_FORWARDED_HOST)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| !s.trim().is_empty());
    if !preserve_host {
        headers.remove(&X_FORWARDED_HOST);
        if let Some(host) = incoming_host {
            if let Ok(val) = HeaderValue::from_str(host) {
                headers.insert(X_FORWARDED_HOST, val);
            }
        }
    }
}

/// Resolves the upstream timeout: a per-target `Some(Duration::ZERO)` disables
/// it, any other per-target value wins, and otherwise the config default
/// applies (where zero also means no timeout).
pub(crate) fn effective_timeout(
    target: Option<Duration>,
    default: Option<Duration>,
) -> Option<Duration> {
    target.or(default).filter(|timeout| !timeout.is_zero())
}

fn is_timeout_error(err: &(dyn StdError + 'static)) -> bool {
    let mut current = Some(err);
    while let Some(e) = current {
        if let Some(io_err) = e.downcast_ref::<io::Error>() {
            if io_err.kind() == io::ErrorKind::TimedOut {
                return true;
            }
        }
        current = e.source();
    }
    false
}

fn error_response(status: StatusCode, code: &'static str, message: &'static str) -> Response<Body> {
    let mut response = Response::new(Body::from(message));
    *response.status_mut() = status;
    attach_gateway_error_code(&mut response, code);
    response
}

#[cfg(test)]
#[path = "../../tests/unit/gateway_api/service_proxy/tests.rs"]
mod tests;
