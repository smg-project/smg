//! Per-request Gateway API `InferencePool` scope and fail-closed backend TLS.
//!
//! When built with `--features gateway-api`, `GatewayApiDispatcher` attaches
//! one `Arc<InferencePoolScope>` extension to every request targeting an
//! `InferencePool`. Middleware copies the `Arc` into [`RouteRequestMeta`], and
//! every router enforces two invariants:
//!
//! - **Pool isolation (I1):** only workers carrying both the matching
//!   `smg.ai/inference-pool` label and `smg.ai/discovery-provider=inference-pool`
//!   may be selected or dialed.
//! - **Backend TLS (I2):** when a scope carries a `PoolTlsContext`, outbound
//!   HTTP sends must use the policy's TLS client (pinning Pod IP addresses to
//!   the policy's SNI hostname) and fail closed with `502` on any mismatch or
//!   unsupported transport.
//!
//! When built without `--features gateway-api`, [`InferencePoolScope`] is an
//! uninhabited shim and the lookup helpers return a constant `None`, so call
//! sites stay free of `#[cfg]` noise at zero runtime cost.

use std::{fmt, sync::Arc};

use axum::{http::Extensions, response::Response};
use smg_worker::identity::basic::Worker;
#[cfg(feature = "gateway-api")]
use {
    parking_lot::Mutex,
    smg_worker::{
        connection::{
            backend_tls::{build_client_config, BackendTlsPolicyConfig},
            http_client::{WorkerHttpClientCache, STALE_POOL_TLS_POLICY},
        },
        identity::{
            basic::{is_tls_policy_current, RuntimeType},
            metadata::route_base,
        },
        inference_pool::{
            worker_in_inference_pool, InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    },
    std::{collections::HashMap, net::SocketAddr},
    tracing::{error, warn},
    url::{Host, Url},
};

use crate::{
    routers::{common::placement::PlacementInputs, error},
    tenant::RouteRequestMeta,
};

/// Upper bound on per-target strong `reqwest::Client` entries held inside a
/// [`PoolTlsContext`] before clearing and refilling on demand.
#[cfg(feature = "gateway-api")]
pub(crate) const MAX_POOL_TLS_CLIENTS: usize = 4096;

/// Target identity for strong client memoization inside [`PoolTlsContext`].
///
/// [`WorkerHttpClientCache`] stores weak references; holding strong handles
/// here keeps connection pools warm across requests to the same Pod or host.
#[cfg(feature = "gateway-api")]
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
enum PoolTlsTarget {
    Pinned(SocketAddr),
    Host(String, u16),
}

/// Validated, snapshot-cached backend TLS policy for an `InferencePool` scope.
#[cfg(feature = "gateway-api")]
pub struct PoolTlsContext {
    policy: BackendTlsPolicyConfig,
    clients: Mutex<HashMap<PoolTlsTarget, Arc<reqwest::Client>>>,
}

#[cfg(feature = "gateway-api")]
impl fmt::Debug for PoolTlsContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PoolTlsContext")
            .field("policy", &self.policy)
            .field("cached_clients", &self.clients.lock().len())
            .finish()
    }
}

#[cfg(feature = "gateway-api")]
impl PoolTlsContext {
    /// Validates `policy` once with [`build_client_config`] and wraps it in a
    /// reusable context.
    pub fn new(policy: BackendTlsPolicyConfig) -> Result<Self, String> {
        build_client_config(&policy, false).map_err(|err| err.to_string())?;
        Ok(Self {
            policy,
            clients: Mutex::new(HashMap::new()),
        })
    }

    /// The underlying backend TLS/mTLS policy.
    pub fn policy(&self) -> &BackendTlsPolicyConfig {
        &self.policy
    }

    fn get_or_build(
        &self,
        target: PoolTlsTarget,
        build: impl FnOnce() -> Result<Arc<reqwest::Client>, String>,
    ) -> Result<Arc<reqwest::Client>, String> {
        if let Some(existing) = self.clients.lock().get(&target) {
            return Ok(Arc::clone(existing));
        }
        let client = build()?;
        let mut map = self.clients.lock();
        if let Some(existing) = map.get(&target) {
            return Ok(Arc::clone(existing));
        }
        if map.len() >= MAX_POOL_TLS_CLIENTS {
            map.clear();
        }
        map.insert(target, Arc::clone(&client));
        Ok(client)
    }

    #[cfg(test)]
    pub(crate) fn cached_client_count(&self) -> usize {
        self.clients.lock().len()
    }
}

/// Request-scoped Gateway API `InferencePool` target and optional backend TLS
/// context.
#[cfg(feature = "gateway-api")]
#[derive(Debug)]
pub struct InferencePoolScope {
    key: InferencePoolKey,
    tls: Option<Arc<PoolTlsContext>>,
}

#[cfg(feature = "gateway-api")]
impl InferencePoolScope {
    /// Creates a scope restricting routing to `key`, optionally enforcing `tls`.
    pub fn new(key: InferencePoolKey, tls: Option<Arc<PoolTlsContext>>) -> Self {
        Self { key, tls }
    }

    /// The target `InferencePool` identity (`{namespace}/{name}`).
    pub fn key(&self) -> &InferencePoolKey {
        &self.key
    }

    /// The backend TLS policy enforced for this pool, if configured.
    pub fn tls(&self) -> Option<&Arc<PoolTlsContext>> {
        self.tls.as_ref()
    }

    /// Whether `worker` belongs to this `InferencePool`, was registered by
    /// `InferencePool` discovery, and is a self-hosted (non-external) backend.
    ///
    /// Allocates nothing. Checking both labels and `runtime_type` prevents
    /// hand-labelled admin, classic Kubernetes, mesh-imported, or third-party
    /// external workers from joining a pool scope.
    #[inline]
    pub fn accepts(&self, worker: &dyn Worker) -> bool {
        let spec = &worker.metadata().spec;
        spec.runtime_type != RuntimeType::External
            && spec
                .labels
                .get(DISCOVERY_PROVIDER_LABEL)
                .is_some_and(|provider| provider == INFERENCE_POOL_DISCOVERY_PROVIDER)
            && worker_in_inference_pool(worker, &self.key)
    }

    /// Whether this scope requires backend TLS enforcement.
    #[inline]
    pub fn has_tls(&self) -> bool {
        self.tls.is_some()
    }
}

#[cfg(feature = "gateway-api")]
impl fmt::Display for InferencePoolScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.key, f)
    }
}

/// Uninhabited shim when `--features gateway-api` is disabled.
#[cfg(not(feature = "gateway-api"))]
#[derive(Debug)]
pub enum InferencePoolScope {}

#[cfg(not(feature = "gateway-api"))]
impl InferencePoolScope {
    #[inline(always)]
    pub fn accepts(&self, _worker: &dyn Worker) -> bool {
        match *self {}
    }

    #[inline(always)]
    pub fn has_tls(&self) -> bool {
        match *self {}
    }
}

#[cfg(not(feature = "gateway-api"))]
impl fmt::Display for InferencePoolScope {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {}
    }
}

/// Reads the `InferencePoolScope` from raw request extensions, falling back to
/// the request's [`RouteRequestMeta`] extension.
#[inline(always)]
pub fn scope_of_extensions(extensions: &Extensions) -> Option<&InferencePoolScope> {
    #[cfg(feature = "gateway-api")]
    {
        if let Some(scope) = extensions.get::<Arc<InferencePoolScope>>() {
            return Some(scope.as_ref());
        }
        extensions
            .get::<RouteRequestMeta>()
            .and_then(|meta| scope_of_meta(Some(meta)))
    }
    #[cfg(not(feature = "gateway-api"))]
    {
        let _ = extensions;
        None
    }
}

/// Reads the `InferencePoolScope` carried on [`RouteRequestMeta`].
#[inline(always)]
pub fn scope_of_meta(meta: Option<&RouteRequestMeta>) -> Option<&InferencePoolScope> {
    #[cfg(feature = "gateway-api")]
    {
        meta.and_then(|m| m.extension::<Arc<InferencePoolScope>>())
            .map(Arc::as_ref)
    }
    #[cfg(not(feature = "gateway-api"))]
    {
        let _ = meta;
        None
    }
}

/// Runs `f` with `inputs` whose `candidate_filter` enforces `scope.accepts`
/// composed with any existing filter.
///
/// With `scope == None`, calls `f(inputs)` directly with the same filter
/// pointer and no extra work.
#[inline]
pub(crate) fn with_pool_filter<R>(
    inputs: PlacementInputs<'_>,
    scope: Option<&InferencePoolScope>,
    f: impl FnOnce(PlacementInputs<'_>) -> R,
) -> R {
    let Some(scope) = scope else {
        return f(inputs);
    };
    let inner = inputs.candidate_filter;
    let combined =
        move |worker: &dyn Worker| scope.accepts(worker) && inner.is_none_or(|pred| pred(worker));
    f(PlacementInputs {
        candidate_filter: Some(&combined),
        ..inputs
    })
}

/// Resolved outbound HTTP client and request URL for a single worker send.
pub(crate) enum Outbound {
    Worker {
        client: Arc<reqwest::Client>,
        url: String,
    },
    #[cfg(feature = "gateway-api")]
    Tls {
        client: Arc<reqwest::Client>,
        url: String,
    },
}

impl Outbound {
    /// Direct worker client and endpoint URL without pool TLS rewriting.
    #[inline]
    pub(crate) fn worker(worker: &dyn Worker, route: &str) -> Self {
        Self::Worker {
            client: worker.http_client(),
            url: worker.endpoint_url(route),
        }
    }

    #[inline]
    pub(crate) fn client(&self) -> &reqwest::Client {
        match self {
            Self::Worker { client, .. } => client.as_ref(),
            #[cfg(feature = "gateway-api")]
            Self::Tls { client, .. } => client.as_ref(),
        }
    }

    #[inline]
    pub(crate) fn url(&self) -> &str {
        match self {
            Self::Worker { url, .. } => url,
            #[cfg(feature = "gateway-api")]
            Self::Tls { url, .. } => url,
        }
    }
}

/// Resolves the HTTP client and target URL for sending `route` to `worker`,
/// acting as both the post-selection pool-isolation backstop (I1) and the
/// fail-closed `BackendTLSPolicy` enforcer (I2).
#[cfg(feature = "gateway-api")]
pub(crate) fn outbound(
    worker: &dyn Worker,
    route: &str,
    scope: Option<&InferencePoolScope>,
    cache: &WorkerHttpClientCache,
) -> Result<Outbound, Response> {
    let Some(scope) = scope else {
        if !is_tls_policy_current(worker) {
            warn!(
                worker = %worker.redacted_url(),
                "failing closed on stale InferencePool BackendTLSPolicy worker client"
            );
            return Err(backend_tls_failed(STALE_POOL_TLS_POLICY));
        }
        return Ok(Outbound::worker(worker, route));
    };

    if !scope.accepts(worker) {
        error!(
            pool = %scope.key(),
            worker = %worker.redacted_url(),
            "selected worker outside InferencePool"
        );
        return Err(pool_unavailable(format!(
            "Selected worker is outside InferencePool {}",
            scope.key()
        )));
    }

    let Some(tls_ctx) = scope.tls() else {
        if !is_tls_policy_current(worker) {
            warn!(
                pool = %scope.key(),
                worker = %worker.redacted_url(),
                "failing closed on stale InferencePool BackendTLSPolicy worker client"
            );
            return Err(backend_tls_failed(STALE_POOL_TLS_POLICY));
        }
        return Ok(Outbound::worker(worker, route));
    };

    let base_url = worker.base_url();
    let parsed = Url::parse(base_url).map_err(|err| {
        warn!(
            pool = %scope.key(),
            worker = %worker.redacted_url(),
            error = %err,
            "cannot apply BackendTLSPolicy to unparsable worker URL"
        );
        backend_tls_failed("worker URL is invalid for backend TLS")
    })?;

    if !matches!(parsed.scheme(), "http" | "https") {
        warn!(
            pool = %scope.key(),
            worker = %worker.redacted_url(),
            scheme = parsed.scheme(),
            "BackendTLSPolicy is unsupported for non-HTTP worker transport"
        );
        return Err(backend_tls_unsupported(format!(
            "BackendTLSPolicy is not supported for {} worker transport",
            parsed.scheme()
        )));
    }

    // The route and any query the worker URL carries; the path before them
    // is the parsed URL's own.
    let endpoint_url = worker.endpoint_url(route);
    let Some(suffix) = endpoint_url.strip_prefix(route_base(worker.http_base_url())) else {
        warn!(
            pool = %scope.key(),
            worker = %worker.redacted_url(),
            "worker endpoint URL does not start with worker HTTP base URL"
        );
        return Err(backend_tls_failed(
            "failed to derive backend TLS request path from worker URL",
        ));
    };

    let Some(port) = parsed.port_or_known_default() else {
        warn!(
            pool = %scope.key(),
            worker = %worker.redacted_url(),
            "worker URL has no port for backend TLS"
        );
        return Err(backend_tls_failed(
            "worker URL is missing a port for backend TLS",
        ));
    };

    let base_path = parsed.path().trim_end_matches('/');
    let policy = tls_ctx.policy();
    let pool_config = &worker.metadata().spec.http_pool;
    let http2 = worker.metadata().http2();

    match parsed.host() {
        Some(Host::Ipv4(ip)) => {
            let addr = SocketAddr::new(ip.into(), port);
            let Some(origin) = policy.sni_origin(port) else {
                warn!(
                    pool = %scope.key(),
                    worker = %worker.redacted_url(),
                    "BackendTLSPolicy for IP-addressed worker is missing sni_hostname"
                );
                return Err(backend_tls_failed(
                    "BackendTLSPolicy for IP-addressed backend requires hostname",
                ));
            };
            let client = tls_ctx
                .get_or_build(PoolTlsTarget::Pinned(addr), || {
                    cache.get_or_build_with_tls_for_addrs(pool_config, http2, policy, &[addr])
                })
                .map_err(|err| {
                    warn!(
                        pool = %scope.key(),
                        worker = %worker.redacted_url(),
                        error = %err,
                        "failed to build pinned backend TLS client"
                    );
                    backend_tls_failed("failed to build backend TLS client")
                })?;
            Ok(Outbound::Tls {
                client,
                url: format!("{origin}{base_path}{suffix}"),
            })
        }
        Some(Host::Ipv6(ip)) => {
            let addr = SocketAddr::new(ip.into(), port);
            let Some(origin) = policy.sni_origin(port) else {
                warn!(
                    pool = %scope.key(),
                    worker = %worker.redacted_url(),
                    "BackendTLSPolicy for IPv6-addressed worker is missing sni_hostname"
                );
                return Err(backend_tls_failed(
                    "BackendTLSPolicy for IP-addressed backend requires hostname",
                ));
            };
            let client = tls_ctx
                .get_or_build(PoolTlsTarget::Pinned(addr), || {
                    cache.get_or_build_with_tls_for_addrs(pool_config, http2, policy, &[addr])
                })
                .map_err(|err| {
                    warn!(
                        pool = %scope.key(),
                        worker = %worker.redacted_url(),
                        error = %err,
                        "failed to build pinned backend TLS client"
                    );
                    backend_tls_failed("failed to build backend TLS client")
                })?;
            Ok(Outbound::Tls {
                client,
                url: format!("{origin}{base_path}{suffix}"),
            })
        }
        Some(Host::Domain(host)) => {
            if let Some(sni) = policy.sni_hostname.as_deref() {
                if !host.eq_ignore_ascii_case(sni) {
                    warn!(
                        pool = %scope.key(),
                        worker = %worker.redacted_url(),
                        expected_sni = sni,
                        "worker DNS hostname does not match BackendTLSPolicy hostname"
                    );
                    return Err(backend_tls_host_mismatch(format!(
                        "Worker hostname does not match BackendTLSPolicy hostname {sni}"
                    )));
                }
            }
            let target = PoolTlsTarget::Host(host.to_ascii_lowercase(), port);
            let client = tls_ctx
                .get_or_build(target, || {
                    cache.get_or_build_with_tls(pool_config, http2, policy)
                })
                .map_err(|err| {
                    warn!(
                        pool = %scope.key(),
                        worker = %worker.redacted_url(),
                        error = %err,
                        "failed to build backend TLS client"
                    );
                    backend_tls_failed("failed to build backend TLS client")
                })?;
            Ok(Outbound::Tls {
                client,
                url: format!("https://{host}:{port}{base_path}{suffix}"),
            })
        }
        None => {
            warn!(
                pool = %scope.key(),
                worker = %worker.redacted_url(),
                "worker URL has no host for backend TLS"
            );
            Err(backend_tls_failed(
                "worker URL is missing a host for backend TLS",
            ))
        }
    }
}

/// `503 inference_pool_unavailable`
pub(crate) fn pool_unavailable(message: impl Into<String>) -> Response {
    error::service_unavailable("inference_pool_unavailable", message)
}

/// `503 inference_pool_unsupported_mode`
pub(crate) fn pool_unsupported_mode(message: impl Into<String>) -> Response {
    error::service_unavailable("inference_pool_unsupported_mode", message)
}

/// `502 backend_tls_unsupported`
pub(crate) fn backend_tls_unsupported(message: impl Into<String>) -> Response {
    error::bad_gateway("backend_tls_unsupported", message)
}

/// `502 backend_tls_failed`
#[cfg(feature = "gateway-api")]
pub(crate) fn backend_tls_failed(message: impl Into<String>) -> Response {
    error::bad_gateway("backend_tls_failed", message)
}

/// `502 backend_tls_host_mismatch`
#[cfg(feature = "gateway-api")]
pub(crate) fn backend_tls_host_mismatch(message: impl Into<String>) -> Response {
    error::bad_gateway("backend_tls_host_mismatch", message)
}

/// `501 inference_pool_route_unsupported`
pub(crate) fn pool_route_unsupported(message: impl Into<String>) -> Response {
    error::not_implemented("inference_pool_route_unsupported", message)
}

/// `404 route_not_available_for_inference_pool`
#[cfg(feature = "gateway-api")]
pub(crate) fn pool_route_not_available(message: impl Into<String>) -> Response {
    error::not_found("route_not_available_for_inference_pool", message)
}

#[cfg(all(test, feature = "gateway-api"))]
#[path = "../../tests/unit/routers/inference_pool/tests.rs"]
mod tests;
