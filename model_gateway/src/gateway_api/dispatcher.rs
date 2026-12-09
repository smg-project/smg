//! Native Kubernetes Gateway API v1 request dispatcher.
//!
//! Wires together the compiled [`smg_gateway_api`] routing snapshot,
//! [`EndpointSliceStore`], [`ServiceProxy`], and an optional injected Axum
//! inference [`Router`] without touching existing gateway server or router
//! code paths.

use std::{
    collections::HashMap,
    future::Future,
    io,
    net::SocketAddr,
    ops::Bound,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use axum::{
    body::{Body, HttpBody},
    extract::ConnectInfo,
    http::{
        header::{HeaderValue, CONTENT_LENGTH, HOST, LOCATION},
        request::Parts,
        Error as HttpError, HeaderMap, Request, Response, StatusCode, Uri,
    },
    routing::any,
    Router,
};
use bytes::Bytes;
use http_body::{Frame, SizeHint};
use http_body_util::{BodyExt, LengthLimitError, Limited};
use parking_lot::RwLock;
use rustls::pki_types::ServerName;
use smg_gateway_api::{
    compiler::{
        BackendTlsResolution, BackendTlsTargetKey, CompiledBackendTls, CompiledGatewayState,
        CompiledSubjectAltName,
    },
    matcher::{
        BackendSelection, BackendTarget, ListenerProtocol, PathModifier, RequestRedirect,
        RouteFilter, RouteRetry, RouteTimeouts,
    },
    GatewaySnapshotHandle, ObjectKey,
};
use smg_service_discovery::{EndpointSliceStore, ResolvedEndpoint};
use smg_worker::{
    connection::backend_tls::{build_client_config, BackendSan, BackendTlsPolicyConfig},
    inference_pool::InferencePoolKey,
};
use tokio::{
    sync::Semaphore,
    time::{sleep, sleep_until, timeout, timeout_at, Instant, Sleep},
};
use tower::ServiceExt;
use tracing::{debug, warn};
use url::Url;

use crate::{
    gateway_api::{
        listeners::ClientCertIdentity,
        service_proxy::{ListenerScheme, ProxyTarget, ServiceProxy, ServiceProxyClient},
    },
    routers::{
        error::extract_error_code_from_response,
        inference_pool::{InferencePoolScope, PoolTlsContext},
    },
};

const DEFAULT_MAX_BUFFERED_BODY_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_INFLIGHT_MIRRORS: usize = 256;
const DEFAULT_MAX_INFLIGHT_MIRROR_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_MIRROR_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RETRY_ATTEMPTS: u32 = 16;

/// Configuration for [`GatewayApiDispatcher`].
#[derive(Clone, Debug)]
pub struct GatewayApiDispatcherConfig {
    /// Maximum request body bytes buffered in memory when a matched route
    /// needs replay (async `RequestMirror` or `RouteRetry`). Routes without
    /// mirrors or retries stream request bodies unbuffered, and requests whose
    /// declared `Content-Length` exceeds this limit skip mirrors and retries
    /// and stream to the primary backend instead.
    pub max_buffered_body_bytes: usize,
    /// Maximum number of `RequestMirror` requests in flight at once. Mirrors
    /// sampled while the cap is reached are dropped.
    pub max_inflight_mirrors: usize,
    /// Maximum aggregate request body bytes retained across all in-flight
    /// `RequestMirror` tasks. Mirrors whose buffered body exceeds the
    /// remaining budget are dropped.
    pub max_inflight_mirror_bytes: usize,
    /// Upper bound on a mirror request's lifetime when its rule sets no
    /// (non-zero) `timeouts.request`.
    pub mirror_timeout: Duration,
}

impl Default for GatewayApiDispatcherConfig {
    fn default() -> Self {
        Self {
            max_buffered_body_bytes: DEFAULT_MAX_BUFFERED_BODY_BYTES,
            max_inflight_mirrors: DEFAULT_MAX_INFLIGHT_MIRRORS,
            max_inflight_mirror_bytes: DEFAULT_MAX_INFLIGHT_MIRROR_BYTES,
            mirror_timeout: DEFAULT_MIRROR_TIMEOUT,
        }
    }
}

/// One declared port of a Kubernetes Service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServicePort {
    /// The Service port (`spec.ports[].port`) a `backendRef` names.
    pub port: u16,
    /// The port's name (`spec.ports[].name`); `None` for a Service's single
    /// unnamed port. EndpointSlice ports carry the same name.
    pub name: Option<String>,
}

/// How a `backendRef` Service port maps onto EndpointSlice ports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServicePortResolution {
    /// The Service declares the port; endpoints are the ones whose
    /// EndpointSlice port carries this name.
    Resolved(Option<String>),
    /// The Service is known but declares no such port.
    MissingPort,
    /// The Service is not (yet) known.
    Unknown,
}

/// Service port name lookup used to pick the EndpointSlice port backing a
/// `backendRef` Service port.
///
/// EndpointSlices carry the Service port's *name* and its *target* port, never
/// the Service port number a `backendRef` names, so a multi-port Service with
/// `port != targetPort` can only be resolved through the Service spec. Feed
/// this store from a Service watch.
#[derive(Debug, Default)]
pub struct ServicePortStore {
    services: RwLock<ServicePortsByNamespace>,
}

/// Declared Service ports keyed by namespace, then Service name.
type ServicePortsByNamespace = HashMap<String, HashMap<String, Arc<[ServicePort]>>>;

impl ServicePortStore {
    /// Creates an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records (or replaces) the declared ports of Service `namespace/name`.
    pub fn upsert(&self, namespace: &str, name: &str, ports: Vec<ServicePort>) {
        self.services
            .write()
            .entry(namespace.to_owned())
            .or_default()
            .insert(name.to_owned(), Arc::from(ports));
    }

    /// Forgets Service `namespace/name`.
    pub fn remove(&self, namespace: &str, name: &str) {
        let mut guard = self.services.write();
        if let Some(services) = guard.get_mut(namespace) {
            services.remove(name);
            if services.is_empty() {
                guard.remove(namespace);
            }
        }
    }

    /// Replaces every recorded Service with `services`.
    pub fn replace_all(
        &self,
        services: impl IntoIterator<Item = (String, String, Vec<ServicePort>)>,
    ) {
        let mut next = ServicePortsByNamespace::new();
        for (namespace, name, ports) in services {
            next.entry(namespace)
                .or_default()
                .insert(name, Arc::from(ports));
        }
        *self.services.write() = next;
    }

    /// Resolves the `backendRef` Service `port` of `namespace/name`.
    pub fn resolve(&self, namespace: &str, name: &str, port: u16) -> ServicePortResolution {
        let guard = self.services.read();
        let Some(ports) = guard.get(namespace).and_then(|ns| ns.get(name)) else {
            return ServicePortResolution::Unknown;
        };
        match ports.iter().find(|p| p.port == port) {
            Some(found) => ServicePortResolution::Resolved(found.name.clone()),
            None => ServicePortResolution::MissingPort,
        }
    }
}

/// A route's per-attempt time budget, keeping "not configured" distinct from
/// "explicitly disabled" (`0s`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttemptBudget {
    /// No route timeout is configured; the proxy's default applies.
    Default,
    /// The route disables its timeouts; no limit applies.
    Unbounded,
    /// The attempt must finish within this duration.
    Limit(Duration),
}

impl AttemptBudget {
    fn is_exhausted(self) -> bool {
        self == Self::Limit(Duration::ZERO)
    }

    /// The [`ProxyTarget::timeout`] value for this budget: `None` inherits the
    /// proxy default and `Some(Duration::ZERO)` disables the timeout.
    fn proxy_timeout(self) -> Option<Duration> {
        match self {
            Self::Default => None,
            Self::Unbounded => Some(Duration::ZERO),
            Self::Limit(limit) => Some(limit),
        }
    }
}

/// Why a Service backend has no endpoint to forward to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndpointUnavailable {
    NotSynced,
    NoReadyEndpoints,
    MissingPort,
    UnknownService,
    AmbiguousPort,
}

impl EndpointUnavailable {
    fn message(self) -> &'static str {
        match self {
            Self::NotSynced => "endpoint discovery has not completed its initial sync",
            Self::NoReadyEndpoints => "no ready endpoints for backend Service port",
            Self::MissingPort => "backend Service does not declare the referenced port",
            Self::UnknownService => "backend Service is not yet known to port discovery",
            Self::AmbiguousPort => {
                "backend Service port mapping is unknown for a multi-port Service"
            }
        }
    }
}

struct SnapshotCacheSlot<T> {
    version: u64,
    entries: HashMap<[u8; 32], T>,
    previous: HashMap<[u8; 32], T>,
}

impl<T> Default for SnapshotCacheSlot<T> {
    fn default() -> Self {
        Self {
            version: 0,
            entries: HashMap::new(),
            previous: HashMap::new(),
        }
    }
}

/// Request dispatcher executing the Gateway API v1 pipeline against a
/// lock-free [`GatewaySnapshotHandle`].
pub struct GatewayApiDispatcher {
    snapshot: GatewaySnapshotHandle,
    endpoint_slices: Arc<EndpointSliceStore>,
    service_ports: Option<Arc<ServicePortStore>>,
    service_proxy: ServiceProxy,
    inference_router: Option<Router>,
    config: GatewayApiDispatcherConfig,
    mirror_permits: Arc<Semaphore>,
    mirror_byte_permits: Arc<Semaphore>,
    /// Two-generation cache of per-backend Service TLS clients keyed by the
    /// compiled policy digest. Unchanged policies are promoted across snapshot
    /// bumps so unrelated Gateway/HTTPRoute edits do not flush warm TLS pools.
    tls_clients: RwLock<SnapshotCacheSlot<ServiceProxyClient>>,
    /// Two-generation cache of validated `InferencePool` backend TLS contexts
    /// keyed by the compiled policy digest, avoiding per-request PEM cloning
    /// and keeping per-Pod TLS clients warm across snapshot bumps.
    pool_tls_contexts: RwLock<SnapshotCacheSlot<Arc<PoolTlsContext>>>,
}

impl GatewayApiDispatcher {
    /// Creates a new dispatcher over the provided snapshot, endpoint store,
    /// and service proxy.
    ///
    /// `inference_router` serves `InferencePool` backends. It receives a single
    /// `Arc<InferencePoolScope>` request extension (carrying the selected
    /// [`InferencePoolKey`] and any validated `PoolTlsContext`) and MUST
    /// restrict worker selection to that pool and enforce that TLS policy. When
    /// `None`, `InferencePool` backends fail closed with `503 Service
    /// Unavailable`.
    pub fn new(
        snapshot: GatewaySnapshotHandle,
        endpoint_slices: Arc<EndpointSliceStore>,
        service_proxy: ServiceProxy,
        inference_router: Option<Router>,
        config: GatewayApiDispatcherConfig,
    ) -> Self {
        let mirror_permits = Arc::new(Semaphore::new(
            config.max_inflight_mirrors.min(Semaphore::MAX_PERMITS),
        ));
        let mirror_byte_permits = Arc::new(Semaphore::new(
            config.max_inflight_mirror_bytes.min(Semaphore::MAX_PERMITS),
        ));
        Self {
            snapshot,
            endpoint_slices,
            service_ports: None,
            service_proxy,
            inference_router,
            config,
            mirror_permits,
            mirror_byte_permits,
            tls_clients: RwLock::new(SnapshotCacheSlot::default()),
            pool_tls_contexts: RwLock::new(SnapshotCacheSlot::default()),
        }
    }

    /// Resolves `backendRef` Service ports to EndpointSlice port names through
    /// `service_ports`, failing closed with `503` whenever a Service has not
    /// been recorded in the store. Without a store, only Services whose ready
    /// endpoints expose a single port are routable.
    #[must_use]
    pub fn with_service_ports(mut self, service_ports: Arc<ServicePortStore>) -> Self {
        self.service_ports = Some(service_ports);
        self
    }

    /// Whether endpoint discovery has completed its initial sync, so a
    /// readiness probe can hold traffic until Service backends are routable.
    pub fn is_ready(&self) -> bool {
        self.endpoint_slices.is_synced()
    }

    /// Wraps this dispatcher as an Axum [`Router`] bound to `listener_port`
    /// without transport-scheme enforcement.
    ///
    /// Production listeners should prefer [`Self::into_router_with_scheme`] (or
    /// [`Self::dispatch_with_scheme`]) so draining plaintext sockets reject
    /// HTTPS-only listeners fail-closed with `421 Misdirected Request`.
    pub fn into_router(self: Arc<Self>, listener_port: u16) -> Router {
        let handler = move |req: Request<Body>| {
            let dispatcher = Arc::clone(&self);
            async move { dispatcher.dispatch(listener_port, req).await }
        };
        Router::new().fallback(any(handler))
    }

    /// Wraps this dispatcher as an Axum [`Router`] bound to `listener_port`
    /// with transport-scheme enforcement enabled for `expected_scheme`.
    pub fn into_router_with_scheme(
        self: Arc<Self>,
        listener_port: u16,
        expected_scheme: ListenerScheme,
    ) -> Router {
        let handler = move |req: Request<Body>| {
            let dispatcher = Arc::clone(&self);
            async move {
                dispatcher
                    .dispatch_with_scheme(listener_port, Some(expected_scheme), req)
                    .await
            }
        };
        Router::new().fallback(any(handler))
    }

    /// Executes the full Gateway API v1 request pipeline for a request arriving
    /// on `listener_port`.
    pub async fn dispatch(
        self: &Arc<Self>,
        listener_port: u16,
        req: Request<Body>,
    ) -> Response<Body> {
        self.dispatch_with_scheme(listener_port, None, req).await
    }

    /// Executes the full Gateway API v1 request pipeline for a request arriving
    /// on `listener_port`, verifying that the matched listener's protocol agrees
    /// with `expected_scheme` when supplied by the accepting socket.
    ///
    /// Rejects protocol mismatches fail-closed with `421 Misdirected Request`
    /// so a draining plaintext socket can never serve HTTPS-only routes during
    /// a port protocol transition.
    pub async fn dispatch_with_scheme(
        self: &Arc<Self>,
        listener_port: u16,
        expected_scheme: Option<ListenerScheme>,
        req: Request<Body>,
    ) -> Response<Body> {
        let mtls_access = req.extensions().get::<ClientCertIdentity>().map(|id| {
            (
                id.subject.clone(),
                id.spiffe_uri().map(str::to_owned),
                req.method().clone(),
                req.uri().path().to_owned(),
            )
        });
        let response = self
            .dispatch_inner(listener_port, expected_scheme, req)
            .await;
        if let Some((subject, spiffe_uri, method, path)) = mtls_access {
            debug!(
                target: "smg::gateway_api::access",
                %method,
                path = %path,
                listener_port,
                status_code = response.status().as_u16(),
                client_cert_subject = %subject,
                client_cert_spiffe_uri = spiffe_uri.as_deref(),
                "handled mTLS Gateway API request"
            );
        }
        response
    }

    async fn dispatch_inner(
        self: &Arc<Self>,
        listener_port: u16,
        expected_scheme: Option<ListenerScheme>,
        req: Request<Body>,
    ) -> Response<Body> {
        let raw_host = extract_host(&req);

        let state = self.snapshot.load_full();
        let snapshot_version = self.snapshot.version();
        let Some(matched) = state.match_request(
            listener_port,
            raw_host,
            req.method(),
            req.uri().path(),
            req.uri().query(),
            req.headers(),
        ) else {
            return status_response(StatusCode::NOT_FOUND, "no matching Gateway API route");
        };

        let gateway_key = &matched.listener.gateway;
        let listener_scheme = match matched.listener.protocol {
            ListenerProtocol::Https => ListenerScheme::Https,
            ListenerProtocol::Http => ListenerScheme::Http,
        };
        if let Some(socket_scheme) = expected_scheme {
            if socket_scheme != listener_scheme {
                warn!(
                    listener_port,
                    socket_scheme = socket_scheme.as_str(),
                    listener_scheme = listener_scheme.as_str(),
                    "rejecting request whose socket transport disagrees with matched listener protocol"
                );
                return status_response(
                    StatusCode::MISDIRECTED_REQUEST,
                    "listener transport protocol does not match route",
                );
            }
        }
        let matched_prefix = matched.matched_prefix();
        let rule = &matched.entry.rule;

        if let Some(redirect) = rule.redirect() {
            return build_redirect_response(
                redirect,
                listener_scheme,
                raw_host,
                listener_port,
                req.uri().path(),
                req.uri().query(),
                matched_prefix,
                &rule.filters,
            );
        }

        let target = match rule.backends.select(rand::random::<u64>()) {
            BackendSelection::Target(target) => target,
            BackendSelection::Invalid | BackendSelection::NoBackend => {
                return status_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "selected backend did not resolve",
                );
            }
        };

        let mut active_mirrors: Vec<&BackendTarget> = rule
            .mirrors()
            .filter(|mirror| mirror.fraction.should_mirror(rand::random::<u64>()))
            .map(|mirror| &mirror.target)
            .collect();

        let (mut parts, body) = req.into_parts();
        apply_request_header_modifiers(&rule.filters, &mut parts.headers);

        if let Some(path_mod) = url_rewrite_path(&rule.filters) {
            let rewritten = path_mod.apply(parts.uri.path(), matched_prefix);
            if let Err(resp) = rewrite_request_path(&mut parts, &rewritten, "rule") {
                return resp;
            }
        }

        let mut max_retries = match target {
            BackendTarget::Service { .. } => rule
                .retry
                .as_ref()
                .map_or(0, |r| r.attempts.unwrap_or(1).min(MAX_RETRY_ATTEMPTS)),
            BackendTarget::InferencePool { .. } => 0,
        };

        let known_body_len = declared_body_len(&parts.headers).or_else(|| body.size_hint().upper());
        if (!active_mirrors.is_empty() || max_retries > 0)
            && known_body_len.is_some_and(|len| len > self.config.max_buffered_body_bytes as u64)
        {
            debug!(
                limit = self.config.max_buffered_body_bytes,
                "request body exceeds replay buffer; skipping RequestMirror and retries"
            );
            active_mirrors.clear();
            max_retries = 0;
        }

        let rule_rewrite_host = url_rewrite_host(&rule.filters);
        let primary_rewrite_host = url_rewrite_host(target.filters()).or(rule_rewrite_host);

        let mut response = if active_mirrors.is_empty() && max_retries == 0 {
            apply_request_header_modifiers(target.filters(), &mut parts.headers);
            if let Some(path_mod) = url_rewrite_path(target.filters()) {
                let rewritten = path_mod.apply(parts.uri.path(), matched_prefix);
                if let Err(resp) = rewrite_request_path(&mut parts, &rewritten, "backend") {
                    return resp;
                }
            }
            let outbound = Request::from_parts(parts, body);
            self.forward_primary_streaming(
                &state,
                snapshot_version,
                gateway_key,
                target,
                listener_scheme,
                primary_rewrite_host,
                rule.timeouts,
                outbound,
            )
            .await
        } else {
            let buffered = match Limited::new(body, self.config.max_buffered_body_bytes)
                .collect()
                .await
            {
                Ok(collected) => collected.to_bytes(),
                Err(err) if err.downcast_ref::<LengthLimitError>().is_some() => {
                    warn!(
                        limit = self.config.max_buffered_body_bytes,
                        "request body exceeded the mirror/retry buffer limit"
                    );
                    return status_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "request body exceeds mirror/retry buffer limit",
                    );
                }
                Err(err) => {
                    debug!(error = %err, "failed to read request body");
                    return status_response(StatusCode::BAD_REQUEST, "failed to read request body");
                }
            };

            // Spawn mirrors BEFORE applying primary backendRef.filters so
            // backend-scoped headers/rewrites never leak to mirrored targets.
            for mirror_target in active_mirrors {
                self.spawn_mirror(
                    Arc::clone(&state),
                    snapshot_version,
                    gateway_key.clone(),
                    mirror_target.clone(),
                    listener_scheme,
                    &parts,
                    rule_rewrite_host.map(str::to_owned),
                    rule.timeouts,
                    buffered.clone(),
                );
            }

            apply_request_header_modifiers(target.filters(), &mut parts.headers);
            if let Some(path_mod) = url_rewrite_path(target.filters()) {
                let rewritten = path_mod.apply(parts.uri.path(), matched_prefix);
                if let Err(resp) = rewrite_request_path(&mut parts, &rewritten, "backend") {
                    return resp;
                }
            }

            self.forward_primary_buffered(
                &state,
                snapshot_version,
                gateway_key,
                target,
                listener_scheme,
                parts,
                buffered,
                primary_rewrite_host,
                rule.timeouts,
                rule.retry.as_ref(),
                max_retries,
            )
            .await
        };

        apply_response_header_modifiers(&rule.filters, response.headers_mut());
        apply_response_header_modifiers(target.filters(), response.headers_mut());
        response
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch helper threading matched route state"
    )]
    async fn forward_primary_streaming(
        &self,
        state: &CompiledGatewayState,
        snapshot_version: u64,
        gateway_key: &ObjectKey,
        target: &BackendTarget,
        listener_scheme: ListenerScheme,
        rewrite_host: Option<&str>,
        timeouts: RouteTimeouts,
        req: Request<Body>,
    ) -> Response<Body> {
        let deadline = request_deadline(timeouts);
        let budget = attempt_budget(timeouts, deadline);
        if budget.is_exhausted() {
            return status_response(StatusCode::GATEWAY_TIMEOUT, "request timeout exceeded");
        }
        match target {
            BackendTarget::Service {
                namespace,
                name,
                port,
                ..
            } => {
                self.forward_to_service(
                    state,
                    snapshot_version,
                    gateway_key,
                    namespace,
                    name,
                    *port,
                    listener_scheme,
                    rewrite_host,
                    budget,
                    req,
                )
                .await
            }
            BackendTarget::InferencePool {
                namespace, name, ..
            } => {
                self.forward_to_inference_pool(
                    state,
                    snapshot_version,
                    gateway_key,
                    namespace,
                    name,
                    rewrite_host,
                    budget,
                    req,
                )
                .await
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal retry/buffered dispatch helper threading matched route state"
    )]
    async fn forward_primary_buffered(
        &self,
        state: &CompiledGatewayState,
        snapshot_version: u64,
        gateway_key: &ObjectKey,
        target: &BackendTarget,
        listener_scheme: ListenerScheme,
        parts: Parts,
        body_bytes: Bytes,
        rewrite_host: Option<&str>,
        timeouts: RouteTimeouts,
        retry: Option<&RouteRetry>,
        max_retries: u32,
    ) -> Response<Body> {
        let deadline = request_deadline(timeouts);
        match target {
            BackendTarget::InferencePool {
                namespace, name, ..
            } => {
                let budget = attempt_budget(timeouts, deadline);
                if budget.is_exhausted() {
                    return status_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "request timeout exceeded",
                    );
                }
                let req = Request::from_parts(parts, Body::from(body_bytes));
                self.forward_to_inference_pool(
                    state,
                    snapshot_version,
                    gateway_key,
                    namespace,
                    name,
                    rewrite_host,
                    budget,
                    req,
                )
                .await
            }
            BackendTarget::Service {
                namespace,
                name,
                port,
                ..
            } => {
                let mut attempt = 0u32;
                loop {
                    let budget = attempt_budget(timeouts, deadline);
                    if budget.is_exhausted() {
                        return status_response(
                            StatusCode::GATEWAY_TIMEOUT,
                            "request timeout exceeded",
                        );
                    }
                    let req = rebuild_request(&parts, body_bytes.clone());
                    let resp = self
                        .forward_to_service(
                            state,
                            snapshot_version,
                            gateway_key,
                            namespace,
                            name,
                            *port,
                            listener_scheme,
                            rewrite_host,
                            budget,
                            req,
                        )
                        .await;

                    let should_retry = attempt < max_retries
                        && retry.is_some_and(|cfg| is_retryable_status(cfg, resp.status()));
                    if !should_retry {
                        return resp;
                    }
                    attempt += 1;

                    if let Some(backoff) = retry.and_then(|r| r.backoff).filter(|d| !d.is_zero()) {
                        if let Some(dl) = deadline {
                            let remaining = dl.saturating_duration_since(Instant::now());
                            if remaining <= backoff {
                                return status_response(
                                    StatusCode::GATEWAY_TIMEOUT,
                                    "request timeout exceeded during retry backoff",
                                );
                            }
                        }
                        sleep(backoff).await;
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal service forwarding helper"
    )]
    async fn forward_to_service(
        &self,
        state: &CompiledGatewayState,
        snapshot_version: u64,
        gateway_key: &ObjectKey,
        namespace: &str,
        name: &str,
        port: u16,
        listener_scheme: ListenerScheme,
        rewrite_host: Option<&str>,
        budget: AttemptBudget,
        req: Request<Body>,
    ) -> Response<Body> {
        let resolution = self.resolve_service_port(namespace, name, port);
        let (endpoint, tls_resolution) = match resolution {
            ServicePortResolution::Resolved(port_name) => {
                let tls_key = BackendTlsTargetKey::service(namespace, name, port_name.clone());
                let tls_resolution = state.backend_tls_for(gateway_key, &tls_key);
                if let BackendTlsResolution::Invalid(reason) = tls_resolution {
                    warn!(%gateway_key, namespace, name, %reason, "failing closed on invalid Service BackendTLSPolicy");
                    return status_response(StatusCode::BAD_GATEWAY, "invalid backend TLS policy");
                }
                match self.pick_service_endpoint_with(
                    namespace,
                    name,
                    ServicePortResolution::Resolved(port_name),
                ) {
                    Ok(endpoint) => (endpoint, tls_resolution),
                    Err(reason) => {
                        debug!(
                            namespace,
                            name,
                            port,
                            ?reason,
                            "no routable Service endpoint"
                        );
                        return status_response(StatusCode::SERVICE_UNAVAILABLE, reason.message());
                    }
                }
            }
            other => match self.pick_service_endpoint_with(namespace, name, other) {
                Ok(endpoint) => {
                    let tls_key =
                        BackendTlsTargetKey::service(namespace, name, endpoint.port_name.clone());
                    let tls_resolution = state.backend_tls_for(gateway_key, &tls_key);
                    (endpoint, tls_resolution)
                }
                Err(reason) => {
                    let base_tls_key = BackendTlsTargetKey::service(namespace, name, None);
                    if let BackendTlsResolution::Invalid(tls_err) =
                        state.backend_tls_for(gateway_key, &base_tls_key)
                    {
                        warn!(%gateway_key, namespace, name, reason = %tls_err, "failing closed on invalid Service BackendTLSPolicy");
                        return status_response(
                            StatusCode::BAD_GATEWAY,
                            "invalid backend TLS policy",
                        );
                    }
                    debug!(
                        namespace,
                        name,
                        port,
                        ?reason,
                        "no routable Service endpoint"
                    );
                    return status_response(StatusCode::SERVICE_UNAVAILABLE, reason.message());
                }
            },
        };

        let (scheme, client) = match tls_resolution {
            BackendTlsResolution::Invalid(reason) => {
                warn!(%gateway_key, namespace, name, %reason, "failing closed on invalid Service section BackendTLSPolicy");
                return status_response(StatusCode::BAD_GATEWAY, "invalid backend TLS policy");
            }
            BackendTlsResolution::Plaintext => ("http", None),
            BackendTlsResolution::Configured(compiled_tls) => {
                match self.tls_client_for(snapshot_version, &compiled_tls) {
                    Ok(client) => ("https", Some(client)),
                    Err(reason) => {
                        warn!(%gateway_key, namespace, name, %reason, "failed to build backend TLS client");
                        return status_response(
                            StatusCode::BAD_GATEWAY,
                            "failed to build backend TLS client",
                        );
                    }
                }
            }
        };

        let Ok(upstream_url) = Url::parse(&endpoint.url(scheme)) else {
            return status_response(StatusCode::BAD_GATEWAY, "invalid endpoint URL");
        };
        let attempt_deadline = match budget {
            AttemptBudget::Limit(limit) => Some(Instant::now() + limit),
            AttemptBudget::Default | AttemptBudget::Unbounded => None,
        };
        let mut proxy_target = ProxyTarget::new(upstream_url).with_listener_scheme(listener_scheme);
        proxy_target.host_override = rewrite_host.map(str::to_owned);
        proxy_target.timeout = budget.proxy_timeout();
        let resp = match client {
            // TLS clients pin the policy hostname as the wire SNI and
            // verification identity while dialing the endpoint address, and
            // never follow upstream redirects.
            Some(client) => {
                self.service_proxy
                    .forward_with_client(&client, req, &proxy_target)
                    .await
            }
            None => self.service_proxy.forward(req, &proxy_target).await,
        };
        match attempt_deadline {
            Some(deadline) => wrap_response_body_deadline(resp, deadline, namespace, name),
            None => resp,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal InferencePool forwarding helper"
    )]
    async fn forward_to_inference_pool(
        &self,
        state: &CompiledGatewayState,
        snapshot_version: u64,
        gateway_key: &ObjectKey,
        namespace: &str,
        name: &str,
        rewrite_host: Option<&str>,
        budget: AttemptBudget,
        mut req: Request<Body>,
    ) -> Response<Body> {
        let Some(inference_router) = self.inference_router.as_ref() else {
            debug!(
                namespace,
                name, "no pool-scoped inference router configured"
            );
            return status_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "InferencePool backends are not supported by this gateway",
            );
        };

        if has_section_scoped_pool_tls_policy(state, namespace, name) {
            warn!(
                %gateway_key,
                namespace,
                name,
                "failing closed on unsupported per-port (sectionName) BackendTLSPolicy for InferencePool"
            );
            return status_response(
                StatusCode::BAD_GATEWAY,
                "unsupported per-port backend TLS policy",
            );
        }

        let tls_key = BackendTlsTargetKey::inference_pool(namespace, name, None);
        let pool_tls = match state.backend_tls_for(gateway_key, &tls_key) {
            BackendTlsResolution::Invalid(reason) => {
                warn!(%gateway_key, namespace, name, %reason, "failing closed on invalid InferencePool BackendTLSPolicy");
                return status_response(StatusCode::BAD_GATEWAY, "invalid backend TLS policy");
            }
            BackendTlsResolution::Configured(compiled_tls) => {
                match self.pool_tls_for(snapshot_version, &compiled_tls) {
                    Ok(ctx) => Some(ctx),
                    Err(reason) => {
                        warn!(%gateway_key, namespace, name, %reason, "failed to validate InferencePool backend TLS policy");
                        return status_response(
                            StatusCode::BAD_GATEWAY,
                            "failed to build backend TLS client",
                        );
                    }
                }
            }
            BackendTlsResolution::Plaintext => None,
        };

        let Ok(pool_key) = InferencePoolKey::new(namespace, name) else {
            return status_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid InferencePool key",
            );
        };
        req.extensions_mut()
            .insert(Arc::new(InferencePoolScope::new(pool_key, pool_tls)));

        if let Some(host_override) = rewrite_host {
            match HeaderValue::from_str(host_override) {
                Ok(val) => {
                    req.headers_mut().insert(HOST, val);
                }
                Err(err) => {
                    warn!(error = %err, "invalid Host rewrite header for InferencePool");
                    return status_response(
                        StatusCode::BAD_GATEWAY,
                        "invalid Host header override",
                    );
                }
            }
        }

        let attempt_deadline = match budget {
            AttemptBudget::Limit(limit) => Some(Instant::now() + limit),
            AttemptBudget::Default | AttemptBudget::Unbounded => None,
        };
        let call = inference_router.clone().oneshot(req);
        let result = match attempt_deadline {
            Some(deadline) => match timeout_at(deadline, call).await {
                Ok(res) => res,
                Err(_) => {
                    return status_response(
                        StatusCode::GATEWAY_TIMEOUT,
                        "inference pool request timed out",
                    );
                }
            },
            None => call.await,
        };
        match result {
            Ok(resp) => match attempt_deadline {
                Some(deadline) => wrap_response_body_deadline(resp, deadline, namespace, name),
                None => resp,
            },
            Err(infallible) => match infallible {},
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "spawns best-effort async mirror task"
    )]
    fn spawn_mirror(
        self: &Arc<Self>,
        state: Arc<CompiledGatewayState>,
        snapshot_version: u64,
        gateway_key: ObjectKey,
        mirror_target: BackendTarget,
        listener_scheme: ListenerScheme,
        parts: &Parts,
        rewrite_host: Option<String>,
        timeouts: RouteTimeouts,
        body_bytes: Bytes,
    ) {
        let Ok(count_permit) = Arc::clone(&self.mirror_permits).try_acquire_owned() else {
            debug!(
                limit = self.config.max_inflight_mirrors,
                "dropping RequestMirror: in-flight mirror limit reached"
            );
            return;
        };
        let byte_permit = if body_bytes.is_empty() {
            None
        } else {
            if body_bytes.len() > self.config.max_inflight_mirror_bytes {
                debug!(
                    body_bytes = body_bytes.len(),
                    limit_bytes = self.config.max_inflight_mirror_bytes,
                    "dropping RequestMirror: body exceeds in-flight mirror byte budget"
                );
                return;
            }
            let Ok(need) = u32::try_from(body_bytes.len()) else {
                debug!(
                    body_bytes = body_bytes.len(),
                    "dropping RequestMirror: body exceeds byte semaphore range"
                );
                return;
            };
            match Arc::clone(&self.mirror_byte_permits).try_acquire_many_owned(need) {
                Ok(permit) => Some(permit),
                Err(_) => {
                    debug!(
                        body_bytes = body_bytes.len(),
                        limit_bytes = self.config.max_inflight_mirror_bytes,
                        "dropping RequestMirror: in-flight mirror byte budget reached"
                    );
                    return;
                }
            }
        };
        let lifetime = timeouts
            .request
            .filter(|d| !d.is_zero())
            .unwrap_or(self.config.mirror_timeout);
        let mut req = rebuild_request(parts, body_bytes);
        let dispatcher = Arc::clone(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "Gateway API RequestMirror is best-effort fire-and-forget and must not block the primary response; the task is bounded by count/byte semaphore permits and a deadline"
        )]
        tokio::spawn(async move {
            let (_count_permit, _byte_permit) = (count_permit, byte_permit);
            apply_request_header_modifiers(mirror_target.filters(), req.headers_mut());
            let effective_host =
                url_rewrite_host(mirror_target.filters()).or(rewrite_host.as_deref());

            let forward = dispatcher.forward_primary_streaming(
                &state,
                snapshot_version,
                &gateway_key,
                &mirror_target,
                listener_scheme,
                effective_host,
                timeouts,
                req,
            );
            match timeout(lifetime, forward).await {
                Ok(resp) => {
                    debug!(status = %resp.status(), "completed async RequestMirror dispatch");
                }
                Err(_) => {
                    debug!(
                        timeout_ms = lifetime.as_millis(),
                        "abandoned async RequestMirror dispatch after its deadline"
                    );
                }
            }
        });
    }

    fn resolve_service_port(
        &self,
        namespace: &str,
        name: &str,
        port: u16,
    ) -> ServicePortResolution {
        self.service_ports
            .as_ref()
            .map_or(ServicePortResolution::Unknown, |store| {
                store.resolve(namespace, name, port)
            })
    }

    fn pick_service_endpoint_with(
        &self,
        namespace: &str,
        name: &str,
        resolution: ServicePortResolution,
    ) -> Result<ResolvedEndpoint, EndpointUnavailable> {
        if !self.endpoint_slices.is_synced() {
            return Err(EndpointUnavailable::NotSynced);
        }
        let candidates = match resolution {
            ServicePortResolution::Resolved(port_name) => {
                self.endpoint_slices
                    .endpoints_for_port(namespace, name, port_name.as_deref())
            }
            ServicePortResolution::MissingPort => return Err(EndpointUnavailable::MissingPort),
            ServicePortResolution::Unknown => {
                if self.service_ports.is_some() {
                    // A ServicePortStore is configured, so an unknown Service
                    // either has not synced yet or does not exist. Fail closed
                    // rather than inferring the port from ready EndpointSlices
                    // (a multi-port Service whose pods currently expose only
                    // one named targetPort would otherwise route a different
                    // Service port to the wrong container port).
                    return Err(EndpointUnavailable::UnknownService);
                }
                // Without a ServicePortStore the backendRef port cannot be
                // mapped onto an EndpointSlice port; only a single-port Service
                // is unambiguous.
                let all = self.endpoint_slices.endpoints(namespace, name);
                let Some(first) = all.first() else {
                    return Err(EndpointUnavailable::NoReadyEndpoints);
                };
                if all.iter().any(|ep| ep.port_name != first.port_name) {
                    return Err(EndpointUnavailable::AmbiguousPort);
                }
                all
            }
        };
        if candidates.is_empty() {
            return Err(EndpointUnavailable::NoReadyEndpoints);
        }
        let idx = rand::random_range(0..candidates.len());
        Ok(candidates[idx].clone())
    }

    fn tls_client_for(
        &self,
        snapshot_version: u64,
        compiled: &CompiledBackendTls,
    ) -> Result<ServiceProxyClient, String> {
        cached_for(&self.tls_clients, snapshot_version, compiled.digest, || {
            let policy = to_worker_tls_policy(compiled);
            let tls_config = build_client_config(&policy, false).map_err(|err| err.to_string())?;
            let server_name = policy
                .sni_hostname
                .map(|host| {
                    ServerName::try_from(host)
                        .map_err(|err| format!("invalid BackendTLSPolicy hostname: {err}"))
                })
                .transpose()?;
            Ok(self
                .service_proxy
                .build_tls_client(Arc::new(tls_config), server_name))
        })
    }

    fn pool_tls_for(
        &self,
        snapshot_version: u64,
        compiled: &CompiledBackendTls,
    ) -> Result<Arc<PoolTlsContext>, String> {
        cached_for(
            &self.pool_tls_contexts,
            snapshot_version,
            compiled.digest,
            || PoolTlsContext::new(to_worker_tls_policy(compiled)).map(Arc::new),
        )
    }
}

fn cached_for<T: Clone>(
    slot: &RwLock<SnapshotCacheSlot<T>>,
    snapshot_version: u64,
    digest: [u8; 32],
    build: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    {
        let guard = slot.read();
        if guard.version == snapshot_version {
            if let Some(entry) = guard.entries.get(&digest) {
                return Ok(entry.clone());
            }
        }
    }
    {
        let mut guard = slot.write();
        if snapshot_version > guard.version {
            guard.previous = std::mem::take(&mut guard.entries);
            guard.version = snapshot_version;
        }
        if snapshot_version == guard.version {
            if let Some(entry) = guard.entries.get(&digest) {
                return Ok(entry.clone());
            }
            if let Some(entry) = guard.previous.remove(&digest) {
                guard.entries.insert(digest, entry.clone());
                return Ok(entry);
            }
        } else if let Some(entry) = guard
            .entries
            .get(&digest)
            .or_else(|| guard.previous.get(&digest))
        {
            return Ok(entry.clone());
        }
    }
    let built = build()?;
    let mut guard = slot.write();
    if snapshot_version > guard.version {
        guard.previous = std::mem::take(&mut guard.entries);
        guard.version = snapshot_version;
    }
    if snapshot_version == guard.version {
        return Ok(guard.entries.entry(digest).or_insert(built).clone());
    }
    Ok(built)
}

/// Whether `state` contains any per-port (`sectionName`) `BackendTLSPolicy`
/// targeting the `InferencePool` `(namespace, name)`.
///
/// Per-port (`sectionName`) `BackendTLSPolicy` on `InferencePool` is not yet
/// supported; both discovery planning and request dispatch check this
/// predicate to fail closed rather than falling back to plaintext.
pub(crate) fn has_section_scoped_pool_tls_policy(
    state: &CompiledGatewayState,
    namespace: &str,
    name: &str,
) -> bool {
    let base = BackendTlsTargetKey::inference_pool(namespace, name, None);
    state
        .backend_tls
        .range((Bound::Excluded(&base), Bound::Unbounded))
        .next()
        .is_some_and(|(key, _)| {
            key.group == base.group
                && key.kind == base.kind
                && key.namespace == base.namespace
                && key.name == base.name
                && key.section_name.is_some()
        })
}

/// Converts a compiled Gateway API [`CompiledBackendTls`] policy into a worker
/// [`BackendTlsPolicyConfig`].
pub fn to_worker_tls_policy(tls: &CompiledBackendTls) -> BackendTlsPolicyConfig {
    let client_identity = tls.client_certificate.as_ref().map(|cert| {
        let mut pem = Vec::with_capacity(cert.cert_pem.len() + cert.key_pem.len() + 1);
        pem.extend_from_slice(&cert.cert_pem);
        if !pem.ends_with(b"\n") {
            pem.push(b'\n');
        }
        pem.extend_from_slice(&cert.key_pem);
        pem
    });
    BackendTlsPolicyConfig {
        ca_certificates: tls.ca_certificates.clone(),
        use_well_known_roots: tls.use_well_known_roots,
        sni_hostname: (!tls.hostname.is_empty()).then(|| tls.hostname.clone()),
        subject_alt_names: tls
            .subject_alt_names
            .iter()
            .map(|san| match san {
                CompiledSubjectAltName::Hostname(host) => BackendSan::Hostname(host.clone()),
                CompiledSubjectAltName::Uri(uri) => BackendSan::Uri(uri.clone()),
            })
            .collect(),
        client_identity,
    }
}

fn apply_request_header_modifiers(filters: &[RouteFilter], headers: &mut HeaderMap) {
    for filter in filters {
        if let RouteFilter::RequestHeaderModifier(modifier) = filter {
            modifier.apply(headers);
        }
    }
}

fn apply_response_header_modifiers(filters: &[RouteFilter], headers: &mut HeaderMap) {
    for filter in filters {
        if let RouteFilter::ResponseHeaderModifier(modifier) = filter {
            modifier.apply(headers);
        }
    }
}

fn url_rewrite_host(filters: &[RouteFilter]) -> Option<&str> {
    filters.iter().rev().find_map(|filter| match filter {
        RouteFilter::UrlRewrite(rewrite) => rewrite.hostname.as_deref(),
        _ => None,
    })
}

fn url_rewrite_path(filters: &[RouteFilter]) -> Option<&PathModifier> {
    filters.iter().rev().find_map(|filter| match filter {
        RouteFilter::UrlRewrite(rewrite) => rewrite.path.as_ref(),
        _ => None,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs Gateway API RequestRedirect response"
)]
fn build_redirect_response(
    redirect: &RequestRedirect,
    listener_scheme: ListenerScheme,
    raw_host: &str,
    listener_port: u16,
    path: &str,
    query: Option<&str>,
    matched_prefix: Option<&str>,
    rule_filters: &[RouteFilter],
) -> Response<Body> {
    let bare_host = strip_host_port(raw_host);
    let location = redirect.location(
        listener_scheme.as_str(),
        bare_host,
        listener_port,
        path,
        query,
        matched_prefix,
    );
    let status = match StatusCode::from_u16(redirect.status_code) {
        Ok(status) if status.is_redirection() => status,
        _ => {
            warn!(
                status_code = redirect.status_code,
                "RequestRedirect carries a non-redirect status code"
            );
            return status_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid redirect status code",
            );
        }
    };
    let location = match HeaderValue::from_str(&location) {
        Ok(val) => val,
        Err(err) => {
            warn!(error = %err, "RequestRedirect produced an invalid Location header");
            return status_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid redirect location",
            );
        }
    };
    let mut resp = Response::new(Body::empty());
    *resp.status_mut() = status;
    resp.headers_mut().insert(LOCATION, location);
    apply_response_header_modifiers(rule_filters, resp.headers_mut());
    resp
}

fn extract_host(req: &Request<Body>) -> &str {
    if let Some(host) = req
        .headers()
        .get(HOST)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
    {
        return host;
    }
    req.uri()
        .authority()
        .map(|a| a.as_str())
        .unwrap_or_default()
}

fn strip_host_port(host: &str) -> &str {
    let trimmed = host.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split_once(']').map_or(rest, |(ip, _)| ip)
    } else {
        match trimmed.rsplit_once(':') {
            Some((name, port))
                if !name.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) =>
            {
                name
            }
            _ => trimmed,
        }
    }
}

/// The request body length declared by `Content-Length`, if any.
fn declared_body_len(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse().ok())
}

fn rewrite_request_path(
    parts: &mut Parts,
    new_path: &str,
    scope: &'static str,
) -> Result<(), Response<Body>> {
    match replace_uri_path(&parts.uri, new_path) {
        Ok(uri) => {
            parts.uri = uri;
            Ok(())
        }
        Err(err) => {
            warn!(error = %err, scope, "failed to apply URLRewrite path modifier");
            Err(status_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "invalid rewritten request URI",
            ))
        }
    }
}

/// Replaces the path of `orig`, keeping its query and any scheme and
/// authority (HTTP/2 requests carry the client's `:authority` there).
fn replace_uri_path(orig: &Uri, new_path: &str) -> Result<Uri, HttpError> {
    let path_and_query = match orig.query() {
        Some(q) if !q.is_empty() => format!("{new_path}?{q}"),
        _ => new_path.to_owned(),
    };
    let mut parts = orig.clone().into_parts();
    parts.path_and_query = Some(path_and_query.parse()?);
    Ok(Uri::from_parts(parts)?)
}

fn request_deadline(timeouts: RouteTimeouts) -> Option<Instant> {
    timeouts
        .request
        .filter(|d| !d.is_zero())
        .map(|d| Instant::now() + d)
}

/// The time budget of one backend attempt. A zero `request` or
/// `backendRequest` disables that timeout, which is distinct from leaving it
/// unset (`AttemptBudget::Default`).
fn attempt_budget(timeouts: RouteTimeouts, deadline: Option<Instant>) -> AttemptBudget {
    let remaining = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
    match (timeouts.backend_request, remaining) {
        (Some(backend), Some(rem)) if !backend.is_zero() => AttemptBudget::Limit(backend.min(rem)),
        (Some(backend), None) if !backend.is_zero() => AttemptBudget::Limit(backend),
        (_, Some(rem)) => AttemptBudget::Limit(rem),
        (Some(_), None) => AttemptBudget::Unbounded,
        (None, None) if timeouts.request.is_some() => AttemptBudget::Unbounded,
        (None, None) => AttemptBudget::Default,
    }
}

fn is_retryable_status(retry: &RouteRetry, status: StatusCode) -> bool {
    if retry.codes.is_empty() {
        matches!(
            status,
            StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE | StatusCode::GATEWAY_TIMEOUT
        )
    } else {
        retry.codes.contains(&status.as_u16())
    }
}

fn rebuild_request(parts: &Parts, body_bytes: Bytes) -> Request<Body> {
    let mut req = Request::new(Body::from(body_bytes));
    *req.method_mut() = parts.method.clone();
    *req.uri_mut() = parts.uri.clone();
    *req.version_mut() = parts.version;
    *req.headers_mut() = parts.headers.clone();
    if let Some(connect_info) = parts.extensions.get::<ConnectInfo<SocketAddr>>() {
        req.extensions_mut().insert(*connect_info);
    }
    if let Some(client_cert) = parts.extensions.get::<ClientCertIdentity>() {
        req.extensions_mut().insert(client_cert.clone());
    }
    req
}

/// Bounds an upstream response body stream by the matched route's deadline so
/// an upstream that sends headers immediately and stalls mid-body cannot live
/// past `timeouts.request` or `timeouts.backendRequest`.
struct DeadlineBody {
    inner: Body,
    deadline: Pin<Box<Sleep>>,
    backend_namespace: String,
    backend_name: String,
    timed_out: bool,
}

impl DeadlineBody {
    fn new(
        inner: Body,
        deadline: Instant,
        backend_namespace: String,
        backend_name: String,
    ) -> Self {
        Self {
            inner,
            deadline: Box::pin(sleep_until(deadline)),
            backend_namespace,
            backend_name,
            timed_out: false,
        }
    }
}

impl HttpBody for DeadlineBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.timed_out || self.inner.is_end_stream() {
            return Poll::Ready(None);
        }
        if self.deadline.as_mut().poll(cx).is_ready() {
            self.timed_out = true;
            // Drop the underlying upstream stream immediately instead of
            // waiting for the caller to drop `DeadlineBody`.
            self.inner = Body::empty();
            warn!(
                namespace = %self.backend_namespace,
                name = %self.backend_name,
                "aborting upstream response body: route timeout exceeded"
            );
            return Poll::Ready(Some(Err(axum::Error::new(io::Error::new(
                io::ErrorKind::TimedOut,
                "route response timeout exceeded",
            )))));
        }
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.timed_out || self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

fn wrap_response_body_deadline(
    resp: Response<Body>,
    deadline: Instant,
    backend_namespace: &str,
    backend_name: &str,
) -> Response<Body> {
    if resp.body().is_end_stream() || !extract_error_code_from_response(&resp).is_empty() {
        return resp;
    }
    let ns = backend_namespace.to_owned();
    let name = backend_name.to_owned();
    resp.map(|body| Body::new(DeadlineBody::new(body, deadline, ns, name)))
}

fn status_response(status: StatusCode, message: &'static str) -> Response<Body> {
    let mut resp = Response::new(Body::from(message));
    *resp.status_mut() = status;
    resp
}

#[cfg(test)]
#[path = "../../tests/unit/gateway_api/dispatcher/tests.rs"]
mod tests;
