//! Runtime orchestrator for native Kubernetes Gateway API mode.
//!
//! Connects the compiled [`smg_gateway_api`] controller, [`LeaseElector`]
//! leader election, [`EndpointSliceStore`] and [`ServicePortStore`] watchers,
//! [`GatewayApiDispatcher`], and [`ListenerManager`] behind a single
//! graceful-shutdown [`CancellationToken`].
//!
//! Scope:
//! - Every watch is restricted to the target Gateway's namespace, so HTTPRoutes,
//!   Services, and EndpointSlices in other namespaces are ignored.
//! - Requests are matched only against the target Gateway's listeners.
//! - `InferencePool` backends route through an allow-listed view of the
//!   gateway's data-plane router when [`InferencePoolIntegration`] is supplied,
//!   and fail closed (`503`) otherwise.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use axum::{
    body::Body,
    extract::Extension,
    http::{Method, Request},
    middleware::{from_fn, Next},
    response::Response,
    routing::any,
    Router,
};
use futures::StreamExt;
use k8s_openapi::api::core::v1::Service;
use kube::{
    runtime::{watcher, watcher::Event, WatchStreamExt},
    Api, Client,
};
use smg_gateway_api::{
    compiler::{
        BackendTlsResolution, BackendTlsTargetKey, CompiledBackendTls, CompiledGatewayState,
        CompiledInferencePool, CompilerConfig, SelfEndpointPicker, SMG_CONTROLLER_NAME,
    },
    crds::GatewayStatusAddress,
    matcher::{
        AppProtocol, CompiledListener, ListenerProtocol as RouteListenerProtocol, RouteTable,
    },
    snapshot_channel, GatewayController, GatewayControllerConfig, GatewaySnapshotHandle,
    GatewaySnapshotPublisher, LeaseConfigError, LeaseElector, LeaseElectorConfig, ObjectKey,
};
use smg_service_discovery::{
    run_inference_pool_discovery, watch_endpoint_slices, DiscoveryHost, EndpointSliceStore,
    InferencePoolDiscoveryConfig, InferencePoolTarget, PoolTransport, H2C_APP_PROTOCOL,
    HTTP_APP_PROTOCOL,
};
use smg_worker::{
    connection::backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry},
    identity::basic::ConnectionMode,
    inference_pool::InferencePoolKey,
};
use thiserror::Error;
use tokio::{
    sync::watch,
    task::JoinHandle,
    time::{sleep_until, timeout, timeout_at, Instant},
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::{
    config::{ConfigError, RouterConfig},
    gateway_api::{
        config::DEFAULT_LEASE_NAME_PREFIX,
        dispatcher::{
            has_section_scoped_pool_tls_policy, to_worker_tls_policy, GatewayApiDispatcher,
            GatewayApiDispatcherConfig, ServicePort, ServicePortStore,
        },
        listeners::{
            normalize_pattern, DynamicSniResolver, ListenerBinding, ListenerError, ListenerManager,
            ListenerPort, ListenerProtocol, ListenerSetConfig, ListenerSocketTls, PemKeyPair,
            SniTableConfig,
        },
        service_proxy::{ListenerScheme, ServiceProxy, ServiceProxyConfig},
    },
    routers::inference_pool::pool_route_not_available,
    server::{connection_timeouts::ConnectionTimeouts, install_crypto_provider},
};

/// Errors returned while starting [`GatewayApiRuntime`].
#[derive(Debug, Error)]
pub enum GatewayApiRuntimeError {
    #[error("invalid Gateway API configuration: {0}")]
    Config(#[from] ConfigError),
    #[error("failed to initialize Kubernetes client: {0}")]
    KubernetesClient(#[from] kube::Error),
    #[error("invalid Lease leader-election configuration: {0}")]
    LeaseConfig(#[from] LeaseConfigError),
    #[error("failed to build Gateway API service proxy client: {0}")]
    ServiceProxy(#[from] std::io::Error),
}

/// First delay before retrying a listener reconcile that failed to bind.
const BIND_RETRY_MIN: Duration = Duration::from_secs(1);
/// Upper bound on the listener bind retry delay.
const BIND_RETRY_MAX: Duration = Duration::from_secs(30);
/// Extra time past the listener drain budget that shutdown waits for tasks.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// Configuration driving [`GatewayApiRuntime`].
#[derive(Clone, Debug)]
pub struct GatewayApiRuntimeOptions {
    /// Controller name matched on `GatewayClass.spec.controllerName`.
    pub controller_name: String,
    /// Optional single namespace watched for Gateways, HTTPRoutes,
    /// InferencePools, EndpointSlices, and related objects (`None` watches all).
    pub namespace: Option<String>,
    /// GatewayClass name (used to derive the default leader-election Lease name).
    pub gateway_class_name: String,
    /// Optional Gateway name (used to derive the default leader-election Lease name).
    pub gateway_name: Option<String>,
    /// Optional target `Gateway` `<namespace>/<name>` restricting which
    /// Gateway listeners this runtime binds and matches requests against
    /// (`None` serves all compiled listeners).
    pub target_gateway: Option<ObjectKey>,
    /// Optional explicit Lease name for leader-elected status writes.
    pub lease_name: Option<String>,
    /// Namespace holding the leader-election Lease (defaults to `namespace` or `"default"`).
    pub lease_namespace: Option<String>,
    /// Opt-in watch for TLS `Secret` resources (listener certs and backend client certs).
    pub watch_secrets: bool,
    /// Opt-in watch for `BackendTLSPolicy` and CA `ConfigMap` resources (used
    /// by both `BackendTLSPolicy` and `Gateway.spec.tls.frontend` client-cert
    /// validation).
    pub watch_backend_tls: bool,
    /// Opt-in watch for cluster `Namespace` labels (`allowedRoutes.namespaces.from: Selector`).
    pub watch_namespace_labels: bool,
    /// Addresses published in `Gateway.status.addresses`. When empty, existing
    /// addresses written by external controllers are left untouched.
    pub gateway_addresses: Vec<GatewayStatusAddress>,
    /// SMG's own Kubernetes Service accepted as `InferencePool.spec.endpointPickerRef`
    /// (for GAIE <=v1.5 pools where the field is required).
    pub self_endpoint_picker: Option<SelfEndpointPicker>,
    /// Ports reserved for static SMG listeners (data, admin, probe, metrics, mesh)
    /// that dynamic Gateway API listeners must never attempt to bind.
    pub reserved_ports: BTreeSet<u16>,
    /// Listener bind, timeout, connection-limit, and drain settings.
    pub listener_config: ListenerSetConfig,
    /// Request dispatcher configuration.
    pub dispatcher_config: GatewayApiDispatcherConfig,
    /// Generic service reverse proxy configuration.
    pub service_proxy_config: ServiceProxyConfig,
    /// Process-local registry supplying compiled `BackendTLSPolicy` configs to
    /// worker registration probes, health checks, and load reads.
    ///
    /// Populated atomically on every snapshot change before updated
    /// [`InferencePoolTarget`]s are published to discovery.
    pub pool_backend_tls: Arc<PoolBackendTlsRegistry>,
}

impl Default for GatewayApiRuntimeOptions {
    fn default() -> Self {
        Self {
            controller_name: SMG_CONTROLLER_NAME.to_owned(),
            namespace: None,
            gateway_class_name: "smg".to_owned(),
            gateway_name: None,
            target_gateway: None,
            lease_name: None,
            lease_namespace: None,
            watch_secrets: false,
            watch_backend_tls: false,
            watch_namespace_labels: false,
            gateway_addresses: Vec::new(),
            self_endpoint_picker: None,
            reserved_ports: BTreeSet::new(),
            listener_config: ListenerSetConfig::default(),
            dispatcher_config: GatewayApiDispatcherConfig::default(),
            service_proxy_config: ServiceProxyConfig::default(),
            pool_backend_tls: Arc::new(PoolBackendTlsRegistry::new()),
        }
    }
}

impl GatewayApiRuntimeOptions {
    /// Builds validated runtime options from SMG's [`RouterConfig`] and bound
    /// static listener metadata.
    pub fn from_router_config(
        router_config: &RouterConfig,
        bind_ip: IpAddr,
        drain_timeout: Duration,
        extra_reserved_ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ConfigError> {
        let gw_cfg = &router_config.gateway_api;
        gw_cfg.validate(
            router_config.port,
            router_config.admin_port,
            router_config.health_check_port,
        )?;
        let gw_ref = gw_cfg
            .parsed_gateway_name()?
            .ok_or_else(|| ConfigError::MissingRequired {
                field: "gateway_api.gateway_name (--gateway-name)".to_owned(),
            })?;
        let lease_name = gw_cfg.effective_lease_name()?;
        let gateway_addresses = gw_cfg
            .parsed_gateway_addresses()?
            .into_iter()
            .map(|addr| GatewayStatusAddress {
                type_: Some(addr.kind.as_gateway_api_str().to_owned()),
                value: addr.value,
            })
            .collect();
        let self_endpoint_picker = gw_cfg.parsed_endpoint_picker()?;

        let mut reserved_ports = BTreeSet::from([router_config.port]);
        if let Some(admin_port) = router_config.admin_port {
            reserved_ports.insert(admin_port);
        }
        if let Some(health_port) = router_config.health_check_port {
            reserved_ports.insert(health_port);
        }
        reserved_ports.extend(extra_reserved_ports);

        Ok(Self {
            controller_name: gw_cfg.controller_name.clone(),
            namespace: Some(gw_ref.namespace.clone()),
            gateway_class_name: gw_cfg.gateway_class_name.clone(),
            gateway_name: Some(gw_ref.name.clone()),
            target_gateway: Some(ObjectKey::new(gw_ref.namespace.clone(), gw_ref.name)),
            lease_name,
            lease_namespace: Some(gw_ref.namespace),
            watch_secrets: gw_cfg.watch_secrets,
            watch_backend_tls: gw_cfg.watch_backend_tls,
            watch_namespace_labels: false,
            gateway_addresses,
            self_endpoint_picker,
            reserved_ports,
            listener_config: ListenerSetConfig {
                bind_ip,
                connection_timeouts: ConnectionTimeouts::from_secs(
                    router_config.header_read_timeout_secs,
                    router_config.idle_connection_timeout_secs,
                ),
                max_connections: router_config.max_connections,
                graceful_shutdown_timeout: drain_timeout,
                ..ListenerSetConfig::default()
            },
            dispatcher_config: GatewayApiDispatcherConfig::default(),
            service_proxy_config: ServiceProxyConfig::default(),
            pool_backend_tls: Arc::new(PoolBackendTlsRegistry::new()),
        })
    }

    /// Builds the [`GatewayControllerConfig`] derived from these runtime options.
    pub fn controller_config(&self) -> GatewayControllerConfig {
        GatewayControllerConfig {
            compiler: CompilerConfig {
                controller_name: self.controller_name.clone(),
                // Accepts GAIE <=v1.5 InferencePools whose required endpointPickerRef
                // names SMG's own Service. Until production startup wires a pool-scoped
                // inference router, data-plane requests to accepted pools still fail
                // closed with 503.
                self_endpoint_picker: self.self_endpoint_picker.clone(),
                gateway_addresses: self.gateway_addresses.clone(),
                require_secret_objects: self.watch_secrets,
                config_maps_watched: self.watch_backend_tls,
                backend_tls_policies_watched: self.watch_backend_tls,
            },
            namespace: self.namespace.clone(),
            gateway: self.target_gateway.clone(),
            watch_namespace_labels: self.watch_namespace_labels,
            watch_backend_tls_policies: self.watch_backend_tls,
            watch_tls_secrets: self.watch_secrets,
            watch_config_maps: self.watch_backend_tls,
            ..GatewayControllerConfig::default()
        }
    }
}

/// Maps active Gateway HTTP/HTTPS listeners and resolved TLS certificates from
/// a compiled snapshot into [`ListenerBinding`] entries for [`ListenerManager`].
///
/// Fail-closed invariants:
/// - Never binds plaintext HTTP on a port that has an HTTPS listener (mixed
///   HTTP + HTTPS on the same port is skipped).
/// - Never binds an HTTPS port without at least one validated certificate+key
///   pair, and skips any listener whose certificate Secret is missing or whose
///   PEM/key pair fails validation.
/// - Merges multiple HTTPS hostnames sharing one port into a single
///   [`SniTableConfig`].
pub fn snapshot_to_listener_bindings(state: &CompiledGatewayState) -> Vec<ListenerBinding> {
    snapshot_to_listener_bindings_filtered(state, None, &BTreeSet::new())
}

fn snapshot_to_listener_bindings_filtered(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
    reserved_ports: &BTreeSet<u16>,
) -> Vec<ListenerBinding> {
    plan_listeners(state, target_gateway, reserved_ports).0
}

/// Computes both the desired [`ListenerBinding`]s and the dispatcher's
/// fail-closed [`CompiledGatewayState`] in a single pass.
///
/// Only listeners belonging to `target_gateway` (when set), targeting
/// non-reserved ports, free of HTTP/HTTPS port conflicts, and (for HTTPS)
/// carrying a validated certificate covering their hostname are admitted into
/// the returned `RouteTable`. Rejected HTTPS listeners therefore cannot be
/// matched via another listener's wildcard or default certificate on the same
/// port.
pub fn plan_listeners(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
    reserved_ports: &BTreeSet<u16>,
) -> (Vec<ListenerBinding>, CompiledGatewayState) {
    let mut by_port: BTreeMap<u16, Vec<&CompiledListener>> = BTreeMap::new();
    for listener in state.routes.listeners() {
        if let Some(target) = target_gateway {
            if &listener.gateway != target {
                continue;
            }
        }
        if reserved_ports.contains(&listener.port) {
            warn!(
                port = listener.port,
                listener = %listener.name,
                gateway = %listener.gateway,
                "omitting Gateway listener targeting reserved SMG static listener port (fail-closed)"
            );
            continue;
        }
        by_port.entry(listener.port).or_default().push(listener);
    }

    let mut bindings = Vec::with_capacity(by_port.len());
    let mut accepted_listeners = Vec::new();
    for (port, listeners) in by_port {
        let has_http = listeners
            .iter()
            .any(|l| l.protocol == RouteListenerProtocol::Http);
        let has_https = listeners
            .iter()
            .any(|l| l.protocol == RouteListenerProtocol::Https);

        if has_http && has_https {
            warn!(
                port,
                "omitting port with conflicting HTTP and HTTPS listeners (fail-closed)"
            );
            continue;
        }

        if has_http {
            bindings.push(ListenerBinding {
                port,
                protocol: ListenerProtocol::Http,
            });
            accepted_listeners.extend(listeners.into_iter().cloned());
            continue;
        }

        if let Some((sni_table, accepted)) = compile_port_sni_table(state, port, &listeners) {
            bindings.push(ListenerBinding {
                port,
                protocol: ListenerProtocol::Https(sni_table),
            });
            accepted_listeners.extend(accepted);
        }
    }

    let mut scoped = state.clone();
    scoped.status = Default::default();
    scoped.routes = RouteTable::new(accepted_listeners);
    (bindings, scoped)
}

/// Maps a compiled snapshot and bind IP into [`ListenerSetConfig`] paired with
/// its desired [`ListenerBinding`] list.
pub fn snapshot_to_listener_set(
    state: &CompiledGatewayState,
    bind_ip: IpAddr,
) -> (ListenerSetConfig, Vec<ListenerBinding>) {
    let config = ListenerSetConfig {
        bind_ip,
        ..ListenerSetConfig::default()
    };
    (config, snapshot_to_listener_bindings(state))
}

fn resolve_pool_backend_tls(
    state: &CompiledGatewayState,
    pool_key: &ObjectKey,
    pool: &CompiledInferencePool,
    target_gateway: Option<&ObjectKey>,
) -> BackendTlsResolution {
    if has_section_scoped_pool_tls_policy(state, &pool_key.namespace, &pool_key.name) {
        return BackendTlsResolution::Invalid(
            "per-port (sectionName) BackendTLSPolicy on InferencePool is not yet supported"
                .to_owned(),
        );
    }
    let tls_key = BackendTlsTargetKey::inference_pool(&pool_key.namespace, &pool_key.name, None);
    if let Some(gateway) = target_gateway {
        return state.backend_tls_for(gateway, &tls_key);
    }

    // Without an explicit target_gateway (for example in-process tests),
    // resolve across every candidate Gateway and fail closed if any is invalid
    // or if multiple Gateways disagree on the effective TLS policy (such as
    // distinct GEP-3155 client certificates).
    let candidates: Vec<&ObjectKey> = if pool.referenced_by.is_empty() {
        state.gateways.iter().map(|gw| &gw.key).collect()
    } else {
        pool.referenced_by.iter().collect()
    };
    if candidates.is_empty() {
        return state.backend_tls_for(&ObjectKey::new("", ""), &tls_key);
    }

    let mut resolved: Option<Arc<CompiledBackendTls>> = None;
    let mut saw_plaintext = false;
    for gateway in candidates {
        match state.backend_tls_for(gateway, &tls_key) {
            BackendTlsResolution::Invalid(reason) => return BackendTlsResolution::Invalid(reason),
            BackendTlsResolution::Plaintext => saw_plaintext = true,
            BackendTlsResolution::Configured(compiled) => {
                if let Some(prev) = &resolved {
                    if prev.digest != compiled.digest {
                        return BackendTlsResolution::Invalid(
                            "multiple Gateways resolve conflicting BackendTLSPolicy \
                             configurations for InferencePool without target_gateway"
                                .to_owned(),
                        );
                    }
                } else {
                    resolved = Some(compiled);
                }
            }
        }
    }
    match (resolved, saw_plaintext) {
        (Some(compiled), false) => BackendTlsResolution::Configured(compiled),
        (None, _) => BackendTlsResolution::Plaintext,
        (Some(_), true) => BackendTlsResolution::Invalid(
            "multiple Gateways disagree on BackendTLSPolicy for InferencePool without \
             target_gateway"
                .to_owned(),
        ),
    }
}

/// Computes both the desired [`InferencePoolTarget`]s and the active
/// process-local [`BackendTlsPolicyConfig`] map for [`PoolBackendTlsRegistry`]
/// in a single pass over `state`.
///
/// Fail-closed invariants:
/// - Any per-port (`sectionName`) `BackendTLSPolicy` targeting an
///   `InferencePool` marks the pool [`PoolTransport::Invalid`] with a warning
///   and omits it from the policy map.
/// - Any invalid or unresolved `BackendTLSPolicy` (or broken Gateway
///   `spec.tls.backend.clientCertificateRef`) marks the pool
///   [`PoolTransport::Invalid`] and omits it from the policy map.
/// - A valid `BackendTLSPolicy` sets [`PoolTransport::Tls`] with the compiled
///   policy digest; for HTTP pools it inserts the converted
///   [`BackendTlsPolicyConfig`] into the returned policy map (gRPC pools fail
///   closed during endpoint projection until gRPC backend TLS is supported).
pub fn plan_inference_pools(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
) -> (
    Vec<InferencePoolTarget>,
    HashMap<InferencePoolKey, Arc<BackendTlsPolicyConfig>>,
) {
    let mut targets = Vec::with_capacity(state.inference_pools.len());
    let mut policies = HashMap::new();
    for (key, pool) in &state.inference_pools {
        let pool_key = match InferencePoolKey::new(&key.namespace, &key.name) {
            Ok(pool_key) => pool_key,
            Err(err) => {
                warn!(pool = %key, error = %err, "skipping InferencePool with invalid key");
                continue;
            }
        };
        let app_protocol = match pool.app_protocol {
            AppProtocol::Http => Some(HTTP_APP_PROTOCOL),
            AppProtocol::H2c => Some(H2C_APP_PROTOCOL),
        };
        let mut target = match InferencePoolTarget::new(
            pool_key.clone(),
            &pool.selector,
            &pool.target_ports,
            app_protocol,
        ) {
            Ok(target) => target,
            Err(err) => {
                warn!(pool = %key, error = %err, "skipping invalid InferencePool target");
                continue;
            }
        };
        match resolve_pool_backend_tls(state, key, pool, target_gateway) {
            BackendTlsResolution::Plaintext => {}
            BackendTlsResolution::Configured(compiled) => {
                // Derive the worker policy first so PoolTransport::Tls,
                // DiscoveredWorker.expected_pool_tls_digest, and
                // PoolBackendTlsRegistry share one canonical 32-byte digest.
                let worker_policy = to_worker_tls_policy(&compiled);
                let digest = worker_policy.digest();
                target = target.with_transport(PoolTransport::Tls { digest });
                match pool.app_protocol {
                    AppProtocol::Http => {
                        policies.insert(pool_key, Arc::new(worker_policy));
                    }
                    AppProtocol::H2c => {
                        warn!(
                            pool = %key,
                            "BackendTLSPolicy on gRPC (kubernetes.io/h2c) InferencePool is not \
                             yet supported; failing closed with zero endpoints"
                        );
                    }
                }
            }
            BackendTlsResolution::Invalid(reason) => {
                warn!(
                    pool = %key,
                    %reason,
                    "InferencePool BackendTLSPolicy invalid or unsupported; failing closed"
                );
                target = target.with_transport(PoolTransport::Invalid);
            }
        }
        targets.push(target);
    }
    (targets, policies)
}

/// Pools whose planned transport forbids plaintext traffic even though no
/// active HTTP TLS policy is installed in [`PoolBackendTlsRegistry`] (invalid
/// or unsupported policies such as `sectionName`, broken CA/client certs, or
/// gRPC+TLS).
fn blocked_pools_from_targets(targets: &[InferencePoolTarget]) -> HashSet<InferencePoolKey> {
    targets
        .iter()
        .filter(|target| {
            matches!(target.transport(), PoolTransport::Invalid)
                || (matches!(target.transport(), PoolTransport::Tls { .. })
                    && target.connection_mode() == ConnectionMode::Grpc)
        })
        .map(|target| target.key().clone())
        .collect()
}

/// Converts valid compiled `InferencePool`s from a snapshot into
/// [`InferencePoolTarget`] specs for Kubernetes Pod/EndpointSlice projection,
/// resolving each pool's effective `BackendTLSPolicy` for `target_gateway`.
pub fn snapshot_to_inference_pool_targets(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
) -> Vec<InferencePoolTarget> {
    plan_inference_pools(state, target_gateway).0
}

/// Returns `state` restricted to the listeners of `target_gateway` that pass
/// fail-closed binding validation (excluding other Gateways, mixed HTTP/HTTPS
/// ports, and HTTPS listeners with missing or invalid certificates). Status
/// updates are dropped because the dispatcher never reads them.
pub fn scope_snapshot_to_gateway(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
) -> CompiledGatewayState {
    plan_listeners(state, target_gateway, &BTreeSet::new()).1
}

/// Converts a Kubernetes `Service` into `(namespace, name, ports)` for
/// [`ServicePortStore`], skipping ports outside `1..=65535`.
pub fn service_ports_of(service: &Service) -> Option<(String, String, Vec<ServicePort>)> {
    let namespace = service.metadata.namespace.clone()?;
    let name = service.metadata.name.clone()?;
    let ports = service
        .spec
        .as_ref()
        .and_then(|spec| spec.ports.as_ref())
        .map(|ports| {
            ports
                .iter()
                .filter_map(|port| {
                    let number = u16::try_from(port.port).ok().filter(|p| *p != 0)?;
                    Some(ServicePort {
                        port: number,
                        name: port.name.clone().filter(|n| !n.is_empty()),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    Some((namespace, name, ports))
}

/// Data-plane router, worker-discovery host, and backend TLS policy registry
/// wiring `InferencePool` backends into [`GatewayApiRuntime`].
pub struct InferencePoolIntegration {
    /// The gateway's data-plane Axum [`Router`] (`apps.data`), wrapped in
    /// [`inference_pool_router`] before passing to [`GatewayApiDispatcher`].
    pub data: Router,
    /// The discovery host whose worker registry and job queue receive
    /// `InferencePool`-projected workers, or `None` when local Pod discovery is
    /// withheld (for example on a controller follower, where `InferencePool`
    /// backends are served only from controller-supplied workers labelled
    /// `smg.ai/discovery-provider=inference-pool` and
    /// `smg.ai/inference-pool=<ns>/<name>`, and otherwise return `503`
    /// `inference_pool_unavailable`).
    pub host: Option<Arc<dyn DiscoveryHost>>,
    /// Process-local registry supplying compiled `BackendTLSPolicy` configs to
    /// worker registration probes, health checks, and load reads.
    ///
    /// Populated atomically on every snapshot change **before** updated
    /// [`InferencePoolTarget`]s are published to discovery, so the policy is
    /// always visible before an `https://` pool worker is registered.
    pub pool_backend_tls: Arc<PoolBackendTlsRegistry>,
}

struct UnpackedInferenceIntegration {
    router: Option<Router>,
    host: Option<Arc<dyn DiscoveryHost>>,
    pool_backend_tls: Option<Arc<PoolBackendTlsRegistry>>,
}

fn unpack_inference_integration(
    inference: Option<InferencePoolIntegration>,
) -> UnpackedInferenceIntegration {
    match inference {
        Some(integration) => {
            if integration.host.is_none() {
                warn!(
                    "Gateway API InferencePool local Pod discovery is disabled (no local \
                     discovery host provided, e.g. controller follower mode); InferencePool \
                     backends are served only from controller-supplied workers labelled \
                     smg.ai/discovery-provider=inference-pool and \
                     smg.ai/inference-pool=<ns>/<name>, otherwise requests return 503 \
                     inference_pool_unavailable"
                );
            }
            UnpackedInferenceIntegration {
                router: Some(inference_pool_router(integration.data)),
                host: integration.host,
                pool_backend_tls: Some(integration.pool_backend_tls),
            }
        }
        None => UnpackedInferenceIntegration {
            router: None,
            host: None,
            pool_backend_tls: None,
        },
    }
}

/// Exact paths reachable through Gateway API `InferencePool` backends (POST only).
const INFERENCE_POOL_ALLOWED_PATHS: &[&str] = &[
    "/generate",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/rerank",
    "/rerank",
    "/v1/classify",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/responses",
    "/v1/audio/transcriptions",
];

/// Wraps `data` in a strict allow-list admitting only POST requests to exact
/// inference routes for `InferencePool` backends.
///
/// Any other method or path (including stored-response GET/DELETE,
/// conversations, `/v1/models`, realtime, health/info, tokenize, parse, wasm,
/// and admin routes) fails closed with `404 route_not_available_for_inference_pool`.
pub fn inference_pool_router(data: Router) -> Router {
    data.layer(from_fn(allow_inference_pool_route))
}

async fn allow_inference_pool_route(req: Request<Body>, next: Next) -> Response {
    if *req.method() == Method::POST && INFERENCE_POOL_ALLOWED_PATHS.contains(&req.uri().path()) {
        next.run(req).await
    } else {
        pool_route_not_available(format!(
            "Route {} {} is not available for InferencePool backends",
            req.method(),
            req.uri().path()
        ))
    }
}

/// Running Gateway API runtime holding owned background tasks, dynamic
/// listeners, dispatcher, and live `InferencePoolTarget` watch output.
pub struct GatewayApiRuntime {
    listener_manager: Arc<ListenerManager>,
    dispatcher: Arc<GatewayApiDispatcher>,
    scoped_snapshot: GatewaySnapshotHandle,
    pool_targets_rx: watch::Receiver<Vec<InferencePoolTarget>>,
    pool_backend_tls: Arc<PoolBackendTlsRegistry>,
    shutdown: CancellationToken,
    shutdown_timeout: Duration,
    tasks: Vec<JoinHandle<()>>,
}

impl GatewayApiRuntime {
    /// Starts the in-process reconciler and dynamic listener stack over an
    /// existing [`GatewaySnapshotHandle`], [`EndpointSliceStore`], and
    /// [`ServicePortStore`] (no live Kubernetes cluster required).
    ///
    /// `inference_router` serves `InferencePool` backends and must enforce the
    /// request's `Arc<InferencePoolScope>` extension; `None` makes those
    /// backends fail closed (see [`GatewayApiDispatcher::new`]).
    pub fn start_with_snapshot(
        snapshot: GatewaySnapshotHandle,
        endpoint_slices: Arc<EndpointSliceStore>,
        service_ports: Arc<ServicePortStore>,
        inference_router: Option<Router>,
        options: GatewayApiRuntimeOptions,
        shutdown: CancellationToken,
    ) -> Result<Self, GatewayApiRuntimeError> {
        Self::start_with_snapshot_inner(
            snapshot,
            endpoint_slices,
            service_ports,
            inference_router,
            options,
            shutdown,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn start_with_snapshot_observed(
        snapshot: GatewaySnapshotHandle,
        endpoint_slices: Arc<EndpointSliceStore>,
        service_ports: Arc<ServicePortStore>,
        inference_router: Option<Router>,
        options: GatewayApiRuntimeOptions,
        shutdown: CancellationToken,
        on_targets_published: TargetPublishObserver,
    ) -> Result<Self, GatewayApiRuntimeError> {
        Self::start_with_snapshot_inner(
            snapshot,
            endpoint_slices,
            service_ports,
            inference_router,
            options,
            shutdown,
            Some(on_targets_published),
        )
    }

    fn start_with_snapshot_inner(
        snapshot: GatewaySnapshotHandle,
        endpoint_slices: Arc<EndpointSliceStore>,
        service_ports: Arc<ServicePortStore>,
        inference_router: Option<Router>,
        options: GatewayApiRuntimeOptions,
        shutdown: CancellationToken,
        #[cfg(test)] on_targets_published: Option<TargetPublishObserver>,
    ) -> Result<Self, GatewayApiRuntimeError> {
        // The dispatcher reads a private, Gateway-scoped copy of the compiled
        // snapshot containing only listeners that pass fail-closed binding
        // validation; the reconciler republishes it only when a new compiled
        // snapshot Arc is observed (never on bind retries).
        let initial_state = snapshot.load_full();
        let (_, initial_scoped) = plan_listeners(
            &initial_state,
            options.target_gateway.as_ref(),
            &options.reserved_ports,
        );
        let (scoped_publisher, scoped_snapshot) = snapshot_channel();
        scoped_publisher.publish(initial_scoped);
        let service_proxy = ServiceProxy::new(options.service_proxy_config)?;
        let dispatcher = Arc::new(
            GatewayApiDispatcher::new(
                scoped_snapshot.clone(),
                endpoint_slices,
                service_proxy,
                inference_router,
                options.dispatcher_config,
            )
            .with_service_ports(service_ports),
        );
        let dispatch_router = build_dynamic_dispatch_router(Arc::clone(&dispatcher));
        let shutdown_timeout = options.listener_config.graceful_shutdown_timeout;
        let listener_manager = Arc::new(ListenerManager::new(
            dispatch_router,
            options.listener_config,
        ));

        let (initial_targets, initial_pool_tls) =
            plan_inference_pools(&initial_state, options.target_gateway.as_ref());
        let initial_blocked = blocked_pools_from_targets(&initial_targets);
        let pool_backend_tls = options.pool_backend_tls;
        // Publish initial TLS policies and blocked-pool markers before creating
        // the discovery target channel so any consumer sees the policy before
        // registering workers.
        pool_backend_tls.replace_with_blocked(initial_pool_tls, initial_blocked);
        #[cfg(test)]
        if let Some(observer) = &on_targets_published {
            observer(&initial_targets);
        }
        let (pool_targets_tx, pool_targets_rx) = watch::channel(initial_targets);
        let reconciler_task = spawn_snapshot_reconciler(
            snapshot,
            scoped_publisher,
            initial_state,
            Arc::clone(&listener_manager),
            pool_targets_tx,
            Arc::clone(&pool_backend_tls),
            options.target_gateway,
            options.reserved_ports,
            shutdown.clone(),
            #[cfg(test)]
            on_targets_published,
        );

        Ok(Self {
            listener_manager,
            dispatcher,
            scoped_snapshot,
            pool_targets_rx,
            pool_backend_tls,
            shutdown,
            shutdown_timeout,
            tasks: vec![reconciler_task],
        })
    }

    /// Starts the Kubernetes Gateway API runtime when `router_config.gateway_api.enabled`
    /// is set, returning `(Some(shutdown_token), Some(runtime))`, or `(None, None)`
    /// immediately when disabled.
    ///
    /// When `inference` is `Some`, `InferencePool` backends route through
    /// [`inference_pool_router`] and `InferencePool` Pod discovery reconciles
    /// workers into `inference.host`; when `None`, `InferencePool` backends
    /// fail closed with `503`.
    pub async fn start_if_enabled(
        router_config: &RouterConfig,
        bind_ip: IpAddr,
        drain_timeout: Duration,
        extra_reserved_ports: impl IntoIterator<Item = u16>,
        inference: Option<InferencePoolIntegration>,
    ) -> Result<(Option<CancellationToken>, Option<Self>), GatewayApiRuntimeError> {
        if !router_config.gateway_api.enabled {
            return Ok((None, None));
        }
        let mut options = GatewayApiRuntimeOptions::from_router_config(
            router_config,
            bind_ip,
            drain_timeout,
            extra_reserved_ports,
        )?;
        let UnpackedInferenceIntegration {
            router: inference_router,
            host: discovery_host,
            pool_backend_tls,
        } = unpack_inference_integration(inference);
        if let Some(registry) = pool_backend_tls {
            options.pool_backend_tls = registry;
        }
        let shutdown = CancellationToken::new();
        let runtime =
            Self::start_kubernetes(inference_router, discovery_host, options, shutdown.clone())
                .await?;
        Ok((Some(shutdown), Some(runtime)))
    }

    /// Starts the full Kubernetes-backed Gateway API runtime: `LeaseElector`,
    /// `GatewayController`, `EndpointSlice` and `Service` watchers, optional
    /// `InferencePool` Pod discovery, and the dynamic listener reconciler.
    pub async fn start_kubernetes(
        inference_router: Option<Router>,
        discovery_host: Option<Arc<dyn DiscoveryHost>>,
        options: GatewayApiRuntimeOptions,
        shutdown: CancellationToken,
    ) -> Result<Self, GatewayApiRuntimeError> {
        install_crypto_provider();
        let client = Client::try_default().await?;

        let lease_ns = options
            .lease_namespace
            .clone()
            .or_else(|| options.namespace.clone())
            .or_else(|| {
                std::env::var("POD_NAMESPACE")
                    .ok()
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "default".to_owned());
        let lease_name = options.lease_name.clone().unwrap_or_else(|| {
            let suffix = options
                .gateway_name
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(&options.gateway_class_name);
            format!("{DEFAULT_LEASE_NAME_PREFIX}{suffix}")
        });
        let holder_identity = default_holder_identity();
        let lease_cfg = LeaseElectorConfig::new(lease_ns, lease_name, holder_identity);
        let (elector, leadership) = LeaseElector::new(lease_cfg)?;

        let controller_cfg = options.controller_config();
        let (controller, snapshot) =
            GatewayController::new(client.clone(), controller_cfg, Arc::new(leadership));

        let endpoint_slices = Arc::new(EndpointSliceStore::new());
        let service_ports = Arc::new(ServicePortStore::new());
        let watch_namespace = options.namespace.clone();
        match watch_namespace.as_deref() {
            Some(namespace) => info!(
                namespace,
                "Gateway API runtime watches only namespace {namespace}; HTTPRoutes, Services, \
                 and EndpointSlices in other namespaces are ignored"
            ),
            None => info!("Gateway API runtime watches all namespaces"),
        }

        let mut runtime = Self::start_with_snapshot(
            snapshot,
            Arc::clone(&endpoint_slices),
            Arc::clone(&service_ports),
            inference_router,
            options,
            shutdown.clone(),
        )?;

        let elector_client = client.clone();
        let elector_shutdown = shutdown.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "GatewayApiRuntime owns the LeaseElector JoinHandle and awaits graceful lease release on shutdown"
        )]
        let elector_task = tokio::spawn(async move {
            elector
                .run(elector_client, elector_shutdown.cancelled_owned())
                .await;
        });

        let controller_shutdown = shutdown.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "GatewayApiRuntime owns the GatewayController JoinHandle and stops it on shutdown"
        )]
        let controller_task = tokio::spawn(async move {
            controller.run(controller_shutdown.cancelled_owned()).await;
        });

        let slice_shutdown = shutdown.clone();
        let slice_client = client.clone();
        let slice_namespace = watch_namespace.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "GatewayApiRuntime owns the EndpointSlice watcher JoinHandle and cancels it on shutdown"
        )]
        let slice_task = tokio::spawn(async move {
            tokio::select! {
                () = slice_shutdown.cancelled() => {}
                () = watch_endpoint_slices(
                    slice_client,
                    slice_namespace.as_deref(),
                    watcher::Config::default(),
                    endpoint_slices,
                ) => {}
            }
        });

        let service_shutdown = shutdown.clone();
        let service_client = client.clone();
        let service_namespace = watch_namespace.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "GatewayApiRuntime owns the Service watcher JoinHandle and cancels it on shutdown"
        )]
        let service_task = tokio::spawn(async move {
            tokio::select! {
                () = service_shutdown.cancelled() => {}
                () = watch_service_ports(service_client, service_namespace, service_ports) => {}
            }
        });

        runtime
            .tasks
            .extend([elector_task, controller_task, slice_task, service_task]);

        if let Some(host) = discovery_host {
            let pool_targets = runtime.pool_targets();
            let discovery_cfg = InferencePoolDiscoveryConfig {
                namespace: watch_namespace,
                ..InferencePoolDiscoveryConfig::default()
            };
            #[expect(
                clippy::disallowed_methods,
                reason = "GatewayApiRuntime owns the InferencePool discovery JoinHandle and cancels it on shutdown"
            )]
            let pool_discovery_task = tokio::spawn(async move {
                tokio::select! {
                    () = shutdown.cancelled() => {}
                    () = run_inference_pool_discovery(client, discovery_cfg, pool_targets, host) => {}
                }
            });
            runtime.tasks.push(pool_discovery_task);
        }

        info!("started native Kubernetes Gateway API runtime");
        Ok(runtime)
    }

    /// Returns the actual bound address of the dynamic listener for `port`, if active.
    pub async fn active_addr(&self, port: u16) -> Option<SocketAddr> {
        self.listener_manager.active_addr(port).await
    }

    /// Returns a watch receiver for live [`InferencePoolTarget`] updates.
    pub fn pool_targets(&self) -> watch::Receiver<Vec<InferencePoolTarget>> {
        self.pool_targets_rx.clone()
    }

    /// Returns the process-local [`PoolBackendTlsRegistry`] kept in sync with
    /// compiled snapshots ahead of `pool_targets`.
    pub fn pool_backend_tls(&self) -> &Arc<PoolBackendTlsRegistry> {
        &self.pool_backend_tls
    }

    /// Returns the underlying [`GatewayApiDispatcher`].
    pub fn dispatcher(&self) -> &Arc<GatewayApiDispatcher> {
        &self.dispatcher
    }

    /// Whether endpoint discovery has completed its initial sync; until then
    /// Service backends answer `503`.
    pub fn is_ready(&self) -> bool {
        self.dispatcher.is_ready()
    }

    /// Current publication version of the dispatcher's Gateway-scoped snapshot.
    pub fn scoped_snapshot_version(&self) -> u64 {
        self.scoped_snapshot.version()
    }

    /// Cancels all Gateway API background tasks, drains dynamic listeners, and
    /// awaits clean termination (including best-effort Lease release), all
    /// within one overall deadline.
    pub async fn shutdown(mut self) {
        self.shutdown.cancel();
        let deadline = Instant::now() + self.shutdown_timeout + SHUTDOWN_GRACE;
        for mut task in self.tasks.drain(..) {
            if timeout_at(deadline, &mut task).await.is_err() {
                task.abort();
                warn!("timed out waiting for Gateway API runtime task during shutdown");
            }
        }
        let remaining = deadline
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(100));
        if timeout(remaining, self.listener_manager.shutdown_all())
            .await
            .is_err()
        {
            warn!("timed out draining dynamic Gateway API listeners during shutdown");
        }
    }
}

impl Drop for GatewayApiRuntime {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

/// Runs the Kubernetes Gateway API runtime until `shutdown` is cancelled, then
/// drains all listeners and releases the leader-election Lease cleanly.
pub async fn run_gateway_api_runtime(
    inference_router: Option<Router>,
    discovery_host: Option<Arc<dyn DiscoveryHost>>,
    options: GatewayApiRuntimeOptions,
    shutdown: CancellationToken,
) -> Result<(), GatewayApiRuntimeError> {
    let runtime = GatewayApiRuntime::start_kubernetes(
        inference_router,
        discovery_host,
        options,
        shutdown.clone(),
    )
    .await?;
    shutdown.cancelled().await;
    runtime.shutdown().await;
    Ok(())
}

/// Feeds Service port declarations into `store` until the watch ends.
async fn watch_service_ports(
    client: Client,
    namespace: Option<String>,
    store: Arc<ServicePortStore>,
) {
    let api: Api<Service> = match namespace.as_deref() {
        Some(namespace) => Api::namespaced(client, namespace),
        None => Api::all(client),
    };
    let events = watcher(api, watcher::Config::default())
        .modify(|service| service.metadata.managed_fields = None)
        .default_backoff();
    let mut events = std::pin::pin!(events);
    let mut staged: Option<Vec<(String, String, Vec<ServicePort>)>> = None;
    while let Some(event) = events.next().await {
        match event {
            Ok(Event::Apply(service)) => {
                if service.metadata.deletion_timestamp.is_some() {
                    if let (Some(namespace), Some(name)) =
                        (&service.metadata.namespace, &service.metadata.name)
                    {
                        store.remove(namespace, name);
                    }
                } else if let Some((namespace, name, ports)) = service_ports_of(&service) {
                    store.upsert(&namespace, &name, ports);
                }
            }
            Ok(Event::Delete(service)) => {
                if let (Some(namespace), Some(name)) =
                    (&service.metadata.namespace, &service.metadata.name)
                {
                    store.remove(namespace, name);
                }
            }
            Ok(Event::Init) => staged = Some(Vec::new()),
            Ok(Event::InitApply(service)) => {
                if service.metadata.deletion_timestamp.is_none() {
                    if let (Some(buffer), Some(entry)) =
                        (staged.as_mut(), service_ports_of(&service))
                    {
                        buffer.push(entry);
                    }
                }
            }
            Ok(Event::InitDone) => {
                if let Some(buffer) = staged.take() {
                    store.replace_all(buffer);
                }
            }
            Err(error) => {
                warn!(%error, "Service watcher error (auto-retrying with backoff); multi-port Service backends may answer 503");
            }
        }
    }
    warn!("Service watcher stream ended; Service port mappings no longer update");
}

fn build_dynamic_dispatch_router(dispatcher: Arc<GatewayApiDispatcher>) -> Router {
    let handler = move |Extension(ListenerPort(port)): Extension<ListenerPort>,
                        Extension(ListenerSocketTls(is_tls)): Extension<ListenerSocketTls>,
                        req: Request<Body>| {
        let dispatcher = Arc::clone(&dispatcher);
        let scheme = if is_tls {
            ListenerScheme::Https
        } else {
            ListenerScheme::Http
        };
        async move {
            dispatcher
                .dispatch_with_scheme(port, Some(scheme), req)
                .await
        }
    };
    Router::new().fallback(any(handler))
}

/// Whether a failed listener reconcile is worth retrying without a snapshot
/// change (a port may be released later); validation errors are not.
fn is_retryable_listener_error(err: &ListenerError) -> bool {
    matches!(
        err,
        ListenerError::BindErrors(_)
            | ListenerError::Bind { .. }
            | ListenerError::ServerSetup { .. }
    )
}

/// Exponential backoff for listener bind retries.
fn next_bind_retry_delay(previous: Option<Duration>) -> Duration {
    previous.map_or(BIND_RETRY_MIN, |delay| (delay * 2).min(BIND_RETRY_MAX))
}

#[cfg(test)]
pub(crate) type TargetPublishObserver = Arc<dyn Fn(&[InferencePoolTarget]) + Send + Sync>;

/// Snapshot-driven listener reconciler state, including the bind-retry
/// schedule for ports that failed to bind.
struct SnapshotReconciler {
    snapshot: GatewaySnapshotHandle,
    scoped_publisher: GatewaySnapshotPublisher,
    last_published_state: Arc<CompiledGatewayState>,
    listener_manager: Arc<ListenerManager>,
    pool_targets_tx: watch::Sender<Vec<InferencePoolTarget>>,
    pool_backend_tls: Arc<PoolBackendTlsRegistry>,
    target_gateway: Option<ObjectKey>,
    reserved_ports: BTreeSet<u16>,
    retry_delay: Option<Duration>,
    retry_at: Option<Instant>,
    #[cfg(test)]
    on_targets_published: Option<TargetPublishObserver>,
}

impl SnapshotReconciler {
    /// Plans listeners and reconciles against the latest compiled state,
    /// republishing the dispatcher's scoped snapshot, `PoolBackendTlsRegistry`,
    /// and `InferencePoolTarget` watch only when the source snapshot `Arc`
    /// changes (avoiding version tearing and preventing bind-retry ticks from
    /// churning warm TLS pools).
    async fn run_once(&mut self) {
        let state = self.snapshot.load_full();
        let (bindings, scoped_state) =
            plan_listeners(&state, self.target_gateway.as_ref(), &self.reserved_ports);
        if !Arc::ptr_eq(&self.last_published_state, &state) {
            let (targets, pool_tls) = plan_inference_pools(&state, self.target_gateway.as_ref());
            let blocked = blocked_pools_from_targets(&targets);
            // Update process-local backend TLS policies and blocked-pool
            // markers BEFORE publishing the updated discovery targets so
            // registration workflows always see the policy before probing
            // `https://` endpoints and plaintext pool workers stop probing
            // immediately.
            self.pool_backend_tls
                .replace_with_blocked(pool_tls, blocked);
            self.scoped_publisher.publish(scoped_state);
            #[cfg(test)]
            let observer = self.on_targets_published.clone();
            self.pool_targets_tx.send_modify(|current| {
                *current = targets;
                #[cfg(test)]
                if let Some(observer) = &observer {
                    observer(current);
                }
            });
            self.last_published_state = state;
        }
        match self.listener_manager.reconcile(bindings).await {
            Ok(()) => {
                self.retry_delay = None;
                self.retry_at = None;
            }
            Err(err) if is_retryable_listener_error(&err) => {
                let delay = next_bind_retry_delay(self.retry_delay);
                warn!(
                    error = %err,
                    retry_in_ms = delay.as_millis(),
                    "failed to bind dynamic Gateway API listeners; retrying"
                );
                self.retry_delay = Some(delay);
                self.retry_at = Some(Instant::now() + delay);
            }
            Err(err) => {
                warn!(error = %err, "failed to reconcile dynamic Gateway API listeners");
                self.retry_delay = None;
                self.retry_at = None;
            }
        }
    }

    async fn wait_for_retry(retry_at: Option<Instant>) {
        match retry_at {
            Some(at) => sleep_until(at).await,
            None => std::future::pending().await,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "spawns the runtime snapshot reconciler loop"
)]
fn spawn_snapshot_reconciler(
    snapshot: GatewaySnapshotHandle,
    scoped_publisher: GatewaySnapshotPublisher,
    initial_state: Arc<CompiledGatewayState>,
    listener_manager: Arc<ListenerManager>,
    pool_targets_tx: watch::Sender<Vec<InferencePoolTarget>>,
    pool_backend_tls: Arc<PoolBackendTlsRegistry>,
    target_gateway: Option<ObjectKey>,
    reserved_ports: BTreeSet<u16>,
    shutdown: CancellationToken,
    #[cfg(test)] on_targets_published: Option<TargetPublishObserver>,
) -> JoinHandle<()> {
    let mut rx = snapshot.subscribe();
    let mut reconciler = SnapshotReconciler {
        snapshot,
        scoped_publisher,
        last_published_state: initial_state,
        listener_manager,
        pool_targets_tx,
        pool_backend_tls,
        target_gateway,
        reserved_ports,
        retry_delay: None,
        retry_at: None,
        #[cfg(test)]
        on_targets_published,
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "GatewayApiRuntime owns this reconciler JoinHandle and drains listeners on shutdown"
    )]
    tokio::spawn(async move {
        let initial = reconciler.snapshot.load_full();
        if reconciler.snapshot.version() > 0
            || !initial.routes.listeners().is_empty()
            || !initial.inference_pools.is_empty()
        {
            reconciler.run_once().await;
        }

        loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                changed = rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    reconciler.run_once().await;
                }
                () = SnapshotReconciler::wait_for_retry(reconciler.retry_at) => {
                    debug!("retrying dynamic Gateway API listener reconcile");
                    reconciler.run_once().await;
                }
            }
        }

        reconciler.listener_manager.shutdown_all().await;
    })
}

fn compile_port_sni_table(
    state: &CompiledGatewayState,
    port: u16,
    listeners: &[&CompiledListener],
) -> Option<(SniTableConfig, Vec<CompiledListener>)> {
    let mut table = SniTableConfig::default();
    let mut accepted = Vec::new();
    let mut expected_client_validation = None;
    let mut client_validation_set = false;

    for listener in listeners {
        // Check frontend client-certificate validation agreement across EVERY
        // listener on the port before any duplicate-hostname/default `continue`
        // so a second listener asking for stricter mTLS is never silently skipped.
        let listener_client_validation = listener
            .tls
            .as_ref()
            .and_then(|tls| tls.client_validation.as_ref());
        if client_validation_set {
            if expected_client_validation != listener_client_validation {
                warn!(
                    port,
                    listener = %listener.name,
                    "omitting HTTPS port with conflicting frontend client-certificate validation configs (fail-closed)"
                );
                return None;
            }
        } else {
            expected_client_validation = listener_client_validation;
            client_validation_set = true;
        }
        let normalized = match listener
            .hostname
            .as_deref()
            .map(normalize_pattern)
            .transpose()
        {
            Ok(normalized) => normalized,
            Err(err) => {
                warn!(
                    port,
                    listener = %listener.name,
                    error = %err,
                    "skipping HTTPS listener with invalid hostname pattern"
                );
                continue;
            }
        };
        if let Some(hostname) = &normalized {
            if table.certificates.contains_key(hostname) {
                continue;
            }
        } else if table.default.is_some() {
            continue;
        }
        let Some(pair) = resolve_listener_cert(state, port, listener, normalized.as_deref()) else {
            continue;
        };
        match normalized {
            Some(hostname) => {
                table.certificates.insert(hostname, pair);
            }
            None => table.default = Some(pair),
        }
        accepted.push((*listener).clone());
    }

    if table.certificates.is_empty() && table.default.is_none() {
        warn!(
            port,
            "omitting HTTPS port with no valid certificates (fail-closed)"
        );
        return None;
    }
    table.client_validation = expected_client_validation.cloned();
    let resolver = match DynamicSniResolver::from_config(&table) {
        Ok(resolver) => Arc::new(resolver),
        Err(err) => {
            warn!(
                port,
                error = %err,
                "omitting HTTPS port whose merged SNI table failed validation (fail-closed)"
            );
            return None;
        }
    };
    if let Err(err) = resolver.build_server_config(Vec::new(), table.client_validation.as_ref()) {
        warn!(
            port,
            error = %err,
            "omitting HTTPS port whose frontend client-certificate validation failed (fail-closed)"
        );
        return None;
    }

    Some((table, accepted))
}

/// Returns the first certificate of `listener` that parses, matches its key,
/// and (for a hostname listener) covers `hostname`, validated on its own so
/// one bad listener never takes down the other listeners on its port.
fn resolve_listener_cert(
    state: &CompiledGatewayState,
    port: u16,
    listener: &CompiledListener,
    hostname: Option<&str>,
) -> Option<PemKeyPair> {
    let refs = listener
        .tls
        .as_ref()
        .map(|tls| tls.certificate_refs.as_slice())
        .unwrap_or_default();
    if refs.is_empty() {
        warn!(
            port,
            listener = %listener.name,
            "HTTPS listener has no certificateRefs (fail-closed)"
        );
        return None;
    }

    for secret_key in refs {
        let Some(cert) = state.listener_certificate(secret_key) else {
            warn!(
                port,
                listener = %listener.name,
                secret = %secret_key,
                "HTTPS listener certificate Secret is not loaded (fail-closed)"
            );
            continue;
        };
        let pair = PemKeyPair {
            cert_pem: cert.cert_pem.clone(),
            key_pem: cert.key_pem.clone(),
        };
        let mut single = SniTableConfig::default();
        match hostname {
            Some(hostname) => {
                single
                    .certificates
                    .insert(hostname.to_owned(), pair.clone());
            }
            None => single.default = Some(pair.clone()),
        }
        match DynamicSniResolver::from_config(&single) {
            Ok(_) => return Some(pair),
            Err(err) => {
                warn!(
                    port,
                    listener = %listener.name,
                    secret = %secret_key,
                    error = %err,
                    "HTTPS listener certificate failed validation (fail-closed)"
                );
            }
        }
    }

    None
}

fn default_holder_identity() -> String {
    let host = std::env::var("POD_NAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "smg".to_owned());
    format!("{host}-{}", Uuid::now_v7())
}

#[cfg(test)]
#[path = "../../tests/unit/gateway_api/runtime/tests.rs"]
mod tests;
