//! Native Kubernetes Gateway API runtime. The controller, leader election, watchers and dynamic
//! listeners share one shutdown token. [`GatewayApiRuntimeOptions::from_router_config`] scopes
//! namespaced watches to the target Gateway's namespace and requests to its listeners.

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

const BIND_RETRY_MIN: Duration = Duration::from_secs(1);
const BIND_RETRY_MAX: Duration = Duration::from_secs(30);
/// Extra time past the listener drain budget that shutdown waits for tasks.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

#[derive(Clone, Debug)]
pub struct GatewayApiRuntimeOptions {
    /// Controller name matched on `GatewayClass.spec.controllerName`.
    pub controller_name: String,
    /// Watch namespaced resources in this namespace, or all namespaces for `None`.
    pub namespace: Option<String>,
    /// GatewayClass name (used to derive the default leader-election Lease name).
    pub gateway_class_name: String,
    /// Optional Gateway name (used to derive the default leader-election Lease name).
    pub gateway_name: Option<String>,
    /// Restrict binding and matching to `<namespace>/<name>`. `None` considers all listeners.
    pub target_gateway: Option<ObjectKey>,
    /// Optional explicit Lease name for leader-elected status writes.
    pub lease_name: Option<String>,
    /// Lease namespace defaults to `namespace`, then nonempty `POD_NAMESPACE`, then `"default"`.
    pub lease_namespace: Option<String>,
    /// Opt-in watch for TLS `Secret` resources (listener certs and backend client certs).
    pub watch_secrets: bool,
    /// Opt into `BackendTLSPolicy` and CA `ConfigMap` watches. Both backend policies and
    /// `Gateway.spec.tls.frontend` client certificate validation use these CA maps.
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
    pub dispatcher_config: GatewayApiDispatcherConfig,
    pub service_proxy_config: ServiceProxyConfig,
    /// Process-local policies for registration probes, health checks and load reads.
    /// See [`GatewayApiRuntime::pool_backend_tls`] for publication order.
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
    /// Require a target Gateway and reserve the static listener ports.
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

    pub fn controller_config(&self) -> GatewayControllerConfig {
        GatewayControllerConfig {
            compiler: CompilerConfig {
                controller_name: self.controller_name.clone(),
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

/// Bindings from [`plan_listeners`] across all Gateways with no reserved ports.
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

/// Use the same listeners for bindings and dispatch. Filter by `target_gateway` when set and
/// skip reserved ports and ports mixing HTTP and HTTPS. Merge HTTPS hostnames into one SNI
/// table per port. A port with no valid certificate and key pair cannot serve HTTPS.
///
/// Each HTTPS listener needs a valid pair covering its hostname if it has one. Exclude rejected
/// listeners from dispatch so another listener's wildcard or default certificate on the port
/// cannot make them reachable. Drop status updates because dispatch ignores them.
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

/// Pair [`snapshot_to_listener_bindings`] with default listener settings except for `bind_ip`.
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

    // Without a target, reject invalid or conflicting policies across candidate Gateways,
    // including different GEP-3155 client certificates or a mix of TLS and plaintext.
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

/// Plan discovery targets and worker TLS policies together for `target_gateway`.
/// A per-port (`sectionName`), invalid or unresolved `BackendTLSPolicy` or a broken Gateway
/// `spec.tls.backend.clientCertificateRef` yields a warning, `PoolTransport::Invalid` and no
/// policy entry for the affected target.
///
/// Derive `PoolTransport::Tls` from the worker policy so its 32-byte digest agrees with
/// `DiscoveredWorker.expected_pool_tls_digest` and, for HTTP, `PoolBackendTlsRegistry`.
/// Only HTTP policies enter the map. Projection yields no endpoints for gRPC pools with TLS.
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

/// Require explicit plaintext permission for HTTP and gRPC. A missing TLS policy can also
/// mean invalid TLS, unsupported gRPC with TLS or a pool that lost its last route.
fn plaintext_pools_from_targets(targets: &[InferencePoolTarget]) -> HashSet<InferencePoolKey> {
    targets
        .iter()
        .filter(|target| matches!(target.transport(), PoolTransport::Plaintext))
        .map(|target| target.key().clone())
        .collect()
}

/// Pod and EndpointSlice projection targets with transport resolved by [`plan_inference_pools`].
pub fn snapshot_to_inference_pool_targets(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
) -> Vec<InferencePoolTarget> {
    plan_inference_pools(state, target_gateway).0
}

/// Dispatcher state from [`plan_listeners`] with no reserved ports.
pub fn scope_snapshot_to_gateway(
    state: &CompiledGatewayState,
    target_gateway: Option<&ObjectKey>,
) -> CompiledGatewayState {
    plan_listeners(state, target_gateway, &BTreeSet::new()).1
}

/// Requires namespace and name. Skip ports outside `1..=65535` when populating `ServicePortStore`.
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

/// Without a local discovery host (e.g. on a follower), pools require controller-supplied workers
/// labelled `smg.ai/discovery-provider=inference-pool` and `smg.ai/inference-pool=<ns>/<name>`.
/// Without such workers those requests return `503 inference_pool_unavailable`.
pub struct InferencePoolIntegration {
    /// Gateway data-plane router (`apps.data`) wrapped by [`inference_pool_router`].
    pub data: Router,
    /// Local Pod discovery sends projected workers to this host's registry and job queue.
    /// `None` disables local discovery.
    pub host: Option<Arc<dyn DiscoveryHost>>,
    /// Shared with [`GatewayApiRuntimeOptions::pool_backend_tls`].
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

/// Allow only POST to exact inference paths. Other methods and paths, including stored-response
/// GET and DELETE, return `404 route_not_available_for_inference_pool`.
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
    /// Start the reconciler and listeners without a live cluster. `inference_router` must enforce
    /// the request's `Arc<InferencePoolScope>` extension. With `None`, `InferencePool` backends
    /// return `503` (see [`GatewayApiDispatcher::new`]).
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
        let initial_plaintext = plaintext_pools_from_targets(&initial_targets);
        let pool_backend_tls = options.pool_backend_tls;
        // Apply the `pool_backend_tls` publication order even before creating the channel.
        pool_backend_tls.replace_snapshot(initial_pool_tls, initial_plaintext);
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

    /// Returns `(None, None)` immediately when `router_config.gateway_api.enabled` is false.
    /// On successful startup returns both shutdown token and runtime. Without `inference`, even
    /// accepted `InferencePool` backends return `503`. Otherwise see [`InferencePoolIntegration`]
    /// for routing and optional local Pod discovery.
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

    /// Start Kubernetes watches and leader election with [`Self::start_with_snapshot`]'s router
    /// contract. Local `InferencePool` Pod discovery requires `discovery_host`.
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

    pub fn pool_targets(&self) -> watch::Receiver<Vec<InferencePoolTarget>> {
        self.pool_targets_rx.clone()
    }

    /// At startup and on each new snapshot, atomically replace TLS policies and explicit
    /// plaintext permissions before publishing [`Self::pool_targets`]. Registration must see the
    /// policy before HTTPS probes. Stale plaintext probes must stop immediately, including when
    /// a pool loses its last route.
    pub fn pool_backend_tls(&self) -> &Arc<PoolBackendTlsRegistry> {
        &self.pool_backend_tls
    }

    pub fn dispatcher(&self) -> &Arc<GatewayApiDispatcher> {
        &self.dispatcher
    }

    /// Service backends answer `503` until endpoint discovery completes its initial sync.
    pub fn is_ready(&self) -> bool {
        self.dispatcher.is_ready()
    }

    /// Current publication version of the dispatcher's Gateway-scoped snapshot.
    pub fn scoped_snapshot_version(&self) -> u64 {
        self.scoped_snapshot.version()
    }

    /// Task cancellation, best-effort Lease release and listener drain share a deadline.
    /// The final drain gets at least 100 ms even if the task budget expires.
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

/// Run until cancellation, then attempt graceful [`GatewayApiRuntime::shutdown`].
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

/// A port may become available without a new snapshot. Validation errors need a change.
fn is_retryable_listener_error(err: &ListenerError) -> bool {
    matches!(
        err,
        ListenerError::BindErrors(_)
            | ListenerError::Bind { .. }
            | ListenerError::ServerSetup { .. }
    )
}

fn next_bind_retry_delay(previous: Option<Duration>) -> Duration {
    previous.map_or(BIND_RETRY_MIN, |delay| (delay * 2).min(BIND_RETRY_MAX))
}

#[cfg(test)]
pub(crate) type TargetPublishObserver = Arc<dyn Fn(&[InferencePoolTarget]) + Send + Sync>;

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
    async fn run(mut self, mut rx: watch::Receiver<u64>, shutdown: CancellationToken) {
        let initial = self.snapshot.load_full();
        if self.snapshot.version() > 0
            || !initial.routes.listeners().is_empty()
            || !initial.inference_pools.is_empty()
        {
            self.run_once().await;
        }

        loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break,
                changed = rx.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    self.run_once().await;
                }
                () = SnapshotReconciler::wait_for_retry(self.retry_at) => {
                    debug!("retrying dynamic Gateway API listener reconcile");
                    self.run_once().await;
                }
            }
        }

        self.listener_manager.shutdown_all().await;
    }

    /// Republish scoped routes, transport policy and discovery targets only for a new snapshot
    /// `Arc`. Bind retries must neither split versions nor churn warm TLS pools.
    async fn run_once(&mut self) {
        let state = self.snapshot.load_full();
        let (bindings, scoped_state) =
            plan_listeners(&state, self.target_gateway.as_ref(), &self.reserved_ports);
        if !Arc::ptr_eq(&self.last_published_state, &state) {
            let (targets, pool_tls) = plan_inference_pools(&state, self.target_gateway.as_ref());
            let plaintext_pools = plaintext_pools_from_targets(&targets);
            // Keep `GatewayApiRuntime::pool_backend_tls` publication order.
            self.pool_backend_tls
                .replace_snapshot(pool_tls, plaintext_pools);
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
    let rx = snapshot.subscribe();
    let reconciler = SnapshotReconciler {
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
    tokio::spawn(reconciler.run(rx, shutdown))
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
        // All listeners on this port must agree on client validation. Check before skipping
        // duplicate hostnames or defaults, which may require stricter mTLS.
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

/// Validate each ref separately to isolate missing Secrets and bad pairs. Use the first certificate
/// that parses, matches its key and covers `hostname` if supplied.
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
