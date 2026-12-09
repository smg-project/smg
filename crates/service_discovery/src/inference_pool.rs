//! The Pods a Gateway API `InferencePool` selects, as workers.
//!
//! An `InferencePool` names, in its own namespace, a label selector over
//! model-server Pods, the ports they serve on and one application protocol
//! for the whole pool. [`InferencePoolTarget`] is that spec, checked once;
//! [`project_inference_pool_endpoints`] turns a set of targets and the Pods
//! in view into the endpoints they publish:
//!
//! - a Pod counts only in its pool's own namespace, while Ready, Running and
//!   not being deleted, with an address that parses;
//! - it publishes one endpoint per target port, over gRPC when the pool's
//!   protocol is `kubernetes.io/h2c` and over HTTP otherwise, with an IPv6
//!   address in brackets. `kubernetes.io/h2c` is read as gRPC on purpose:
//!   the pool's `appProtocol` distinguishes HTTP model servers from gRPC
//!   ones. An HTTP/2 (h2c) OpenAI-API server belongs in an `http` pool, where
//!   the worker's own HTTP probe negotiates HTTP/2 when the gateway runs with
//!   upstream HTTP/2;
//! - each endpoint carries its pool's key, which the worker it becomes keeps
//!   under the `smg.ai/inference-pool` label, beside the Pod's name and UID.
//!
//! Pools are projected in key order. When two pools select one Pod on one
//! port, both endpoints are returned, but they are one backend: the desired
//! set the reconciler keeps holds one worker an address, and keeps the first,
//! which is the pool whose key sorts first. [`shadowed_inference_pool_endpoints`]
//! reports the endpoints that lose this tie-break, so a provider can warn or
//! set a pool status condition. Each pool's worker is its own instance (its
//! discovery identity names the pool), so a backend that changes pools is
//! replaced rather than relabeled in place.

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use futures::StreamExt;
use k8s_openapi::{api::core::v1::Pod, apimachinery::pkg::apis::meta::v1::LabelSelector};
use kube::{
    api::Api,
    runtime::{reflector, watcher, WatchStreamExt},
    Client,
};
use openai_protocol::worker::{ConnectionMode, WorkerType};
use smg_worker::{
    identity::endpoint::Endpoint,
    inference_pool::{InferencePoolKey, INFERENCE_POOL_LABEL},
};
use tokio::{
    sync::{watch, Notify},
    time,
};
use tracing::{debug, error, info, warn};

use super::{
    config::DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
    host::DiscoveryHost,
    kubernetes::{drive_watch, pod_ip, pod_is_ready, POD_NAME_LABEL, POD_UID_LABEL},
    label_selector::{LabelSelectorError, LabelSelectorMatcher},
    provider::{DiscoveredWorker, DiscoveryKind},
    reconciler::{self, DesiredState},
};

/// The application protocol that puts a pool on gRPC (HTTP/2 over cleartext).
pub const H2C_APP_PROTOCOL: &str = "kubernetes.io/h2c";
/// The application protocol of an HTTP pool, the default.
pub const HTTP_APP_PROTOCOL: &str = "http";

/// Why an `InferencePool` spec cannot be projected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferencePoolTargetError {
    /// The selector is not one the API server would accept.
    Selector(LabelSelectorError),
    /// The selector states no requirement: it would sweep every Pod of the
    /// namespace.
    EmptySelector,
    /// No target port, or a port of zero.
    InvalidTargetPorts,
    /// An application protocol other than `http` and `kubernetes.io/h2c`.
    UnsupportedAppProtocol(String),
}

impl fmt::Display for InferencePoolTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Selector(error) => write!(f, "invalid selector: {error}"),
            Self::EmptySelector => f.write_str("the selector selects every Pod of the namespace"),
            Self::InvalidTargetPorts => {
                f.write_str("an inference pool needs at least one non-zero target port")
            }
            Self::UnsupportedAppProtocol(protocol) => write!(
                f,
                "app protocol {protocol:?} is neither {HTTP_APP_PROTOCOL:?} nor {H2C_APP_PROTOCOL:?}"
            ),
        }
    }
}

impl std::error::Error for InferencePoolTargetError {}

/// Transport policy governing how workers projected from an
/// [`InferencePoolTarget`] are probed and registered.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum PoolTransport {
    /// Plaintext transport (`http://` for HTTP pools, `grpc://` for h2c pools).
    #[default]
    Plaintext,
    /// TLS/mTLS transport governed by a `BackendTLSPolicy` whose effective
    /// configuration hashes to `digest`.
    ///
    /// Projects `https://` endpoints for HTTP pools and feeds a short digest
    /// tag into the worker's discovery fingerprint so CA or client-certificate
    /// rotation triggers an in-place worker upsert.
    Tls {
        /// Deterministic 32-byte digest of the effective TLS policy material
        /// (CA certificates, SNI/SANs, and any Gateway client certificate).
        digest: [u8; 32],
    },
    /// The pool's TLS policy is invalid, unresolved, or unsupported (for
    /// example a per-port `sectionName` policy on an `InferencePool`):
    /// projection fails closed and emits no endpoints so owned workers are
    /// removed.
    Invalid,
}

/// One `InferencePool` spec, checked and ready to select Pods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferencePoolTarget {
    key: InferencePoolKey,
    selector: LabelSelectorMatcher,
    target_ports: Vec<u16>,
    connection_mode: ConnectionMode,
    transport: PoolTransport,
}

impl InferencePoolTarget {
    /// The pool `key` (whose namespace is where its Pods are), selecting
    /// with `selector` and serving on `target_ports` (deduplicated, in the
    /// order given) over `app_protocol` (`None` reads as HTTP).
    pub fn new(
        key: InferencePoolKey,
        selector: &LabelSelector,
        target_ports: &[u16],
        app_protocol: Option<&str>,
    ) -> Result<Self, InferencePoolTargetError> {
        let selector =
            LabelSelectorMatcher::new(selector).map_err(InferencePoolTargetError::Selector)?;
        Self::from_matcher(key, selector, target_ports, app_protocol)
    }

    /// Same as [`Self::new`], taking an already-compiled
    /// [`LabelSelectorMatcher`].
    pub fn from_matcher(
        key: InferencePoolKey,
        selector: LabelSelectorMatcher,
        target_ports: &[u16],
        app_protocol: Option<&str>,
    ) -> Result<Self, InferencePoolTargetError> {
        if selector.is_empty() {
            return Err(InferencePoolTargetError::EmptySelector);
        }
        if target_ports.is_empty() || target_ports.contains(&0) {
            return Err(InferencePoolTargetError::InvalidTargetPorts);
        }
        let mut ports = Vec::with_capacity(target_ports.len());
        for port in target_ports {
            if !ports.contains(port) {
                ports.push(*port);
            }
        }
        let connection_mode = match app_protocol {
            None | Some(HTTP_APP_PROTOCOL) => ConnectionMode::Http,
            Some(H2C_APP_PROTOCOL) => ConnectionMode::Grpc,
            Some(other) => {
                return Err(InferencePoolTargetError::UnsupportedAppProtocol(
                    other.to_string(),
                ))
            }
        };
        Ok(Self {
            key,
            selector,
            target_ports: ports,
            connection_mode,
            transport: PoolTransport::Plaintext,
        })
    }

    /// Set the transport policy for endpoints projected from this pool.
    #[must_use]
    pub fn with_transport(mut self, transport: PoolTransport) -> Self {
        self.transport = transport;
        self
    }

    pub fn key(&self) -> &InferencePoolKey {
        &self.key
    }

    pub fn selector(&self) -> &LabelSelectorMatcher {
        &self.selector
    }

    pub fn target_ports(&self) -> &[u16] {
        &self.target_ports
    }

    pub fn connection_mode(&self) -> ConnectionMode {
        self.connection_mode
    }

    /// The transport policy governing endpoints projected from this pool.
    pub fn transport(&self) -> &PoolTransport {
        &self.transport
    }

    /// Whether the pool selects `pod`: in the pool's namespace, by label.
    /// Readiness is not read here.
    pub fn selects(&self, pod: &Pod) -> bool {
        pod.metadata.namespace.as_deref() == Some(self.key.namespace())
            && self.selector.matches_pod(pod)
    }
}

/// One port of one ready Pod a pool selects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferencePoolEndpoint {
    pub pool: InferencePoolKey,
    pub pod_name: String,
    pub pod_uid: String,
    pub ip: IpAddr,
    pub port: u16,
    pub connection_mode: ConnectionMode,
    pub transport: PoolTransport,
}

impl InferencePoolEndpoint {
    /// `http://ip:port`, `https://ip:port`, or `grpc://ip:port`, an IPv6
    /// address in brackets.
    pub fn url(&self) -> String {
        let scheme = match (self.connection_mode, &self.transport) {
            (ConnectionMode::Grpc, _) => "grpc",
            (_, PoolTransport::Tls { .. }) => "https",
            _ => "http",
        };
        format!("{scheme}://{}", SocketAddr::new(self.ip, self.port))
    }

    /// The worker instance's identity: the pool, the Pod's UID and the port.
    pub fn discovery_id(&self) -> String {
        format!("{}:{}:{}", self.pool, self.pod_uid, self.port)
    }
}

/// The endpoints `targets` publish from `pods`, pools in key order, Pods in
/// the order given, ports in each pool's order.
///
/// Pools with [`PoolTransport::Invalid`] and gRPC (`kubernetes.io/h2c`) pools
/// with [`PoolTransport::Tls`] fail closed and project no endpoints.
pub fn project_inference_pool_endpoints(
    targets: &[InferencePoolTarget],
    pods: &[Arc<Pod>],
) -> Vec<InferencePoolEndpoint> {
    let mut ordered: Vec<&InferencePoolTarget> = targets.iter().collect();
    ordered.sort_by(|a, b| a.key.cmp(&b.key));
    let mut endpoints = Vec::new();
    for target in ordered {
        match (&target.transport, target.connection_mode) {
            (PoolTransport::Invalid, _) => {
                debug!(
                    pool = %target.key,
                    "InferencePool has invalid TLS policy; projecting no endpoints (fail-closed)"
                );
                continue;
            }
            (PoolTransport::Tls { .. }, ConnectionMode::Grpc) => {
                debug!(
                    pool = %target.key,
                    "BackendTLSPolicy on gRPC (kubernetes.io/h2c) InferencePool is not yet \
                     supported; projecting no endpoints (fail-closed)"
                );
                continue;
            }
            _ => {}
        }
        for pod in pods {
            if !target.selects(pod) {
                continue;
            }
            let Some((pod_name, pod_uid, ip)) = routable_pod(pod) else {
                continue;
            };
            for port in &target.target_ports {
                endpoints.push(InferencePoolEndpoint {
                    pool: target.key.clone(),
                    pod_name: pod_name.to_string(),
                    pod_uid: pod_uid.to_string(),
                    ip,
                    port: *port,
                    connection_mode: target.connection_mode,
                    transport: target.transport.clone(),
                });
            }
        }
    }
    endpoints
}

/// An endpoint that another pool already publishes at the same address and
/// port, so the reconciler drops it in favour of `kept_by`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadowedInferencePoolEndpoint {
    /// The endpoint that loses the tie-break.
    pub endpoint: InferencePoolEndpoint,
    /// The pool whose endpoint at the same address and port is kept: the
    /// first one in `endpoints`, which for a projection is the lowest key.
    pub kept_by: InferencePoolKey,
}

/// The endpoints in `endpoints` (as [`project_inference_pool_endpoints`]
/// returns them, pools in key order) that a pool listed earlier already
/// publishes at the same address and port. The reconciler keeps one worker
/// per address, so these never become workers of their own pool. Empty when
/// no two pools select the same Pod on the same port.
pub fn shadowed_inference_pool_endpoints(
    endpoints: &[InferencePoolEndpoint],
) -> Vec<ShadowedInferencePoolEndpoint> {
    let mut kept: HashMap<SocketAddr, &InferencePoolKey> = HashMap::new();
    let mut shadowed = Vec::new();
    for endpoint in endpoints {
        let addr = SocketAddr::new(endpoint.ip, endpoint.port);
        match kept.get(&addr) {
            Some(winner) if **winner != endpoint.pool => {
                shadowed.push(ShadowedInferencePoolEndpoint {
                    endpoint: endpoint.clone(),
                    kept_by: (*winner).clone(),
                });
            }
            Some(_) => {}
            None => {
                kept.insert(addr, &endpoint.pool);
            }
        }
    }
    shadowed
}

/// A Pod's name, UID and address, when it may take traffic: Ready, Running,
/// not being deleted.
fn routable_pod(pod: &Pod) -> Option<(&str, &str, IpAddr)> {
    if pod.metadata.deletion_timestamp.is_some() {
        return None;
    }
    let name = pod.metadata.name.as_deref().filter(|s| !s.is_empty())?;
    let uid = pod.metadata.uid.as_deref().filter(|s| !s.is_empty())?;
    let status = pod.status.as_ref()?;
    if status.phase.as_deref() != Some("Running") || !pod_is_ready(status.conditions.as_deref()) {
        return None;
    }
    let ip = pod_ip(name, status.pod_ip.as_deref()?)?;
    Some((name, uid, ip))
}

/// Lowercase hex encoding of the first 16 bytes (128 bits) of a 32-byte
/// transport policy digest.
fn transport_digest_tag(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;

    let mut tag = String::with_capacity(32);
    for byte in &digest[..16] {
        let _ = write!(&mut tag, "{byte:02x}");
    }
    tag
}

/// Turn projected endpoints into reconciler [`DiscoveredWorker`] records.
///
/// Callers that also want [`shadowed_inference_pool_endpoints`] project once
/// with [`project_inference_pool_endpoints`], pass `&endpoints` to the shadow
/// check, and move `endpoints` here so both read the same projection.
pub(crate) fn inference_pool_workers(
    endpoints: Vec<InferencePoolEndpoint>,
) -> Vec<DiscoveredWorker> {
    endpoints
        .into_iter()
        .filter_map(|endpoint| {
            let (transport_tag, expected_pool_tls_digest) =
                match (&endpoint.transport, endpoint.connection_mode) {
                    (PoolTransport::Plaintext, _) => (None, None),
                    (PoolTransport::Tls { digest }, ConnectionMode::Http) => {
                        (Some(transport_digest_tag(digest)), Some(*digest))
                    }
                    (PoolTransport::Invalid, _) | (PoolTransport::Tls { .. }, _) => return None,
                };
            let url = endpoint.url();
            let Ok(parsed) = Endpoint::parse(&url) else {
                warn!(
                    "Pod {} of inference pool {} has an unusable address, skipping",
                    endpoint.pod_name, endpoint.pool
                );
                return None;
            };
            Some(DiscoveredWorker {
                discovery_id: endpoint.discovery_id(),
                endpoint: parsed,
                worker_type: WorkerType::Regular,
                bootstrap_port: None,
                model_id_override: None,
                kv_connector: None,
                kv_role: None,
                kv_engine_id: None,
                pairing_protocol: None,
                transport_tag,
                expected_pool_tls_digest,
                // The pool label rides in `compat_labels`, which do not move
                // the fingerprint. It stays correct only because the pool is
                // part of `discovery_id`: a backend that changes pools gets a
                // new identity and is replaced, never left carrying a stale
                // label. Keep the pool in the identity, or make it a typed,
                // fingerprinted field, before simplifying either.
                compat_labels: BTreeMap::from([
                    (POD_NAME_LABEL.to_string(), endpoint.pod_name),
                    (POD_UID_LABEL.to_string(), endpoint.pod_uid),
                    (INFERENCE_POOL_LABEL.to_string(), endpoint.pool.to_string()),
                ]),
            })
        })
        .collect()
}

/// Configuration for [`run_inference_pool_discovery`].
#[derive(Debug, Clone)]
pub struct InferencePoolDiscoveryConfig {
    /// Optional single namespace to watch Pods in (`None` watches all namespaces).
    pub namespace: Option<String>,
    /// Periodic reconciliation interval for retrying deferred or failed updates.
    pub check_interval: Duration,
}

impl Default for InferencePoolDiscoveryConfig {
    fn default() -> Self {
        Self {
            namespace: None,
            check_interval: Duration::from_secs(DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS),
        }
    }
}

/// Pure projection from live `InferencePoolTarget` specs and Pods into a
/// reconciler [`DesiredState`], warning on endpoints shadowed by an earlier
/// pool in key order.
pub(crate) fn desired_inference_pool_state(
    targets: &[InferencePoolTarget],
    pods: &[Arc<Pod>],
) -> DesiredState {
    let endpoints = project_inference_pool_endpoints(targets, pods);
    for shadowed in shadowed_inference_pool_endpoints(&endpoints) {
        warn!(
            pool = %shadowed.endpoint.pool,
            kept_by = %shadowed.kept_by,
            pod = %shadowed.endpoint.pod_name,
            port = shadowed.endpoint.port,
            "InferencePool endpoint shadowed by another pool at the same address; keeping lower pool key"
        );
    }
    DesiredState::from_workers(inference_pool_workers(endpoints))
}

/// Runs one `InferencePool` worker reconciliation pass against `host`, dropping
/// addresses owned by foreign sources so an `Upsert` never overwrites a manual,
/// classic Kubernetes, or mesh-imported worker.
pub(crate) async fn reconcile_inference_pools(
    targets: &[InferencePoolTarget],
    pods: &[Arc<Pod>],
    host: &dyn DiscoveryHost,
) {
    let started_at = time::Instant::now();
    let mut desired = desired_inference_pool_state(targets, pods);
    reconciler::drop_foreign_addresses(&mut desired, host, DiscoveryKind::InferencePool);
    reconciler::reconcile(&desired, DiscoveryKind::InferencePool, host, started_at).await;
}

/// Watches Kubernetes Pods and live `InferencePoolTarget` updates, reconciling
/// `smg.ai/inference-pool`-labelled workers owned by `DiscoveryKind::InferencePool`.
///
/// Runs until dropped (the caller selects on its shutdown token) or until the
/// `targets` watch sender is dropped.
pub async fn run_inference_pool_discovery(
    client: Client,
    config: InferencePoolDiscoveryConfig,
    mut targets: watch::Receiver<Vec<InferencePoolTarget>>,
    host: Arc<dyn DiscoveryHost>,
) {
    let pods: Api<Pod> = match &config.namespace {
        Some(namespace) => Api::namespaced(client, namespace),
        None => Api::all(client),
    };
    let (store, writer) = reflector::store::<Pod>();
    let notify = Notify::new();

    let stream = watcher(pods, watcher::Config::default())
        .modify(|pod| pod.metadata.managed_fields = None)
        .default_backoff()
        .reflect(writer)
        .boxed();

    let reconcile_loop = async {
        if store.wait_until_ready().await.is_err() {
            error!(
                "InferencePool Pod watcher dropped before initial sync; reconciliation disabled"
            );
            return;
        }
        info!(
            namespace = config.namespace.as_deref().unwrap_or("*"),
            check_interval_secs = config.check_interval.as_secs(),
            "InferencePool Pod store synced; reconciling on change and periodically"
        );
        let mut interval = time::interval(config.check_interval);
        interval.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        interval.tick().await;

        let mut current_targets = targets.borrow_and_update().clone();
        reconcile_inference_pools(&current_targets, &store.state(), host.as_ref()).await;

        loop {
            tokio::select! {
                () = notify.notified() => {
                    time::sleep(Duration::from_secs(1)).await;
                }
                changed = targets.changed() => {
                    if changed.is_err() {
                        debug!("InferencePool targets watch closed; stopping discovery");
                        return;
                    }
                    current_targets.clone_from(&targets.borrow_and_update());
                }
                _ = interval.tick() => {}
            }
            reconcile_inference_pools(&current_targets, &store.state(), host.as_ref()).await;
        }
    };

    tokio::select! {
        () = drive_watch(stream, &notify) => {}
        () = reconcile_loop => {}
    }
}

#[cfg(test)]
#[path = "../tests/unit/inference_pool/tests.rs"]
mod tests;
