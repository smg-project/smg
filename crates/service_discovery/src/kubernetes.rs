//! Kubernetes worker discovery: the Pods a label selector names, as workers.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    net::{IpAddr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use futures::{Stream, StreamExt};
use k8s_openapi::api::core::v1::{Pod, PodCondition};
use kube::{
    api::Api,
    runtime::{
        reflector::{self, Store},
        watcher::{self, watcher, Config},
        WatchStreamExt,
    },
    Client,
};
use openai_protocol::worker::WorkerType;
use rustls::crypto::ring;
use smg_worker::{
    identity::{
        basic::{MOONCAKE_CONNECTOR, NIXL_CONNECTOR, NIXL_PULL_CONNECTOR, NIXL_PUSH_CONNECTOR},
        endpoint::Endpoint,
    },
    pd::pairing::{connector_profile, KvTransferProfile},
};
use tokio::{sync::Notify, task, time};
use tracing::{debug, error, info, warn};

use super::{
    host::DiscoveryHost,
    provider::{DiscoveredWorker, DiscoveryKind},
    reconciler::{self, DesiredState},
};

#[cfg(test)]
std::thread_local! {
    static PROJECTION_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Ownership does not depend on the pod-name and pod-uid labels: the generic provider label
/// decides it.
pub const POD_NAME_LABEL: &str = "smg.ai/pod-name";
pub const POD_UID_LABEL: &str = "smg.ai/pod-uid";

/// Where a worker's `model_id` override comes from.
#[derive(Debug, Clone)]
pub enum ModelIdSource {
    Namespace,
    Label(String),
    Annotation(String),
}

impl ModelIdSource {
    /// Parse a CLI string like `"namespace"`, `"label:key"`, or `"annotation:key"`.
    pub fn parse(s: &str) -> Result<Self, String> {
        if s.eq_ignore_ascii_case("namespace") {
            Ok(Self::Namespace)
        } else if let Some(key) = s.strip_prefix("label:") {
            if key.is_empty() {
                Err("label: requires a key name".to_string())
            } else {
                Ok(Self::Label(key.to_string()))
            }
        } else if let Some(key) = s.strip_prefix("annotation:") {
            if key.is_empty() {
                Err("annotation: requires a key name".to_string())
            } else {
                Ok(Self::Annotation(key.to_string()))
            }
        } else {
            Err(format!(
                "Invalid model-id-from value '{s}'. Expected: namespace, label:<key>, or annotation:<key>"
            ))
        }
    }

    pub fn extract(&self, pod: &Pod) -> Option<String> {
        match self {
            Self::Namespace => pod.metadata.namespace.clone(),
            Self::Label(key) => pod
                .metadata
                .labels
                .as_ref()
                .and_then(|labels| labels.get(key).cloned()),
            Self::Annotation(key) => pod
                .metadata
                .annotations
                .as_ref()
                .and_then(|annotations| annotations.get(key).cloned()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServiceDiscoveryConfig {
    pub selector: HashMap<String, String>,
    pub check_interval: Duration,
    pub port: u16,
    pub namespace: Option<String>,
    pub disaggregated_mode: bool,
    pub encode_selector: HashMap<String, String>,
    pub prefill_selector: HashMap<String, String>,
    pub decode_selector: HashMap<String, String>,
    pub bootstrap_port_annotation: String,
    pub worker_ports_annotation: String,
    pub kv_connector_annotation: String,
    pub kv_engine_id_annotation: String,
    /// Trimmed; absent or empty states none. Relabelling a live Pod updates its workers in place.
    pub pairing_protocol_label: String,
    pub model_id_source: Option<ModelIdSource>,
}

impl ServiceDiscoveryConfig {
    /// In disaggregated mode, the labels common to the role selectors, so one list covers every
    /// role; empty when none is common.
    fn list_label_selector(&self) -> String {
        if self.disaggregated_mode {
            let selectors = self.disaggregated_selectors();
            let Some(first) = selectors.first() else {
                return String::new();
            };
            selector_string(first.iter().filter(|(k, v)| {
                selectors
                    .iter()
                    .skip(1)
                    .all(|selector| selector.get(*k) == Some(*v))
            }))
        } else {
            selector_string(&self.selector)
        }
    }

    fn role_selectors(&self) -> [(&HashMap<String, String>, PodType); 3] {
        [
            (&self.encode_selector, PodType::Encode),
            (&self.prefill_selector, PodType::Prefill),
            (&self.decode_selector, PodType::Decode),
        ]
    }

    fn disaggregated_selectors(&self) -> Vec<&HashMap<String, String>> {
        self.role_selectors()
            .into_iter()
            .map(|(selector, _)| selector)
            .filter(|selector| !selector.is_empty())
            .collect()
    }

    /// The role of the first role selector the Pod matches (encode, prefill, decode order),
    /// else `Regular`. Outside disaggregated routing every Pod is `Regular`.
    fn pod_type_of(&self, pod: &Pod) -> PodType {
        if !self.disaggregated_mode {
            return PodType::Regular;
        }
        self.role_selectors()
            .into_iter()
            .find(|(selector, _)| matches_selector(pod, selector))
            .map_or(PodType::Regular, |(_, role)| role)
    }
}

/// A selector as the API server reads it: `key=value` pairs joined by commas.
pub fn selector_string<'a>(pairs: impl IntoIterator<Item = (&'a String, &'a String)>) -> String {
    pairs
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// A kube watcher `Config` that pushes `label_selector` down to the API server, and logs the `kind`
/// watcher's start at INFO.
pub fn build_watcher_config(kind: &str, label_selector: &str) -> Config {
    info!("Starting K8s {kind} watcher | selector: '{label_selector}'");
    if label_selector.is_empty() {
        Config::default()
    } else {
        Config::default().labels(label_selector)
    }
}

/// How long a read on a watch's client may stay silent before it ends in an error: the client
/// library's default bound until its 4.0 left a client with none, and a list call has no other.
const WATCH_READ_TIMEOUT: Duration = Duration::from_secs(295);

/// A try-later answer (429, 503, 504) comes back as it is: the watcher's backoff spaces the next
/// call, and the client does not retry by itself.
pub fn watch_client(inferred: kube::Config) -> Result<Client, kube::Error> {
    Client::try_from(watch_config(inferred))
}

fn watch_config(mut inferred: kube::Config) -> kube::Config {
    inferred.read_timeout = Some(WATCH_READ_TIMEOUT);
    inferred.default_retry = false;
    inferred
}

impl Default for ServiceDiscoveryConfig {
    fn default() -> Self {
        ServiceDiscoveryConfig {
            selector: HashMap::new(),
            check_interval: Duration::from_secs(60),
            port: 8000,
            namespace: None,
            disaggregated_mode: false,
            encode_selector: HashMap::new(),
            prefill_selector: HashMap::new(),
            decode_selector: HashMap::new(),
            bootstrap_port_annotation: "sglang.ai/bootstrap-port".to_string(),
            worker_ports_annotation: "smg.ai/worker-ports".to_string(),
            kv_connector_annotation: "smg.ai/kv-connector".to_string(),
            kv_engine_id_annotation: "smg.ai/kv-engine-id".to_string(),
            pairing_protocol_label: "smg.ai/pairing-protocol".to_string(),
            model_id_source: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PodType {
    Encode,
    Prefill,
    Decode,
    Regular,
}

impl PodType {
    fn worker_type(&self) -> WorkerType {
        match self {
            Self::Encode => WorkerType::Encode,
            Self::Prefill => WorkerType::Prefill,
            Self::Decode => WorkerType::Decode,
            Self::Regular => WorkerType::Regular,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PodInfo {
    pub name: String,
    pub uid: String,
    pub ip: IpAddr,
    pub status: String,
    pub is_ready: bool,
    pub pod_type: Option<PodType>,
    pub ports: Vec<u16>,
    pub bootstrap_ports: Vec<Option<u16>>,
    pub kv_connector: Option<String>,
    pub kv_engine_ids: Vec<Option<String>>,
    pub pairing_protocol: Option<String>,
    pub model_id_override: Option<String>,
}

/// An empty selector matches no Pod.
pub fn matches_selector(pod: &Pod, selector: &HashMap<String, String>) -> bool {
    if selector.is_empty() {
        return false;
    }

    pod.metadata
        .labels
        .as_ref()
        .is_some_and(|labels| selector.iter().all(|(k, v)| labels.get(k) == Some(v)))
}

/// Whether a Pod's conditions carry `Ready = True`.
pub fn pod_is_ready(conditions: Option<&[PodCondition]>) -> bool {
    conditions.is_some_and(|conditions| {
        conditions
            .iter()
            .any(|condition| condition.type_ == "Ready" && condition.status == "True")
    })
}

impl PodInfo {
    pub fn should_include(pod: &Pod, config: &ServiceDiscoveryConfig) -> bool {
        if config.disaggregated_mode {
            let selectors = config.disaggregated_selectors();
            if selectors.is_empty() {
                warn!("Disaggregated mode enabled but all role selectors are empty");
                return false;
            }
            selectors
                .iter()
                .any(|selector| matches_selector(pod, selector))
        } else {
            if config.selector.is_empty() {
                warn!("Regular mode enabled but selector is empty");
                return false;
            }
            matches_selector(pod, &config.selector)
        }
    }

    pub fn from_pod(pod: &Pod, config: Option<&ServiceDiscoveryConfig>) -> Option<Self> {
        let name = pod.metadata.name.clone()?;
        let Some(uid) = pod.metadata.uid.clone() else {
            warn!(
                "Pod {} has no UID, skipping -- cannot track identity for reconciliation",
                name
            );
            return None;
        };
        let status = pod.status.clone()?;
        let ip = pod_ip(&name, &status.pod_ip?)?;
        let is_ready = pod_is_ready(status.conditions.as_deref());
        let pod_status = status.phase.unwrap_or_else(|| "Unknown".to_string());

        let pod_type = config.map(|config| config.pod_type_of(pod));
        let ports = config
            .map(|config| resolve_worker_ports(&name, pod, config))
            .unwrap_or_default();
        let bootstrap_ports = if matches!(&pod_type, Some(PodType::Encode | PodType::Prefill)) {
            config
                .map(|config| resolve_bootstrap_ports(&name, pod, config, ports.len()))
                .unwrap_or_default()
        } else {
            vec![None; ports.len()]
        };
        let kv_connector = config.and_then(|config| kv_connector_of(&name, pod, config));
        let kv_engine_ids = config
            .map(|config| resolve_kv_engine_ids(&name, pod, config, ports.len()))
            .unwrap_or_else(|| vec![None; ports.len()]);
        let pairing_protocol =
            config.and_then(|config| label_value(pod, &config.pairing_protocol_label));
        let model_id_override = config
            .and_then(|config| config.model_id_source.as_ref())
            .and_then(|source| source.extract(pod));

        Some(PodInfo {
            name,
            uid,
            ip,
            status: pod_status,
            is_ready,
            pod_type,
            ports,
            bootstrap_ports,
            kv_connector,
            kv_engine_ids,
            pairing_protocol,
            model_id_override,
        })
    }

    pub fn is_healthy(&self) -> bool {
        self.is_ready && self.status == "Running"
    }
}

/// The Pod's address, parsed so the worker URL brackets an IPv6 address;
/// `format!("{ip}:{port}")` on the string would give the unusable `fd00::1:8080`.
pub fn pod_ip(name: &str, raw: &str) -> Option<IpAddr> {
    raw.parse()
        .inspect_err(|e| warn!("Pod {} has an unparsable Pod IP '{}': {e}", name, raw))
        .ok()
}

fn kv_connector_of(name: &str, pod: &Pod, config: &ServiceDiscoveryConfig) -> Option<String> {
    let connector = annotation_value(pod, &config.kv_connector_annotation)?;
    if !matches!(
        connector,
        MOONCAKE_CONNECTOR | NIXL_CONNECTOR | NIXL_PULL_CONNECTOR | NIXL_PUSH_CONNECTOR
    ) && connector_profile(connector) != KvTransferProfile::Store
    {
        warn!(
            "Pod {}: {} annotation '{}' is not a connector with explicit PD handling; \
             using passthrough behavior",
            name, config.kv_connector_annotation, connector
        );
    }
    Some(connector.to_string())
}

const MAX_WORKER_PORTS: usize = 256;

fn parse_port_list(raw: &str) -> Option<Vec<u16>> {
    let mut ports = Vec::new();
    for part in raw.split(',') {
        let port: u16 = part.trim().parse().ok()?;
        if port == 0 {
            return None;
        }
        ports.push(port);
    }
    Some(ports)
}

fn resolve_worker_ports(pod_name: &str, pod: &Pod, config: &ServiceDiscoveryConfig) -> Vec<u16> {
    let Some(raw) = pod
        .metadata
        .annotations
        .as_ref()
        .and_then(|annotations| annotations.get(&config.worker_ports_annotation))
    else {
        return vec![config.port];
    };
    if raw.split(',').nth(MAX_WORKER_PORTS).is_some() {
        warn!(
            "Pod {}: {} annotation lists more than {} ports, falling back to port {}",
            pod_name, config.worker_ports_annotation, MAX_WORKER_PORTS, config.port
        );
        return vec![config.port];
    }
    match parse_port_list(raw) {
        Some(mut ports) => {
            let mut seen = HashSet::new();
            ports.retain(|port| seen.insert(*port));
            ports
        }
        None => {
            warn!(
                "Pod {}: invalid {} annotation '{}', falling back to port {}",
                pod_name, config.worker_ports_annotation, raw, config.port
            );
            vec![config.port]
        }
    }
}

fn annotation_value<'a>(pod: &'a Pod, key: &str) -> Option<&'a str> {
    pod.metadata
        .annotations
        .as_ref()?
        .get(key)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
}

fn label_value(pod: &Pod, key: &str) -> Option<String> {
    pod.metadata
        .labels
        .as_ref()?
        .get(key)
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// Unlike bootstrap ports, one ID cannot be broadcast: each engine core owns a distinct ID.
fn resolve_kv_engine_ids(
    pod_name: &str,
    pod: &Pod,
    config: &ServiceDiscoveryConfig,
    num_ports: usize,
) -> Vec<Option<String>> {
    let Some(raw) = annotation_value(pod, &config.kv_engine_id_annotation) else {
        return vec![None; num_ports];
    };
    let ids: Vec<&str> = raw.split(',').map(str::trim).collect();
    let mut seen = HashSet::new();
    if ids.len() != num_ports
        || ids.iter().any(|id| id.is_empty())
        || !ids.iter().all(|id| seen.insert(*id))
    {
        warn!(
            "Pod {}: {} annotation '{}' must contain one distinct non-empty ID for each of {} \
             worker port(s), ignoring",
            pod_name, config.kv_engine_id_annotation, raw, num_ports
        );
        return vec![None; num_ports];
    }
    ids.into_iter().map(|id| Some(id.to_string())).collect()
}

fn resolve_bootstrap_ports(
    pod_name: &str,
    pod: &Pod,
    config: &ServiceDiscoveryConfig,
    num_ports: usize,
) -> Vec<Option<u16>> {
    let Some(raw) = pod
        .metadata
        .annotations
        .as_ref()
        .and_then(|annotations| annotations.get(&config.bootstrap_port_annotation))
    else {
        return vec![None; num_ports];
    };
    match parse_port_list(raw) {
        Some(ports) if ports.len() == 1 => vec![Some(ports[0]); num_ports],
        Some(ports) if ports.len() == num_ports => ports.into_iter().map(Some).collect(),
        _ => {
            warn!(
                "Pod {}: {} annotation '{}' does not align with {} worker port(s), ignoring",
                pod_name, config.bootstrap_port_annotation, raw, num_ports
            );
            vec![None; num_ports]
        }
    }
}

pub(super) async fn start_kubernetes_discovery(
    config: ServiceDiscoveryConfig,
    host: Arc<dyn DiscoveryHost>,
) -> Result<task::JoinHandle<()>, kube::Error> {
    let inferred = kube::Config::infer()
        .await
        .map_err(kube::Error::InferConfig)?;
    start_service_discovery_on(inferred, config, host)
}

/// The one start of the watch, so it never runs on a client with the client library's defaults.
pub fn start_service_discovery_on(
    inferred: kube::Config,
    config: ServiceDiscoveryConfig,
    host: Arc<dyn DiscoveryHost>,
) -> Result<task::JoinHandle<()>, kube::Error> {
    let _ = ring::default_provider().install_default();
    let client = watch_client(inferred)?;

    if config.disaggregated_mode {
        info!(
            "Starting K8s service discovery | disaggregated mode | encode: '{}' | prefill: '{}' | decode: '{}'",
            selector_string(&config.encode_selector),
            selector_string(&config.prefill_selector),
            selector_string(&config.decode_selector)
        );
    } else {
        info!(
            "Starting K8s service discovery | selector: '{}'",
            selector_string(&config.selector)
        );
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "worker discovery runs for the lifetime of the server; shutdown aborts the handle"
    )]
    let handle = task::spawn(async move {
        let pods: Api<Pod> = if let Some(namespace) = &config.namespace {
            Api::namespaced(client, namespace)
        } else {
            Api::all(client)
        };

        debug!("K8s service discovery initialized");

        let (store, writer) = reflector::store::<Pod>();
        let notify = Notify::new();

        let watcher_config = build_watcher_config("worker", &config.list_label_selector());
        let stream = watcher(pods, watcher_config)
            .modify(|pod| pod.metadata.managed_fields = None)
            .default_backoff()
            .reflect(writer)
            .boxed();

        tokio::join!(
            drive_watch(stream, &notify),
            reconcile_on_change(&store, &notify, &config, host.as_ref())
        );
    });

    Ok(handle)
}

/// The initial list wakes only the store's readiness waiter; later complete re-lists wake the
/// reconcile loop too.
pub(super) async fn drive_watch(
    mut stream: impl Stream<Item = watcher::Result<watcher::Event<Pod>>> + Unpin,
    notify: &Notify,
) {
    let mut initial_sync = true;
    while let Some(item) = stream.next().await {
        match item {
            Ok(watcher::Event::Apply(_) | watcher::Event::Delete(_)) => notify.notify_one(),
            Ok(watcher::Event::InitDone) => {
                if initial_sync {
                    initial_sync = false;
                } else {
                    notify.notify_one();
                }
            }
            Ok(watcher::Event::Init | watcher::Event::InitApply(_)) => {}
            Err(e) => {
                error!("K8s worker watcher error (auto-retrying with backoff): {e}");
            }
        }
    }
    error!("K8s worker watcher stream ended; discovery no longer receives updates");
}

async fn reconcile_on_change(
    store: &Store<Pod>,
    notify: &Notify,
    config: &ServiceDiscoveryConfig,
    host: &dyn DiscoveryHost,
) {
    if store.wait_until_ready().await.is_err() {
        error!("K8s worker watcher dropped before initial sync; reconciliation disabled");
        return;
    }
    info!(
        "K8s worker store synced, reconciling on change and every {}s",
        config.check_interval.as_secs()
    );
    let mut interval = time::interval(config.check_interval);
    interval.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
    interval.tick().await;

    let started_at = time::Instant::now();
    let mut desired = compute_desired_state(&store.state(), config);
    reconciler::reconcile(&desired, DiscoveryKind::Kubernetes, host, started_at).await;

    loop {
        let changed = tokio::select! {
            () = notify.notified() => {
                time::sleep(Duration::from_secs(1)).await;
                true
            }
            _ = interval.tick() => false
        };
        let started_at = time::Instant::now();
        if changed {
            desired = compute_desired_state(&store.state(), config);
        }
        reconciler::reconcile(&desired, DiscoveryKind::Kubernetes, host, started_at).await;
    }
}

fn compute_desired_state(pods: &[Arc<Pod>], config: &ServiceDiscoveryConfig) -> DesiredState {
    #[cfg(test)]
    PROJECTION_PASSES.set(PROJECTION_PASSES.get() + 1);

    let mut workers = Vec::new();
    for pod in pods {
        if !PodInfo::should_include(pod, config) {
            continue;
        }
        if pod.metadata.deletion_timestamp.is_some() {
            continue;
        }
        let Some(info) = PodInfo::from_pod(pod, Some(config)) else {
            continue;
        };
        // Ready is Kubernetes' traffic-admission signal; Running is required too, so a Pod is
        // either published or not: the reconciler has no "present but not yet addable" state.
        if !info.is_healthy() {
            continue;
        }
        for (index, port) in info.ports.iter().enumerate() {
            let url = SocketAddr::new(info.ip, *port).to_string();
            let Ok(endpoint) = Endpoint::parse(&url) else {
                warn!(
                    "Pod {} has an unusable worker address '{}', skipping",
                    info.name, url
                );
                continue;
            };
            workers.push(DiscoveredWorker {
                discovery_id: format!("{}:{port}", info.uid),
                endpoint,
                worker_type: info
                    .pod_type
                    .as_ref()
                    .map_or(WorkerType::Regular, PodType::worker_type),
                bootstrap_port: info.bootstrap_ports.get(index).copied().flatten(),
                model_id_override: info.model_id_override.clone(),
                kv_connector: info.kv_connector.clone(),
                // No kv_role annotation exists; `None` keeps the registration label fallback.
                kv_role: None,
                kv_engine_id: info.kv_engine_ids.get(index).cloned().flatten(),
                pairing_protocol: info.pairing_protocol.clone(),
                transport_tag: None,
                expected_pool_tls_digest: None,
                compat_labels: BTreeMap::from([
                    (POD_NAME_LABEL.to_string(), info.name.clone()),
                    (POD_UID_LABEL.to_string(), info.uid.clone()),
                ]),
            });
        }
    }
    DesiredState::from_workers(workers)
}

#[cfg(test)]
#[path = "../tests/unit/kubernetes/tests.rs"]
mod tests;
