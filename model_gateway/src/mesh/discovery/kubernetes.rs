//! Kubernetes watcher for SMG router Pods.
//!
//! Membership follows pod names, the gateway count follows Ready pod UIDs.
//! Only a completed list can tell the mesh which pods disappeared between watches.
//! A pod name seen in two namespaces follows the pod seen first; once it is gone,
//! the next namesake takes the name at its latest sight.

use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    num::NonZeroU32,
};

use futures::StreamExt;
use k8s_openapi::api::core::v1::Pod;
use kube::{
    api::Api,
    runtime::{
        watcher::{watcher, Event},
        WatchStreamExt,
    },
};
use rustls::crypto::ring;
use smg_mesh::{
    gossip::{NodeState, NodeStatus},
    member_transition_line, status_of, MemberTable, Written,
};
use smg_service_discovery::{
    build_watcher_config, matches_selector, pod_ip, pod_is_ready, selector_string, watch_client,
};
use tokio::task;
use tracing::{debug, error, info, warn};

use crate::config::DiscoveryConfig;

/// Configuration for Kubernetes router-peer discovery.
#[derive(Debug, Clone)]
pub struct MeshDiscoveryConfig {
    /// `None` = all namespaces.
    pub namespace: Option<String>,
    /// Label selector identifying router Pods. Empty means disabled.
    pub router_selector: HashMap<String, String>,
    /// Pod annotation carrying the router's mesh port.
    pub router_mesh_port_annotation: String,
}

impl Default for MeshDiscoveryConfig {
    fn default() -> Self {
        Self {
            namespace: None,
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
        }
    }
}

impl MeshDiscoveryConfig {
    /// Router discovery as configured today: inside Kubernetes worker
    /// discovery, so it runs only alongside it. `None` without a router
    /// selector, and under any other worker provider.
    pub fn from_discovery(discovery: &DiscoveryConfig) -> Option<Self> {
        let DiscoveryConfig::Kubernetes(kubernetes) = discovery else {
            return None;
        };
        Some(Self {
            namespace: kubernetes.namespace.clone(),
            router_selector: kubernetes.router_selector.clone(),
            router_mesh_port_annotation: kubernetes.router_mesh_port_annotation.clone(),
        })
        .filter(Self::is_enabled)
    }

    /// Router discovery only runs with a selector; without one there is no way
    /// to tell a router Pod from any other Pod in the namespace.
    pub fn is_enabled(&self) -> bool {
        !self.router_selector.is_empty()
    }

    /// Build a label selector string for router Pod list/watch calls. Empty
    /// when unset, in which case the watcher lists without server-side
    /// label filtering.
    fn label_selector(&self) -> String {
        selector_string(&self.router_selector)
    }
}

fn is_serving(pod: &Pod) -> bool {
    pod.status.as_ref().is_some_and(|status| {
        status.phase.as_deref() == Some("Running") && pod_is_ready(status.conditions.as_deref())
    })
}

fn pod_socket(
    pod: &Pod,
    name: &str,
    config: &MeshDiscoveryConfig,
    default_mesh_port: u16,
) -> Option<SocketAddr> {
    let ip = pod_ip(name, pod.status.as_ref()?.pod_ip.as_deref()?)?;
    let port = pod
        .metadata
        .annotations
        .as_ref()
        .and_then(|annotations| annotations.get(&config.router_mesh_port_annotation))
        .and_then(|raw| match raw.trim().parse::<u16>() {
            Ok(port) if port != 0 => Some(port),
            _ => {
                warn!(
                    "Router pod {}: invalid {} annotation '{}', falling back to the \
                     gateway's own mesh port",
                    name, config.router_mesh_port_annotation, raw
                );
                None
            }
        })
        .unwrap_or(default_mesh_port);
    Some(SocketAddr::new(ip, port))
}

struct WatchedPod {
    uid: String,
    namespace: Option<String>,
    listed: bool,
    /// Seen with a deletion timestamp, and already reported deleted once.
    terminating: bool,
    /// The latest socket seen since its UID was first seen.
    socket: Option<SocketAddr>,
    /// Sights of the pods of this name waiting in other namespaces, one pod each, in
    /// order: a new one at each change of its socket, else the latest replaced, as is one
    /// with no socket.
    namesakes: Vec<Pod>,
    /// Namespaces of `namesakes` that a relist has not listed yet.
    unlisted_namesakes: Vec<Option<String>>,
}

impl WatchedPod {
    fn new(uid: String, namespace: Option<String>) -> Self {
        Self {
            uid,
            namespace,
            listed: true,
            terminating: false,
            socket: None,
            namesakes: Vec::new(),
            unlisted_namesakes: Vec::new(),
        }
    }

    /// Ends the waiting pods `ended` picks out. A waiting pod holds no name, so its end
    /// reaches the mesh when the watch sees it, at its sockets alone.
    fn end_namesakes(
        &mut self,
        ended: impl Fn(&Pod) -> bool,
        name: &str,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        let (gone, waiting): (Vec<Pod>, Vec<Pod>) = std::mem::take(&mut self.namesakes)
            .into_iter()
            .partition(ended);
        self.namesakes = waiting;
        let sockets: Vec<String> = gone
            .iter()
            .filter_map(|seen| pod_socket(seen, name, config, default_mesh_port))
            .map(|socket| socket.to_string())
            .collect();
        if !sockets.is_empty() {
            log_pod_change(name, members.namesake_ended(name, sockets));
        }
    }
}

#[derive(Default)]
struct RouterPods {
    by_name: HashMap<String, WatchedPod>,
    ready: HashSet<String>,
    listed: bool,
    stated: Option<NonZeroU32>,
}

impl RouterPods {
    /// The count of gateways where it changed, never under 1, and none
    /// inside a list. A pod counts while Ready with no deletion timestamp:
    /// a terminating pod stays Ready until its probes fail.
    fn heard(&mut self, event: &Event<Pod>, config: &MeshDiscoveryConfig) -> Option<NonZeroU32> {
        match event {
            Event::Init => {
                self.ready.clear();
                self.listed = false;
            }
            Event::InitDone if !self.listed => warn!(
                "The router selector '{}' matches no pod (namespace: {}): the count of gateways \
                 reads 1, so this gateway takes the whole of a share of auto",
                config.label_selector(),
                config.namespace.as_deref().unwrap_or("any")
            ),
            Event::InitDone => {}
            Event::Apply(pod) | Event::InitApply(pod) | Event::Delete(pod) => {
                if !matches_selector(pod, &config.router_selector) {
                    return None;
                }
                self.listed |= matches!(event, Event::InitApply(_));
                let uid = pod.metadata.uid.clone()?;
                let conditions = pod.status.as_ref().and_then(|s| s.conditions.as_deref());
                let ending = pod.metadata.deletion_timestamp.is_some();
                if !matches!(event, Event::Delete(_)) && !ending && pod_is_ready(conditions) {
                    self.ready.insert(uid);
                } else {
                    self.ready.remove(&uid);
                }
            }
        }
        if matches!(event, Event::Init | Event::InitApply(_)) {
            return None;
        }
        let count = u32::try_from(self.ready.len()).unwrap_or(u32::MAX);
        let count = NonZeroU32::new(count).unwrap_or(NonZeroU32::MIN);
        (self.stated.replace(count) != Some(count)).then_some(count)
    }

    /// A relist can be interrupted. Keep every name until a complete list omits it.
    fn apply_router_event(
        &mut self,
        event: &Event<Pod>,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        let pod = match event {
            Event::Init => {
                for pod in self.by_name.values_mut() {
                    pod.listed = false;
                    pod.unlisted_namesakes = pod
                        .namesakes
                        .iter()
                        .map(|seen| seen.metadata.namespace.clone())
                        .collect();
                }
                return;
            }
            Event::InitDone => {
                for (name, pod) in &mut self.by_name {
                    let unlisted = std::mem::take(&mut pod.unlisted_namesakes);
                    pod.end_namesakes(
                        |seen| unlisted.contains(&seen.metadata.namespace),
                        name,
                        config,
                        members,
                        default_mesh_port,
                    );
                }
                let gone: Vec<String> = self
                    .by_name
                    .iter()
                    .filter(|(_, pod)| !pod.listed)
                    .map(|(name, _)| name.clone())
                    .collect();
                for name in gone {
                    self.withdraw(&name, config, members, default_mesh_port);
                }
                return;
            }
            Event::Apply(pod) | Event::InitApply(pod) | Event::Delete(pod) => pod,
        };
        if !matches_selector(pod, &config.router_selector) {
            return;
        }
        let Some(name) = pod.metadata.name.as_deref() else {
            return;
        };
        let Some(uid) = pod.metadata.uid.as_ref() else {
            warn!("Router pod {name} has no UID, skipping");
            return;
        };
        let socket = pod_socket(pod, name, config, default_mesh_port);
        let at_this_gateway =
            socket.is_some_and(|socket| members.is_own_address(&socket.to_string()));
        let namespace = &pod.metadata.namespace;
        if let Some(holder) = self
            .by_name
            .get_mut(name)
            .filter(|held| held.namespace != *namespace)
        {
            let waits = |seen: &Pod| seen.metadata.namespace == *namespace;
            let replaced = holder
                .namesakes
                .iter()
                .rfind(|seen| waits(seen))
                .is_some_and(|seen| seen.metadata.uid.as_ref() != Some(uid));
            let deleted = matches!(event, Event::Delete(_));
            // A late delete of a pod already replaced ends nothing.
            if replaced && deleted {
                return;
            }
            if replaced || deleted {
                holder.end_namesakes(waits, name, config, members, default_mesh_port);
            }
            if deleted {
                return;
            }
            if matches!(event, Event::InitApply(_)) {
                holder
                    .unlisted_namesakes
                    .retain(|unlisted| unlisted != namespace);
            }
            let seen_elsewhere = holder.namesakes.iter().any(|seen| {
                seen.metadata.uid.as_ref() == Some(uid)
                    && pod_socket(seen, name, config, default_mesh_port).is_some()
            });
            // First seen at this gateway's socket, the pod waits for no name, as below,
            // and its namespace's earlier sights go with it.
            if at_this_gateway && !seen_elsewhere {
                holder.namesakes.retain(|seen| !waits(seen));
                return;
            }
            warn!(
                "Router pod {name} in namespace {} waits: mesh discovery follows the pod \
                 of that name in namespace {} until it is gone",
                namespace.as_deref().unwrap_or_default(),
                holder.namespace.as_deref().unwrap_or_default()
            );
            // Replayed when the name is handed on, so the pod's end reaches each socket.
            let latest = holder.namesakes.iter().rposition(waits);
            let same_sight = latest.filter(|&at| {
                pod_socket(&holder.namesakes[at], name, config, default_mesh_port)
                    .is_none_or(|seen| Some(seen) == socket)
            });
            match same_sight {
                Some(at) => holder.namesakes[at].clone_from(pod),
                None => holder.namesakes.push(pod.clone()),
            }
            return;
        }
        let holder = self.by_name.get(name).filter(|held| held.uid == *uid);
        // A pod first seen at this gateway's own socket, such as this gateway's own, takes
        // no name and waits for none, and hands on a name it took before it had a socket.
        // A pod seen first at another socket is followed there as anywhere.
        if at_this_gateway && !holder.is_some_and(|held| held.socket.is_some()) {
            if holder.is_some() {
                log_pod_change(name, members.pod_replaced(name));
                self.hand_on(name, config, members, default_mesh_port);
            }
            return;
        }
        let replaced = self.by_name.get(name).is_some_and(|old| old.uid != *uid);
        // A pod is reported deleted twice at most: when it starts to
        // terminate, and when a delete or a complete list confirms it gone.
        // Each report voids the probes sent before it, so a repeated sight
        // of the same terminating pod is not reported again.
        if matches!(event, Event::Delete(_)) {
            if !replaced {
                self.withdraw(name, config, members, default_mesh_port);
            }
            return;
        }
        // A terminating pod under a new UID is tracked in place of the old
        // one, so its first sight voids the old pod's probes and its removal
        // is still seen.
        if pod.metadata.deletion_timestamp.is_some() {
            let ending = self
                .by_name
                .entry(name.to_owned())
                .or_insert_with(|| WatchedPod::new(uid.clone(), namespace.clone()));
            if replaced {
                log_pod_change(name, members.pod_replaced(name));
                ending.uid.clone_from(uid);
                ending.terminating = false;
                ending.socket = None;
            }
            // A socket first seen while it terminates is reported too, so its end reaches it.
            let moved = socket.is_some() && socket != ending.socket;
            ending.socket = socket.or(ending.socket);
            ending.listed = true;
            if !std::mem::replace(&mut ending.terminating, true) || moved {
                let socket = socket.map(|socket| socket.to_string());
                log_pod_change(name, members.pod_terminating(name, socket));
            }
            return;
        }
        if replaced {
            log_pod_change(name, members.pod_replaced(name));
        }
        let held = self
            .by_name
            .entry(name.to_owned())
            .or_insert_with(|| WatchedPod::new(uid.clone(), namespace.clone()));
        held.socket = socket.or_else(|| held.socket.filter(|_| !replaced));
        held.uid.clone_from(uid);
        held.listed = true;
        held.terminating = false;
        let written = match socket.filter(|_| is_serving(pod)) {
            Some(address) => members.pod_ready(name, address.to_string()),
            None => members.pod_not_ready(name, socket.map(|socket| socket.to_string())),
        };
        log_pod_change(name, written);
    }

    /// Ends the deleted pod that holds `name` and hands the name on.
    fn withdraw(
        &mut self,
        name: &str,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        log_pod_change(name, members.pod_deleted(name));
        self.hand_on(name, config, members, default_mesh_port);
    }

    /// Stops following the pod that holds `name`. Its namesakes are seen again in
    /// order, so the first takes the name as a new pod of that name.
    fn hand_on(
        &mut self,
        name: &str,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        let (mut namesakes, unlisted) = self
            .by_name
            .remove(name)
            .map(|pod| (pod.namesakes, pod.unlisted_namesakes))
            .unwrap_or_default();
        // Only a namespace's latest sight carries its readiness: an earlier one is replayed
        // for the socket its pod's end reaches.
        let mut latest_seen = HashSet::new();
        for pod in namesakes.iter_mut().rev() {
            if !latest_seen.insert(pod.metadata.namespace.clone()) {
                if let Some(status) = pod.status.as_mut() {
                    status.phase = None;
                }
            }
        }
        for pod in namesakes {
            self.apply_router_event(&Event::Apply(pod), config, members, default_mesh_port);
        }
        // A relist under way still has to list the namespaces it had not listed.
        if let Some(holder) = self.by_name.get_mut(name) {
            holder.listed &= !unlisted.contains(&holder.namespace);
            holder.unlisted_namesakes = unlisted;
        }
    }
}

fn log_pod_change(name: &str, written: Option<Written>) {
    let Some((held, node)) = written else {
        debug!("Router pod {name}: the entry held stands");
        return;
    };
    // A relist may change the address without changing the status.
    let unchanged = held
        .as_ref()
        .is_some_and(|held| held.status == node.status && held.address == node.address);
    if !unchanged {
        let how = match status_of(&node) {
            NodeStatus::Alive => format!("a ready pod at {}", node.address),
            NodeStatus::Suspected => "a pod not ready".to_owned(),
            _ => "a deleted pod".to_owned(),
        };
        let was = was(held.as_ref(), &node.address);
        info!(
            "{}",
            member_transition_line(&node, format_args!("{how}{was}"))
        );
    }
}

/// The `was` clause of a transition line: the status held before, when the
/// member was in the table, and the address held before, when it moved.
fn was(held: Option<&NodeState>, address: &str) -> String {
    match held {
        None => String::new(),
        Some(held) if held.address == address => format!("; was {:?}", status_of(held)),
        Some(held) => format!("; was {:?} at {}", status_of(held), held.address),
    }
}

/// Start Kubernetes router-peer discovery against the default in-cluster or
/// kubeconfig client.
///
/// Errors when the config is disabled. Without a selector the watcher would
/// LIST/WATCH every Pod in scope — cluster-wide when no namespace is set — and
/// then discard all of them, so refusing is safer than starting a watch that
/// can never produce a router.
/// `hosts` takes each count of gateways; with no `members` no member is
/// written.
pub async fn start_mesh_discovery(
    config: MeshDiscoveryConfig,
    members: Option<MemberTable>,
    default_mesh_port: u16,
    hosts: Option<Box<dyn Fn(NonZeroU32) + Send>>,
) -> Result<task::JoinHandle<()>, kube::Error> {
    if !config.is_enabled() {
        return Err(kube::Error::Api(
            kube::core::Status::failure(
                "Mesh router discovery is disabled: no router selector configured",
                "ConfigurationError",
            )
            .with_code(400)
            .boxed(),
        ));
    }

    let inferred = kube::Config::infer()
        .await
        .map_err(kube::Error::InferConfig)?;
    start_mesh_discovery_on(inferred, config, members, default_mesh_port, hosts)
}

/// Run router discovery on the client configuration `inferred`, for a config
/// that names a router selector: the one start of the watch, so nothing runs
/// it on a client with the client library's defaults. The module exports it
/// only under `test-util`, for this crate's own integration tests: they hand
/// it the configuration of a scripted API server, and the watch they start
/// runs on the client a served gateway's watch runs on.
pub fn start_mesh_discovery_on(
    inferred: kube::Config,
    config: MeshDiscoveryConfig,
    members: Option<MemberTable>,
    default_mesh_port: u16,
    hosts: Option<Box<dyn Fn(NonZeroU32) + Send>>,
) -> Result<task::JoinHandle<()>, kube::Error> {
    debug_assert!(
        config.is_enabled(),
        "mesh router discovery requires a router selector"
    );
    let _ = ring::default_provider().install_default();
    let client = watch_client(inferred)?;

    info!(
        "Router node discovery enabled | selector: '{}' | mesh port annotation: '{}'",
        config.label_selector(),
        config.router_mesh_port_annotation
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "router discovery runs for the lifetime of the server; shutdown aborts the handle"
    )]
    let handle = task::spawn(async move {
        let pods: Api<Pod> = if let Some(namespace) = &config.namespace {
            Api::namespaced(client, namespace)
        } else {
            Api::all(client)
        };

        let watcher_config = build_watcher_config("router", &config.label_selector());
        let mut stream = watcher(pods, watcher_config).default_backoff().boxed();

        let mut routers = RouterPods::default();
        while let Some(item) = stream.next().await {
            match item {
                Ok(event) => {
                    if let Some(members) = &members {
                        routers.apply_router_event(&event, &config, members, default_mesh_port);
                    }
                    if let Some(state) = &hosts {
                        if let Some(count) = routers.heard(&event, &config) {
                            state(count);
                        }
                    }
                }
                Err(e) => error!("Router watcher error (auto-retrying with backoff): {e}"),
            }
        }

        error!("K8s router watcher stream ended; router discovery no longer receives updates");
    });

    Ok(handle)
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/discovery/kubernetes/tests.rs"]
mod tests;
