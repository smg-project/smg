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

#[derive(Clone)]
struct WaitingPod {
    pod: Pod,
    /// The latest socket seen for this waiting pod's UID, kept across IP-less updates.
    socket: Option<SocketAddr>,
    /// Claim mark when this waiting UID was first seen, bounding deferred adoption.
    queued_at: u64,
}

struct WatchedPod {
    uid: String,
    namespace: Option<String>,
    listed: bool,
    /// Seen with a deletion timestamp, and already reported deleted once.
    terminating: bool,
    /// The latest socket seen since its UID was first seen.
    socket: Option<SocketAddr>,
    /// Claim mark from a waiting pod promoted before it had a socket, adopted at its first one.
    takes_name_since: Option<u64>,
    /// The latest sight of each pod of this name waiting in another namespace, in the
    /// order they came.
    namesakes: Vec<WaitingPod>,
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
            takes_name_since: None,
            namesakes: Vec::new(),
            unlisted_namesakes: Vec::new(),
        }
    }

    /// Tells the mesh the pod took its name at `socket` if promoted before it had one.
    fn take_name_at_first(
        &mut self,
        socket: Option<SocketAddr>,
        name: &str,
        members: &MemberTable,
    ) {
        if let (Some(at), Some(since)) = (socket, self.takes_name_since) {
            self.takes_name_since = None;
            members.pod_took_name_since(name, at.to_string(), since);
        }
    }

    /// Ends the waiting pods `ended` picks out, at their sockets and at `carried`, one the
    /// event that ends them carries. A waiting pod holds no name, so its end reaches the
    /// mesh when the watch sees it, at its sockets alone, but for one the holder's pod has
    /// since taken.
    fn end_namesakes(
        &mut self,
        ended: impl Fn(&WaitingPod) -> bool,
        carried: Option<SocketAddr>,
        name: &str,
        members: &MemberTable,
    ) {
        let (gone, waiting): (Vec<WaitingPod>, Vec<WaitingPod>) =
            std::mem::take(&mut self.namesakes)
                .into_iter()
                .partition(ended);
        self.namesakes = waiting;
        let mut sockets: Vec<SocketAddr> = gone.iter().filter_map(|seen| seen.socket).collect();
        sockets.extend(carried.filter(|socket| !sockets.contains(socket)));
        self.end_namesake_at(sockets, false, name, members);
    }

    /// Moves the holder's pod to `socket`. A waiting pod seen there has left it, so it ends
    /// there first, as later ends of waiting pods spare the holder's socket.
    fn take_socket(&mut self, socket: Option<SocketAddr>, name: &str, members: &MemberTable) {
        let vacated =
            socket.filter(|&at| Some(at) != self.socket && waiting_at(at, &self.namesakes));
        if let Some(at) = vacated {
            log_pod_change(name, members.namesake_ended(name, vec![at.to_string()]));
        }
        self.socket = socket.or(self.socket);
    }

    /// Ends a waiting pod, `terminating` or gone, at `sockets`, but for the one the
    /// holder's pod has since taken.
    fn end_namesake_at(
        &self,
        sockets: impl IntoIterator<Item = SocketAddr>,
        terminating: bool,
        name: &str,
        members: &MemberTable,
    ) {
        let sockets: Vec<String> = sockets
            .into_iter()
            .filter(|socket| Some(*socket) != self.socket)
            .map(|socket| socket.to_string())
            .collect();
        if sockets.is_empty() {
            return;
        }
        let written = if terminating {
            members.namesake_terminating(name, sockets)
        } else {
            members.namesake_ended(name, sockets)
        };
        log_pod_change(name, written);
    }
}

#[derive(Default)]
struct RouterPods {
    by_name: HashMap<String, WatchedPod>,
    /// Pods waiting for a name no pod holds, in the order they came, until a relist under
    /// way lists them or completes without them.
    unlisted_waiting: HashMap<String, Vec<WaitingPod>>,
    /// The namespace and UID of the pod of each name last seen at this gateway's own
    /// socket, which holds no name: a delete of an earlier pod there ends nothing.
    pods_at_this_gateway: HashMap<String, (Option<String>, String)>,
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
                        .map(|seen| seen.pod.metadata.namespace.clone())
                        .collect();
                }
                return;
            }
            Event::InitDone => {
                for (name, pod) in &mut self.by_name {
                    let unlisted = std::mem::take(&mut pod.unlisted_namesakes);
                    pod.end_namesakes(
                        |seen| unlisted.contains(&seen.pod.metadata.namespace),
                        None,
                        name,
                        members,
                    );
                }
                for (name, waiting) in std::mem::take(&mut self.unlisted_waiting) {
                    let sockets: Vec<String> = waiting
                        .iter()
                        .filter_map(|seen| seen.socket)
                        .map(|socket| socket.to_string())
                        .collect();
                    if !sockets.is_empty() {
                        log_pod_change(&name, members.namesake_ended(&name, sockets));
                    }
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
        let namespace = &pod.metadata.namespace;
        let deleted = matches!(event, Event::Delete(_));
        let replaced_here = self.replaced_at_this_gateway(name, namespace.as_deref(), uid);
        let at_this_gateway =
            self.at_this_gateway(name, namespace.as_deref(), uid, socket, members);
        if at_this_gateway && !deleted {
            let seen = (namespace.clone(), uid.clone());
            self.pods_at_this_gateway.insert(name.to_owned(), seen);
        }
        // A sight of a pod while unlisted pods wait for its name ends its earlier sight's
        // socket if it moved or replaced that UID, and ends there a waiting pod seen at its
        // socket. It takes the name if it can, and the others wait behind it.
        if let Some(waiting) = self.unlisted_waiting.remove(name) {
            let (own, others): (Vec<WaitingPod>, Vec<WaitingPod>) = waiting
                .into_iter()
                .partition(|seen| seen.pod.metadata.namespace == *namespace);
            let same_waiting = own
                .last()
                .filter(|seen| seen.pod.metadata.uid.as_ref() == Some(uid));
            // A late delete of a waiting pod already replaced ends nothing.
            if deleted && !own.is_empty() && same_waiting.is_none() {
                let mut kept = own;
                kept.extend(others);
                self.unlisted_waiting.insert(name.to_owned(), kept);
                return;
            }
            let ending = pod.metadata.deletion_timestamp.is_some();
            let taken = socket.filter(|&at| waiting_at(at, &others));
            let mut ended: Vec<String> = own
                .iter()
                .filter_map(|seen| {
                    let at = seen.socket?;
                    let same = !deleted
                        && seen.pod.metadata.uid.as_ref() == Some(uid)
                        && (socket == Some(at) || (socket.is_none() && ending));
                    (!same && taken != Some(at)).then(|| at.to_string())
                })
                .collect();
            if let Some(at) = socket.filter(|&at| deleted && !own.is_empty() && taken != Some(at)) {
                let at = at.to_string();
                if !ended.contains(&at) {
                    ended.push(at);
                }
            }
            ended.extend(taken.map(|at| at.to_string()));
            if !ended.is_empty() {
                log_pod_change(name, members.namesake_ended(name, ended));
            }
            if deleted && !own.is_empty() {
                if !others.is_empty() {
                    self.unlisted_waiting.insert(name.to_owned(), others);
                }
                return;
            }
            // Adopt verified provisional claims before recording a takeover or termination.
            let adopt = same_waiting
                .filter(|seen| {
                    !deleted
                        && !at_this_gateway
                        && (seen.socket.is_none()
                            || seen.socket == socket
                            || (socket.is_none() && ending))
                })
                .map(|seen| (socket.or(seen.socket), seen.queued_at));
            let adopt_at = adopt.and_then(|(at, _)| at);
            // A pod that terminated while it waited ended then, so it takes the name as such,
            // unless it is now listed at this gateway's own socket.
            let ended_waiting = same_waiting.filter(|seen| {
                !deleted && !at_this_gateway && seen.pod.metadata.deletion_timestamp.is_some()
            });
            if let Some(seen) = ended_waiting {
                self.promote(name, seen.clone(), config, members, default_mesh_port);
            }
            if let Some((Some(at), since)) = adopt {
                members.pod_took_name_since(name, at.to_string(), since);
            }
            if !deleted
                && !at_this_gateway
                && ending
                && socket.is_none()
                && ended_waiting.is_none()
                && adopt_at.is_some()
            {
                let mut tracked = WatchedPod::new(uid.clone(), namespace.clone());
                tracked.terminating = true;
                tracked.socket = adopt_at;
                self.by_name.insert(name.to_owned(), tracked);
                let at = adopt_at.map(|at| at.to_string());
                log_pod_change(name, members.pod_terminating(name, at));
            } else {
                self.apply_router_event(event, config, members, default_mesh_port);
                if let Some((None, since)) = adopt {
                    self.took_name(name, Some(uid.as_str()), None, since, members);
                }
            }
            match self.by_name.get_mut(name) {
                Some(holder) => {
                    holder.unlisted_namesakes = others
                        .iter()
                        .map(|seen| seen.pod.metadata.namespace.clone())
                        .collect();
                    holder.namesakes = others;
                }
                None if !others.is_empty() => {
                    self.unlisted_waiting.insert(name.to_owned(), others);
                }
                None => {}
            }
            return;
        }
        if let Some(holder) = self
            .by_name
            .get_mut(name)
            .filter(|held| held.namespace != *namespace)
        {
            let waits = |seen: &WaitingPod| seen.pod.metadata.namespace == *namespace;
            let replaced = match holder.namesakes.iter().rfind(|seen| waits(seen)) {
                Some(seen) => seen.pod.metadata.uid.as_ref() != Some(uid),
                None => replaced_here,
            };
            // A late delete of a pod already replaced ends nothing.
            if replaced && deleted {
                return;
            }
            if replaced || deleted {
                let carried = socket.filter(|_| deleted);
                holder.end_namesakes(waits, carried, name, members);
            }
            if deleted {
                return;
            }
            if matches!(event, Event::InitApply(_)) {
                holder
                    .unlisted_namesakes
                    .retain(|unlisted| unlisted != namespace);
            }
            let seen_elsewhere = holder
                .namesakes
                .iter()
                .any(|seen| seen.pod.metadata.uid.as_ref() == Some(uid) && seen.socket.is_some());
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
            // The pod ends at a socket it leaves for another and where it starts to
            // terminate, retaining its full last known socket across IP-less updates.
            let seen = holder.namesakes.iter().position(waits);
            let (seen_at, was_ending, queued_at) = seen.map_or_else(
                || (None, false, MemberTable::claim_mark()),
                |at| {
                    let seen = &holder.namesakes[at];
                    (
                        seen.socket,
                        seen.pod.metadata.deletion_timestamp.is_some(),
                        seen.queued_at,
                    )
                },
            );
            let ending = pod.metadata.deletion_timestamp.is_some();
            let effective = socket.or(seen_at);
            let left = seen_at.filter(|&at| socket.is_some_and(|next| next != at));
            let ends_here = effective.filter(|&at| ending && (!was_ending || seen_at != Some(at)));
            holder.end_namesake_at(left, false, name, members);
            holder.end_namesake_at(ends_here, true, name, members);
            let waiting = WaitingPod {
                pod: pod.clone(),
                socket: effective,
                queued_at,
            };
            match seen {
                Some(at) => holder.namesakes[at] = waiting,
                None => holder.namesakes.push(waiting),
            }
            return;
        }
        let held = self.by_name.get(name);
        let replaced = held.is_some_and(|old| old.uid != *uid);
        // A pod first seen at this gateway's own socket, such as this gateway's own, takes
        // no name and waits for none. It hands on a name it took before it had a socket,
        // as does a pod it replaced. A pod seen first at another socket is followed there.
        if at_this_gateway && !held.is_some_and(|held| !replaced && held.socket.is_some()) {
            if held.is_some() && !(replaced && deleted) {
                members.pod_replaced(name);
                self.hand_on(name, config, members, default_mesh_port);
            }
            return;
        }
        // A pod's end is reported when it starts to terminate, at each new
        // socket seen while it terminates, and when a delete or a complete list
        // confirms it gone. Each report voids the probes sent before it, so the
        // mesh ends a terminating pod at a socket once, however often it is seen there.
        if deleted {
            if !replaced && !(held.is_none() && replaced_here) {
                // A socket first seen at the delete is reported too, so the end reaches it.
                let unseen = socket.filter(|&at| held.is_none_or(|held| held.socket != Some(at)));
                if let Some(socket) = unseen {
                    if let Some(held) = self.by_name.get_mut(name) {
                        held.take_name_at_first(Some(socket), name, members);
                    }
                    log_pod_change(
                        name,
                        members.pod_terminating(name, Some(socket.to_string())),
                    );
                }
                self.withdraw(name, config, members, default_mesh_port);
            }
            return;
        }
        // A terminating pod under a new UID is tracked in place of the old
        // one, so its first sight voids the old pod's probes and its removal
        // is still seen.
        if pod.metadata.deletion_timestamp.is_some() {
            if replaced {
                members.pod_replaced(name);
            }
            let ending = self
                .by_name
                .entry(name.to_owned())
                .or_insert_with(|| WatchedPod::new(uid.clone(), namespace.clone()));
            if replaced {
                ending.uid.clone_from(uid);
                ending.terminating = false;
                ending.socket = None;
                ending.takes_name_since = None;
            }
            // A socket first seen while it terminates is reported too, so its end reaches it.
            let moved = socket.is_some() && socket != ending.socket;
            ending.take_socket(socket, name, members);
            ending.take_name_at_first(socket, name, members);
            ending.listed = true;
            if !std::mem::replace(&mut ending.terminating, true) || moved {
                let socket = socket.map(|socket| socket.to_string());
                log_pod_change(name, members.pod_terminating(name, socket));
            }
            return;
        }
        if replaced {
            members.pod_replaced(name);
        }
        let held = self
            .by_name
            .entry(name.to_owned())
            .or_insert_with(|| WatchedPod::new(uid.clone(), namespace.clone()));
        if replaced {
            held.socket = None;
            held.takes_name_since = None;
        }
        held.take_socket(socket, name, members);
        held.take_name_at_first(socket, name, members);
        held.uid.clone_from(uid);
        held.listed = true;
        held.terminating = false;
        let written = match socket.filter(|_| is_serving(pod)) {
            Some(address) => members.pod_ready(name, address.to_string()),
            None => members.pod_not_ready_at(name, socket.map(|socket| socket.to_string())),
        };
        log_pod_change(name, written);
    }

    /// Whether the pod is at this gateway's own socket or, with no socket, its UID was
    /// last seen there: this gateway's own pod keeps no name while its IP is unknown.
    fn at_this_gateway(
        &self,
        name: &str,
        namespace: Option<&str>,
        uid: &str,
        socket: Option<SocketAddr>,
        members: &MemberTable,
    ) -> bool {
        match socket {
            Some(socket) => members.is_own_address(&socket.to_string()),
            None => self
                .pods_at_this_gateway
                .get(name)
                .is_some_and(|(seen_in, seen)| seen_in.as_deref() == namespace && seen == uid),
        }
    }

    /// Whether another UID of the pod `name` in `namespace` was seen at this gateway's
    /// socket since: a late delete of this one ends nothing.
    fn replaced_at_this_gateway(&self, name: &str, namespace: Option<&str>, uid: &str) -> bool {
        self.pods_at_this_gateway
            .get(name)
            .is_some_and(|(seen_in, seen)| seen_in.as_deref() == namespace && seen != uid)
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

    /// Hands `name` to the waiting pod `waiting`, with what it answered as at its socket
    /// while it waited. One that terminated while it waited ended at its socket then, so the
    /// mesh is told where it is, not that it ends again.
    fn promote(
        &mut self,
        name: &str,
        waiting: WaitingPod,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        let pod = waiting.pod;
        let socket = waiting.socket;
        let queued_at = waiting.queued_at;
        let at_this_gateway =
            socket.is_some_and(|socket| members.is_own_address(&socket.to_string()));
        let pod_uid = pod.metadata.uid.clone();
        match &pod.metadata.uid {
            Some(uid) if pod.metadata.deletion_timestamp.is_some() && !at_this_gateway => {
                let mut ended = WatchedPod::new(uid.clone(), pod.metadata.namespace.clone());
                ended.terminating = true;
                ended.socket = socket;
                self.by_name.insert(name.to_owned(), ended);
                let socket = socket.map(|socket| socket.to_string());
                log_pod_change(name, members.pod_seen_terminating(name, socket));
            }
            Some(uid)
                if pod_socket(&pod, name, config, default_mesh_port).is_none()
                    && socket.is_some()
                    && !at_this_gateway =>
            {
                let mut held = WatchedPod::new(uid.clone(), pod.metadata.namespace.clone());
                held.socket = socket;
                self.by_name.insert(name.to_owned(), held);
                let socket = socket.map(|socket| socket.to_string());
                log_pod_change(name, members.pod_not_ready_at(name, socket));
            }
            _ => self.apply_router_event(&Event::Apply(pod), config, members, default_mesh_port),
        }
        self.took_name(name, pod_uid.as_deref(), socket, queued_at, members);
    }

    /// Tells the mesh that the waiting pod `uid` took `name` at `socket`, or remembers its
    /// queue mark for its first socket if it has none yet.
    fn took_name(
        &mut self,
        name: &str,
        uid: Option<&str>,
        socket: Option<SocketAddr>,
        since: u64,
        members: &MemberTable,
    ) {
        let Some(held) = self
            .by_name
            .get_mut(name)
            .filter(|held| uid == Some(held.uid.as_str()))
        else {
            return;
        };
        match socket {
            Some(socket) => members.pod_took_name_since(name, socket.to_string(), since),
            None => held.takes_name_since = Some(since),
        }
    }

    /// Stops following the pod that holds `name`. Its namesakes are seen again in order
    /// until one takes the name as a new pod of that name. The others wait behind it as
    /// they were seen, so nothing they reported is reported again. A relist under way
    /// hands the name to no pod it has not listed: those wait for it.
    fn hand_on(
        &mut self,
        name: &str,
        config: &MeshDiscoveryConfig,
        members: &MemberTable,
        default_mesh_port: u16,
    ) {
        let Some(held) = self.by_name.remove(name) else {
            return;
        };
        let (mut namesakes, unlisted) = (held.namesakes, held.unlisted_namesakes);
        while !self.by_name.contains_key(name) {
            let listed = |seen: &WaitingPod| !unlisted.contains(&seen.pod.metadata.namespace);
            let Some(next) = namesakes.iter().position(listed) else {
                break;
            };
            let waiting = namesakes.remove(next);
            // The pod taking the name takes its socket from a pod that waits behind it.
            let taken = waiting.socket.filter(|&at| waiting_at(at, &namesakes));
            if let Some(at) = taken {
                log_pod_change(name, members.namesake_ended(name, vec![at.to_string()]));
            }
            self.promote(name, waiting, config, members, default_mesh_port);
        }
        match self.by_name.get_mut(name) {
            Some(holder) => {
                holder.namesakes = namesakes;
                holder.unlisted_namesakes = unlisted;
            }
            None if !namesakes.is_empty() => {
                self.unlisted_waiting.insert(name.to_owned(), namesakes);
            }
            None => {}
        }
    }
}

/// Whether a pod in `waiting` was seen last at `socket`. A pod seen there since has taken
/// it, so the waiting pod ends there before that pod's write.
fn waiting_at(socket: SocketAddr, waiting: &[WaitingPod]) -> bool {
    waiting.iter().any(|seen| seen.socket == Some(socket))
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
