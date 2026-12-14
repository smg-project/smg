use std::{
    collections::{BTreeMap, HashMap},
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::Result;
use parking_lot::RwLock;
use tokio::sync::watch;
use tracing as log;

pub mod gossip {
    #![allow(unused_qualifications, clippy::absolute_paths)]
    #![allow(clippy::trivially_copy_pass_by_ref, clippy::allow_attributes)]
    tonic::include_proto!("mesh.gossip");
}
use gossip::{gossip_message, NodeState, NodeStatus, NodeUpdate, Ping, StateSync};

use crate::{
    dialer::Dialer,
    gossip_controller::GossipController,
    gossip_service::{GossipService, PreparedGossipServer},
    kv::MeshKV,
    mtls::{MTLSConfig, MTLSManager},
    partition::PartitionDetector,
};

pub type ClusterState = Arc<RwLock<BTreeMap<String, NodeState>>>;

pub struct MeshServerConfig {
    pub self_name: String,
    pub bind_addr: SocketAddr,
    pub advertise_addr: SocketAddr,
    /// With no live peer, try the join peers (`--mesh-peer-urls`) in turn,
    /// each under its own backoff, alternating with probes of possible restarts.
    pub init_peers: Vec<SocketAddr>,
    pub mtls_config: Option<MTLSConfig>,
}

/// MeshServerHandler
/// It is the handler for the mesh server, which is responsible for the node management.
/// Includes some basic node management logic, like shutdown,
/// node discovery(TODO), node status update(TODO), etc.
pub struct MeshServerHandler {
    pub state: ClusterState,
    pub self_name: String,
    signal_tx: watch::Sender<bool>,
    partition_detector: Option<Arc<PartitionDetector>>,
    /// Shared with the MeshServer so adapters can subscribe to stream
    /// namespaces (broadcast/targeted) and publish values that reach
    /// peers via the gossip loop.
    mesh_kv: Arc<MeshKV>,
    /// The node's dials, shared with the gossip loop: the `Leaving` broadcast
    /// goes through the channels the probes keep, with the node's TLS
    /// identity when the mesh has one.
    dialer: Arc<Dialer>,
    peers_sought: Arc<AtomicBool>,
}

impl MeshServerHandler {
    /// Whether the gossip loop has sought its peers: the first dial of every
    /// join peer has ended, answered or failed, or the table holds another
    /// live member. True from the start with no join peer.
    pub fn peers_sought(&self) -> bool {
        self.peers_sought.load(Ordering::Acquire)
    }

    /// Get partition detector
    pub fn partition_detector(&self) -> Option<&Arc<PartitionDetector>> {
        self.partition_detector.as_ref()
    }

    /// Check if we should serve (have quorum)
    pub fn should_serve(&self) -> bool {
        self.partition_detector
            .as_ref()
            .map(|pd| pd.should_serve())
            .unwrap_or(true) // If no partition detector, consider should serve
    }

    /// Shutdown immediately without graceful shutdown
    pub fn shutdown(&self) {
        self.signal_tx.send(true).ok();
    }

    /// Graceful shutdown: broadcast LEAVING status to all alive nodes,
    /// wait for propagation, then shutdown
    pub async fn graceful_shutdown(&self) -> Result<()> {
        log::info!("Graceful shutdown for node {}", self.self_name);

        let maybe_leaving = {
            let mut state = self.state.write();
            // Broadcast targets: the live members other than this node.
            let alive_nodes = state
                .values()
                .filter(|node| {
                    node.status == NodeStatus::Alive as i32 && node.name != self.self_name
                })
                .cloned()
                .collect::<Vec<NodeState>>();
            // Written into this node's own table first: a probe it still
            // answers before its loop stops says Leaving too, instead of
            // turning a member's view of it back to Alive.
            write_member(&mut state, &self.self_name, Write::Leave)
                .map(|(_, leaving)| (leaving, alive_nodes))
        };
        let (leaving_node, alive_nodes) = match maybe_leaving {
            Some(values) => values,
            None => {
                self.signal_tx.send(true).ok();
                return Ok(());
            }
        };

        log::info!(
            "Broadcasting LEAVING status to {} alive nodes",
            alive_nodes.len()
        );

        // Broadcast LEAVING status to all alive nodes
        let (success_count, total_count) = broadcast_node_states(
            vec![leaving_node],
            alive_nodes,
            Some(Duration::from_secs(3)),
            Arc::clone(&self.dialer),
        )
        .await;

        log::info!(
            "Broadcast LEAVING status: {}/{} successful",
            success_count,
            total_count
        );

        // Wait a bit more for state propagation
        let propagation_delay = Duration::from_secs(1);
        log::info!(
            "Waiting {} seconds for LEAVING status propagation",
            propagation_delay.as_secs()
        );
        tokio::time::sleep(propagation_delay).await;

        log::info!("Signaling shutdown");
        self.signal_tx.send(true).ok();
        Ok(())
    }

    /// Shared MeshKV handle — adapters subscribe to stream namespaces
    /// and publish values through this. The handle is Arc-cloned, so
    /// subscribers created here see the same events as the gossip loop.
    pub fn mesh_kv(&self) -> &Arc<MeshKV> {
        &self.mesh_kv
    }
}

pub struct MeshServerBuilder {
    state: ClusterState,
    self_name: String,
    bind_addr: SocketAddr,
    advertise_addr: SocketAddr,
    init_peers: Vec<SocketAddr>,
    mtls_manager: Option<Arc<MTLSManager>>,
}

impl MeshServerBuilder {
    pub fn new(
        self_name: String,
        bind_addr: SocketAddr,
        advertise_addr: SocketAddr,
        init_peers: Vec<SocketAddr>,
    ) -> Self {
        let state = Arc::new(RwLock::new(BTreeMap::from([(
            self_name.clone(),
            NodeState {
                name: self_name.clone(),
                address: advertise_addr.to_string(),
                status: NodeStatus::Alive as i32,
                version: 1,
                metadata: HashMap::new(),
            },
        )])));
        Self {
            state,
            self_name,
            bind_addr,
            advertise_addr,
            init_peers,
            mtls_manager: None,
        }
    }

    pub fn with_mtls(mut self, mtls_config: MTLSConfig) -> Self {
        self.mtls_manager = Some(Arc::new(MTLSManager::new(mtls_config)));
        self
    }

    pub fn build(&self) -> (MeshServer, MeshServerHandler) {
        let (signal_tx, signal_rx) = watch::channel(false);
        let partition_detector = Arc::new(PartitionDetector::default());
        let mesh_kv = Arc::new(MeshKV::new(self.self_name.clone()));
        // One dialer for the server, its gossip loop and the handler: every
        // dial to a peer, from any of them, goes through the same channel.
        let dialer = Dialer::new(self.mtls_manager.clone());
        let peers_sought = Arc::new(AtomicBool::new(self.init_peers.is_empty()));
        (
            MeshServer {
                state: self.state.clone(),
                self_name: self.self_name.clone(),
                bind_addr: self.bind_addr,
                advertise_addr: self.advertise_addr,
                init_peers: self.init_peers.clone(),
                signal_rx,
                partition_detector: Some(partition_detector.clone()),
                dialer: Arc::clone(&dialer),
                mesh_kv: mesh_kv.clone(),
                peers_sought: Arc::clone(&peers_sought),
            },
            MeshServerHandler {
                state: self.state.clone(),
                self_name: self.self_name.clone(),
                signal_tx,
                partition_detector: Some(partition_detector),
                mesh_kv,
                dialer,
                peers_sought,
            },
        )
    }
}

impl From<&MeshServerConfig> for MeshServerBuilder {
    fn from(value: &MeshServerConfig) -> Self {
        let mut builder = MeshServerBuilder::new(
            value.self_name.clone(),
            value.bind_addr,
            value.advertise_addr,
            value.init_peers.clone(),
        );
        if let Some(mtls_config) = &value.mtls_config {
            builder = builder.with_mtls(mtls_config.clone());
        }
        builder
    }
}

pub struct MeshServer {
    state: ClusterState,
    self_name: String,
    bind_addr: SocketAddr,
    advertise_addr: SocketAddr,
    init_peers: Vec<SocketAddr>,
    signal_rx: watch::Receiver<bool>,
    partition_detector: Option<Arc<PartitionDetector>>,
    /// The node's dials, shared by the gossip controller, the service and
    /// the handler.
    dialer: Arc<Dialer>,
    /// Node-wide MeshKV handle shared by the gossip controller and service.
    mesh_kv: Arc<MeshKV>,
    peers_sought: Arc<AtomicBool>,
}

impl MeshServer {
    fn build_gossip_service(&self) -> GossipService {
        GossipService::new(
            self.state.clone(),
            self.bind_addr,
            self.advertise_addr,
            &self.self_name,
        )
        .with_mesh_kv(self.mesh_kv.clone())
    }

    fn build_controller(&self) -> GossipController {
        GossipController::new(
            self.state.clone(),
            self.advertise_addr,
            &self.self_name,
            self.init_peers.clone(),
            Arc::clone(&self.dialer),
            Arc::clone(&self.peers_sought),
        )
        .with_mesh_kv(self.mesh_kv.clone())
    }

    pub async fn start(self) -> Result<()> {
        self.prepare(None).await?.serve().await
    }

    pub async fn start_with_listener(self, listener: tokio::net::TcpListener) -> Result<()> {
        self.prepare_with_listener(listener).await?.serve().await
    }

    /// Everything this server does before it serves from `listener`, which
    /// the caller bound on the configured bind address: the listener against
    /// that address, the gossip service and its controller, the tonic server
    /// with the TLS configuration from the node's material. Every failure the
    /// mesh server can raise before it serves surfaces here, so a caller can
    /// refuse its own start on it instead of learning of it from the task
    /// the server runs in, after it serves. [`PreparedMeshServer::serve`]
    /// runs the result.
    pub async fn prepare_with_listener(
        self,
        listener: tokio::net::TcpListener,
    ) -> Result<PreparedMeshServer> {
        let bound_addr = listener
            .local_addr()
            .map_err(|e| anyhow::anyhow!("Failed to read listener local addr: {e}"))?;
        if bound_addr != self.bind_addr {
            return Err(anyhow::anyhow!(
                "Listener/bind_addr mismatch: listener={}, bind_addr={}",
                bound_addr,
                self.bind_addr
            ));
        }
        self.prepare(Some(listener)).await
    }

    async fn prepare(
        self,
        listener: Option<tokio::net::TcpListener>,
    ) -> Result<PreparedMeshServer> {
        #[expect(
            clippy::expect_used,
            reason = "partition_detector is always set to Some by MeshServerBuilder::build() before start() is called"
        )]
        let partition_detector = self
            .partition_detector
            .clone()
            .expect("partition detector missing");

        // Build controller first so we can share its current_stream_batch
        // with server-side sync_stream handlers.
        let controller = self.build_controller();

        let mut service = self.build_gossip_service();

        service = service.with_partition_detector(partition_detector);

        // Share the controller's current_stream_batch so server-side
        // sync_stream handlers see the same drained stream entries as
        // client-side.
        service = service.with_current_stream_batch(controller.current_stream_batch());

        // The node's dials, and with them its TLS identity for the listener.
        service = service.with_dialer(Arc::clone(&self.dialer));

        let server = service.prepare(listener).await?;
        Ok(PreparedMeshServer {
            self_name: self.self_name,
            bind_addr: self.bind_addr,
            advertise_addr: self.advertise_addr,
            signal_rx: self.signal_rx,
            controller,
            server,
        })
    }
}

/// A mesh server with everything that can fail before it serves already
/// done ([`MeshServer::prepare_with_listener`]); [`serve`](Self::serve) runs
/// it for the life of the process.
pub struct PreparedMeshServer {
    self_name: String,
    bind_addr: SocketAddr,
    advertise_addr: SocketAddr,
    signal_rx: watch::Receiver<bool>,
    controller: GossipController,
    server: PreparedGossipServer,
}

impl PreparedMeshServer {
    /// Serves the gossip service and runs the gossip loop until the handler
    /// signals shutdown or either of them fails.
    pub async fn serve(self) -> Result<()> {
        log::info!(
            "Mesh server listening on {} and advertising {}",
            self.bind_addr,
            self.advertise_addr
        );
        let mut service_shutdown = self.signal_rx.clone();

        #[expect(
            clippy::disallowed_methods,
            reason = "handle is awaited immediately below via tokio::select!, bounded by shutdown signal"
        )]
        let server_handle = tokio::spawn(self.server.serve(async move {
            _ = service_shutdown.changed().await;
        }));
        tokio::time::sleep(Duration::from_secs(1)).await;
        #[expect(
            clippy::disallowed_methods,
            reason = "handle is awaited immediately below via tokio::select!, bounded by shutdown signal"
        )]
        let app_handle = tokio::spawn(self.controller.event_loop(self.signal_rx.clone()));

        tokio::select! {
            res = server_handle => res??,
            res = app_handle => res??,
        }

        log::info!(
            "Mesh server {} at {} is shutting down",
            self.self_name,
            self.advertise_addr
        );
        Ok(())
    }
}

/// The status a table entry carries, for the log lines (an unknown value
/// reads as `Init`).
pub fn status_of(entry: &NodeState) -> NodeStatus {
    NodeStatus::try_from(entry.status).unwrap_or(NodeStatus::Init)
}

pub(crate) fn is_live(entry: &NodeState) -> bool {
    !matches!(status_of(entry), NodeStatus::Down | NodeStatus::Leaving)
}

/// An unconfirmed pod or verdict. The value names the member that answered, if any.
pub(crate) const DISCOVERED: &str = "discovered";

/// Whether no member's word stands behind `entry`.
pub fn is_discovered(entry: &NodeState) -> bool {
    entry.metadata.contains_key(DISCOVERED)
}

pub(crate) fn is_confirmed(entry: &NodeState) -> bool {
    is_live(entry) && !is_discovered(entry)
}

fn is_ready_pod(entry: &NodeState) -> bool {
    is_discovered(entry) && status_of(entry) == NodeStatus::Alive
}

// The pod and the member can advertise different sockets. Neither is proof of life.
const POD_PROBE: &str = "probe-pod:";
const PEER_PROBE: &str = "probe-peer:";
const PROBE_SOURCES: [&str; 2] = [POD_PROBE, PEER_PROBE];
// The watch's socket outlives a failed probe and stays local until the UID ends.
const POD_SEEN: &str = "pod-seen:";
const POD_AT_SOCKET: &str = "pod-seen:socket:";
const POD_MEMBER: &str = "pod-member:";
const MEMBER_POD: &str = "member-pod:";

fn bare_name(name: &str) -> Option<&str> {
    name.split_once('/').map(|(_, bare)| bare)
}

fn local_link<'a>(own: Option<&'a NodeState>, prefix: &str, name: &str) -> Option<&'a str> {
    let linked = own?.metadata.get(&format!("{prefix}{name}"))?;
    std::str::from_utf8(linked).ok()
}

fn next_report() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PodPhase {
    Ready,
    NotReady,
    Terminating,
    Displaced,
}

#[derive(Clone, Copy)]
struct PodObservation<'a> {
    address: Option<&'a str>,
    generation: u64,
    phase: PodPhase,
}

impl<'a> PodObservation<'a> {
    fn read(own: Option<&'a NodeState>, name: &str) -> Option<Self> {
        let seen = own?.metadata.get(&format!("{POD_SEEN}{name}"))?;
        let (&phase, rest) = seen.split_first()?;
        let (generation, address) = rest.split_first_chunk()?;
        let address = std::str::from_utf8(address).ok()?;
        Some(Self {
            address: (!address.is_empty()).then_some(address),
            generation: u64::from_le_bytes(*generation),
            phase: match phase {
                0 => PodPhase::Ready,
                1 => PodPhase::NotReady,
                2 => PodPhase::Terminating,
                3 => PodPhase::Displaced,
                _ => return None,
            },
        })
    }

    fn address(own: Option<&'a NodeState>, name: &str) -> Option<&'a str> {
        Self::read(own, name)?.active_address()
    }

    fn active_address(self) -> Option<&'a str> {
        self.address.filter(|_| self.phase != PodPhase::Displaced)
    }

    fn at_socket(own: Option<&'a NodeState>, address: &str) -> Option<&'a str> {
        local_link(own, POD_AT_SOCKET, address)
    }

    fn unbound_at(own: Option<&'a NodeState>, address: &str) -> Option<&'a str> {
        let pod = Self::at_socket(own, address)?;
        local_link(own, POD_MEMBER, pod).is_none().then_some(pod)
    }

    fn holds(self, own: Option<&'a NodeState>, name: &str, address: &str) -> bool {
        self.active_address() == Some(address)
            && Self::at_socket(own, address).is_none_or(|pod| pod == name)
    }

    fn restart_owner(own: Option<&'a NodeState>, name: &str, address: &str) -> Option<&'a str> {
        Self::unbound_at(own, address)
            .filter(|pod| bare_name(pod) == Some(name))
            .or_else(|| local_link(own, MEMBER_POD, name))
    }

    fn replace(own: &mut NodeState, name: &str, next: Option<(PodPhase, Option<&str>)>) {
        let key = format!("{POD_SEEN}{name}");
        if let Some(address) = PodObservation::address(Some(own), name) {
            let previous = format!("{POD_AT_SOCKET}{address}");
            if own
                .metadata
                .get(&previous)
                .is_some_and(|pod| pod.as_slice() == name.as_bytes())
            {
                own.metadata.remove(&previous);
            }
        }
        let Some((phase, address)) = next else {
            own.metadata.remove(&key);
            return;
        };
        if let Some(address) = address {
            let socket = format!("{POD_AT_SOCKET}{address}");
            match phase {
                PodPhase::Ready => {
                    own.metadata.insert(socket, name.as_bytes().to_vec());
                }
                PodPhase::NotReady | PodPhase::Terminating => {
                    own.metadata
                        .entry(socket)
                        .or_insert_with(|| name.as_bytes().to_vec());
                }
                PodPhase::Displaced => {}
            }
        }
        let value = [
            [phase as u8].as_slice(),
            next_report().to_le_bytes().as_slice(),
            address.unwrap_or_default().as_bytes(),
        ]
        .concat();
        own.metadata.insert(key, value);
    }

    // A relist and delayed gossip carry no evidence of a new occupant.
    fn rejects(self, own: Option<&'a NodeState>, write: &Write<'_>) -> bool {
        match write {
            Write::Peer(entry) if is_live(entry) => {
                self.address.is_some()
                    && (is_ready_pod(entry) || self.address == Some(entry.address.as_str()))
                    && !self.holds(own, &entry.name, &entry.address)
            }
            _ if self.phase != PodPhase::Displaced => false,
            Write::Ready { address, .. } => self.address == Some(address.as_str()),
            Write::NotReady(_, address) | Write::Terminating(_, address) => {
                address.is_none() || self.address == address.as_deref()
            }
            _ => false,
        }
    }
}

// A repeated report keeps the socket valid for an answer, but earns a new try on failure.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SocketReports {
    first: u64,
    latest: u64,
    check_while_live: bool,
}

impl SocketReports {
    fn record(own: &mut NodeState, key: String, address: &str, check_while_live: bool) {
        let latest = next_report();
        let (first, check_while_live) = own
            .metadata
            .get(&key)
            .and_then(|value| Self::read(value))
            .filter(|(_, old)| *old == address)
            .map_or((latest, check_while_live), |(reports, _)| {
                (reports.first, reports.check_while_live)
            });
        let value = [
            [u8::from(check_while_live)].as_slice(),
            first.to_le_bytes().as_slice(),
            latest.to_le_bytes().as_slice(),
            address.as_bytes(),
        ]
        .concat();
        own.metadata.insert(key, value);
    }

    fn read(value: &[u8]) -> Option<(Self, &str)> {
        let (&check, rest) = value.split_first()?;
        let (first, rest) = rest.split_first_chunk()?;
        let (latest, address) = rest.split_first_chunk()?;
        let reports = Self {
            first: u64::from_le_bytes(*first),
            latest: u64::from_le_bytes(*latest),
            check_while_live: check != 0,
        };
        Some((reports, std::str::from_utf8(address).ok()?))
    }

    /// Keeps the socket but starts a new generation, so replies to the probes
    /// already sent no longer match.
    fn restart(own: &mut NodeState, key: String) {
        let Some((reports, address)) = own.metadata.remove(&key).and_then(|value| {
            Self::read(&value).map(|(reports, address)| (reports, address.to_owned()))
        }) else {
            return;
        };
        Self::record(own, key, &address, reports.check_while_live);
    }

    fn checked(own: &mut NodeState, key: &str) {
        if let Some(check) = own
            .metadata
            .get_mut(key)
            .and_then(|value| value.first_mut())
        {
            *check = 0;
        }
    }

    fn forget_socket(own: &mut NodeState, name: &str, socket: &str) {
        for prefix in PROBE_SOURCES {
            let key = format!("{prefix}{name}");
            if own
                .metadata
                .get(&key)
                .and_then(|value| Self::read(value))
                .is_some_and(|(_, previous)| previous == socket)
            {
                own.metadata.remove(&key);
            }
        }
    }
}

fn note_probe_address(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    write: &Write<'_>,
    accepted: Option<&NodeState>,
    change: ProbeChanges,
) {
    let name = write.name(self_name);
    if name == self_name {
        return;
    }
    if let Some((PodPhase::Ready, Some(socket))) = &change.observation {
        let previous = PodObservation::unbound_at(table.get(self_name), socket)
            .filter(|&pod| pod != name)
            .map(str::to_owned);
        if let Some(pod) = previous {
            retire_previous_alias(table, self_name, &pod, None);
        }
    }
    let held = table.get(name);
    let unconfirmed = held.is_some_and(|held| !is_confirmed(held));
    let Some(own) = table
        .get_mut(self_name)
        .filter(|own| status_of(own) == NodeStatus::Alive)
    else {
        return;
    };
    if unconfirmed && accepted.is_some_and(is_confirmed) {
        own.metadata.remove(&format!("{PEER_PROBE}{name}"));
    }
    if let Some((phase, address)) = change.observation {
        PodObservation::replace(own, name, Some((phase, address.as_deref())));
    }
    if change.invalidate {
        SocketReports::restart(own, format!("{PEER_PROBE}{name}"));
        if let Some(key) = change.linked {
            SocketReports::restart(own, key);
        }
    }
    match write {
        Write::Ready { address, .. } if *address != own.address => {
            // A peer may supply a different advertised address before our first dial.
            SocketReports::record(own, format!("{POD_PROBE}{name}"), address, true);
        }
        Write::Peer(member)
            if unconfirmed
                && accepted.is_none()
                && status_of(member) == NodeStatus::Alive
                && member.address != own.address =>
        {
            SocketReports::record(own, format!("{PEER_PROBE}{name}"), &member.address, false);
        }
        Write::Answer { probe, .. } if accepted.is_some() && probe.target.name == name => {
            if let ProbeSource::Restart { key, .. } = &probe.source {
                SocketReports::checked(own, key);
            } else if PodObservation::address(Some(own), name)
                == Some(probe.target.address.as_str())
            {
                SocketReports::checked(own, &format!("{POD_PROBE}{name}"));
            }
        }
        Write::Ready { .. } | Write::Deleted(_) | Write::Replaced(_) => {
            own.metadata.remove(&format!("{POD_PROBE}{name}"));
            PodObservation::replace(own, name, None);
        }
        Write::NotReady(..) | Write::Terminating(..) => {
            own.metadata.remove(&format!("{POD_PROBE}{name}"));
        }
        Write::Leave | Write::Peer(_) | Write::Retire { .. } | Write::Answer { .. } => {}
    }
}

/// Only the last watched socket to answer as a member can withdraw it.
/// A member's own word can replace the discovery, so the watch keeps its link locally.
fn watched_member<'a>(
    table: &'a BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    name: &str,
) -> Option<&'a NodeState> {
    table.get(local_link(own, POD_MEMBER, name)?)
}

fn bound_member<'a>(
    table: &'a BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    pod: &NodeState,
) -> Option<&'a NodeState> {
    if let Some(member) = watched_member(table, own, &pod.name) {
        return Some(member);
    }
    let alias = pod
        .metadata
        .get(DISCOVERED)
        .filter(|name| !name.is_empty())?;
    let member = std::str::from_utf8(alias).ok()?;
    // An alias learned between UIDs has no claim on the next watched pod.
    if PodObservation::read(own, &pod.name).is_some()
        || local_link(own, MEMBER_POD, member).is_some_and(|owner| owner != pod.name)
    {
        return None;
    }
    table.get(member)
}

fn update_binding(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    write: &Write<'_>,
    accepted: Option<&NodeState>,
    invalidate_probes: bool,
) -> bool {
    let name = write.name(self_name);
    let own = table.get(self_name);
    let watched = |probe: &Probe<'_>| {
        PodObservation::read(own, name)
            .is_some_and(|pod| pod.holds(own, name, &probe.target.address))
    };
    let mut inferred = None;
    let next = match write {
        Write::Retire {
            probe,
            answered: Some(member),
        } if *member != self_name && watched(probe) => Some(*member),
        Write::Deleted(_) | Write::Replaced(_) => None,
        Write::Ready { .. } if invalidate_probes => None,
        Write::Answer { probe, .. } if accepted.is_some_and(is_live) && watched(probe) => None,
        Write::Answer { probe, .. }
            if accepted.is_some_and(is_live)
                && probe
                    .member_target()
                    .is_none_or(|target| target.name == name) =>
        {
            let Some(pod) = probe.pod(own, name) else {
                return false;
            };
            inferred = Some(pod.to_owned());
            Some(name)
        }
        _ => return false,
    };
    let name = inferred.as_deref().unwrap_or(name);
    let previous_member = local_link(own, POD_MEMBER, name);
    if previous_member == next {
        return next.is_some();
    }
    // An unrelated name at a departed member's socket joins separately.
    if let Some(member) = next {
        if previous_member.is_none()
            && bare_name(name) != Some(member)
            && !table.get(name).is_some_and(is_discovered)
        {
            return false;
        }
    }
    let old_key = previous_member.map(|member| format!("{MEMBER_POD}{member}"));
    let Some(own) = table
        .get_mut(self_name)
        .filter(|own| status_of(own) == NodeStatus::Alive)
    else {
        return false;
    };
    let pod_key = format!("{POD_MEMBER}{name}");
    if let Some(key) = old_key {
        own.metadata.remove(&pod_key);
        own.metadata.remove(&key);
    }
    let Some(member) = next else {
        return false;
    };
    own.metadata.insert(pod_key, member.as_bytes().to_vec());
    let previous = own
        .metadata
        .insert(format!("{MEMBER_POD}{member}"), name.as_bytes().to_vec());
    if let Some(pod) = previous
        .as_deref()
        .and_then(|pod| std::str::from_utf8(pod).ok())
    {
        retire_previous_alias(table, self_name, pod, Some(member));
    }
    true
}

// Retire the former pod's own socket. The new member may still advertise it.
fn retire_previous_alias(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    pod: &str,
    member: Option<&str>,
) {
    let Some(own) = table.get_mut(self_name) else {
        return;
    };
    own.metadata.remove(&format!("{POD_MEMBER}{pod}"));
    let Some(socket) = PodObservation::address(Some(own), pod).map(str::to_owned) else {
        return;
    };
    PodObservation::replace(own, pod, Some((PodPhase::Displaced, Some(&socket))));
    SocketReports::forget_socket(own, pod, &socket);
    let Some(old) = table.get_mut(pod) else {
        return;
    };
    let was = status_of(old);
    let reused = old.address == socket && is_live(old);
    let Some(alias) = old.metadata.get_mut(DISCOVERED) else {
        return;
    };
    if !reused && member.is_none_or(|member| alias.as_slice() != member.as_bytes()) {
        return;
    }
    alias.clear();
    old.version = old.version.saturating_add(1);
    if reused {
        old.status = NodeStatus::Down as i32;
        let how = format_args!("pod displaced; was {was:?}");
        log::info!("{}", member_transition_line(old, how));
    }
}

struct RestartHint<'a> {
    held: &'a NodeState,
    address: &'a str,
    key: &'a str,
    reports: SocketReports,
}

/// In dial order for each name. A relay can use either socket.
fn restart_hints<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
) -> impl Iterator<Item = RestartHint<'a>> {
    let own = table.get(self_name);
    PROBE_SOURCES.into_iter().flat_map(move |prefix| {
        own.into_iter()
            .flat_map(|own| &own.metadata)
            .filter_map(move |(key, value)| {
                let held = table.get(key.strip_prefix(prefix)?)?;
                let (reports, address) = SocketReports::read(value)?;
                let checking =
                    reports.check_while_live && is_confirmed(held) && held.address != address;
                if (!checking && is_live(held))
                    || bound_member(table, own, held).is_some_and(is_live)
                {
                    return None;
                }
                Some(RestartHint {
                    held,
                    address,
                    key,
                    reports,
                })
            })
    })
}

pub(crate) fn restart_targets<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
) -> impl Iterator<Item = (&'a NodeState, &'a str)> {
    restart_hints(table, self_name).map(|hint| (hint.held, hint.address))
}

fn current_restart<'a>(
    table: &'a BTreeMap<String, NodeState>,
    self_name: &str,
    target: &NodeState,
) -> Option<RestartHint<'a>> {
    restart_hints(table, self_name)
        .find(|hint| hint.held.name == target.name)
        .filter(|hint| hint.address == target.address)
}

fn advertised(entry: &NodeState) -> NodeState {
    let metadata = entry
        .metadata
        .iter()
        .filter(|(key, _)| {
            !PROBE_SOURCES
                .iter()
                .chain([&POD_SEEN, &POD_MEMBER, &MEMBER_POD])
                .any(|&prefix| key.starts_with(prefix))
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    NodeState {
        name: entry.name.clone(),
        address: entry.address.clone(),
        status: entry.status,
        version: entry.version,
        metadata,
    }
}

enum ProbeSource {
    Join,
    Member,
    Restart { key: String, reports: SocketReports },
}

/// Even a join must match the watch at dial time, once the responder's name is known.
pub(crate) struct Probe<'a> {
    target: &'a NodeState,
    source: ProbeSource,
    at_dial: BTreeMap<String, NodeState>,
}

impl<'a> Probe<'a> {
    pub(crate) fn start(
        target: &'a NodeState,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
    ) -> Self {
        let source = if is_live(target) && table.get(&target.name) == Some(target) {
            ProbeSource::Member
        } else {
            current_restart(table, self_name, target).map_or(ProbeSource::Member, |hint| {
                ProbeSource::Restart {
                    key: hint.key.to_owned(),
                    reports: hint.reports,
                }
            })
        };
        Self {
            target,
            source,
            at_dial: table.clone(),
        }
    }

    pub(crate) fn join(target: &'a NodeState, table: &BTreeMap<String, NodeState>) -> Self {
        Self {
            target,
            source: ProbeSource::Join,
            at_dial: table.clone(),
        }
    }

    pub(crate) fn member_target(&self) -> Option<&NodeState> {
        (!matches!(self.source, ProbeSource::Join)).then_some(self.target)
    }

    pub(crate) fn live_target(&self) -> Option<&NodeState> {
        (matches!(self.source, ProbeSource::Member) && is_live(self.target)).then_some(self.target)
    }

    fn unchanged(&self, member: &NodeState) -> bool {
        self.at_dial.get(&member.name) == Some(member)
    }

    fn unchanged_target(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        held: &NodeState,
    ) -> bool {
        self.unchanged(held)
            && bound_member(table, table.get(self_name), held)
                .is_none_or(|member| self.unchanged(member))
    }

    // A routine probe follows the member even if it advertises a namesake's socket.
    // A restart or join follows the dialled socket and can transfer the binding.
    fn pod<'b>(&self, own: Option<&'b NodeState>, name: &str) -> Option<&'b str> {
        let bound = local_link(own, MEMBER_POD, name);
        if self
            .live_target()
            .is_some_and(|target| target.name == name && is_confirmed(target))
            && bound
                .and_then(|pod| PodObservation::read(own, pod))
                .is_some_and(|pod| pod.phase == PodPhase::Ready)
        {
            return bound;
        }
        PodObservation::restart_owner(own, name, &self.target.address)
    }

    // A confirmed entry can survive a UID change with the same version and address.
    fn same_pod(&self, own: Option<&NodeState>, self_name: &str, name: &str) -> bool {
        let generation = |own| {
            let seen = |pod: &str| PodObservation::read(own, pod).map(|seen| seen.generation);
            let pod = self.pod(own, name).unwrap_or(name);
            let socket = PodObservation::at_socket(own, &self.target.address);
            (seen(pod), socket.and_then(seen))
        };
        generation(self.at_dial.get(self_name)) == generation(own)
    }

    fn accepts(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answer: &NodeUpdate,
    ) -> bool {
        let target = self.target;
        let own = table.get(self_name);
        if !self.same_pod(own, self_name, &answer.name)
            || self.member_target().is_some_and(|member| {
                member.name != answer.name && !self.same_pod(own, self_name, &member.name)
            })
        {
            return false;
        }
        if let Some(held) = table.get(&answer.name).filter(|held| !self.unchanged(held)) {
            // A member's own answer can clear a newer suspicion at the same socket.
            return self.live_target().is_some_and(is_confirmed)
                && self.unchanged(target)
                && target.name == answer.name
                && target.address == held.address
                && held.version == target.version.saturating_add(1)
                && answer.address == held.address
                && answer.status() == NodeStatus::Alive
                && !is_discovered(held)
                && status_of(held) == NodeStatus::Suspected;
        }
        match &self.source {
            ProbeSource::Join => true,
            ProbeSource::Member => is_live(target) && table.get(&target.name) == Some(target),
            ProbeSource::Restart { key, reports } => current_restart(table, self_name, target)
                .is_some_and(|hint| {
                    hint.key == key
                        && hint.reports.first == reports.first
                        && self.unchanged_target(table, self_name, hint.held)
                }),
        }
    }

    fn answer(
        &self,
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        answer: &NodeUpdate,
    ) -> Option<NodeState> {
        if answer.name == self_name
            || !matches!(answer.status(), NodeStatus::Alive | NodeStatus::Leaving)
            || !self.accepts(table, self_name, answer)
        {
            return None;
        }
        let held = table.get(&answer.name);
        let mut entry = member_word(held, answer);
        if let Some(held) = held {
            if status_of(held) == NodeStatus::Leaving && answer.status() != NodeStatus::Alive {
                return None;
            }
            let moved = is_confirmed(held) && held.address != answer.address;
            if answer.status() == NodeStatus::Alive && (!is_live(held) || moved) {
                entry.version = held.version.saturating_add(1);
            }
        }
        Some(entry)
    }

    /// A failure or another name consumes only the observation used for this dial.
    fn discard_restart(&self, table: &mut BTreeMap<String, NodeState>, self_name: &str) {
        let ProbeSource::Restart { key, reports } = &self.source else {
            return;
        };
        let target = self.target;
        let Some(held) = table.get(&target.name) else {
            return;
        };
        if !self.unchanged_target(table, self_name, held) {
            return;
        }
        let live = is_confirmed(held);
        let Some(own) = table.get_mut(self_name) else {
            return;
        };
        if own
            .metadata
            .get(key)
            .and_then(|value| SocketReports::read(value))
            .is_some_and(|(current, _)| current == *reports)
        {
            if live {
                SocketReports::checked(own, key);
            } else {
                own.metadata.remove(key);
            }
        }
    }

    pub(crate) fn relay_request(&self) -> gossip_message::Payload {
        gossip_message::Payload::PingReq(gossip::PingReq {
            node: Some(self.target.clone()),
        })
    }

    /// The relay needs a live entry or a current restart socket under this name.
    pub(crate) fn can_relay(
        table: &BTreeMap<String, NodeState>,
        self_name: &str,
        target: &NodeState,
    ) -> bool {
        table
            .get(&target.name)
            .is_some_and(|held| is_live(held) && held.address == target.address)
            || restart_targets(table, self_name)
                .any(|(held, address)| held.name == target.name && address == target.address)
    }

    pub(crate) fn state_sync(table: &BTreeMap<String, NodeState>, self_name: &str) -> StateSync {
        let nodes = table
            .values()
            .map(|member| {
                if member.name == self_name {
                    advertised(member)
                } else {
                    member.clone()
                }
            })
            .collect();
        StateSync { nodes }
    }
}

/// Replies and failures must still match the watched pod and dialled socket.
/// The answering member must also be current. Only an `Alive` reply after the
/// latest departure restores it, and a failure consumes only its own report.
///
/// Only this node writes under its name. A Ready pod cannot claim this
/// node's address.
pub(crate) enum Write<'a> {
    Leave,
    /// At equal versions a member's word beats a discovery and a leave
    /// beats a suspicion, since a failed probe can race a shutdown.
    Peer(NodeState),
    Answer {
        answer: &'a NodeUpdate,
        probe: &'a Probe<'a>,
    },
    /// A miss advances an unchanged live member or consumes a restart report.
    /// A different name answering retires the previous occupant.
    Retire {
        probe: &'a Probe<'a>,
        answered: Option<&'a str>,
    },
    /// A watch's pod `name`, ready at `address`.
    Ready {
        name: &'a str,
        address: String,
    },
    /// A watch may first learn a pod's socket while it is unavailable.
    NotReady(&'a str, Option<String>),
    /// Mark the pod Down and keep its binding so removal can invalidate intervening probes.
    Terminating(&'a str, Option<String>),
    /// Final removal marks the pod Down and clears its binding for the next UID.
    Deleted(&'a str),
    /// Retire the old UID's discovery and advance its version even if unbound.
    /// A confirmed member keeps its entry.
    Replaced(&'a str),
}

#[derive(Default)]
struct ProbeChanges {
    observation: Option<(PodPhase, Option<String>)>,
    invalidate: bool,
    linked: Option<String>,
}

#[derive(Default)]
struct PodChange<'a> {
    probes: ProbeChanges,
    bare_member: Option<&'a NodeState>,
}

impl Write<'_> {
    fn name<'a>(&'a self, self_name: &'a str) -> &'a str {
        match self {
            Self::Leave => self_name,
            Self::Peer(entry) => &entry.name,
            Self::Answer { answer, .. } => &answer.name,
            Self::Retire { probe, .. } => &probe.target.name,
            Self::Ready { name, .. }
            | Self::NotReady(name, _)
            | Self::Terminating(name, _)
            | Self::Deleted(name)
            | Self::Replaced(name) => name,
        }
    }

    /// A move or withdrawal invalidates earlier probes under both names once.
    /// Before an answer, match each bare entry or report against the watch's socket.
    fn pod_change<'a>(
        &mut self,
        table: &'a BTreeMap<String, NodeState>,
        own: Option<&NodeState>,
    ) -> Option<PodChange<'a>> {
        let phase = match self {
            Self::Ready { .. } => Some(PodPhase::Ready),
            Self::NotReady(..) => Some(PodPhase::NotReady),
            Self::Terminating(..) => Some(PodPhase::Terminating),
            _ => None,
        };
        let binding = |name: &str| watched_member(table, own, name);
        let (name, address, bound) = match self {
            Self::Ready { name, address } => (*name, Some(address.as_str()), binding(name)),
            Self::NotReady(name, address) | Self::Terminating(name, address) => {
                let bound = binding(name);
                // A changed annotation cannot move a binding until the new socket is Ready.
                if bound.is_some() || own.is_some_and(|own| address.as_ref() == Some(&own.address))
                {
                    *address = None;
                }
                (*name, address.as_deref(), bound)
            }
            Self::Deleted(name) | Self::Replaced(name) => (*name, None, binding(name)),
            _ => return None,
        };
        let seen = PodObservation::read(own, name);
        let previous = seen.and_then(PodObservation::active_address);
        let changed = address.is_some() && previous != address;
        let moved = previous.is_some() && changed;
        let repeated = !changed && seen.is_some_and(|pod| Some(pod.phase) == phase);
        let ready = phase == Some(PodPhase::Ready);
        let invalidate = match phase {
            Some(PodPhase::Ready) => moved,
            Some(PodPhase::NotReady) => {
                changed || seen.is_some_and(|pod| pod.phase == PodPhase::Ready)
            }
            Some(PodPhase::Terminating) => !repeated,
            _ => true,
        };
        let observation = phase
            .filter(|_| !repeated)
            .map(|phase| (phase, address.or(previous).map(str::to_owned)));
        let mut change = PodChange {
            probes: ProbeChanges {
                observation,
                invalidate,
                linked: None,
            },
            bare_member: None,
        };
        if (ready && !moved) || (phase == Some(PodPhase::Terminating) && repeated) {
            return Some(change);
        }
        let bare = bare_name(name);
        let Some(member) = bound.or_else(|| table.get(bare?)) else {
            return Some(change);
        };
        let matches_socket = |owner: Option<&str>, candidate: &str| match owner {
            Some(owner) => owner == name,
            None => previous == Some(candidate) || (!ready && address == Some(candidate)),
        };
        let owner = local_link(own, MEMBER_POD, &member.name)
            .or_else(|| PodObservation::at_socket(own, &member.address));
        if bare == Some(member.name.as_str()) && matches_socket(owner, &member.address) {
            change.bare_member = Some(member);
        }
        if invalidate {
            let key = format!("{PEER_PROBE}{}", member.name);
            if own
                .and_then(|own| own.metadata.get(&key))
                .and_then(|value| SocketReports::read(value))
                .is_some_and(|(_, address)| {
                    matches_socket(
                        PodObservation::restart_owner(own, &member.name, address),
                        address,
                    )
                })
            {
                change.probes.linked = Some(key);
            }
        }
        Some(change)
    }
}

/// Gossip carries no UID. Only a local probe can establish a binding.
fn drop_peer_binding(held: Option<&NodeState>, entry: &mut NodeState) {
    let held = held
        .filter(|held| held.address == entry.address)
        .and_then(|held| held.metadata.get(DISCOVERED));
    if let Some(binding) = entry
        .metadata
        .get_mut(DISCOVERED)
        .filter(|binding| held != Some(&**binding))
    {
        binding.clear();
    }
}

/// The entry a write held before, and the one it wrote.
pub type Written = (Option<NodeState>, NodeState);

/// Writes `write` into `table`, node `self_name`'s, where the rule of
/// [`Write`] lets it.
pub(crate) fn write_member(
    table: &mut BTreeMap<String, NodeState>,
    self_name: &str,
    mut write: Write<'_>,
) -> Option<Written> {
    let own = table.get(self_name);
    let held = table.get(write.name(self_name));
    if PodObservation::read(own, write.name(self_name)).is_some_and(|pod| pod.rejects(own, &write))
    {
        return None;
    }
    if let Write::Peer(entry) = &mut write {
        drop_peer_binding(held, entry);
    }
    let pod = write.pod_change(table, own);
    let name = write.name(self_name);
    let from_watch = pod.is_some();
    let PodChange {
        probes,
        bare_member,
    } = pod.unwrap_or_default();
    if matches!(write, Write::Terminating(..)) && !probes.invalidate {
        return None;
    }
    let rule = |write: &Write<'_>, held| ruled(table, self_name, write, held, probes.invalidate);
    let entry = rule(&write, held);
    let bare = bare_member.and_then(|member| match write {
        Write::Ready { .. } => rule(&Write::Replaced(&member.name), Some(member)),
        _ => rule(&write, Some(member)),
    });
    let keep_socket = update_binding(table, self_name, &write, entry.as_ref(), probes.invalidate);
    if let Write::Retire { probe, .. } = &write {
        if entry.is_none() && !keep_socket {
            probe.discard_restart(table, self_name);
            return None;
        }
    }
    note_probe_address(table, self_name, &write, entry.as_ref(), probes);
    let mut record = |entry: NodeState| {
        let held = table.insert(entry.name.clone(), entry.clone());
        (held, entry)
    };
    let written = entry.map(&mut record);
    let linked = bare.map(record);
    if from_watch {
        if written.is_none() && linked.is_none() {
            log::debug!("Router pod {name}: the entry held stands");
        }
        for (held, node) in written.iter().chain(&linked) {
            log_pod_change(held.as_ref(), node);
        }
    }
    written.or(linked)
}

fn ruled(
    table: &BTreeMap<String, NodeState>,
    self_name: &str,
    write: &Write<'_>,
    held: Option<&NodeState>,
    invalidate_probes: bool,
) -> Option<NodeState> {
    let own = table.get(self_name);
    if let Some(leave) = held.filter(|entry| status_of(entry) == NodeStatus::Leaving) {
        match write {
            Write::Answer { .. } => {}
            Write::Peer(next)
                if next.name != self_name
                    && status_of(next) == NodeStatus::Leaving
                    && next.version > leave.version =>
            {
                return Some(next.clone());
            }
            _ => return None,
        }
    }
    let entry = match write {
        Write::Leave => {
            let own = own?;
            return Some(NodeState {
                status: NodeStatus::Leaving as i32,
                version: own.version.saturating_add(1),
                ..advertised(own)
            });
        }
        Write::Peer(entry) if entry.name == self_name => {
            let own = own.filter(|own| entry.version > own.version)?;
            let version = entry.version.saturating_add(1);
            return Some(NodeState {
                version,
                ..own.clone()
            });
        }
        Write::Peer(entry) => newer(table, own, entry)?,
        Write::Answer { answer, probe } => return probe.answer(table, self_name, answer),
        Write::Retire {
            probe,
            answered: None,
        } => {
            let target = probe.live_target()?;
            if !probe.same_pod(own, self_name, &target.name) {
                return None;
            }
            GossipController::probe_verdict(held?, target)?
        }
        Write::Retire {
            probe,
            answered: Some(answered),
        } => {
            let answered = *answered;
            let probed = probe.target;
            let held = held?;
            if answered == probed.name {
                return None;
            }
            if probe.live_target().is_some() {
                if held != probed || !probe.same_pod(own, self_name, &probed.name) {
                    return None;
                }
            } else if answered == self_name
                || PodObservation::address(own, &held.name)? != probed.address
                || held.metadata.get(DISCOVERED)?.as_slice() == answered.as_bytes()
            {
                return None;
            }
            let mut entry = NodeState {
                address: probed.address.clone(),
                status: NodeStatus::Down as i32,
                version: held.version.saturating_add(1),
                ..held.clone()
            };
            if is_discovered(held) {
                let alias = answered.as_bytes().to_vec();
                entry.metadata.insert(DISCOVERED.to_owned(), alias);
            }
            entry
        }
        Write::Ready { name, address } => {
            let version = held.map_or(1, |held| held.version.saturating_add(1));
            let entry = NodeState {
                name: (*name).to_owned(),
                address: address.clone(),
                status: NodeStatus::Alive as i32,
                version,
                metadata: HashMap::from([(DISCOVERED.to_owned(), Vec::new())]),
            };
            newer(table, own, &entry)?
        }
        Write::NotReady(_, address) => {
            let held = held.filter(|held| match status_of(held) {
                NodeStatus::Init | NodeStatus::Alive => true,
                NodeStatus::Suspected => invalidate_probes && is_discovered(held),
                NodeStatus::Down | NodeStatus::Leaving => false,
            })?;
            let obsolete =
                is_discovered(held) && address.as_ref().is_some_and(|new| *new != held.address);
            let status = if obsolete {
                NodeStatus::Down
            } else {
                NodeStatus::Suspected
            };
            NodeState {
                status: status as i32,
                version: held.version.saturating_add(1),
                ..held.clone()
            }
        }
        Write::Terminating(..) | Write::Deleted(_) | Write::Replaced(_) => {
            let held = held?;
            let replaced = matches!(write, Write::Replaced(_));
            if replaced && !is_discovered(held) {
                return None;
            }
            let mut entry = held.clone();
            if !matches!(write, Write::Terminating(..)) {
                if let Some(alias) = entry.metadata.get_mut(DISCOVERED) {
                    alias.clear();
                }
            }
            entry.status = NodeStatus::Down as i32;
            if !replaced && entry == *held {
                return None;
            }
            entry.version = held.version.saturating_add(1);
            entry
        }
    };
    let own_pod = is_ready_pod(&entry) && own.is_some_and(|own| own.address == entry.address);
    (entry.name != self_name && !own_pod).then_some(entry)
}

fn member_word(held: Option<&NodeState>, answer: &NodeUpdate) -> NodeState {
    let mut metadata = held.map(|entry| entry.metadata.clone()).unwrap_or_default();
    metadata.remove(DISCOVERED);
    NodeState {
        name: answer.name.clone(),
        address: answer.address.clone(),
        status: answer.status,
        version: held.map_or(1, |entry| entry.version),
        metadata,
    }
}

/// `entry`, where it replaces the entry held under its name or none is held.
fn newer(
    table: &BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    entry: &NodeState,
) -> Option<NodeState> {
    let Some(held) = table.get(&entry.name) else {
        return Some(entry.clone());
    };
    if !replaces(table, own, held, entry) {
        return None;
    }
    let verdict = matches!(status_of(entry), NodeStatus::Suspected | NodeStatus::Down);
    if verdict && entry.address != held.address {
        return None;
    }
    // A verdict can come back without the discovery marker after passing through a peer.
    let keep = if is_discovered(held) {
        (verdict || is_discovered(entry))
            && held.address == entry.address
            && PodObservation::address(own, &held.name) == Some(held.address.as_str())
    } else {
        verdict && is_discovered(entry)
    };
    if keep {
        return (held.status != entry.status || held.version != entry.version).then(|| NodeState {
            status: entry.status,
            version: entry.version,
            ..held.clone()
        });
    }
    Some(entry.clone())
}

fn replaces(
    table: &BTreeMap<String, NodeState>,
    own: Option<&NodeState>,
    held: &NodeState,
    incoming: &NodeState,
) -> bool {
    let later = incoming.version > held.version;
    if is_ready_pod(incoming) {
        if is_confirmed(held) {
            return false;
        }
        let same_pod = own
            .and_then(|own| own.metadata.get(&format!("{POD_PROBE}{}", held.name)))
            .and_then(|value| SocketReports::read(value))
            .is_some_and(|(_, address)| address == incoming.address);
        let changed = held.address != incoming.address;
        if same_pod && !changed && is_ready_pod(held) {
            return false;
        }
        let replaceable = bound_member(table, own, held).is_none_or(|member| !is_live(member));
        return later && (replaceable || (!same_pod && changed));
    }
    let same = incoming.version == held.version;
    let leave =
        status_of(incoming) == NodeStatus::Leaving && status_of(held) == NodeStatus::Suspected;
    let word = is_discovered(held) && !is_discovered(incoming);
    later || (same && (leave || word))
}

/// A node's membership table, for a writer outside the mesh such as a watch
/// of pods: its writes keep the membership rule (`write_member`).
#[derive(Clone)]
pub struct MemberTable {
    state: ClusterState,
    self_name: String,
}

impl MemberTable {
    /// The table `state` of the node `self_name`.
    pub fn new(state: ClusterState, self_name: impl Into<String>) -> Self {
        Self {
            state,
            self_name: self_name.into(),
        }
    }

    /// Writes the pod `name` ready at `address`, where the rule lets it.
    pub fn pod_ready(&self, name: &str, address: String) -> Option<Written> {
        self.write(Write::Ready { name, address })
    }

    /// Writes the pod `name` not ready, where the rule lets it.
    pub fn pod_not_ready(&self, name: &str) -> Option<Written> {
        self.pod_unavailable(name, None, false)
    }

    /// Writes the pod `name` terminating, where the rule lets it.
    pub fn pod_terminating(&self, name: &str) -> Option<Written> {
        self.pod_unavailable(name, None, true)
    }

    /// An unavailable pod's socket can identify a member without supplying a new probe.
    pub fn pod_unavailable(
        &self,
        name: &str,
        address: Option<String>,
        terminating: bool,
    ) -> Option<Written> {
        self.write(if terminating {
            Write::Terminating(name, address)
        } else {
            Write::NotReady(name, address)
        })
    }

    /// Writes the pod `name` deleted, where the rule lets it.
    pub fn pod_deleted(&self, name: &str) -> Option<Written> {
        self.write(Write::Deleted(name))
    }

    /// Ends the report of the pod `name` that a new pod of that name
    /// replaced, so no answer to a probe of the old pod counts for the new one.
    pub fn pod_replaced(&self, name: &str) {
        self.write(Write::Replaced(name));
    }

    fn write(&self, write: Write<'_>) -> Option<Written> {
        write_member(&mut self.state.write(), &self.self_name, write)
    }
}

fn log_pod_change(held: Option<&NodeState>, node: &NodeState) {
    // A relist may change the address without changing the status.
    if held.is_some_and(|old| old.status == node.status && old.address == node.address) {
        return;
    }
    let how = match status_of(node) {
        NodeStatus::Alive => format!("a ready pod at {}", node.address),
        NodeStatus::Suspected => "a pod not ready".to_owned(),
        _ => "a deleted pod".to_owned(),
    };
    let was = match held {
        None => String::new(),
        Some(old) if old.address == node.address => format!("; was {:?}", status_of(old)),
        Some(old) => format!("; was {:?} at {}", status_of(old), old.address),
    };
    log::info!(
        "{}",
        member_transition_line(node, format_args!("{how}{was}"))
    );
}

/// The one info line a member's status change writes, whoever changes the
/// table: `Member <name> is <Status> at version <n> (<how>)`. `how` names
/// what changed it (the README's table of log lines lists the spellings);
/// the caller writes the line only when the status held before differs.
pub fn member_transition_line(entry: &NodeState, how: impl std::fmt::Display) -> String {
    format!(
        "Member {} is {:?} at version {} ({how})",
        entry.name,
        status_of(entry),
        entry.version
    )
}

/// Broadcast node state updates to target nodes, each dialed through
/// `dialer` (the channel the probes keep to it, with the node's TLS identity
/// when the mesh has one). `timeout` (3 s when `None`) bounds each dial, not
/// the wait for all of them: a peer that stalls costs the broadcast the
/// deadline and nothing else, the answers that arrived are counted, and no
/// dial outlives the call (the dials are the call's own futures, so dropping
/// the call drops them too).
/// Returns (success_count, total_count)
pub(crate) async fn broadcast_node_states(
    nodes_to_broadcast: Vec<NodeState>,
    target_nodes: Vec<NodeState>,
    timeout: Option<Duration>,
    dialer: Arc<Dialer>,
) -> (usize, usize) {
    if nodes_to_broadcast.is_empty() || target_nodes.is_empty() {
        log::debug!(
            "Nothing to broadcast: nodes_to_broadcast={}, target_nodes={}",
            nodes_to_broadcast.len(),
            target_nodes.len()
        );
        return (0, target_nodes.len());
    }

    let deadline = timeout.unwrap_or(Duration::from_secs(3));
    let broadcasts = target_nodes.iter().map(|target_node| {
        let nodes = nodes_to_broadcast.clone();
        let dialer = &dialer;
        async move {
            let ping_payload = gossip_message::Payload::Ping(Ping {
                state_sync: Some(StateSync { nodes }),
            });
            let answer =
                tokio::time::timeout(deadline, dialer.ping(target_node, Some(ping_payload)))
                    .await
                    .unwrap_or_else(|_| {
                        Err(tonic::Status::deadline_exceeded(format!(
                            "no answer within {deadline:?}"
                        )))
                    });
            match answer {
                Ok(_) => {
                    log::debug!("Successfully broadcasted to {}", target_node.name);
                    Ok(())
                }
                Err(e) => {
                    log::warn!("Failed to broadcast to {}: {}", target_node.name, e);
                    Err(e)
                }
            }
        }
    });

    let results: Vec<Result<(), tonic::Status>> = futures::future::join_all(broadcasts).await;
    let success_count = results.iter().filter(|r| r.is_ok()).count();
    let total_count = target_nodes.len();
    log::info!(
        "Broadcast completed: {}/{} successful",
        success_count,
        total_count
    );
    (success_count, total_count)
}

#[macro_export]
macro_rules! mesh_run {
    ($addr:expr, $init_peers:expr) => {{
        mesh_run!($addr.to_string(), $addr, $init_peers)
    }};

    ($name:expr, $addr:expr, $init_peers:expr) => {{
        tracing::info!("Starting mesh server : {}", $addr);
        use $crate::MeshServerBuilder;
        let (server, handler) =
            MeshServerBuilder::new($name.to_string(), $addr, $addr, $init_peers).build();
        #[expect(clippy::disallowed_methods, reason = "test macro: spawned server runs for the test lifetime and handler is returned for assertions")]
        tokio::spawn(async move {
            if let Err(e) = server.start().await {
                tracing::error!("Mesh server failed: {}", e);
            }
        });
        handler
    }};

    ($name:expr, $listener:expr, $addr:expr, $init_peers:expr) => {{
        tracing::info!("Starting mesh server : {}", $addr);
        use $crate::MeshServerBuilder;
        let (server, handler) =
            MeshServerBuilder::new($name.to_string(), $addr, $addr, $init_peers).build();
        #[expect(clippy::disallowed_methods, reason = "test macro: spawned server runs for the test lifetime and handler is returned for assertions")]
        tokio::spawn(async move {
            if let Err(e) = server.start_with_listener($listener).await {
                tracing::error!("Mesh server failed: {}", e);
            }
        });
        handler
    }};
}

#[cfg(test)]
#[path = "../tests/unit/service/tests.rs"]
mod tests;
