use std::{
    collections::{BTreeMap, HashMap, HashSet},
    net::SocketAddr,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, Ordering},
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
use gossip::{NodeState, NodeStatus};

use crate::{
    dialer::Dialer,
    gossip_controller::{broadcast_node_states, GossipController},
    gossip_service::{GossipService, PreparedGossipServer},
    kv::MeshKV,
    membership::{notify_membership, write_member, ClusterState, MemberTable, Write},
    mtls::{MTLSConfig, MTLSManager},
    partition::PartitionDetector,
};

pub struct MeshServerConfig {
    pub self_name: String,
    pub bind_addr: SocketAddr,
    pub advertise_addr: SocketAddr,
    /// Join peers (`--mesh-peer-urls`) dialed under independent backoff until each answers live
    /// or a live member is held at its address; with no live peer, all entries rotate in turn.
    pub init_peers: Vec<SocketAddr>,
    pub mtls_config: Option<MTLSConfig>,
}

/// A handle to a running mesh node: its membership table and watches, its key-value store, its
/// quorum check and its shutdown.
pub struct MeshServerHandler {
    pub state: ClusterState,
    pub self_name: String,
    signal_tx: watch::Sender<bool>,
    partition_detector: Option<Arc<PartitionDetector>>,
    mesh_kv: Arc<MeshKV>,
    dialer: Arc<Dialer>,
    peers_sought: Arc<AtomicBool>,
    all_peers_sought: Arc<AtomicBool>,
    configured_fleet_size: NonZeroU32,
    membership_tx: Arc<watch::Sender<u64>>,
}

impl MeshServerHandler {
    /// Whether the gossip loop has sought its peers: the first dial of every
    /// join peer (a name's lookup too) has ended, answered or failed, or the table holds another
    /// live member. True from the start with no join peer.
    pub fn peers_sought(&self) -> bool {
        self.peers_sought.load(Ordering::Acquire)
    }

    /// Configured fleet size (above 1) while initial peer probing is still in flight.
    pub fn bootstrap_fleet_size(&self) -> Option<NonZeroU32> {
        (self.configured_fleet_size.get() > 1 && !self.all_peers_sought.load(Ordering::Acquire))
            .then_some(self.configured_fleet_size)
    }

    /// Advances when a membership-table write changes an entry or initial peer discovery finishes;
    /// probe bookkeeping does not advance it.
    pub fn watch_membership(&self) -> watch::Receiver<u64> {
        self.membership_tx.subscribe()
    }

    /// Returns a table writer that also notifies membership watchers on change.
    pub fn member_table(&self) -> MemberTable {
        MemberTable::new(Arc::clone(&self.state), self.self_name.clone())
            .with_membership_watch(Arc::clone(&self.membership_tx))
    }

    pub fn partition_detector(&self) -> Option<&Arc<PartitionDetector>> {
        self.partition_detector.as_ref()
    }

    /// Whether this node should serve: it has a quorum, or no partition detector is configured.
    pub fn should_serve(&self) -> bool {
        self.partition_detector
            .as_ref()
            .map(|pd| pd.should_serve())
            .unwrap_or(true) // If no partition detector, consider should serve
    }

    /// Signal the mesh server to stop now, without telling peers that this node is leaving.
    pub fn shutdown(&self) {
        self.signal_tx.send(true).ok();
    }

    /// Mark this node Leaving, send that to every alive node, wait briefly for it to spread, then
    /// signal the mesh server to stop.
    pub async fn graceful_shutdown(&self) -> Result<()> {
        log::info!("Graceful shutdown for node {}", self.self_name);

        let maybe_leaving = {
            let mut state = self.state.write();
            let alive_nodes = state
                .values()
                .filter(|node| {
                    node.status == NodeStatus::Alive as i32 && node.name != self.self_name
                })
                .cloned()
                .collect::<Vec<NodeState>>();
            // Written into this node's own table first, so a probe it still answers before its loop
            // stops says Leaving instead of turning a member's view of it back to Alive.
            write_member(&mut state, &self.self_name, Write::Leave)
                .map(|(_, leaving)| (leaving, alive_nodes))
        };
        let (leaving_node, alive_nodes) = match maybe_leaving {
            Some(values) => {
                notify_membership(&self.membership_tx);
                values
            }
            None => {
                self.signal_tx.send(true).ok();
                return Ok(());
            }
        };

        log::info!(
            "Broadcasting LEAVING status to {} alive nodes",
            alive_nodes.len()
        );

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

    /// The shared `MeshKV` handle; subscribers created from it see the gossip loop's events.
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
    init_peer_names: Vec<String>,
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
            init_peer_names: Vec::new(),
            mtls_manager: None,
        }
    }

    /// Adds join peers by `host:port` name. Each is looked up again and again, and the addresses
    /// that no live member holds are dialed.
    pub fn with_init_peer_names(mut self, names: Vec<String>) -> Self {
        self.init_peer_names = names;
        self
    }

    pub fn with_mtls(mut self, mtls_config: MTLSConfig) -> Self {
        self.mtls_manager = Some(Arc::new(MTLSManager::new(mtls_config)));
        self
    }

    pub fn build(&self) -> (MeshServer, MeshServerHandler) {
        let (signal_tx, signal_rx) = watch::channel(false);
        let partition_detector = Arc::new(PartitionDetector::default());
        let mesh_kv = Arc::new(MeshKV::new(self.self_name.clone()));
        let dialer = Dialer::new(self.mtls_manager.clone());
        let no_join_peer = self.init_peers.is_empty() && self.init_peer_names.is_empty();
        let peers_sought = Arc::new(AtomicBool::new(no_join_peer));
        let all_peers_sought = Arc::new(AtomicBool::new(no_join_peer));
        let (membership_tx, _) = watch::channel(0u64);
        let membership_tx = Arc::new(membership_tx);
        (
            MeshServer {
                state: self.state.clone(),
                self_name: self.self_name.clone(),
                bind_addr: self.bind_addr,
                advertise_addr: self.advertise_addr,
                init_peers: self.init_peers.clone(),
                init_peer_names: self.init_peer_names.clone(),
                signal_rx,
                partition_detector: Some(partition_detector.clone()),
                dialer: Arc::clone(&dialer),
                mesh_kv: mesh_kv.clone(),
                peers_sought: Arc::clone(&peers_sought),
                all_peers_sought: Arc::clone(&all_peers_sought),
                membership_tx: Arc::clone(&membership_tx),
            },
            MeshServerHandler {
                state: self.state.clone(),
                self_name: self.self_name.clone(),
                signal_tx,
                partition_detector: Some(partition_detector),
                mesh_kv,
                dialer,
                peers_sought,
                all_peers_sought,
                configured_fleet_size: self.configured_fleet_size(),
                membership_tx,
            },
        )
    }

    fn configured_fleet_size(&self) -> NonZeroU32 {
        let (bind, adv) = (norm_sock(self.bind_addr), norm_sock(self.advertise_addr));
        let me = self.self_name.trim_end_matches('.').to_ascii_lowercase();
        let all = self.init_peers.iter().map(ToString::to_string);
        let peers: HashSet<String> = all
            .chain(self.init_peer_names.iter().cloned())
            .filter_map(|entry| peer_key(&entry, &me, bind, adv))
            .collect();
        NonZeroU32::MIN.saturating_add(u32::try_from(peers.len()).unwrap_or(u32::MAX))
    }
}

fn peer_key(entry: &str, me: &str, bind: SocketAddr, adv: SocketAddr) -> Option<String> {
    let unspec = bind.ip().is_unspecified();
    if let Ok(a) = entry.parse::<SocketAddr>().map(norm_sock) {
        let own =
            a == adv || a == bind || (unspec && a.ip().is_loopback() && a.port() == bind.port());
        return (!own).then(|| a.to_string());
    }
    let (h, p) = entry.rsplit_once(':')?;
    let host = h.trim_end_matches('.').to_ascii_lowercase();
    let port: u16 = p.parse().ok().filter(|&p| p != 0)?;
    let same = port == adv.port() || port == bind.port();
    let loop_ok = adv.ip().is_loopback() || bind.ip().is_loopback() || unspec;
    let own =
        !me.is_empty() && (host == me || host.strip_prefix(me).is_some_and(|r| r.starts_with('.')));
    if host.is_empty() || (same && (own || (host == "localhost" && loop_ok))) {
        return None;
    }
    Some(format!("{host}:{port}"))
}

fn norm_sock(mut addr: SocketAddr) -> SocketAddr {
    if let SocketAddr::V6(v6) = &mut addr {
        v6.set_flowinfo(0);
    }
    addr.set_ip(addr.ip().to_canonical());
    addr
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
    init_peer_names: Vec<String>,
    signal_rx: watch::Receiver<bool>,
    partition_detector: Option<Arc<PartitionDetector>>,
    dialer: Arc<Dialer>,
    mesh_kv: Arc<MeshKV>,
    peers_sought: Arc<AtomicBool>,
    all_peers_sought: Arc<AtomicBool>,
    membership_tx: Arc<watch::Sender<u64>>,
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
        .with_membership_watch(Arc::clone(&self.membership_tx))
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
        .with_init_peer_names(self.init_peer_names.clone())
        .with_all_peers_sought(Arc::clone(&self.all_peers_sought))
        .with_mesh_kv(self.mesh_kv.clone())
        .with_membership_watch(Arc::clone(&self.membership_tx))
    }

    pub async fn start(self) -> Result<()> {
        self.prepare(None).await?.serve().await
    }

    pub async fn start_with_listener(self, listener: tokio::net::TcpListener) -> Result<()> {
        self.prepare_with_listener(listener).await?.serve().await
    }

    /// Every failure the mesh server can raise before it serves surfaces here; the listener must be
    /// bound on the configured bind address.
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

        // Build the controller first: the server-side sync_stream handlers share its
        // current_stream_batch.
        let controller = self.build_controller();

        let mut service = self.build_gossip_service();

        service = service.with_partition_detector(partition_detector);

        service = service.with_current_stream_batch(controller.current_stream_batch());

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

/// A mesh server with everything that can fail before it serves already done
/// ([`MeshServer::prepare_with_listener`]); [`serve`](Self::serve) runs it until shutdown.
pub struct PreparedMeshServer {
    self_name: String,
    bind_addr: SocketAddr,
    advertise_addr: SocketAddr,
    signal_rx: watch::Receiver<bool>,
    controller: GossipController,
    server: PreparedGossipServer,
}

impl PreparedMeshServer {
    /// Serves the gossip service and runs the gossip loop until the handler signals shutdown or
    /// either of them fails.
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
