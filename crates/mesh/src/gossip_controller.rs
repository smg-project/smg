//! Node-wide gossip event loop and outbound stream management.
//!
//! Despite the name, this file does more than outbound gossip. It owns the
//! single per-node tick (1 Hz) that drives several responsibilities:
//!
//! 1. **SWIM-style peer probing.** Picks a peer from cluster state, sends a
//!    `Ping` (with `ping_req` indirect-probe fallback), updates membership.
//! 2. **Outbound `sync_stream` lifecycle.** Dials peers that need a stream,
//!    spawns the per-peer outbound sender task, retries with exponential
//!    backoff on failure, garbage-collects finished connections.
//! 3. **Round collection (node-wide housekeeping).** Drains the local
//!    [`MeshKV`](crate::kv::MeshKV) into a fresh [`RoundBatch`](crate::kv::RoundBatch)
//!    and publishes it into a shared `Arc<RwLock<Arc<RoundBatch>>>` slot
//!    that is read by BOTH the outbound senders here AND the inbound
//!    senders in [`gossip_service`](crate::gossip_service). This step is
//!    not outbound-specific — it produces the shared per-round data that
//!    every outgoing stream (in either direction) consumes.
//! 4. **Periodic housekeeping**: chunk-assembler GC, retry-manager pruning.
//!
//! Per-peer outbound stream tasks also live here. They are spawned by
//! [`GossipController::event_loop`] when this node initiates a stream to a
//! peer. The peer's name is captured as a `String` at task-spawn time, so
//! these senders never need to learn peer identity at runtime — contrast
//! with the inbound senders in `gossip_service.rs`, which must learn the
//! counterparty from the first inbound frame. What both ends do with an open
//! stream (the sender's round, the inbound frames) is
//! [`transport::peer_stream`](crate::transport::peer_stream).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::Future,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::Result;
use parking_lot::RwLock;
use rand::seq::{IndexedRandom, SliceRandom};
use tokio::sync::{mpsc, watch, Mutex};
use tracing as log;
use tracing::{instrument, Instrument};

use super::{
    dialer::Dialer,
    membership::{
        is_confirmed, is_live, member_transition_line, membership_changed, notify_membership,
        restart_targets, status_of, write_member, ClusterState, Probe, Write,
    },
    service::gossip::{
        gossip_client::GossipClient, gossip_message, NodeState, NodeStatus, NodeUpdate, Ping,
        StateSync, StreamMessage,
    },
};
use crate::{
    crdt_kv::CrdtWatermark,
    kv::{MeshKV, RoundBatch},
    metrics,
    transport::{
        limits::{MAX_MESSAGE_SIZE, STREAM_HEARTBEAT_INTERVAL},
        peer_stream::{handle_frame, next_frame, send_round, Frame, RoundOutcome, SenderState},
        sync_stream::build_heartbeat,
    },
};

/// Join peers have log names until they answer. Members can have the same names.
const INIT_PEER_NAME: &str = "init_peer";

/// The placeholder name of the join peer at `index` of the configured list.
fn join_peer_name(index: usize) -> String {
    if index == 0 {
        INIT_PEER_NAME.to_string()
    } else {
        format!("{INIT_PEER_NAME}_{index}")
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum PeerKey {
    Join(usize),
    Member(String),
}

struct DialTarget {
    key: PeerKey,
    node: NodeState,
}

impl DialTarget {
    fn member(node: NodeState) -> Self {
        Self {
            key: PeerKey::Member(node.name.clone()),
            node,
        }
    }

    fn probe(&self, table: &BTreeMap<String, NodeState>, self_name: &str) -> Probe<'_> {
        match self.key {
            PeerKey::Join(_) => Probe::join(&self.node, table, self_name),
            PeerKey::Member(_) => Probe::start(&self.node, table, self_name),
        }
    }
}

/// The period of the node's tick: one round is one probe of one random
/// member and one collection of the stream round.
pub(crate) const ROUND_PERIOD: Duration = Duration::from_secs(1);

/// The per-node event loop driver. Holds the cluster-state reference,
/// self-identity, init-peer address, mTLS config, the live set of
/// outbound sync_stream task handles, and the shared `RoundBatch` slot.
///
/// One instance per mesh node. See module docs for the full set of
/// responsibilities driven by [`event_loop`](Self::event_loop).
pub struct GossipController {
    state: ClusterState,
    self_name: String,
    self_addr: SocketAddr,
    init_peers: Vec<SocketAddr>,
    /// The node's dials: the probes, the relayed probes and the status
    /// broadcasts go through it, one channel per peer address.
    dialer: Arc<Dialer>,
    /// Whether this node has sought its peers: see [`Self::seek`].
    peers_sought: Arc<AtomicBool>,
    // Track active sync_stream connections
    sync_connections: Arc<Mutex<HashMap<String, tokio::task::JoinHandle<()>>>>,
    /// Current stream round batch, drained once per round from MeshKV.
    /// Per-peer senders read this and filter targeted entries to their
    /// own peer; drain_entries are broadcast to every peer.
    current_stream_batch: Arc<RwLock<Arc<RoundBatch>>>,
    /// Node-wide MeshKV handle. Owns the stream buffers, subscriber
    /// registry, and chunk assembler shared with the server-side
    /// SyncStream handlers.
    mesh_kv: Option<Arc<MeshKV>>,
    membership: Option<Arc<watch::Sender<u64>>>,
}

impl GossipController {
    pub fn new(
        state: ClusterState,
        self_addr: SocketAddr,
        self_name: &str,
        init_peers: Vec<SocketAddr>,
        dialer: Arc<Dialer>,
        peers_sought: Arc<AtomicBool>,
    ) -> Self {
        Self {
            state,
            self_name: self_name.to_string(),
            self_addr,
            peers_sought,
            init_peers,
            dialer,
            sync_connections: Arc::new(Mutex::new(HashMap::new())),
            current_stream_batch: Arc::new(RwLock::new(Arc::new(RoundBatch::default()))),
            mesh_kv: None,
            membership: None,
        }
    }

    /// Attach the node-wide MeshKV handle. Plumbed from the server
    /// builder so stream buffers, subscribers, and the chunk assembler
    /// are shared between client-side (outbound) and server-side
    /// (inbound) SyncStream handlers.
    pub fn with_mesh_kv(mut self, mesh_kv: Arc<MeshKV>) -> Self {
        self.mesh_kv = Some(mesh_kv);
        self
    }

    pub(crate) fn with_membership_watch(mut self, membership: Arc<watch::Sender<u64>>) -> Self {
        self.membership = Some(membership);
        self
    }

    fn notify_membership_change(&self) {
        if let Some(tx) = &self.membership {
            notify_membership(tx);
        }
    }

    /// Get a handle to the shared stream RoundBatch. Used by GossipService
    /// so server-side sync_stream handlers see the same drained stream
    /// entries as client-side handlers.
    pub fn current_stream_batch(&self) -> Arc<RwLock<Arc<RoundBatch>>> {
        self.current_stream_batch.clone()
    }

    #[instrument(fields(name = %self.self_name), skip(self, signal))]
    pub async fn event_loop(self, mut signal: watch::Receiver<bool>) -> Result<()> {
        let mut round: u64 = 0;
        let mut retry_managers = HashMap::new();
        let mut unprobed: HashSet<usize> = (0..self.init_peers.len()).collect();

        loop {
            log::trace!("Round {} Status:{:?}", round, self.state.read());
            self.reap_finished_streams().await;
            let probe_round = round;
            round += 1;
            self.periodic_gc(round, &mut retry_managers);
            self.collect_stream_batch();

            tokio::select! {
                _ = signal.changed() => {
                    log::info!("Gossip app_server {} at {} is shutting down", self.self_name, self.self_addr);
                    break;
                }

                () = tokio::time::sleep(ROUND_PERIOD) => {
                    // Pick the peer after the round wait so a member marked
                    // Down or Leaving during the sleep is not treated as live.
                    let targets = self.probe_targets();
                    let Some(target) = self.peer_to_dial(&targets, probe_round) else {
                        log::debug!("No peer address available to connect");
                        continue;
                    };
                    let outcome = Self::dial_with_backoff(
                        &mut retry_managers,
                        &target.key,
                        || self.connect_to_peer(&target),
                        || self.has_another_member(),
                    )
                    .await;
                    self.seek(&mut unprobed, &target.key, &outcome);
                    let peer = &target.node;
                    match outcome {
                        DialOutcome::Connected => {
                            log::debug!("Successfully connected to peer {}", peer.name);
                        }
                        DialOutcome::JoinPeerAlone { next_delay } => {
                            log::debug!(
                                "The join peer answered but the table has no other live member; next dial in {:?}",
                                next_delay
                            );
                        }
                        DialOutcome::Failed {
                            error,
                            attempt,
                            next_delay,
                        } => {
                            log::warn!(
                                "Error connecting to peer {} (attempt {}): {}. Next retry in {:?}",
                                peer.name,
                                attempt,
                                error,
                                next_delay
                            );
                        }
                        DialOutcome::BackingOff { next_delay } => {
                            log::debug!(
                                "Skipping connection to peer {} (backoff: {:?} remaining)",
                                peer.name,
                                next_delay
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ---- The round's phases ----

    /// One live member can supply the whole table even before the last join peer answers.
    fn seek(&self, unprobed: &mut HashSet<usize>, peer: &PeerKey, outcome: &DialOutcome) {
        if let PeerKey::Join(index) = peer {
            if !matches!(outcome, DialOutcome::BackingOff { .. }) {
                unprobed.remove(index);
            }
        }
        if (unprobed.is_empty() || self.has_another_member())
            && !self.peers_sought.swap(true, Ordering::AcqRel)
        {
            self.notify_membership_change();
        }
    }

    /// Drop the handles of sync-stream tasks that have ended, so a peer whose
    /// stream closed is dialled again.
    async fn reap_finished_streams(&self) {
        let mut connections = self.sync_connections.lock().await;
        connections.retain(|peer_name, handle| {
            if handle.is_finished() {
                log::info!(
                    "Sync stream connection to {} has finished, removing",
                    peer_name
                );
                false
            } else {
                true
            }
        });
    }

    fn probe_sockets<'a>(
        &'a self,
        state: &'a BTreeMap<String, NodeState>,
    ) -> impl Iterator<Item = (&'a NodeState, &'a str)> {
        let live = state
            .iter()
            .filter(move |(name, node)| self.is_live_peer(name, node))
            .map(|(_, node)| (node, node.address.as_str()));
        restart_targets(state, &self.self_name).chain(live)
    }

    fn probe_targets(&self) -> BTreeMap<String, NodeState> {
        let mut targets = BTreeMap::new();
        for (held, address) in self.probe_sockets(&self.state.read()) {
            targets.entry(held.name.clone()).or_insert_with(|| {
                let mut target = held.clone();
                if address != target.address {
                    address.clone_into(&mut target.address);
                }
                target
            });
        }
        targets
    }

    /// Alternate with join peers so a stalled restart cannot prevent joining.
    fn peer_to_dial(
        &self,
        targets: &BTreeMap<String, NodeState>,
        round: u64,
    ) -> Option<DialTarget> {
        let alternate = !targets.is_empty()
            && !self.init_peers.is_empty()
            && targets
                .iter()
                .all(|(name, node)| !self.is_live_peer(name, node));
        if targets.is_empty() || (alternate && round.is_multiple_of(2)) {
            let round = if alternate { round / 2 } else { round };
            let count = u64::try_from(self.init_peers.len()).ok()?;
            let index = usize::try_from(round.checked_rem(count)?).ok()?;
            return self.init_peers.get(index).map(|init_peer| DialTarget {
                key: PeerKey::Join(index),
                node: NodeState {
                    name: join_peer_name(index),
                    address: init_peer.to_string(),
                    status: NodeStatus::Suspected as i32,
                    version: 1,
                    metadata: HashMap::new(),
                },
            });
        }
        let random_nodes = get_random_values_refs(targets, 1);
        random_nodes
            .first()
            .map(|&node| DialTarget::member(node.clone()))
    }

    /// The sender retries expired partial assemblies with a fresh generation.
    /// Keep channels and retry timers for join peers and possible restarts
    /// even when their dial addresses are absent from the membership table.
    /// Otherwise their backoff would reset every minute.
    fn periodic_gc(&self, round: u64, retry_managers: &mut HashMap<PeerKey, RetryManager>) {
        if round.is_multiple_of(5) {
            if let Some(mesh_kv) = &self.mesh_kv {
                mesh_kv.chunk_assembler().gc(Duration::from_secs(30));
            }
        }
        if round.is_multiple_of(60) {
            let mut sockets = HashSet::from([self.self_addr]);
            sockets.extend(&self.init_peers);
            let state = self.state.read();
            let mut names = HashSet::new();
            for (member, address) in self.probe_sockets(&state) {
                names.insert(member.name.as_str());
                if let Ok(socket) = address.parse::<SocketAddr>() {
                    sockets.insert(socket);
                }
            }
            retry_managers.retain(|peer, _| match peer {
                PeerKey::Join(_) => true,
                PeerKey::Member(name) => names.contains(name.as_str()),
            });
            drop(state);
            self.dialer.retain(|addr| sockets.contains(addr));
        }
    }

    /// Stream round collection: drain the stream namespace buffers and the
    /// drain callbacks exactly once per round (destructive) into the slot
    /// the per-peer senders read. Per-peer senders filter the targeted
    /// entries by their own peer id and broadcast the drained entries to all
    /// peers. Nothing is collected without a MeshKV attached.
    fn collect_stream_batch(&self) {
        if let Some(mesh_kv) = &self.mesh_kv {
            let stream_batch = mesh_kv.collect_round_batch();
            *self.current_stream_batch.write() = Arc::new(stream_batch);
        }
    }

    /// A successful dial resets the backoff unless a join peer leaves this
    /// node alone. The peer may be this node itself or a departing member,
    /// so count the attempt to avoid dialling it every round.
    async fn dial_with_backoff<F, Fut>(
        retry_managers: &mut HashMap<PeerKey, RetryManager>,
        peer: &PeerKey,
        connect: F,
        has_another_member: impl FnOnce() -> bool,
    ) -> DialOutcome
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<()>>,
    {
        let retry_manager = retry_managers.entry(peer.clone()).or_default();
        if !retry_manager.should_retry() {
            return DialOutcome::BackingOff {
                next_delay: retry_manager.next_delay(),
            };
        }
        match connect().await {
            Ok(()) if matches!(peer, PeerKey::Join(_)) && !has_another_member() => {
                retry_manager.record_attempt();
                DialOutcome::JoinPeerAlone {
                    next_delay: retry_manager.next_delay(),
                }
            }
            Ok(()) => {
                retry_manager.reset();
                DialOutcome::Connected
            }
            Err(error) => {
                retry_manager.record_attempt();
                DialOutcome::Failed {
                    error,
                    attempt: retry_manager.attempt_count(),
                    next_delay: retry_manager.next_delay(),
                }
            }
        }
    }

    /// Records a direct or relayed `Alive` or `Leaving` reply and its advertised
    /// address, logging status changes. Returns `None` for other statuses, this
    /// node, a stale socket or a stale reply under the answering name. Only an
    /// `Alive` reply to a probe that saw the latest departure can restore a member.
    fn record_in_table_with(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        node_update: &NodeUpdate,
        membership: Option<&watch::Sender<u64>>,
    ) -> Option<NodeState> {
        let mut changed = false;
        let recorded = {
            let mut table = state.write();
            let mut write = |change| {
                let written = write_member(&mut table, self_name, change);
                if membership_changed(written.as_ref()) {
                    changed = true;
                }
                written
            };
            let recorded = write(Write::Answer {
                answer: node_update,
                probe,
            });
            let answered = node_update.name.as_str();
            if node_update.status() == NodeStatus::Alive
                && probe
                    .member_target()
                    .is_some_and(|target| target.name != answered)
                && (recorded.is_some() || answered == self_name)
            {
                if let Some((Some(held), entry)) = write(Write::Retire {
                    probe,
                    answered: Some(answered),
                }) {
                    let how = format_args!("answered as {answered}; was {:?}", status_of(&held));
                    log::info!("{}", member_transition_line(&entry, how));
                }
            }
            recorded
        };
        if changed {
            if let Some(tx) = membership {
                notify_membership(tx);
            }
        }
        let (held, entry) = recorded?;
        let held = held.as_ref().map(status_of);
        if held != Some(status_of(&entry)) {
            log::info!(
                "{}",
                member_transition_line(
                    &entry,
                    format_args!(
                        "its own word; was {}",
                        held.map_or_else(
                            || "not in the table".to_string(),
                            |status| format!("{status:?}")
                        )
                    )
                )
            );
        }
        Some(entry)
    }

    /// A reply can prove reachability after a move. A live member must answer
    /// under its own name because another node may now hold the old address.
    /// Starting a stream here would retry the failed direct link.
    fn record_relayed_answer_with(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        relay_address: &str,
        node_update: &NodeUpdate,
        membership: Option<&watch::Sender<u64>>,
    ) -> bool {
        if let Some(probed) = probe
            .live_target()
            .filter(|target| is_confirmed(target) && node_update.name != target.name)
        {
            log::warn!(
                "The relay through {} answered for {}, not {}: a stale address, next relay",
                relay_address,
                node_update.name,
                probed.name
            );
            return false;
        }
        log::debug!("Received NodeUpdate through the relay: {:?}", node_update);
        Self::record_in_table_with(state, self_name, probe, node_update, membership);
        true
    }

    /// Record a peer's answer to a direct probe: its status and address
    /// (`record_in_table_with`), and for an `Alive` member the sync stream,
    /// started at the freshest address over the link that has just answered.
    async fn record_answer(&self, probe: &Probe<'_>, node_update: NodeUpdate) {
        log::debug!("Received NodeUpdate from peer: {:?}", node_update);
        let recorded = Self::record_in_table_with(
            &self.state,
            &self.self_name,
            probe,
            &node_update,
            self.membership.as_deref(),
        );
        let Some(updated_peer) = recorded else {
            return;
        };

        // If node is Alive, establish sync_stream connection with freshest address.
        if node_update.status == NodeStatus::Alive as i32 {
            if let Err(e) = self
                .start_sync_stream_connection(updated_peer.clone())
                .await
            {
                log::warn!(
                    "Failed to start sync_stream to {}: {}",
                    updated_peer.name,
                    e
                );
                // Connection failure doesn't affect ping flow, will retry in next cycle
            }
        }
    }

    /// A failed probe advances only an unchanged live entry to `Suspected`, then
    /// `Down`. A reply can change the address or discovery mark at the same version.
    pub(crate) fn probe_verdict(entry: &NodeState, probed: &NodeState) -> Option<NodeState> {
        if entry != probed {
            return None;
        }
        let next_status = match status_of(entry) {
            NodeStatus::Init | NodeStatus::Alive => NodeStatus::Suspected,
            NodeStatus::Suspected => NodeStatus::Down,
            NodeStatus::Down | NodeStatus::Leaving => return None,
        };
        let mut verdict = entry.clone();
        verdict.status = next_status as i32;
        verdict.version = verdict.version.saturating_add(1);
        Some(verdict)
    }

    async fn connect_to_peer(&self, target: &DialTarget) -> Result<()> {
        let peer = &target.node;
        log::debug!("Connecting to peer {} at {}", peer.name, peer.address);

        let read_state = self.state.clone();

        let (probe, state_sync) = {
            let table = read_state.read();
            (
                target.probe(&table, &self.self_name),
                Probe::state_sync(&table, &self.self_name),
            )
        };
        let peer_addr = &peer.address;
        let peer_name = &peer.name;
        match self
            .dialer
            .ping(
                peer,
                Some(gossip_message::Payload::Ping(Ping {
                    state_sync: Some(state_sync),
                })),
            )
            .await
        {
            Ok(node_update) => {
                self.record_answer(&probe, node_update).await;
            }
            Err(e) => {
                log::warn!(
                    "Failed to connect to peer {} at {}: {}, now try ping-req",
                    peer_name,
                    peer.address,
                    e
                );
                let mut map = read_state.read().clone();
                map.retain(|k, v| {
                    k.ne(&self.self_name)
                        && probe.member_target().is_none_or(|member| k != &member.name)
                        && v.status == NodeStatus::Alive as i32
                });
                let random_nodes = get_random_values_refs(&map, 3);
                let mut reachable = false;
                for node in random_nodes {
                    log::debug!(
                        "Trying to ping-req node {}, req target: {}",
                        node.address,
                        peer_addr
                    );
                    let relay_probe = target.probe(&read_state.read(), &self.self_name);
                    let relayed = self
                        .dialer
                        .ping(node, Some(relay_probe.relay_request()))
                        .await;
                    if let Ok(node_update) = relayed {
                        if !Self::record_relayed_answer_with(
                            &self.state,
                            &self.self_name,
                            &relay_probe,
                            &node.address,
                            &node_update,
                            self.membership.as_deref(),
                        ) {
                            continue;
                        }
                        reachable = true;
                        break;
                    }
                }
                if !reachable {
                    let failed = anyhow::anyhow!(
                        "Failed to connect to peer {peer_name}: direct ping and ping-req both failed"
                    );
                    let Some(probed) = probe.live_target() else {
                        write_member(
                            &mut read_state.write(),
                            &self.self_name,
                            Write::Retire {
                                probe: &probe,
                                answered: None,
                            },
                        );
                        return Err(failed);
                    };
                    // Checked and written under one lock, so no pod end comes between
                    // them; the peers hear the verdict after.
                    let (verdict, target_nodes, changed) = {
                        let mut table = read_state.write();
                        if probe.failure_voided(&table, &self.self_name) {
                            return Err(failed);
                        }
                        let Some(entry) = table.get(peer_name) else {
                            log::debug!(
                                "Skipping failure verdict for {}: not in the membership table",
                                peer_name,
                            );
                            return Err(failed);
                        };
                        let Some(verdict) = Self::probe_verdict(entry, probed) else {
                            log::debug!(
                                "Skipping failure verdict for {}: table holds {:?} at version {} (probed {:?} at version {})",
                                peer_name,
                                status_of(entry),
                                entry.version,
                                status_of(peer),
                                peer.version,
                            );
                            return Err(failed);
                        };
                        let written =
                            write_member(&mut table, &self.self_name, Write::Peer(verdict.clone()));
                        let changed = membership_changed(written.as_ref());
                        if let Some((Some(held), entry)) = written {
                            let how = format_args!("a failed probe; was {:?}", status_of(&held));
                            log::info!("{}", member_transition_line(&entry, how));
                        }
                        let target_nodes: Vec<NodeState> = table
                            .values()
                            .filter(|v| {
                                v.name != *peer_name
                                    && v.name != self.self_name
                                    && v.status == NodeStatus::Alive as i32
                            })
                            .cloned()
                            .collect();
                        (verdict, target_nodes, changed)
                    };
                    if changed {
                        self.notify_membership_change();
                    }

                    log::info!(
                        "Broadcasting node status to {} alive nodes, new_state: {:?}",
                        target_nodes.len(),
                        verdict
                    );
                    let (success_count, total_count) = broadcast_node_states(
                        vec![verdict],
                        target_nodes,
                        None, // Use default timeout
                        Arc::clone(&self.dialer),
                    )
                    .await;
                    log::info!(
                        "Broadcast node status: {}/{} successful",
                        success_count,
                        total_count
                    );
                    return Err(failed);
                }
            }
        }

        log::debug!("Successfully connected to peer {}", peer_addr);

        Ok(())
    }

    fn is_live_peer(&self, name: &str, node: &NodeState) -> bool {
        name != self.self_name && is_live(node)
    }

    fn has_another_member(&self) -> bool {
        self.state
            .read()
            .iter()
            .any(|(name, node)| self.is_live_peer(name, node))
    }

    /// Determine if this node should initiate sync_stream connection
    /// Use lexicographic ordering to avoid duplicate connections
    fn should_initiate_connection(&self, peer_name: &str) -> bool {
        self.self_name.as_str() < peer_name
    }

    /// Spawn a task to handle sync_stream messages
    fn spawn_sync_stream_handler(
        &self,
        mut incoming_stream: tonic::Streaming<StreamMessage>,
        tx: mpsc::Sender<StreamMessage>,
        self_name: String,
        peer_name: String,
    ) -> tokio::task::JoinHandle<()> {
        let sync_connections = self.sync_connections.clone();
        let current_stream_batch = self.current_stream_batch.clone();
        let mesh_kv = self.mesh_kv.clone();

        // Log connection lifecycle: spawn
        log::debug!(
            peer = %peer_name,
            "spawn_sync_stream_handler called — spawning handler task"
        );

        // Create a span for the spawned task
        let span = tracing::info_span!(
            "sync_stream_handler",
            peer = %peer_name
        );

        #[expect(clippy::disallowed_methods, reason = "handle is returned to caller (spawn_sync_stream_handler) and stored in sync_connections map for lifecycle tracking")]
        tokio::spawn(
            async move {
                // Log active connection count at handler start
                let active_connections = sync_connections.lock().await.len();
                log::debug!(
                    peer = %peer_name,
                    active_connections,
                    "Sync stream handler started"
                );

                // This end's frame counter: every frame sent or received
                // advances it.
                let sequence = Arc::new(AtomicU64::new(0));

                // Per-peer CRDT send watermark (per-key acked versions). The
                // sender filters by it; the inbound loop advances it on CrdtAck.
                let acked: Arc<RwLock<CrdtWatermark>> =
                    Arc::new(RwLock::new(CrdtWatermark::new()));

                // Send initial heartbeat
                let heartbeat =
                    build_heartbeat(sequence.fetch_add(1, Ordering::Relaxed), &self_name);
                if tx.send(heartbeat).await.is_err() {
                    log::warn!("Failed to send initial heartbeat to {}", peer_name);
                    return;
                }

                // The periodic sender: the shared round every second, with
                // this end's round metrics around it. The peer is known from
                // the start, so every round can carry its targeted entries.
                // It also sends a heartbeat every
                // `STREAM_HEARTBEAT_INTERVAL`, which the acceptor answers, so
                // an idle stream is not closed by either end's idle timeout.
                let incremental_sender_handle = {
                    let tx_incremental = tx.clone();
                    let self_name_incremental = self_name.clone();
                    let peer_name_incremental = peer_name.clone();
                    let shared_sequence = sequence.clone();
                    let stream_batch_handle = current_stream_batch.clone();
                    let acked_incremental = acked.clone();

                    #[expect(clippy::disallowed_methods, reason = "incremental sender handle is stored and aborted when the parent sync_stream handler exits")]
                    tokio::spawn(async move {
                        let mut interval = tokio::time::interval(Duration::from_secs(1));
                        let mut sender = SenderState::default();
                        let mut last_heartbeat = tokio::time::Instant::now();

                        loop {
                            interval.tick().await;

                            if last_heartbeat.elapsed() >= STREAM_HEARTBEAT_INTERVAL {
                                last_heartbeat = tokio::time::Instant::now();
                                let heartbeat = build_heartbeat(
                                    shared_sequence.fetch_add(1, Ordering::Relaxed),
                                    &self_name_incremental,
                                );
                                if tx_incremental.send(heartbeat).await.is_err() {
                                    return;
                                }
                            }

                            let round_start = Instant::now();
                            let stream_batch = stream_batch_handle.read().clone();
                            let outcome = send_round(
                                &mut sender,
                                &stream_batch,
                                Some(&peer_name_incremental),
                                &acked_incremental,
                                &self_name_incremental,
                                &mut || shared_sequence.fetch_add(1, Ordering::Relaxed),
                                &tx_incremental,
                            );
                            if outcome == RoundOutcome::Closed {
                                log::warn!(
                                    peer = %peer_name_incremental,
                                    "stream sender: channel closed, stopping"
                                );
                                return;
                            }

                            let round_elapsed = round_start.elapsed();
                            metrics::record_sync_round_duration(
                                &peer_name_incremental,
                                round_elapsed,
                            );
                            if round_elapsed.as_millis() > 10 {
                                log::debug!(
                                    peer = %peer_name_incremental,
                                    round_ms = round_elapsed.as_millis(),
                                    "mesh sync round"
                                );
                            }
                        }
                    })
                };

                // Handle incoming messages
                let peer_arc: Arc<str> = Arc::from(peer_name.as_str());
                while let Some(msg) = next_frame(&mut incoming_stream, &peer_name).await {
                    sequence.fetch_add(1, Ordering::Relaxed);
                    let frame = handle_frame(
                        msg,
                        &peer_arc,
                        &self_name,
                        mesh_kv.as_deref(),
                        &acked,
                        &mut || sequence.fetch_add(1, Ordering::Relaxed),
                        &tx,
                    )
                    .await;
                    match frame {
                        Frame::Continue | Frame::Heartbeat => {}
                        Frame::Ack { sequence, .. } => {
                            log::trace!("Received ACK from {} (seq: {})", peer_name, sequence);
                        }
                        Frame::Nack { sequence } => {
                            log::warn!("Received NACK from {} (seq: {})", peer_name, sequence);
                        }
                        Frame::PeerMismatch => break,
                    }
                }

                incremental_sender_handle.abort();
                let _ = incremental_sender_handle.await;
                log::debug!(
                    peer = %peer_name,
                    "sync_stream_handler exited — handler dropped"
                );
            }
            .instrument(span),
        )
    }

    /// Start a sync_stream connection to a peer
    async fn start_sync_stream_connection(&self, peer: NodeState) -> Result<()> {
        let peer_name = peer.name.clone();
        let peer_addr = peer.address.clone();

        // Check if connection already exists
        {
            let connections = self.sync_connections.lock().await;
            if connections.contains_key(&peer_name) {
                log::debug!("Sync stream connection to {} already exists", peer_name);
                return Ok(());
            }
        }

        // Check if we should initiate connection (avoid duplicates)
        if !self.should_initiate_connection(&peer_name) {
            log::debug!(
                "Skipping sync_stream to {} (peer should initiate)",
                peer_name
            );
            return Ok(());
        }

        log::info!(
            "Starting sync_stream connection to peer {} at address {}",
            peer_name,
            peer_addr
        );

        // The stream runs on the channel the probes keep for the peer's
        // address, with the node's TLS identity when the mesh has one: one
        // connection per direction of a pair, reconnected by the channel
        // itself after a loss (see `dialer`).
        let addr = peer_addr.parse::<SocketAddr>().map_err(|e| {
            anyhow::anyhow!("Invalid peer address {peer_addr} for the sync stream: {e}")
        })?;
        let channel = self.dialer.channel(&peer_name, addr).await.map_err(|e| {
            log::warn!(
                "Failed to connect to peer {} for sync_stream: {}",
                peer_name,
                e
            );
            anyhow::anyhow!("Connection failed: {e}")
        })?;
        let mut client = GossipClient::new(channel)
            .max_decoding_message_size(MAX_MESSAGE_SIZE)
            .max_encoding_message_size(MAX_MESSAGE_SIZE)
            .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
            .send_compressed(tonic::codec::CompressionEncoding::Gzip);

        // Create bidirectional stream
        let (tx, rx) = mpsc::channel::<StreamMessage>(128);
        let outgoing_stream = tokio_stream::wrappers::ReceiverStream::new(rx);

        let response = client.sync_stream(outgoing_stream).await.map_err(|e| {
            log::error!("Failed to establish sync_stream with {}: {}", peer_name, e);
            anyhow::anyhow!("sync_stream RPC failed: {e}")
        })?;

        let incoming_stream = response.into_inner();

        // Spawn task to handle the bidirectional stream
        let self_name = self.self_name.clone();
        let peer_name_clone = peer_name.clone();

        let handle =
            self.spawn_sync_stream_handler(incoming_stream, tx, self_name, peer_name_clone);

        // Store the task handle
        {
            let mut connections = self.sync_connections.lock().await;
            connections.insert(peer_name.clone(), handle);
        }

        log::info!("Sync stream connection to {} established", peer_name);
        Ok(())
    }
}

// TODO: Support weighted random selection. e.g. nodes in INIT state should be more likely to be selected.
fn get_random_values_refs<K, V>(map: &BTreeMap<K, V>, k: usize) -> Vec<&V> {
    let values: Vec<&V> = map.values().collect();

    if k >= values.len() {
        let mut all_values = values;
        all_values.shuffle(&mut rand::rng());
        return all_values;
    }

    let mut rng = rand::rng();

    values.sample(&mut rng, k).copied().collect()
}

/// What one round's dial of a peer came to (see
/// `GossipController::dial_with_backoff`).
#[derive(Debug)]
enum DialOutcome {
    /// The peer answered; its retry state is reset.
    Connected,
    /// The join peer answered without adding a live member. Its backoff still applies.
    JoinPeerAlone { next_delay: Duration },
    /// The dial failed; the attempt is recorded and the next one waits
    /// `next_delay`.
    Failed {
        error: anyhow::Error,
        attempt: u32,
        next_delay: Duration,
    },
    /// No dial during backoff. The round reports the full `next_delay`,
    /// even when part of it has elapsed.
    BackingOff { next_delay: Duration },
}

/// Exponential backoff calculator used by the per-peer reconnect loop.
#[derive(Debug, Clone)]
struct ExponentialBackoff {
    initial_delay: Duration,
    max_delay: Duration,
    multiplier: f64,
}

impl ExponentialBackoff {
    fn new(initial_delay: Duration, max_delay: Duration, multiplier: f64) -> Self {
        Self {
            initial_delay,
            max_delay,
            multiplier,
        }
    }

    /// Delay for attempt number (0-indexed).
    fn delay_for_attempt(&self, attempt: u32) -> Duration {
        let max_delay_secs = self.max_delay.as_secs_f64();
        let delay_secs = self.initial_delay.as_secs_f64()
            * self.multiplier.powi(attempt.min(i32::MAX as u32) as i32);
        // Guard against f64 overflow to infinity which would panic in
        // Duration::from_secs_f64.
        let capped = if delay_secs.is_finite() && delay_secs >= 0.0 {
            delay_secs.min(max_delay_secs)
        } else {
            max_delay_secs
        };
        Duration::from_secs_f64(capped)
    }
}

impl Default for ExponentialBackoff {
    fn default() -> Self {
        Self::new(Duration::from_secs(1), Duration::from_secs(60), 2.0)
    }
}

/// Per-peer reconnect state tracker with exponential backoff. Owned
/// by the controller's `HashMap<PeerKey, RetryManager>` and only
/// touched on the controller's task, so plain `&mut self` mutation
/// is sufficient — no interior mutability needed.
#[derive(Debug, Default)]
struct RetryManager {
    backoff: ExponentialBackoff,
    last_attempt: Option<Instant>,
    attempt_count: u32,
}

impl RetryManager {
    /// Whether enough time has elapsed since the last attempt to retry.
    /// `attempt_count` counts *completed* attempts; the next retry's
    /// delay slot is therefore the zero-indexed `attempt_count - 1`.
    fn should_retry(&self) -> bool {
        match self.last_attempt {
            Some(last_attempt) => last_attempt.elapsed() >= self.next_delay(),
            None => true,
        }
    }

    fn record_attempt(&mut self) {
        self.last_attempt = Some(Instant::now());
        self.attempt_count = self.attempt_count.saturating_add(1);
    }

    /// Reset on successful connection.
    fn reset(&mut self) {
        self.last_attempt = None;
        self.attempt_count = 0;
    }

    fn attempt_count(&self) -> u32 {
        self.attempt_count
    }

    fn next_delay(&self) -> Duration {
        // `attempt_count` counts completed attempts; the upcoming retry
        // is in the zero-indexed slot one below it.
        self.backoff
            .delay_for_attempt(self.attempt_count.saturating_sub(1))
    }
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

#[cfg(test)]
impl GossipController {
    pub(crate) fn record_in_table(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        node_update: &NodeUpdate,
    ) -> Option<NodeState> {
        Self::record_in_table_with(state, self_name, probe, node_update, None)
    }

    pub(crate) fn record_relayed_answer(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        relay_address: &str,
        node_update: &NodeUpdate,
    ) -> bool {
        Self::record_relayed_answer_with(state, self_name, probe, relay_address, node_update, None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/gossip_controller/retry_manager_tests.rs"]
mod retry_manager_tests;

#[cfg(test)]
#[path = "../tests/unit/gossip_controller/dial_tests.rs"]
mod dial_tests;

#[cfg(test)]
#[path = "../tests/unit/gossip_controller/heartbeat_tests.rs"]
mod heartbeat_tests;
