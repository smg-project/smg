use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::Future,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::Result;
use futures::{future::BoxFuture, StreamExt};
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

struct JoinState {
    unprobed: HashSet<usize>,
    unjoined: HashSet<usize>,
    cursor: usize,
}

impl JoinState {
    fn new(count: usize) -> Self {
        let all: HashSet<usize> = (0..count).collect();
        Self {
            unprobed: all.clone(),
            unjoined: all,
            cursor: 0,
        }
    }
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

pub(crate) const ROUND_PERIOD: Duration = Duration::from_secs(1);
/// A common resolver asks its second server only after 5 s.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);
/// End-to-end bound on join pings, probes during initial peer search, and status broadcasts.
const PING_TIMEOUT: Duration = Duration::from_secs(3);
/// How many addresses of one name are dialed at a time, so that a dead one delays few others.
const NAME_DIALS: usize = 8;

type LookUp = dyn Fn(String) -> BoxFuture<'static, Result<Vec<SocketAddr>>> + Send + Sync;

async fn look_up(name: String) -> Result<Vec<SocketAddr>> {
    let found = tokio::time::timeout(LOOKUP_TIMEOUT, tokio::net::lookup_host(name));
    Ok(found.await??.collect())
}

/// The per-node event loop driver, one per mesh node.
pub struct GossipController {
    state: ClusterState,
    self_name: String,
    self_addr: SocketAddr,
    init_peers: Vec<SocketAddr>,
    /// The `host:port` join peers, sought beside the rounds.
    init_peer_names: Vec<String>,
    literals_sought: AtomicBool,
    names_unsought: AtomicUsize,
    look_up: Box<LookUp>,
    dialer: Arc<Dialer>,
    peers_sought: Arc<AtomicBool>,
    all_peers_sought: Arc<AtomicBool>,
    sync_connections: Arc<Mutex<HashMap<String, tokio::task::JoinHandle<()>>>>,
    current_stream_batch: Arc<RwLock<Arc<RoundBatch>>>,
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
        // A join peer is compared with addresses parsed from text, which have no IPv6 flow label.
        let mut init_peers = init_peers;
        for peer in &mut init_peers {
            if let SocketAddr::V6(peer) = peer {
                peer.set_flowinfo(0);
            }
        }
        let literals_sought = AtomicBool::new(init_peers.is_empty());
        Self {
            state,
            self_name: self_name.to_string(),
            self_addr,
            peers_sought,
            all_peers_sought: Arc::new(AtomicBool::new(false)),
            init_peers,
            init_peer_names: Vec::new(),
            literals_sought,
            names_unsought: AtomicUsize::new(0),
            look_up: Box::new(|name| Box::pin(look_up(name))),
            dialer,
            sync_connections: Arc::new(Mutex::new(HashMap::new())),
            current_stream_batch: Arc::new(RwLock::new(Arc::new(RoundBatch::default()))),
            mesh_kv: None,
            membership: None,
        }
    }

    pub fn with_mesh_kv(mut self, mesh_kv: Arc<MeshKV>) -> Self {
        self.mesh_kv = Some(mesh_kv);
        self
    }

    pub(crate) fn with_init_peer_names(mut self, names: Vec<String>) -> Self {
        self.names_unsought = AtomicUsize::new(names.len());
        self.init_peer_names = names;
        self
    }

    pub(crate) fn with_all_peers_sought(mut self, all_peers_sought: Arc<AtomicBool>) -> Self {
        self.all_peers_sought = all_peers_sought;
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

    /// The slot holding each round's drained stream batch; server-side handlers read it to send
    /// the entries the controller's senders send.
    pub fn current_stream_batch(&self) -> Arc<RwLock<Arc<RoundBatch>>> {
        self.current_stream_batch.clone()
    }

    #[instrument(fields(name = %self.self_name), skip(self, signal))]
    pub async fn event_loop(self, signal: watch::Receiver<bool>) -> Result<()> {
        self.literals_sought
            .store(self.init_peers.is_empty(), Ordering::SeqCst);
        let mut stop = signal.clone();
        let seek_names = async {
            let names = self.init_peer_names.iter().map(|name| self.seek_name(name));
            tokio::select! {
                biased;
                _ = stop.changed() => {}
                _ = futures::future::join_all(names) => {}
            }
        };
        let (ended, ()) = tokio::join!(self.rounds(signal), seek_names);
        ended
    }

    /// Looks a name up again and again, and pings each address found that no confirmed member holds.
    async fn seek_name(&self, name: &str) {
        let mut retry = RetryManager::default();
        loop {
            match (self.look_up)(name.to_owned()).await {
                Ok(found) => {
                    let pings = futures::stream::iter(found);
                    let ping = |addr| self.introduce(name, addr);
                    pings.for_each_concurrent(NAME_DIALS, ping).await;
                }
                Err(e) => self.log_failed_seek(&format!("Failed to look up join peer {name}: {e}")),
            }
            if retry.attempt_count() == 0 {
                self.names_unsought.fetch_sub(1, Ordering::SeqCst);
                self.end_seeking();
            }
            retry.record_attempt();
            tokio::time::sleep(retry.next_delay()).await;
        }
    }

    /// Only records who answers: the rounds alone open streams, so no member gets two.
    async fn introduce(&self, name: &str, addr: SocketAddr) {
        let node = NodeState {
            name: name.to_owned(),
            address: addr.to_string(),
            ..Default::default()
        };
        let (probe, state_sync) = {
            let table = self.state.read();
            if self.probe_sockets(&table).any(|(held, address)| {
                held.name != self.self_name && is_confirmed(held) && address.parse() == Ok(addr)
            }) {
                return;
            }
            let probe = Probe::join(&node, &table, &self.self_name);
            (probe, Some(Probe::state_sync(&table, &self.self_name)))
        };
        let ping = gossip_message::Payload::Ping(Ping { state_sync });
        match tokio::time::timeout(PING_TIMEOUT, self.dialer.ping(&node, Some(ping))).await {
            Ok(Ok(answer)) => {
                let (state, membership) = (&self.state, self.membership.as_deref());
                let (recorded, _) =
                    Self::record_in_table_with(state, &self.self_name, &probe, &answer, membership);
                if recorded.is_some() {
                    self.end_seeking();
                }
            }
            Ok(Err(e)) => self.log_failed_seek(&format!("Failed to dial {name} at {addr}: {e}")),
            Err(_) => self.log_failed_seek(&format!(
                "Failed to dial {name} at {addr}: no answer within {PING_TIMEOUT:?}"
            )),
        }
    }

    fn log_failed_seek(&self, failed: &str) {
        if self.has_another_member() {
            log::debug!("{failed}");
        } else {
            log::warn!("{failed}");
        }
    }

    async fn rounds(&self, mut signal: watch::Receiver<bool>) -> Result<()> {
        let mut round: u64 = 0;
        let mut retry_managers = HashMap::new();
        let mut join = JoinState::new(self.init_peers.len());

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
                    let targets = self.round_targets(&mut join);
                    if join.unprobed.is_empty() {
                        self.literals_sought.store(true, Ordering::SeqCst);
                        self.end_seeking();
                    }
                    let Some(target) =
                        self.peer_to_dial(&targets, probe_round, &mut join, &retry_managers)
                    else {
                        self.end_seeking();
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
                    self.seek(&mut join, &target, &outcome);
                    let peer = &target.node;
                    match outcome {
                        DialOutcome::Connected { .. } => {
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
                            let msg = format!(
                                "Error connecting to peer {} (attempt {}): {}. Next retry in {:?}",
                                peer.name, attempt, error, next_delay
                            );
                            if matches!(target.key, PeerKey::Join(_))
                                && attempt > 1
                                && self.has_another_member()
                            {
                                log::debug!("{msg}");
                            } else {
                                log::warn!("{msg}");
                            }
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

    /// `unprobed` tracks each join peer's first dial for `peers_sought`; `unjoined` keeps entries
    /// that have not answered live (or as this node while another is live), nor held a confirmed
    /// member. One live member can supply the whole table even before the last join peer answers.
    fn seek(&self, join: &mut JoinState, peer: &DialTarget, outcome: &DialOutcome) {
        if let Ok(socket) = peer.node.address.parse::<SocketAddr>() {
            if !matches!(outcome, DialOutcome::BackingOff { .. }) {
                join.unprobed
                    .retain(|&index| self.init_peers.get(index) != Some(&socket));
            }
            if matches!(outcome, DialOutcome::Connected { live: true }) {
                join.unjoined
                    .retain(|&index| self.init_peers.get(index) != Some(&socket));
            }
        }
        self.literals_sought
            .store(join.unprobed.is_empty(), Ordering::SeqCst);
        self.end_seeking();
    }

    fn end_seeking(&self) {
        let all_sought = self.literals_sought.load(Ordering::SeqCst)
            && self.names_unsought.load(Ordering::SeqCst) == 0;
        let first = (all_sought || self.has_another_member())
            && !self.peers_sought.swap(true, Ordering::AcqRel);
        let all = all_sought && !self.all_peers_sought.swap(true, Ordering::AcqRel);
        if first || all {
            self.notify_membership_change();
        }
    }

    /// No join dial for an entry at a confirmed member's probe socket, the table's or a ready pod's.
    /// Returns the round's targets, read under the same guard.
    fn round_targets(&self, join: &mut JoinState) -> BTreeMap<String, NodeState> {
        let table = self.state.read();
        let is_held = |index: usize| {
            let peer = self.init_peers.get(index);
            self.probe_sockets(&table).any(|(held, address)| {
                held.name != self.self_name
                    && is_confirmed(held)
                    && address.parse().ok().as_ref() == peer
            })
        };
        join.unjoined.retain(|&index| !is_held(index));
        join.unprobed.retain(|index| join.unjoined.contains(index));
        self.targets_in(&table)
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

    fn targets_in(&self, table: &BTreeMap<String, NodeState>) -> BTreeMap<String, NodeState> {
        let mut targets = BTreeMap::new();
        for (held, address) in self.probe_sockets(table) {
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

    /// A join peer in `unprobed` comes first: a live member may hold nobody of its mesh. Later
    /// join retries take even rounds, skipping peers in backoff so live members stay probed.
    fn peer_to_dial(
        &self,
        targets: &BTreeMap<String, NodeState>,
        round: u64,
        join: &mut JoinState,
        retry_managers: &HashMap<PeerKey, RetryManager>,
    ) -> Option<DialTarget> {
        let count = self.init_peers.len();
        let alternate = !targets.is_empty()
            && count > 0
            && targets
                .iter()
                .all(|(name, node)| !self.is_live_peer(name, node));
        let even = round.is_multiple_of(2);
        let ready = |index: usize| {
            retry_managers
                .get(&PeerKey::Join(index))
                .is_none_or(RetryManager::should_retry)
        };
        let undialed = (!alternate || even)
            .then(|| join.unprobed.iter().copied().filter(|&i| ready(i)).min())
            .flatten();
        let scan = |eligible: &dyn Fn(usize) -> bool| {
            (0..count)
                .map(|step| (join.cursor + step) % count)
                .find(|&i| eligible(i) && ready(i))
        };
        let index = if count == 0 {
            None
        } else {
            undialed.or_else(|| {
                if targets.is_empty() {
                    scan(&|_| true).or(Some(join.cursor % count))
                } else if !even {
                    None
                } else if alternate {
                    scan(&|_| true)
                } else {
                    scan(&|i| join.unjoined.contains(&i))
                }
            })
        };
        if let Some(index) = index {
            let target = self.init_peers.get(index).map(|init_peer| DialTarget {
                key: PeerKey::Join(index),
                node: NodeState {
                    name: join_peer_name(index),
                    address: init_peer.to_string(),
                    status: NodeStatus::Suspected as i32,
                    version: 1,
                    metadata: HashMap::new(),
                },
            })?;
            join.cursor = (index + 1) % count;
            return Some(target);
        }
        let random_nodes = get_random_values_refs(targets, 1);
        random_nodes
            .first()
            .map(|&node| DialTarget::member(node.clone()))
    }

    /// Keep channels and retry timers for join peers and possible restarts even when absent from
    /// the membership table, or their backoff would reset every minute.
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

    /// Drains destructively, exactly once per round, into the slot the per-peer senders read.
    fn collect_stream_batch(&self) {
        if let Some(mesh_kv) = &self.mesh_kv {
            let stream_batch = mesh_kv.collect_round_batch();
            *self.current_stream_batch.write() = Arc::new(stream_batch);
        }
    }

    /// A successful dial resets the backoff unless a join peer leaves this node alone (e.g. this
    /// node itself or a concurrent departure), so the attempt counts or it is dialled every round.
    async fn dial_with_backoff<F, Fut>(
        retry_managers: &mut HashMap<PeerKey, RetryManager>,
        peer: &PeerKey,
        connect: F,
        has_another_member: impl FnOnce() -> bool,
    ) -> DialOutcome
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<DialResult>>,
    {
        let retry_manager = retry_managers.entry(peer.clone()).or_default();
        if !retry_manager.should_retry() {
            return DialOutcome::BackingOff {
                next_delay: retry_manager.next_delay(),
            };
        }
        match connect().await {
            Ok(result) => {
                let live = if matches!(peer, PeerKey::Join(_)) {
                    if !has_another_member() {
                        retry_manager.record_attempt();
                        return DialOutcome::JoinPeerAlone {
                            next_delay: retry_manager.next_delay(),
                        };
                    }
                    result != DialResult::Other
                } else {
                    match result {
                        DialResult::Live => true,
                        DialResult::SelfAlive => has_another_member(),
                        DialResult::Other => false,
                    }
                };
                retry_manager.reset();
                DialOutcome::Connected { live }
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

    /// Returns `None` for statuses other than `Alive` and `Leaving`, this node, a stale socket or a
    /// stale reply under the answering name; the boolean marks a fresh `Alive` reply from this node.
    fn record_in_table_with(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        node_update: &NodeUpdate,
        membership: Option<&watch::Sender<u64>>,
    ) -> (Option<NodeState>, bool) {
        let mut changed = false;
        let (recorded, self_alive) = {
            let mut table = state.write();
            let self_alive = node_update.name == self_name
                && node_update.status() == NodeStatus::Alive
                && probe.accepts(&table, self_name, node_update);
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
            (recorded, self_alive)
        };
        if changed {
            if let Some(tx) = membership {
                notify_membership(tx);
            }
        }
        let Some((held, entry)) = recorded else {
            return (None, self_alive);
        };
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
        (Some(entry), self_alive)
    }

    /// A live member must answer under its own name because another node may now hold the old
    /// address.
    fn record_relayed_answer_with(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        relay_address: &str,
        node_update: &NodeUpdate,
        membership: Option<&watch::Sender<u64>>,
    ) -> Option<DialResult> {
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
            return None;
        }
        log::debug!("Received NodeUpdate through the relay: {:?}", node_update);
        let (recorded, self_alive) =
            Self::record_in_table_with(state, self_name, probe, node_update, membership);
        Some(
            if recorded.is_some_and(|entry| status_of(&entry) == NodeStatus::Alive) {
                DialResult::Live
            } else if self_alive {
                DialResult::SelfAlive
            } else {
                DialResult::Other
            },
        )
    }

    async fn record_answer(&self, probe: &Probe<'_>, node_update: NodeUpdate) -> DialResult {
        log::debug!("Received NodeUpdate from peer: {:?}", node_update);
        let (recorded, self_alive) = Self::record_in_table_with(
            &self.state,
            &self.self_name,
            probe,
            &node_update,
            self.membership.as_deref(),
        );
        let Some(updated_peer) = recorded else {
            return if self_alive {
                DialResult::SelfAlive
            } else {
                DialResult::Other
            };
        };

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
            }
            return DialResult::Live;
        }
        DialResult::Other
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

    async fn bounded_ping(
        &self,
        peer: &NodeState,
        payload: Option<gossip_message::Payload>,
        bound: bool,
    ) -> Result<NodeUpdate, tonic::Status> {
        let ping = self.dialer.ping(peer, payload);
        if bound {
            match tokio::time::timeout(PING_TIMEOUT, ping).await {
                Ok(result) => result,
                Err(_) => Err(tonic::Status::deadline_exceeded(format!(
                    "no answer within {PING_TIMEOUT:?}"
                ))),
            }
        } else {
            ping.await
        }
    }

    async fn connect_to_peer(&self, target: &DialTarget) -> Result<DialResult> {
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
        let payload = Some(gossip_message::Payload::Ping(Ping {
            state_sync: Some(state_sync),
        }));
        let bound =
            matches!(target.key, PeerKey::Join(_)) || !self.literals_sought.load(Ordering::Acquire);
        let ping = self.bounded_ping(peer, payload, bound).await;
        let result = match ping {
            Ok(node_update) => {
                let answered = node_update.name.clone();
                let status = node_update.status();
                let result = self.record_answer(&probe, node_update).await;
                if matches!(target.key, PeerKey::Join(_)) && result == DialResult::Other {
                    return Err(anyhow::anyhow!(
                        "Join peer {peer_name} at {peer_addr} answered as {answered} ({status:?}), not recorded live"
                    ));
                }
                result
            }
            Err(e) => {
                if matches!(target.key, PeerKey::Join(_)) {
                    return Err(anyhow::anyhow!(
                        "Failed to dial join peer {peer_name} at {peer_addr}: {e}"
                    ));
                }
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
                let mut relayed_result = None;
                for node in random_nodes {
                    log::debug!(
                        "Trying to ping-req node {}, req target: {}",
                        node.address,
                        peer_addr
                    );
                    let relay_probe = target.probe(&read_state.read(), &self.self_name);
                    let relayed = self
                        .bounded_ping(node, Some(relay_probe.relay_request()), bound)
                        .await;
                    if let Ok(node_update) = relayed {
                        let Some(result) = Self::record_relayed_answer_with(
                            &self.state,
                            &self.self_name,
                            &relay_probe,
                            &node.address,
                            &node_update,
                            self.membership.as_deref(),
                        ) else {
                            continue;
                        };
                        relayed_result = Some(result);
                        break;
                    }
                }
                if relayed_result.is_none() {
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
                relayed_result.unwrap_or(DialResult::Other)
            }
        };

        log::debug!("Successfully connected to peer {}", peer_addr);

        Ok(result)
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

    /// The lexicographically lower name dials, which avoids duplicate connections.
    fn should_initiate_connection(&self, peer_name: &str) -> bool {
        self.self_name.as_str() < peer_name
    }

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

        log::debug!(
            peer = %peer_name,
            "spawn_sync_stream_handler called — spawning handler task"
        );

        let span = tracing::info_span!(
            "sync_stream_handler",
            peer = %peer_name
        );

        #[expect(clippy::disallowed_methods, reason = "handle is returned to caller (spawn_sync_stream_handler) and stored in sync_connections map for lifecycle tracking")]
        tokio::spawn(
            async move {
                let active_connections = sync_connections.lock().await.len();
                log::debug!(
                    peer = %peer_name,
                    active_connections,
                    "Sync stream handler started"
                );

                let sequence = Arc::new(AtomicU64::new(0));

                let acked: Arc<RwLock<CrdtWatermark>> =
                    Arc::new(RwLock::new(CrdtWatermark::new()));

                let heartbeat =
                    build_heartbeat(sequence.fetch_add(1, Ordering::Relaxed), &self_name);
                if tx.send(heartbeat).await.is_err() {
                    log::warn!("Failed to send initial heartbeat to {}", peer_name);
                    return;
                }

                // The periodic sender also sends a heartbeat every `STREAM_HEARTBEAT_INTERVAL`,
                // which the acceptor answers, so neither end's idle timeout closes an idle stream.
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

    async fn start_sync_stream_connection(&self, peer: NodeState) -> Result<()> {
        let peer_name = peer.name.clone();
        let peer_addr = peer.address.clone();

        {
            let connections = self.sync_connections.lock().await;
            if connections.contains_key(&peer_name) {
                log::debug!("Sync stream connection to {} already exists", peer_name);
                return Ok(());
            }
        }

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

        let (tx, rx) = mpsc::channel::<StreamMessage>(128);
        let outgoing_stream = tokio_stream::wrappers::ReceiverStream::new(rx);

        let response = client.sync_stream(outgoing_stream).await.map_err(|e| {
            log::error!("Failed to establish sync_stream with {}: {}", peer_name, e);
            anyhow::anyhow!("sync_stream RPC failed: {e}")
        })?;

        let incoming_stream = response.into_inner();

        let self_name = self.self_name.clone();
        let peer_name_clone = peer_name.clone();

        let handle =
            self.spawn_sync_stream_handler(incoming_stream, tx, self_name, peer_name_clone);

        {
            let mut connections = self.sync_connections.lock().await;
            connections.insert(peer_name.clone(), handle);
        }

        log::info!("Sync stream connection to {} established", peer_name);
        Ok(())
    }
}

// TODO: Support weighted random selection, e.g. nodes in INIT state picked more often.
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DialResult {
    Live,
    SelfAlive,
    Other,
}

#[derive(Debug)]
enum DialOutcome {
    /// The peer answered; its retry state is reset. `live` is true for an accepted `Alive` reply,
    /// or this node's own fresh `Alive` word while another member is live.
    Connected { live: bool },
    /// The join peer answered without adding a live member. Its backoff still applies.
    JoinPeerAlone { next_delay: Duration },
    Failed {
        error: anyhow::Error,
        attempt: u32,
        next_delay: Duration,
    },
    /// The round reports the full `next_delay`, even when part of it has elapsed.
    BackingOff { next_delay: Duration },
}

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

    fn delay_for_attempt(&self, attempt: u32) -> Duration {
        let max_delay_secs = self.max_delay.as_secs_f64();
        let delay_secs = self.initial_delay.as_secs_f64()
            * self.multiplier.powi(attempt.min(i32::MAX as u32) as i32);
        // Guard against f64 overflow to infinity, which would panic in Duration::from_secs_f64.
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

#[derive(Debug, Default)]
struct RetryManager {
    backoff: ExponentialBackoff,
    last_attempt: Option<Instant>,
    attempt_count: u32,
}

impl RetryManager {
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

/// `timeout` (3 s when `None`) bounds each dial, not the wait for all of them; returns
/// `(success_count, total_count)`.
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

    let deadline = timeout.unwrap_or(PING_TIMEOUT);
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
        Self::record_in_table_with(state, self_name, probe, node_update, None).0
    }

    pub(crate) fn record_relayed_answer(
        state: &ClusterState,
        self_name: &str,
        probe: &Probe<'_>,
        relay_address: &str,
        node_update: &NodeUpdate,
    ) -> bool {
        Self::record_relayed_answer_with(state, self_name, probe, relay_address, node_update, None)
            .is_some()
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
