//! `WorkerSyncAdapter` publishes shareable local workers under `worker:{worker_id}`.
//! Imports belong to their peers. Local puts also notify subscribers, but the registry
//! ignores mesh health updates for locally owned workers.
//!
//! Only the owner tombstones its keys. Mesh names must be unique or two nodes could
//! tombstone each other's keys. Discovery can claim an import under its ID, so two nodes
//! may publish that ID in turn. If the key still names a returning node and that node
//! tombstones it as an orphan, imports can disappear until the other publisher sees
//! the tombstone and republishes its shared worker.
//!
//! Gossip can precede startup registration. After a crash this node can import its own
//! old key and claim the same ID at startup. If it never registers the endpoint again,
//! the key escapes both `is_own_orphan` and the outbound publication history. While the
//! owner is live, the `Mesh` import can persist here and on peers. It can route while
//! probes pass. Failed probes mark it `Failed` without removing it, and it can import
//! again after restart. Cleanup of unclaimed keys would have to wait for startup
//! registrations to finish.
//!
//! Tombstone metadata accumulates per removal. Collection requires causal stability
//! because expiring tombstones by age could resurrect deleted keys.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
    time::Duration,
};

use parking_lot::Mutex;
use smg_mesh::{gossip::NodeStatus, ClusterState, CrdtNamespace, WorkerState};
use smg_service_discovery::DISCOVERY_ID_LABEL;
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        endpoint::{endpoint_key, Endpoint, EndpointKey},
    },
    inference_pool::is_inference_pool_spec,
    registry::{event::WorkerEvent, RemoteWorkerState, WorkerId, WorkerOrigin},
};
use tokio::{sync::broadcast, time::Instant};
use tracing::{debug, info, warn};

use crate::routers::common::snapshot::WorkerRegistry;

const PREFIX: &str = "worker:";

const RECONCILE_INTERVAL: Duration = Duration::from_secs(30);

/// The grace outlasts gossip suspicion but fits within one `RECONCILE_INTERVAL`.
/// A peer still gone one full interval after first observation counts as dead.
const DEAD_OWNER_GRACE: Duration = Duration::from_secs(20);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnerLiveness {
    /// Includes this node, unknown peers and empty owner names from legacy records.
    Live,
    /// During a brief `Down` or `Leaving` spell, keep imports without refreshing health
    /// and skip new imports even at startup. The next pass can import if the owner returns.
    GoneWithinGrace,
    /// `Down` or `Leaving` for at least `DEAD_OWNER_GRACE`.
    Dead,
}

const RETIRED_ENDPOINTS_CAP: usize = 4096;

pub struct WorkerSyncAdapter {
    workers: Arc<CrdtNamespace>,
    worker_registry: Arc<WorkerRegistry>,
    node_name: String,
    cluster_state: ClusterState,
    down_since: Mutex<HashMap<String, Instant>>,
    retired: Mutex<RetiredEndpoints>,
}

/// Keep the URL and optional provider instance ID for retirement even after removal erases the
/// worker's origin or broadcast lag loses the event.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Published {
    url: String,
    instance: Option<String>,
}

#[derive(PartialEq, Eq)]
enum Publication {
    Shared,
    Private,
    HostLocal,
    NoLocalWorker,
}

// Private claims include scheme and rank. Endpoint retirement covers all spellings.
#[derive(Clone, PartialEq, Eq, Hash)]
enum RetiredAddress {
    Registration(Endpoint, Option<usize>),
    Endpoint(EndpointKey),
}

impl RetiredAddress {
    fn registration(url: &str) -> Option<Self> {
        let (endpoint, rank) = Endpoint::parse_with_rank(url).ok()?;
        Some(Self::Registration(endpoint, rank))
    }

    fn matching(url: &str) -> impl Iterator<Item = Self> {
        Endpoint::parse_with_rank(url)
            .into_iter()
            .flat_map(|(endpoint, rank)| {
                let all = Self::Endpoint(endpoint.key());
                [Self::Registration(endpoint, rank), all]
            })
    }
}

/// Past [`RETIRED_ENDPOINTS_CAP`] the oldest retirements are dropped.
#[derive(Default)]
struct RetiredEndpoints {
    entries: HashMap<RetiredAddress, RetiredEndpoint>,
    order: VecDeque<RetiredAddress>,
}

#[derive(Debug)]
struct RetiredEndpoint {
    instance: Option<String>,
    logged: bool,
}

impl std::fmt::Debug for WorkerSyncAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerSyncAdapter")
            .field("prefix", &self.workers.prefix())
            .field("node_name", &self.node_name)
            .finish_non_exhaustive()
    }
}

impl WorkerSyncAdapter {
    /// Use this node's mesh server name as the owner. `cluster_state` supplies owner liveness.
    /// Panics on an empty name or a prefix other than `worker:`.
    pub fn new(
        workers: Arc<CrdtNamespace>,
        worker_registry: Arc<WorkerRegistry>,
        node_name: String,
        cluster_state: ClusterState,
    ) -> Arc<Self> {
        assert_eq!(
            workers.prefix(),
            PREFIX,
            "WorkerSyncAdapter requires a namespace scoped to `{PREFIX}`",
        );
        assert!(
            !node_name.is_empty(),
            "WorkerSyncAdapter requires a non-empty node name"
        );
        Arc::new(Self {
            workers,
            worker_registry,
            node_name,
            cluster_state,
            down_since: Mutex::new(HashMap::new()),
            retired: Mutex::new(RetiredEndpoints::default()),
        })
    }

    /// Subscribe to registry events before the initial resync to cover registrations between
    /// the scan and the publish loop. Subscribe to the store before backfilling existing
    /// keys, which may receive no further writes.
    ///
    /// Drain live events concurrently with the caller's backfill. The bounded `try_send`
    /// can lose updates if backfill blocks the receiver. URL deduplication makes replay of
    /// the same state safe.
    pub fn start(self: &Arc<Self>) {
        let events = self.worker_registry.subscribe_events();
        let outbound = Arc::clone(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "publish loop runs for the adapter's lifetime, which is the process lifetime; the task holds the registry alive, so the Closed arm is defensive only"
        )]
        tokio::spawn(async move {
            outbound.run_outbound(events).await;
        });

        let reconcile = Arc::clone(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "reconcile task runs for the adapter's lifetime, which is the process lifetime"
        )]
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(RECONCILE_INTERVAL);
            // Skip the immediate tick because `start` already backfills.
            interval.tick().await;
            loop {
                interval.tick().await;
                reconcile.reconcile_once();
            }
        });

        let this = Arc::clone(self);
        let mut sub = self.workers.subscribe("");
        #[expect(
            clippy::disallowed_methods,
            reason = "subscription task ends automatically when the mesh KV drops and closes the channel; no handle needed"
        )]
        tokio::spawn(async move {
            while let Some((key, _snapshot)) = sub.receiver.recv().await {
                let Some(worker_id) = key.strip_prefix(PREFIX).filter(|s| !s.is_empty()) else {
                    warn!(key, "worker: subscription yielded unexpected key shape");
                    continue;
                };
                if let Some(url) = this.sync_key_from_store(&key, worker_id) {
                    this.reimport_endpoint(&url);
                }
            }
            debug!("WorkerSyncAdapter subscription closed");
        });
        self.backfill_existing();
    }

    fn backfill_existing(&self) {
        self.refresh_membership();
        let keys = self.workers.keys("");
        self.worker_registry
            .batch_membership(keys.len(), || self.backfill_keys(keys));
    }

    /// Process dead owners first. Otherwise a live key for the same URL could refresh an
    /// import just before its removal, leaving the URL vacant until the next pass.
    /// Use `sync_key_from_store` for the remaining keys so a tombstone can supersede the scan.
    fn backfill_keys(&self, keys: impl IntoIterator<Item = String>) {
        let mut live = Vec::new();
        for key in keys {
            let Some(worker_id) = key.strip_prefix(PREFIX).filter(|s| !s.is_empty()) else {
                warn!(key, "worker: backfill yielded unexpected key shape");
                continue;
            };
            let worker_id = worker_id.to_string();
            match self
                .workers
                .get(&key)
                .map(|bytes| decode_worker_state(&bytes))
            {
                Some(Ok(state)) if self.owner_liveness(&state.owner) == OwnerLiveness::Dead => {
                    self.drop_dead_owner_import(&state);
                }
                _ => live.push((key, worker_id)),
            }
        }
        for (key, worker_id) in live {
            self.sync_key_from_store(&key, &worker_id);
        }
    }

    /// Recover missed puts and tombstones, including startup bursts. Merging the same CRDT
    /// operation again does not repeat a dropped notification. Handle missing keys before
    /// backfill so another publisher can refill the URL in this pass.
    fn reconcile_once(&self) {
        self.refresh_membership();
        // Reuse one key scan for backfill without cloning values to test membership.
        let live: HashSet<String> = self.workers.keys("").into_iter().collect();
        let registered = self.worker_registry.get_all_with_ids();
        let writes = live.len() + registered.len();
        self.worker_registry.batch_membership(writes, || {
            for (id, worker) in registered {
                let key = format!("{PREFIX}{}", id.as_str());
                if live.contains(&key) {
                    continue;
                }
                // A local-only worker has no key to restore.
                if matches!(
                    self.publication(&id, &worker),
                    Publication::Private | Publication::HostLocal
                ) {
                    continue;
                }
                self.sync_key_from_store(&key, id.as_str());
            }
            self.backfill_keys(live);
        });
    }

    /// Read the store because a queued snapshot could revive a removed worker or regress health.
    /// An import adopts the publisher's ID, so a tombstone removes only that ID's import.
    /// Without a following backfill, the caller should try `reimport_endpoint` on the
    /// returned URL.
    fn sync_key_from_store(&self, key: &str, worker_id: &str) -> Option<String> {
        match self.workers.get(key) {
            Some(bytes) => {
                self.apply_incoming(worker_id, &bytes);
                None
            }
            None => {
                let id = WorkerId::from_string(worker_id.to_string());
                // A foreign tombstone or lost publication can leave a shared worker delisted
                // on peers until its next status change. Reassert it immediately.
                if let Some(worker) = self.worker_registry.get(&id) {
                    if self.publication(&id, &worker) == Publication::Shared {
                        warn!(
                            worker_id,
                            "re-publishing locally-owned worker after foreign tombstone"
                        );
                        self.on_worker_changed(
                            worker_id,
                            &worker_state_of(&id, &worker, &self.node_name),
                        );
                        return None;
                    }
                }
                match self.worker_registry.remove_remote(&id) {
                    Some(worker) => {
                        info!(worker_id, "removed worker on remote tombstone");
                        Some(worker.url().to_owned())
                    }
                    None => {
                        debug!(worker_id, "ignored tombstone (unknown id)");
                        None
                    }
                }
            }
        }
    }

    /// Try to refill a vacated URL before the next reconcile pass. On restart or with several
    /// publishers, another key may have arrived first and only refreshed the old import's
    /// health. Rebinding to the new ID lets its later tombstone reach the import.
    fn reimport_endpoint(&self, url: &str) {
        for key in self.workers.keys("") {
            let Some(worker_id) = key.strip_prefix(PREFIX).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(state) = self
                .workers
                .get(&key)
                .and_then(|bytes| decode_worker_state(&bytes).ok())
                .filter(|state| state.url == url)
            else {
                continue;
            };
            self.apply_state(worker_id, state);
            if self.worker_registry.get_by_url(url).is_some() {
                return;
            }
        }
    }

    /// A key left by a crash is ours to retire only if it names this node, no worker here
    /// holds its ID and a `Local` worker holds its URL under another ID. This protects
    /// live echoes and keys still available for startup claims.
    fn is_own_orphan(&self, worker_id: &str, state: &WorkerState) -> bool {
        state.owner == self.node_name
            && self
                .worker_registry
                .get(&WorkerId::from_string(worker_id.to_string()))
                .is_none()
            && self
                .worker_registry
                .get_id_by_url(&state.url)
                .is_some_and(|held| {
                    held.as_str() != worker_id
                        && self.worker_registry.origin_of(&held) == Some(WorkerOrigin::Local)
                })
    }

    /// A startup claim can advance past the version seen locally while a peer holds a later
    /// publication from before the crash. For our shared key, publish above a higher version
    /// or a conflicting specification at the same version so peers can replace the old spec.
    /// At the same version, leave health-only changes to the outbound loop.
    fn republish_above_own_key(&self, worker_id: &str, state: &WorkerState) -> bool {
        if state.owner != self.node_name {
            return false;
        }
        let id = WorkerId::from_string(worker_id.to_string());
        let Some(worker) = self.worker_registry.get(&id) else {
            return false;
        };
        match self.publication(&id, &worker) {
            Publication::Private => {
                self.withdraw_private(&id, &worker);
                return true;
            }
            Publication::HostLocal | Publication::NoLocalWorker => return false,
            Publication::Shared => {}
        }
        let current = worker_state_of(&id, &worker, &self.node_name);
        let stored_outranks = state.version > current.version
            || (state.version == current.version && !specification_matches(state, &current));
        if !stored_outranks {
            return false;
        }
        worker.raise_revision_to(state.version + 1);
        let raised = worker_state_of(&id, &worker, &self.node_name);
        info!(
            worker_id,
            url = %Endpoint::redacted_str(&state.url),
            stored = state.version,
            published = raised.version,
            "publishing a claimed worker above a later state of its key: a peer saw the earlier \
             life's last publication first"
        );
        self.on_worker_changed(worker_id, &raised);
        true
    }

    /// The mesh carries neither gRPC keys nor the guards and credentials each
    /// node discovers for its own InferencePools. ZMQ sockets are host-local.
    fn publication(&self, id: &WorkerId, worker: &Arc<dyn Worker>) -> Publication {
        if self.worker_registry.origin_of(id) != Some(WorkerOrigin::Local) {
            Publication::NoLocalWorker
        } else if private_grpc_worker(worker) {
            Publication::Private
        } else if *worker.connection_mode() == ConnectionMode::Zmq
            || is_inference_pool_spec(&worker.metadata().spec)
        {
            Publication::HostLocal
        } else {
            Publication::Shared
        }
    }

    /// Clear the first-seen time unless membership still shows `Down` or `Leaving`.
    fn refresh_membership(&self) {
        let now = Instant::now();
        let state = self.cluster_state.read();
        let mut down = self.down_since.lock();
        down.retain(|name, _| state.get(name).is_some_and(|node| is_gone(node.status)));
        for (name, node) in state.iter() {
            if is_gone(node.status) {
                down.entry(name.clone()).or_insert(now);
            }
        }
    }

    fn owner_liveness(&self, owner: &str) -> OwnerLiveness {
        if owner.is_empty() || owner == self.node_name {
            return OwnerLiveness::Live;
        }
        let gone_now = self
            .cluster_state
            .read()
            .get(owner)
            .is_some_and(|node| is_gone(node.status));
        if !gone_now {
            return OwnerLiveness::Live;
        }
        // Only a pass records the first observation. Check current membership first
        // so an owner seen back on the event path counts as live immediately.
        match self.down_since.lock().get(owner) {
            Some(since) if since.elapsed() >= DEAD_OWNER_GRACE => OwnerLiveness::Dead,
            _ => OwnerLiveness::GoneWithinGrace,
        }
    }

    /// Several routers may publish one URL. Match the publisher's ID to avoid removing
    /// another key's import.
    fn import_of_key(&self, state: &WorkerState) -> Option<WorkerId> {
        self.worker_registry
            .get_id_by_url(&state.url)
            .filter(|id| id.as_str() == state.worker_id)
            .filter(|id| self.worker_registry.origin_of(id) == Some(WorkerOrigin::Mesh))
    }

    /// A crashed owner can leave `health=true` behind. Remove this key's import and ignore
    /// its health, but leave the key for reimport on an event or pass if the owner returns.
    fn drop_dead_owner_import(&self, state: &WorkerState) {
        match self.import_of_key(state) {
            Some(id) => {
                if self.worker_registry.remove_remote(&id).is_some() {
                    info!(
                        owner = %state.owner,
                        url = %Endpoint::redacted_str(&state.url),
                        worker_id = %id.as_str(),
                        "removed mesh-imported worker: its owner node is down"
                    );
                }
            }
            None => debug!(
                owner = %state.owner,
                url = %Endpoint::redacted_str(&state.url),
                "ignoring worker state published by a node that is down"
            ),
        }
    }

    /// An event or pass can import the endpoint between registry removal and outbound
    /// retirement. Remove that import on the next event or pass that holds its key back.
    fn drop_held_back_import(&self, state: &WorkerState) {
        if let Some(id) = self.import_of_key(state) {
            if self.worker_registry.remove_remote(&id).is_some() {
                info!(
                    url = %Endpoint::redacted_str(&state.url),
                    worker_id = %id.as_str(),
                    "removed mesh-imported worker: this gateway removed its endpoint"
                );
            }
        }
    }

    fn apply_incoming(&self, worker_id: &str, bytes: &[u8]) {
        match decode_worker_state(bytes) {
            Ok(state) => self.apply_state(worker_id, state),
            Err(err) => warn!(worker_id, %err, "failed to decode WorkerState"),
        }
    }

    fn apply_state(&self, worker_id: &str, state: WorkerState) {
        if self.is_own_orphan(worker_id, &state) {
            info!(
                worker_id,
                url = %Endpoint::redacted_str(&state.url),
                "tombstoning a key of this node's name whose endpoint this process holds under \
                 another id: left by an earlier life of the node"
            );
            self.on_worker_removed(worker_id);
            return;
        }
        if self.republish_above_own_key(worker_id, &state) {
            return;
        }
        match self.owner_liveness(&state.owner) {
            OwnerLiveness::Dead => self.drop_dead_owner_import(&state),
            OwnerLiveness::GoneWithinGrace => debug!(
                owner = %state.owner,
                url = %Endpoint::redacted_str(&state.url),
                "leaving worker state alone: its owner node is gone, inside the grace"
            ),
            OwnerLiveness::Live => {
                if self.holds_back(&state) {
                    self.drop_held_back_import(&state);
                } else {
                    self.worker_registry
                        .on_remote_worker_state(&remote_worker_state(state));
                }
            }
        }
    }

    /// A lagging peer or an owner we cannot tell is gone may still advertise the endpoint.
    fn retire(&self, url: &str, instance: Option<String>) {
        if let Ok(key) = endpoint_key(url) {
            self.hold_back(RetiredAddress::Endpoint(key), instance);
        }
    }

    fn hold_back(&self, key: RetiredAddress, instance: Option<String>) {
        let mut retired = self.retired.lock();
        let RetiredEndpoints { entries, order } = &mut *retired;
        if !entries.contains_key(&key) {
            order.push_back(key.clone());
        }
        entries.insert(
            key,
            RetiredEndpoint {
                instance,
                logged: false,
            },
        );
        while entries.len() > RETIRED_ENDPOINTS_CAP {
            match order.pop_front() {
                Some(oldest) => {
                    entries.remove(&oldest);
                }
                None => break,
            }
        }
    }

    /// A shared ID new to `published` clears matching registration and endpoint holds.
    fn readmit(&self, url: &str) {
        let keys = RetiredAddress::matching(url);
        let mut retired = self.retired.lock();
        for key in keys {
            if retired.entries.remove(&key).is_some() {
                retired.order.retain(|k| k != &key);
            }
        }
    }

    /// Each matching hold blocks import unless both instance IDs are known and differ.
    /// An undecodable spec supplies no ID. On rejection the caller must remove any import
    /// this key already created. Only the first rejection per hold is logged here.
    fn holds_back(&self, state: &WorkerState) -> bool {
        let keys = RetiredAddress::matching(&state.url);
        let mut retired = self.retired.lock();
        for key in keys {
            let Some(entry) = retired.entries.get_mut(&key) else {
                continue;
            };
            let incoming = instance_of(&state.spec);
            if let (Some(removed), Some(incoming)) = (&entry.instance, &incoming) {
                if removed != incoming {
                    continue;
                }
            }
            if !entry.logged {
                entry.logged = true;
                info!(
                    url = %Endpoint::redacted_str(&state.url),
                    removed_instance = ?entry.instance,
                    incoming_instance = ?incoming,
                    "Ignoring a peer's state for a worker this gateway withdrew"
                );
            }
            return true;
        }
        false
    }

    async fn run_outbound(self: Arc<Self>, mut events: broadcast::Receiver<WorkerEvent>) {
        let mut published: HashMap<WorkerId, Published> = HashMap::new();
        self.resync_local(&mut published);
        loop {
            match events.recv().await {
                Ok(
                    WorkerEvent::Registered { worker_id, .. }
                    | WorkerEvent::Replaced { worker_id, .. }
                    | WorkerEvent::StatusChanged { worker_id, .. },
                ) => {
                    // An earlier status event can arrive after a private claim.
                    if let Some(worker) = self.worker_registry.get(&worker_id) {
                        self.sync_publication(&mut published, worker_id, &worker, false);
                    }
                }
                Ok(WorkerEvent::Removed {
                    worker_id, worker, ..
                }) => {
                    let previous = published.remove(&worker_id);
                    if private_grpc_worker(&worker) {
                        self.withdraw_private(&worker_id, &worker);
                    } else if let Some(removed) = previous {
                        self.withdraw(&worker_id, &removed);
                    }
                }
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!(lagged = n, "outbound worker sync lagged; resyncing");
                    self.resync_local(&mut published);
                }
                Err(broadcast::error::RecvError::Closed) => {
                    debug!("WorkerSyncAdapter outbound loop closed");
                    return;
                }
            }
        }
    }

    fn sync_publication(
        &self,
        published: &mut HashMap<WorkerId, Published>,
        id: WorkerId,
        worker: &Arc<dyn Worker>,
        resync: bool,
    ) {
        match self.publication(&id, worker) {
            // An import can reuse a local ID before its removal event reaches us.
            Publication::NoLocalWorker => {}
            Publication::Shared => {
                let state = worker_state_of(&id, worker, &self.node_name);
                if !resync || !self.store_matches(&id, &state) {
                    self.on_worker_changed(id.as_str(), &state);
                }
                if published.insert(id, published_of(worker)).is_none() {
                    self.readmit(worker.url());
                }
            }
            Publication::Private => {
                published.remove(&id);
                self.withdraw_private(&id, worker);
            }
            Publication::HostLocal => {
                if published.remove(&id).is_some() {
                    self.on_worker_removed(id.as_str());
                }
            }
        }
    }

    fn withdraw_private(&self, id: &WorkerId, worker: &Arc<dyn Worker>) {
        if let Some(key) = RetiredAddress::registration(worker.url()) {
            self.hold_back(key, instance_label(worker));
        }
        self.on_worker_removed(id.as_str());
    }

    fn withdraw(&self, id: &WorkerId, removed: &Published) {
        self.on_worker_removed(id.as_str());
        self.retire(&removed.url, removed.instance.clone());
    }

    /// At startup and after lag, skip equivalent shared states. Each put creates a Lamport
    /// operation and invalidates every peer's send watermark for that key.
    fn resync_local(&self, published: &mut HashMap<WorkerId, Published>) {
        published.retain(|id, previous| {
            if self.worker_registry.origin_of(id) == Some(WorkerOrigin::Local) {
                return true;
            }
            self.withdraw(id, previous);
            false
        });
        for (id, worker) in self.worker_registry.get_all_with_ids() {
            self.sync_publication(published, id, &worker, true);
        }
    }

    fn store_matches(&self, id: &WorkerId, state: &WorkerState) -> bool {
        let Some(bytes) = self.workers.get(&format!("{PREFIX}{}", id.as_str())) else {
            return false;
        };
        let Ok(stored) = bincode::deserialize::<WorkerState>(&bytes) else {
            return false;
        };
        states_match(&stored, state)
    }

    /// Pass the registry's current state. The adapter formats the key and encodes the value.
    pub fn on_worker_changed(&self, worker_id: &str, state: &WorkerState) {
        match bincode::serialize(state) {
            Ok(bytes) => self.workers.put(&format!("{PREFIX}{worker_id}"), bytes),
            Err(err) => warn!(worker_id, %err, "failed to serialize WorkerState"),
        }
    }

    /// A peer can claim and republish an ID while it remains in our publication history.
    pub fn on_worker_removed(&self, worker_id: &str) {
        let key = format!("{PREFIX}{worker_id}");
        let stored = self
            .workers
            .get(&key)
            .and_then(|bytes| decode_worker_state(&bytes).ok());
        if stored.is_some_and(|state| state.owner == self.node_name && state.worker_id == worker_id)
        {
            self.workers.delete(&key);
        }
    }
}

fn private_grpc_worker(worker: &Arc<dyn Worker>) -> bool {
    worker
        .connection_mode()
        .requires_local_grpc_key(worker.api_key().map(String::as_str))
}

/// The registry ignores the owner and any load sent by older peers.
fn remote_worker_state(state: WorkerState) -> RemoteWorkerState {
    RemoteWorkerState {
        worker_id: state.worker_id,
        model_id: state.model_id,
        url: state.url,
        health: state.health,
        version: state.version,
        spec: state.spec,
    }
}

/// Peers can rebuild workers from `WorkerSpec` without the local `api_key`. Use JSON because
/// positional bincode cannot round-trip skipped fields and imports could fall back to a
/// minimal worker. `version` is the registry revision. Lamport clocks order CRDT writes.
fn worker_state_of(worker_id: &WorkerId, worker: &Arc<dyn Worker>, owner: &str) -> WorkerState {
    let spec = serde_json::to_vec(&worker.metadata().spec).unwrap_or_else(|err| {
        warn!(url = %worker.redacted_url(), %err, "failed to encode WorkerSpec; publishing without spec");
        Vec::new()
    });
    WorkerState {
        worker_id: worker_id.as_str().to_string(),
        model_id: worker.model_id().to_string(),
        url: worker.url().to_string(),
        health: worker.is_healthy(),
        load: 0.0, // Bincode is positional. Older peers expect an f64 before `version`.
        version: worker.revision(),
        spec,
        owner: owner.to_string(),
    }
}

fn is_gone(status: i32) -> bool {
    status == NodeStatus::Down as i32 || status == NodeStatus::Leaving as i32
}

/// Ignore load from older peers when deciding whether to republish.
fn states_match(stored: &WorkerState, state: &WorkerState) -> bool {
    stored.health == state.health
        && stored.version == state.version
        && specification_matches(stored, state)
}

/// Revisions exclude health and load. Map order can change across restarts, so different
/// spec bytes can still denote the same JSON value.
fn specification_matches(stored: &WorkerState, state: &WorkerState) -> bool {
    if stored.worker_id != state.worker_id
        || stored.model_id != state.model_id
        || stored.url != state.url
        || stored.owner != state.owner
    {
        return false;
    }
    // Re-encoding the same spec in process gives stable bytes, saving both JSON parses.
    if stored.spec == state.spec {
        return true;
    }
    match (
        serde_json::from_slice::<serde_json::Value>(&stored.spec),
        serde_json::from_slice::<serde_json::Value>(&state.spec),
    ) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

fn published_of(worker: &Arc<dyn Worker>) -> Published {
    Published {
        url: worker.url().to_string(),
        instance: instance_label(worker),
    }
}

fn instance_label(worker: &Arc<dyn Worker>) -> Option<String> {
    worker
        .metadata()
        .spec
        .labels
        .get(DISCOVERY_ID_LABEL)
        .cloned()
}

fn instance_of(spec: &[u8]) -> Option<String> {
    if spec.is_empty() {
        return None;
    }
    serde_json::from_slice::<openai_protocol::worker::WorkerSpec>(spec)
        .ok()
        .and_then(|spec| spec.labels.get(DISCOVERY_ID_LABEL).cloned())
}

/// Positional bincode cannot supply a missing `owner`. If the shorter legacy layout
/// decodes, treat that record as having an unknown owner.
fn decode_worker_state(bytes: &[u8]) -> bincode::Result<WorkerState> {
    bincode::deserialize::<WorkerState>(bytes).or_else(|err| {
        bincode::deserialize::<LegacyWorkerState>(bytes)
            .map(WorkerState::from)
            .map_err(|_| err)
    })
}

#[derive(serde::Deserialize)]
struct LegacyWorkerState {
    worker_id: String,
    model_id: String,
    url: String,
    health: bool,
    load: f64,
    version: u64,
    spec: Vec<u8>,
}

impl From<LegacyWorkerState> for WorkerState {
    fn from(legacy: LegacyWorkerState) -> Self {
        Self {
            worker_id: legacy.worker_id,
            model_id: legacy.model_id,
            url: legacy.url,
            health: legacy.health,
            load: legacy.load,
            version: legacy.version,
            spec: legacy.spec,
            owner: String::new(),
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/mesh/adapters/worker_sync/tests.rs"]
mod tests;
