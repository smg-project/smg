//! Worker Registry for multi-router support
//!
//! Provides centralized registry for workers with model-based indexing.
//!
//! # Performance Optimizations
//! The model index uses immutable Arc snapshots instead of RwLock for lock-free reads.
//! This is critical for high-concurrency scenarios where many requests query the same model.

#[cfg(any(test, feature = "test-util"))]
use std::sync::mpsc as test_mpsc;
use std::{
    collections::{btree_map, hash_map::Entry as HashMapEntry, BTreeMap, BTreeSet, HashSet},
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
    thread::{current, ThreadId},
};

use arc_swap::ArcSwap;
use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::MutexGuard;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use tokio::sync::{broadcast, mpsc, Notify};
use uuid::Uuid;

pub use self::{
    alias_claims::PublishedModelAlias,
    snapshot::{InferencePoolCounts, RoutingPool, RoutingSnapshot},
};
use self::{
    alias_claims::{is_self_hosted, registration_models, AliasClaims, ResolvedAlias},
    overload_edge::{CountedModels, EdgeHeld},
};
use crate::{
    connection::engine::EngineConnector,
    health::circuit_breaker::CircuitState,
    identity::{
        basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
        endpoint::Endpoint,
        sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL,
    },
    metrics::writers::Metrics,
    metrics_labels,
    model_card::ModelCard,
    registry::event::{WorkerEvent, WorkerSignal},
    settings::RetryConfig,
    worker::{WorkerGroupKey, WorkerStatus},
    UNKNOWN_MODEL_ID,
};

mod alias_claims;
pub mod event;
mod pool;
mod snapshot;
#[cfg(feature = "workflow")]
mod zmq_ranks;

/// Unique identifier for a worker
#[derive(Debug, Clone, Eq)]
pub struct WorkerId(String);

#[cfg(test)]
thread_local! {
    static WORKER_ID_EQ_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ACTIVE_ALIASES_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl std::hash::Hash for WorkerId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl PartialEq for WorkerId {
    fn eq(&self, other: &Self) -> bool {
        #[cfg(test)]
        WORKER_ID_EQ_CALLS.with(|c| c.set(c.get() + 1));
        self.0 == other.0
    }
}

impl WorkerId {
    /// Create a new worker ID
    pub fn new() -> Self {
        Self(Uuid::now_v7().to_string())
    }

    /// Create a worker ID from a string
    pub fn from_string(s: String) -> Self {
        Self(s)
    }

    /// Get the ID as a string
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for WorkerId {
    fn default() -> Self {
        Self::new()
    }
}

/// Indexed list of worker IDs supporting O(1) insert, O(1) swap-remove, and slice iteration.
///
/// Iteration order is unspecified: `remove` swaps the last entry into the freed slot.
#[derive(Debug, Default)]
struct WorkerIdIndex {
    ids: Vec<WorkerId>,
    positions: FxHashMap<WorkerId, usize>,
}

impl WorkerIdIndex {
    fn insert(&mut self, worker_id: WorkerId) {
        if let HashMapEntry::Vacant(slot) = self.positions.entry(worker_id) {
            let pos = self.ids.len();
            self.ids.push(slot.key().clone());
            slot.insert(pos);
        }
    }

    fn remove(&mut self, worker_id: &WorkerId) -> bool {
        let Some(pos) = self.positions.remove(worker_id) else {
            return false;
        };
        self.ids.swap_remove(pos);
        if let Some(moved) = self.ids.get(pos) {
            if let Some(slot) = self.positions.get_mut(moved) {
                *slot = pos;
            }
        }
        true
    }

    fn len(&self) -> usize {
        self.ids.len()
    }

    fn iter(&self) -> std::slice::Iter<'_, WorkerId> {
        self.ids.iter()
    }
}

/// Where a worker's registration came from. `Local` workers are owned by
/// this node (their state is published to the mesh); `Mesh` workers were
/// imported from a peer's published state and must never be re-published.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerOrigin {
    Local,
    Mesh,
}

/// Side-effect-free worker snapshot for subscriber bootstrap or lag recovery.
#[derive(Debug, Clone)]
pub struct WorkerDescriptor {
    pub worker_id: WorkerId,
    pub status: WorkerStatus,
    pub disable_health_check: bool,
    pub check_interval_secs: u64,
}

/// What a host keeps of one membership generation.
///
/// Each membership change publishes a value for every affected model.
/// The fleet gets one value per write, and a batch's as
/// [`WorkerRegistry::batch_membership`] says. A card refresh publishes both.
/// Readers take all roles from one value.
///
/// A superseded value can fall during a registry write. Its destructor
/// must take no registry lock and call nothing of the registry.
pub trait Generation: std::fmt::Debug + Send + Sync + 'static {
    /// Build a per-model value under its model index guard (and the fleet value
    /// when [`Self::of_fleet`] returns `None`).
    /// Only the worker crate reads members here: its routing projection and
    /// [`by_worker_type`](crate::runtime::PoolRoutingSummary::by_worker_type).
    /// Each attaches a pool's `PoolRoutingSummary` without blocking (using a
    /// nonblocking `try_lock` with a lock-free pending handoff). Take no
    /// blocking lock and call nothing of the registry.
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self;

    /// Build the fleet's value for [`WorkerRegistry::global_generation`]
    /// with the registry's active aliases and their self-hosted ownership.
    /// Return `None` (the default) when the fleet value needs no aliases;
    /// publication then skips collecting them and falls back to [`Self::of`].
    /// Runs under the fleet publication guard: take no blocking lock and call
    /// nothing of the registry.
    fn of_fleet(
        members: &Arc<[Arc<dyn Worker>]>,
        aliases: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<Self>
    where
        Self: Sized,
    {
        let _ = (members, aliases);
        None
    }

    /// Build a replacement for [`WorkerRegistry::publish_again`] over unchanged members and cards.
    /// Called under the same guard rules as [`Self::of`].
    ///
    /// The default calls [`Self::of`]. An override keeps only what the host's change leaves
    /// true and starts anew everything else (for example, keeping projections derived from
    /// unchanged members while resetting policy-bound caches).
    fn again(&self) -> Self
    where
        Self: Sized,
    {
        Self::of(Arc::clone(self.members()))
    }

    /// Build a fleet replacement for [`WorkerRegistry::publish_again`] over
    /// unchanged members and cards. Return `None` to fall back to [`Self::again`].
    /// Runs under the fleet publication guard: take no blocking lock and call
    /// nothing of the registry.
    ///
    /// The default calls [`Self::of_fleet`], so generations that do not override
    /// `of_fleet` keep [`Self::again`] without collecting aliases, while those
    /// that do preserve their alias projection across `publish_again` and build
    /// the fleet value anew rather than through `again`. Override this as well
    /// to keep what `again` keeps.
    fn again_fleet(&self, aliases: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self>
    where
        Self: Sized,
    {
        Self::of_fleet(self.members(), aliases)
    }

    /// The generation's members, as [`Self::of`] took them.
    fn members(&self) -> &Arc<[Arc<dyn Worker>]>;
}

/// A model group's retry settings, as the registry keeps them.
#[derive(Debug)]
struct ModelRetry {
    config: RetryConfig,
    /// Whether the registry settled these on the group's workers
    /// ([`WorkerRegistry::settle_model_retry`]); a host's own write
    /// ([`WorkerRegistry::set_model_retry_config`]) is not.
    derived: bool,
}

/// Model index using immutable snapshots for lock-free reads.
/// Updates create new snapshots (copy-on-write semantics), each with its
/// host's value of the generation ([`Generation`]).
///
/// The maps a request's model id or a worker's URL is looked up in hash with
/// [`FxBuildHasher`]: the keys are the server's own (registration and
/// configuration name them; a request's model string is looked up, never
/// inserted), so the std hasher's flooding resistance buys nothing, and its
/// SipHash-1-3 over a 20-40 byte key was 0.7-1.5 % of a request's user
/// instructions with the map lookups on top. The kv index hashes its tenant
/// and node maps the same way.
type ModelIndex<G> = Arc<DashMap<String, Arc<G>, FxBuildHasher>>;

/// Shards of the maps that hold one entry a model: the model index, which
/// [`WorkerRegistry::get_models`] iterates on request paths, on any host,
/// and the per-model retry overrides. Iterating a map costs one lock and one
/// allocation a shard, whether the shard holds an entry or not: the count
/// must not follow the CPUs the process sees, as the library's default does
/// (four shards a CPU).
const MODEL_MAP_SHARDS: usize = 16;

/// Shards of the maps that no request reads (the per-model overload counts
/// and imports, the index by connection mode and the per-worker mutation
/// locks, origins and import records) where the process may run on
/// `parallelism` CPUs. The library's default takes four shards a CPU,
/// rounded up to a power of two, and allocates and writes them up front
/// whether the map holds an entry or not; these maps follow that rule up to
/// 16 shards, so under four CPUs they hold what the default holds.
fn capped_shard_amount(parallelism: NonZeroUsize) -> usize {
    parallelism
        .get()
        .saturating_mul(4)
        .min(16)
        .next_power_of_two()
}

/// Model alias to its active canonical model ID and self-hosted ownership flag.
type ModelAliasIndex = Arc<DashMap<String, ResolvedAlias, FxBuildHasher>>;

/// Per model, the members that entered as imports from a peer.
type ModelImports = Arc<DashMap<String, Vec<Arc<dyn Worker>>, FxBuildHasher>>;

/// O(1) member count and minimum interval override for one canonical load group.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct WorkerGroupSummary {
    pub(crate) member_count: usize,
    pub(crate) min_load_monitor_interval_secs: Option<u64>,
}

#[derive(Debug, Default)]
struct GroupSummaryEntry {
    member_count: usize,
    min_override_secs: Option<u64>,
    override_counts: BTreeMap<u64, usize>,
}

impl GroupSummaryEntry {
    fn add(&mut self, override_secs: Option<u64>) {
        self.member_count += 1;
        if let Some(secs) = override_secs {
            *self.override_counts.entry(secs).or_insert(0) += 1;
            self.min_override_secs = Some(
                self.min_override_secs
                    .map_or(secs, |current| current.min(secs)),
            );
        }
    }

    fn remove(&mut self, override_secs: Option<u64>, count: usize) -> bool {
        debug_assert!(self.member_count >= count);
        self.member_count = self.member_count.saturating_sub(count);
        if let Some(secs) = override_secs {
            if let btree_map::Entry::Occupied(mut entry) = self.override_counts.entry(secs) {
                *entry.get_mut() = entry.get().saturating_sub(count);
                if *entry.get() == 0 {
                    entry.remove();
                    if self.min_override_secs == Some(secs) {
                        self.min_override_secs = self.override_counts.keys().next().copied();
                    }
                }
            }
        }
        self.member_count == 0
    }

    fn summary(&self) -> WorkerGroupSummary {
        WorkerGroupSummary {
            member_count: self.member_count,
            min_load_monitor_interval_secs: self.min_override_secs,
        }
    }
}

type ModelGroupSummaries =
    DashMap<String, FxHashMap<(WorkerType, ConnectionMode), GroupSummaryEntry>, FxBuildHasher>;

type WorkerIndexedModels = DashMap<usize, (Weak<dyn Worker>, FxHashSet<String>), FxBuildHasher>;

fn same_worker_weak(weak: &Weak<dyn Worker>, worker: &Arc<dyn Worker>) -> bool {
    weak.strong_count() > 0 && std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(worker))
}

/// The read a conditional removal makes of the worker as it stands, under its
/// lock ([`WorkerRegistry::remove_if`]).
type RemovalCondition<'a> = &'a mut dyn FnMut(&Arc<dyn Worker>) -> bool;

/// Crate-private event delivered to `WorkerMonitor` in lockstep with
/// `WorkerEvent`, carrying pre-unlink canonical model IDs on removal/replacement.
pub(crate) type MonitorEvent = (WorkerEvent, Option<Arc<[String]>>);

#[derive(Debug, Default)]
struct FleetUpdate {
    batch: Option<ThreadId>,
    changed: bool,
    cards_changed: bool,
    /// The models the published fleet shows, and those of the workers a
    /// batch holds back from it.
    shown: FxHashSet<String>,
    events: Vec<MonitorEvent>,
    /// Aliases with deferred activation or promotion while batching.
    held_aliases: Vec<String>,
    /// Per-worker registration-time alias claims, serialized under this lock.
    alias_claims: AliasClaims,
    #[cfg(any(test, feature = "test-util"))]
    builds: usize,
}

impl FleetUpdate {
    fn batching_here(&self) -> bool {
        self.batch.is_some_and(|id| id == current().id())
    }
}

struct MembershipBatch<'a, G: Generation>(&'a WorkerRegistry<G>);

impl<G: Generation> Drop for MembershipBatch<'_, G> {
    fn drop(&mut self) {
        let mut update = self.0.global_routing_update.lock();
        update.batch = None;
        if update.changed {
            self.0.publish_global(update);
        }
    }
}

/// Pauses the next status transition after whatever its caller did outside
/// the worker's mutation lock and before the lock is taken: the transition
/// reports in, then waits to be let go. The interleaving proofs place
/// another writer's transition in that window.
///
/// `upsert_pauses` does the same for an upsert, which holds no lock between
/// its reads: behind a refused registration, behind its read of the URL's
/// binding (before the replacement), behind a refused replacement, and where
/// its URL then reads free. Each of the four takes the next pause of the
/// list, if one is left.
///
/// `between_fleet_reads` pauses the next read of the fleet and its held-back
/// flag between the two ([`WorkerRegistry::fleet_and_held_back_body_edit`]).
#[cfg(any(test, feature = "test-util"))]
#[derive(Debug, Default)]
struct TransitionTestHooks {
    before_lock: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    upsert_pauses: std::collections::VecDeque<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    between_fleet_reads: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_card_write: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_model_index_write: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_model_deindex: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_worker_leave: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
}

/// Atomic per-worker snapshot captured under `worker_mutation_locks` before
/// deciding whether to queue a health probe or a failed-worker removal.
pub(crate) struct ProbeSnapshot {
    pub(crate) worker: Arc<dyn Worker>,
    pub(crate) status: WorkerStatus,
    pub(crate) revision: u64,
    pub(crate) origin: Option<WorkerOrigin>,
}

/// Worker registry with model-based indexing
#[derive(Debug)]
pub struct WorkerRegistry<G> {
    /// All workers indexed by ID
    workers: Arc<DashMap<WorkerId, Arc<dyn Worker>>>,

    /// Model index for O(1) lookups using immutable snapshots.
    /// Uses `Arc<[T]>` instead of `Arc<RwLock<Vec<T>>>` for lock-free reads.
    model_index: ModelIndex<G>,

    /// Per-model load-group member counts and interval-override summaries,
    /// updated under the matching `model_index` shard guard.
    model_group_summaries: ModelGroupSummaries,

    /// Canonical model IDs currently indexing each live handle, updated under
    /// the matching `model_index` shard guard.
    worker_indexed_models: WorkerIndexedModels,

    /// The keys of the model index that hold a worker
    /// ([`Self::indexed_model_count`]), moved under the entry's shard lock.
    indexed_models: AtomicUsize,
    /// The models the published fleet shows, and those of the workers a
    /// batch holds back from it ([`Self::model_count`]): raised as such a
    /// worker enters, set with each published fleet.
    fleet_models: AtomicUsize,
    /// Set while a write has made a regular HTTP worker or alias routable
    /// through the live indexes before the next fleet publication shows it.
    /// `publish_global` clears it ([`Self::fleet_and_held_back_body_edit`]).
    unpublished_body_edit: AtomicBool,

    /// The worker map and its published list advance in one writer order.
    /// Readers take the last complete generation without the writer lock.
    global_routing_update: parking_lot::Mutex<FleetUpdate>,
    global_routing_snapshot: ArcSwap<G>,
    empty_generation: Arc<G>,

    /// Alias index kept separate from `model_index` so aliases do not appear as
    /// models in discovery or statistics.
    ///
    /// Lock order: `global_routing_update` precedes an entry of this map, which
    /// precedes `model_index`; never take them in the reverse order. All alias
    /// writes run under `global_routing_update`, so the aliases a batch holds
    /// back activate in the same critical section as the fleet publication that
    /// shows their workers (`publish_global` flushes them after swapping in the
    /// new fleet).
    model_alias_index: ModelAliasIndex,

    #[cfg(any(test, feature = "test-util"))]
    transition_test_hooks: parking_lot::Mutex<TransitionTestHooks>,

    /// Workers indexed by worker type
    type_workers: Arc<DashMap<WorkerType, WorkerIdIndex>>,

    /// Workers indexed by connection mode
    connection_workers: Arc<DashMap<ConnectionMode, WorkerIdIndex>>,

    /// URL to worker ID mapping
    url_to_id: Arc<DashMap<String, WorkerId, FxBuildHasher>>,

    /// Per-worker-ID locks for serializing replace() operations.
    /// Only held during the in-memory model index diff (no I/O, microseconds).
    worker_mutation_locks: Arc<DashMap<WorkerId, Arc<parking_lot::Mutex<()>>>>,

    /// Workers currently flagged overloaded, counted once per model they serve.
    model_overloaded: Arc<DashMap<String, AtomicUsize, FxBuildHasher>>,

    /// Count of workers in each pool group, which the pool-size gauge reads.
    /// Moved by a delta where a worker enters, is replaced or leaves, with
    /// the gauge's write in the same hold.
    pool_sizes: pool::PoolSizes,

    /// `--worker-overload-shed`: refuse a request with a 503 when every
    /// candidate is overloaded instead of steering it to the least-loaded
    /// one. Read by every router at its overload decision points.
    overload_shed: Arc<AtomicBool>,

    /// The models counted for each overloaded worker. Flag changes, card
    /// refreshes and departures move the counts and gauges under one lock.
    overload_transitions: Arc<parking_lot::Mutex<CountedModels>>,

    /// How many overload edges the registry applied ([`Self::overload_edges`]):
    /// one add an edge, made under the lock above.
    overload_edges: Arc<AtomicU64>,

    /// Per-model retry settings.
    /// Settled at every change of a model's workers, inside the guard of the
    /// model's index entry ([`Self::settle_model_retry`]): the settings of
    /// the newest worker registered on this node whose spec carries retry
    /// overrides, no entry where none does. A host's own write
    /// ([`Self::set_model_retry_config`]) stands beside them.
    /// Cleaned up when the last worker for a model is removed.
    /// When retries are disabled, max_retries is set to 1.
    model_retry_configs: Arc<DashMap<String, ModelRetry, FxBuildHasher>>,

    /// The entries of `model_retry_configs` that still allow a retry
    /// ([`Self::any_model_retry_override_enables_retries`]). Every write of
    /// the map moves it inside the guard of the entry it writes
    /// ([`Self::count_retry_allowance`]), so the count never differs from
    /// the entries a reader of the map can see.
    retry_overrides_allowing: AtomicUsize,

    /// The entries of `model_retry_configs`, moved by the same writes as
    /// `retry_overrides_allowing`: a read that finds none asks no map.
    retry_overrides_stored: AtomicUsize,

    /// Per model, the members that entered as imports from a peer.
    /// Written with the members themselves, inside the guard of the model's
    /// index entry, so it names exactly the imports the entry holds. An
    /// import is built without resolved resilience settings and gives its
    /// model no retry settings ([`Self::settle_model_retry`]).
    model_imports: ModelImports,

    /// Registration origin per worker (local vs mesh-imported). Written
    /// under the per-worker mutation lock before the `Registered` event,
    /// removed in `remove()` teardown.
    worker_origins: Arc<DashMap<WorkerId, WorkerOrigin>>,

    /// The publication a mesh import was last built from (its owner's
    /// `version`, and whether the import was built from the spec it carried
    /// or is the minimal worker), written with the import and removed with
    /// it. A state on the import's own key with a higher version is its
    /// owner's in-place replacement and rebuilds the import
    /// (`on_remote_worker_state`); the same version replayed by the
    /// reconcile pass is a health hint only.
    import_records: Arc<DashMap<WorkerId, ImportRecord>>,

    /// Broadcast channel for worker state change events.
    event_tx: broadcast::Sender<WorkerEvent>,

    /// Crate-private mirror of `event_tx` carrying pre-unlink indexed models.
    monitor_event_tx: broadcast::Sender<MonitorEvent>,

    /// Sender handed to workers so a completed backend connection can wake
    /// the manager for immediate promotion, and a move of the liveness veto
    /// reaches the health sink (see [`WorkerSignal`]). Lives on the registry
    /// because workers are built before the manager starts, and
    /// dynamically-registered workers need it long after.
    connect_signal_tx: mpsc::UnboundedSender<WorkerSignal>,

    /// Receiver drained by the manager's health loop. One loop holds it at
    /// a time: [`Self::take_connect_signal_receiver`] hands it out, and the
    /// loop hands it back at its end
    /// ([`Self::return_connect_signal_receiver`]). It waits here while no
    /// loop runs: health checks globally disabled, or between two loops of
    /// a host that starts one for each term of its lead.
    connect_signal_rx: parking_lot::Mutex<Option<mpsc::UnboundedReceiver<WorkerSignal>>>,

    /// Wakes a loop that started while another held the receiver: told each
    /// time the receiver comes back.
    connect_signal_home: Notify,

    /// What makes the engine connection of a worker this registry builds
    /// from a peer's published state (see [`Self::with_engine_connector`]).
    engine_connector: Option<Arc<dyn EngineConnector>>,
}

impl<G: Generation> WorkerRegistry<G> {
    // ───────────────────────────────────────────────────────────────────
    // 1. Construction & subscription
    // ───────────────────────────────────────────────────────────────────

    /// Create an empty worker registry.
    ///
    /// Initialises all indexes and a broadcast channel with capacity 1024
    /// for `WorkerEvent` delivery. Holds no locks. Emits no events.
    pub fn new() -> Self {
        // Unbounded so a worker's detached handshake task never blocks on a
        // busy manager; signals are one-per-connect and rare, so the queue
        // cannot grow without bound in practice.
        let (connect_signal_tx, connect_signal_rx) = mpsc::unbounded_channel();
        let empty_generation = Arc::new(G::of(Arc::from(Self::EMPTY_WORKERS)));
        let capped_shards =
            capped_shard_amount(std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN));
        Self {
            workers: Arc::new(DashMap::new()),
            model_index: Arc::new(DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                MODEL_MAP_SHARDS,
            )),
            model_group_summaries: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            ),
            worker_indexed_models: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            ),
            indexed_models: AtomicUsize::new(0),
            fleet_models: AtomicUsize::new(0),
            unpublished_body_edit: AtomicBool::new(false),
            global_routing_update: parking_lot::Mutex::default(),
            global_routing_snapshot: ArcSwap::from(Arc::clone(&empty_generation)),
            empty_generation,
            model_alias_index: Arc::new(DashMap::with_hasher(FxBuildHasher)),
            #[cfg(any(test, feature = "test-util"))]
            transition_test_hooks: parking_lot::Mutex::new(TransitionTestHooks::default()),
            type_workers: Arc::new(DashMap::new()),
            connection_workers: Arc::new(DashMap::with_shard_amount(capped_shards)),
            url_to_id: Arc::new(DashMap::with_hasher(FxBuildHasher)),
            worker_mutation_locks: Arc::new(DashMap::with_shard_amount(capped_shards)),
            model_overloaded: Arc::new(DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            )),
            pool_sizes: pool::PoolSizes::default(),
            overload_shed: Arc::new(AtomicBool::new(false)),
            overload_transitions: Arc::default(),
            overload_edges: Arc::new(AtomicU64::new(0)),
            model_imports: Arc::new(DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            )),
            model_retry_configs: Arc::new(DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                MODEL_MAP_SHARDS,
            )),
            retry_overrides_allowing: AtomicUsize::new(0),
            retry_overrides_stored: AtomicUsize::new(0),
            worker_origins: Arc::new(DashMap::with_shard_amount(capped_shards)),
            import_records: Arc::new(DashMap::with_shard_amount(capped_shards)),
            // Sized for fleet-scale bursts (startup registration, probe
            // storms): a lagged subscriber forces a full state resync, so
            // the capacity should comfortably exceed realistic worker
            // counts. ~100 B per slot; fixed cost ~100 KB.
            event_tx: broadcast::Sender::new(1024),
            monitor_event_tx: broadcast::Sender::new(1024),
            connect_signal_tx,
            connect_signal_rx: parking_lot::Mutex::new(Some(connect_signal_rx)),
            connect_signal_home: Notify::new(),
            engine_connector: None,
        }
    }

    /// The registry with the connector its mesh imports connect through.
    /// The host names it where it builds the registry: a worker imported
    /// from a peer's published state is built here, and a gRPC or ZMQ
    /// worker built without a connector refuses its connect.
    #[must_use]
    pub fn with_engine_connector(mut self, connector: Arc<dyn EngineConnector>) -> Self {
        self.engine_connector = Some(connector);
        self
    }

    /// Registration origin for a worker, if it is currently registered.
    /// `Local` workers are owned by this node; `Mesh` workers were
    /// imported from a peer's published state.
    pub fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
        self.worker_origins.get(worker_id).map(|entry| *entry)
    }

    /// Whether a worker this node owns serves the canonical model
    /// `model_id`. Mesh imports do not count: a model's policy is built from
    /// a local registration's labels and lives as long as one does. An alias
    /// does not count either: policies are keyed by canonical ids, which the
    /// routers resolve every alias to first.
    ///
    /// The worker at each of the model's index entries counts while it lists
    /// the model: a refresh of an endpoint's model list rewrites the worker's
    /// models and leaves the model index as the registration wrote it. A
    /// worker registered without model cards is indexed under its primary
    /// model alone, and counts for that.
    pub fn serves_model_locally(&self, model_id: &str) -> bool {
        let Some(indexed) = self
            .model_index
            .get(model_id)
            .map(|workers| Arc::clone(workers.members()))
        else {
            return false;
        };
        indexed.iter().any(|entry| {
            self.get_id_by_url(entry.url()).is_some_and(|id| {
                self.origin_of(&id) == Some(WorkerOrigin::Local)
                    && self.get(&id).is_some_and(|worker| {
                        worker.any_model(&mut |card| card.id == model_id)
                            || (worker.metadata().spec.models.is_wildcard()
                                && worker.model_id() == model_id)
                    })
            })
        })
    }

    /// Subscribe to the `WorkerEvent` broadcast stream.
    ///
    /// Returns a `broadcast::Receiver` that observes every future mutation
    /// event emitted by `register` / `replace` / `remove` / `transition_status`.
    /// Late subscribers miss past events — callers that need historical
    /// state should combine this with [`Self::reconcile_snapshot`] on startup
    /// and on `RecvError::Lagged`. Holds no locks. Emits no events.
    pub fn subscribe_events(&self) -> broadcast::Receiver<WorkerEvent> {
        self.event_tx.subscribe()
    }

    /// Subscribe to the crate-private load-monitor event stream sent in
    /// lockstep with [`Self::subscribe_events`]. Holds no locks. Emits no events.
    pub(crate) fn subscribe_monitor_events(&self) -> broadcast::Receiver<MonitorEvent> {
        self.monitor_event_tx.subscribe()
    }

    /// Clone the signal sender for a worker. It says there that its backend
    /// connection completed, and that its liveness veto moved. See
    /// [`WorkerSignal`]. Holds no locks.
    pub fn connect_signal_sender(&self) -> mpsc::UnboundedSender<WorkerSignal> {
        self.connect_signal_tx.clone()
    }

    /// Take the connect-signal receiver: `Some` for the one loop that holds
    /// it, `None` while another does. A loop hands it back at its end
    /// ([`Self::return_connect_signal_receiver`]), and the next take gets it
    /// with every signal sent meanwhile. The take is the crate's, as the
    /// hand-back is: a taker that could not hand it back would leave every
    /// later loop without signals. Holds the receiver lock briefly.
    pub(crate) fn take_connect_signal_receiver(
        &self,
    ) -> Option<mpsc::UnboundedReceiver<WorkerSignal>> {
        self.connect_signal_rx.lock().take()
    }

    /// Hand the connect-signal receiver back, at the end of the loop that
    /// took it, and wake a loop that waits for it
    /// ([`Self::connect_signal_receiver_returned`]). Holds the receiver lock
    /// briefly.
    pub(crate) fn return_connect_signal_receiver(
        &self,
        receiver: mpsc::UnboundedReceiver<WorkerSignal>,
    ) {
        *self.connect_signal_rx.lock() = Some(receiver);
        self.connect_signal_home.notify_one();
    }

    /// Resolves once the receiver was handed back. A loop that started
    /// without it awaits this, then takes. A hand-back nobody awaited is
    /// kept for the next await, so a loop that takes nothing on waking
    /// awaits again.
    pub(crate) async fn connect_signal_receiver_returned(&self) {
        self.connect_signal_home.notified().await;
    }

    /// True if any registered worker is Pending and depends on the connect
    /// signal (rather than health polling) to reach Ready. Such a worker is
    /// promoted only by the manager consuming [`WorkerSignal::Connected`], so the
    /// manager must run even when health checks are otherwise disabled.
    pub fn has_workers_awaiting_connect_signal(&self) -> bool {
        self.get_by_connection(ConnectionMode::Zmq)
            .iter()
            .any(|w| w.status() == WorkerStatus::Pending)
    }

    // ───────────────────────────────────────────────────────────────────
    // 2. Read — single worker
    // ───────────────────────────────────────────────────────────────────

    /// Look up a worker by its ID.
    ///
    /// Returns `Some(worker)` when the ID exists, `None` otherwise.
    pub fn get(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.workers.get(worker_id).map(|entry| entry.clone())
    }

    /// Look up a worker together with its status, revision, and origin under
    /// its mutation lock.
    ///
    /// A same-URL replacement bumps the revision and may update status or
    /// ownership while holding that lock, so reading all four together
    /// guarantees they describe the same instance.
    pub(crate) fn snapshot_for_probe(&self, worker_id: &WorkerId) -> Option<ProbeSnapshot> {
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();
        let _guard = lock.lock();

        let Some(worker) = self.workers.get(worker_id).map(|entry| entry.clone()) else {
            drop(_guard);
            self.forget_lock_of_missing(worker_id, lock);
            return None;
        };
        let status = worker.status();
        let revision = worker.revision();
        let origin = self.worker_origins.get(worker_id).map(|entry| *entry);
        Some(ProbeSnapshot {
            worker,
            status,
            revision,
            origin,
        })
    }

    /// Look up a worker by its URL.
    ///
    /// Returns `Some(worker)` when a worker with this URL is registered,
    /// `None` otherwise.
    ///
    /// A scheme-less `host:port` input is canonicalized against the registered
    /// `http://`/`grpc://` form — see `Self::resolve_url_to_id`.
    pub fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.resolve_url_to_id(url).and_then(|id| self.get(&id))
    }

    /// Look up a worker's ID by its URL.
    ///
    /// Returns `Some(id)` when a worker with this URL is registered,
    /// `None` otherwise. Useful for callers that need to invoke
    /// `transition_status_if_revision` with the current worker revision.
    ///
    /// A scheme-less `host:port` input is canonicalized against the registered
    /// `http://`/`grpc://` form — see `Self::resolve_url_to_id`.
    pub fn get_id_by_url(&self, url: &str) -> Option<WorkerId> {
        self.resolve_url_to_id(url)
    }

    /// The id `url` maps to, a reservation from [`Self::reserve_id_for_url`]
    /// included: a `POST`'s registration job owns its reserved id before any
    /// worker stands behind it, where [`Self::get_id_by_url`] answers for
    /// live workers alone. The exact URL, no scheme canonicalisation.
    pub fn get_id_by_url_or_reservation(&self, url: &str) -> Option<WorkerId> {
        self.url_to_id.get(url).map(|id| id.clone())
    }

    /// Resolve a URL string to the `WorkerId` of a live worker.
    ///
    /// Tries exact match first. If the input has no recognized scheme
    /// (`http://`, `https://`, `grpc://`, `grpcs://`), retries with
    /// `http://` and `grpc://` prefixes — service discovery synthesizes
    /// bare `host:port` URLs and the workflow normalizes them to either
    /// scheme based on probe results, so removal-by-url needs to match
    /// either canonical form.
    ///
    /// Skips ids that are present in `url_to_id` but missing from `workers`.
    /// [`Self::reserve_id_for_url`] writes the URL→ID mapping before the
    /// worker is built, so a bare URL submitted to `WorkerService::create_worker`
    /// can shadow the canonical `http://`/`grpc://` entry that the
    /// AddWorker workflow later registers under.
    fn resolve_url_to_id(&self, url: &str) -> Option<WorkerId> {
        let is_live = |id: &WorkerId| self.workers.contains_key(id);

        if let Some(id) = self.url_to_id.get(url) {
            let id = id.clone();
            if is_live(&id) {
                return Some(id);
            }
        }
        let has_scheme = url.starts_with("http://")
            || url.starts_with("https://")
            || url.starts_with("grpc://")
            || url.starts_with("grpcs://");
        if has_scheme {
            return None;
        }
        for scheme in ["http://", "grpc://"] {
            let candidate = format!("{scheme}{url}");
            if let Some(id) = self.url_to_id.get(&candidate) {
                let id = id.clone();
                if is_live(&id) {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Reverse-lookup the URL for a given worker ID.
    ///
    /// Prefers the URL stored on the live worker object; falls back to
    /// scanning `url_to_id` so pre-reserved IDs (from
    /// [`Self::reserve_id_for_url`]) can still be resolved before a worker
    /// is installed.
    pub fn get_url_by_id(&self, worker_id: &WorkerId) -> Option<String> {
        if let Some(worker) = self.get(worker_id) {
            return Some(worker.url().to_string());
        }
        self.url_to_id
            .iter()
            .find_map(|entry| (entry.value() == worker_id).then(|| entry.key().clone()))
    }

    // ───────────────────────────────────────────────────────────────────
    // 3. Read — collections
    // ───────────────────────────────────────────────────────────────────

    /// Empty worker slice constant returned when a lookup has no matches.
    const EMPTY_WORKERS: &'static [Arc<dyn Worker>] = &[];

    /// Return all workers serving a canonical model or alias.
    ///
    /// This is the fastest possible read path: the model index already
    /// stores the slice as an `Arc<[_]>`, so the return value is just an
    /// atomic refcount bump with zero contention. Returns an empty shared
    /// slice when the model is unknown.
    pub fn get_by_model(&self, model_id: &str) -> Arc<[Arc<dyn Worker>]> {
        if let Some(workers) = self.model_index.get(model_id) {
            return Arc::clone(workers.members());
        }
        self.model_alias_index
            .get(model_id)
            .and_then(|resolved| {
                self.model_index
                    .get(resolved.canonical_id.as_ref())
                    .map(|workers| Arc::clone(workers.members()))
            })
            .unwrap_or_else(|| Arc::from(Self::EMPTY_WORKERS))
    }

    /// Return workers directly serving `model_id` in `model_index`, ignoring
    /// `model_alias_index`. O(1).
    pub fn get_canonical_by_model(&self, model_id: &str) -> Arc<[Arc<dyn Worker>]> {
        self.model_index
            .get(model_id)
            .map(|workers| Arc::clone(workers.members()))
            .unwrap_or_else(|| Arc::clone(self.empty_generation.members()))
    }

    /// One generation for a model (alias-aware). A selection of several
    /// roles derives every role from the one value it took: two separate
    /// lookups could straddle a concurrent membership change.
    pub fn model_generation(&self, model_id: &str) -> Option<Arc<G>> {
        // Bind the clone via a `let` so the shard `Ref` drops at the end of
        // the statement (edition 2021 keeps `if let` scrutinee temporaries
        // alive through the body): what a host builds from the value on its
        // first read after a change can walk every member, and must not run
        // under the shard read guard.
        let snapshot = self.canonical_model_generation(model_id);
        if snapshot.is_some() {
            return snapshot;
        }
        let canonical_id = self
            .model_alias_index
            .get(model_id)
            .map(|resolved| Arc::clone(&resolved.canonical_id));
        canonical_id.and_then(|canonical_id| self.canonical_model_generation(canonical_id.as_ref()))
    }

    /// Canonical-only generation lookup (`model_index` only, ignoring aliases). O(1).
    pub fn canonical_model_generation(&self, model_id: &str) -> Option<Arc<G>> {
        let snapshot = self
            .model_index
            .get(model_id)
            .map(|workers| Arc::clone(workers.value()));
        snapshot
    }

    /// One generation for a model, with the wildcard model mapping to the
    /// global generation and an unknown model to the shared empty one.
    pub fn generation(&self, model_id: &str) -> Arc<G> {
        if model_id == UNKNOWN_MODEL_ID {
            return self.global_generation();
        }
        self.model_generation(model_id)
            .unwrap_or_else(|| Arc::clone(&self.empty_generation))
    }

    /// Like [`Self::generation`], consulting `model_index` only (never aliases).
    pub fn canonical_generation(&self, model_id: &str) -> Arc<G> {
        if model_id == UNKNOWN_MODEL_ID {
            return self.global_generation();
        }
        self.canonical_model_generation(model_id)
            .unwrap_or_else(|| Arc::clone(&self.empty_generation))
    }

    /// Whether an all-overloaded candidate pool is refused (`true`) or
    /// steered to its least-loaded worker (the default).
    pub fn overload_shed_enabled(&self) -> bool {
        self.overload_shed.load(Ordering::Relaxed)
    }

    /// Set `--worker-overload-shed` for every router reading this registry.
    pub fn set_overload_shed(&self, shed: bool) {
        self.overload_shed.store(shed, Ordering::Relaxed);
    }

    /// Apply the absolute overload veto and return whether the flag changed.
    /// Call this instead of [`Worker::set_overloaded`]. A verdict for a handle
    /// removed or replaced while the monitor fetched its report is dropped.
    pub fn set_worker_overloaded(&self, worker: &Arc<dyn Worker>, overloaded: bool) -> bool {
        if worker.is_overloaded() == overloaded {
            return false;
        }
        let empty = {
            let mut edge = self.hold_overload_edge();
            if !self.is_current_handle(worker) {
                return false;
            }
            self.apply_overload_edge(&mut edge, worker, overloaded)
        };
        let flipped = empty.is_some();
        self.forget_emptied_overload_counts(empty);
        flipped
    }

    fn apply_overload_edge(
        &self,
        edge: &mut EdgeHeld<'_>,
        worker: &Arc<dyn Worker>,
        overloaded: bool,
    ) -> Option<Vec<String>> {
        if !worker.set_overloaded(overloaded) {
            return None;
        }
        self.overload_edges.fetch_add(1, Ordering::Relaxed);
        Some(self.update_overload_counts(edge, worker, overloaded))
    }

    /// Recheck after releasing the edge lock before dropping a zero count.
    fn forget_emptied_overload_counts(&self, empty: Option<Vec<String>>) {
        for model_id in empty.into_iter().flatten() {
            self.model_overloaded
                .remove_if(&model_id, |_, count| count.load(Ordering::Acquire) == 0);
        }
    }

    /// Flag transitions since the registry was built, including each flag
    /// lowered by a clear, removal or replacement. Repeated verdicts and
    /// model refreshes do not count.
    pub fn overload_edges(&self) -> u64 {
        self.overload_edges.load(Ordering::Relaxed)
    }

    /// A replacement keeps the URL and runtime but may serve different models.
    /// Only the current handle can move its counts.
    pub(crate) fn is_current_handle(&self, worker: &Arc<dyn Worker>) -> bool {
        let Some(worker_id) = self.url_to_id.get(worker.url()).map(|id| id.clone()) else {
            return false;
        };
        self.workers
            .get(&worker_id)
            .is_some_and(|current| Arc::ptr_eq(current.value(), worker))
    }

    /// Clear the veto on every registered worker, returning how many were
    /// flagged. Used by the load monitor's reset paths, where the feed that
    /// would otherwise clear the flags is itself being torn down.
    pub fn clear_all_overload_flags(&self) -> usize {
        let workers: Vec<Arc<dyn Worker>> = self
            .workers
            .iter()
            .map(|entry| Arc::clone(entry.value()))
            .collect();
        workers
            .iter()
            .filter(|worker| self.set_worker_overloaded(worker, false))
            .count()
    }

    /// Workers of `model_id` currently flagged overloaded. O(1).
    pub fn overloaded_worker_count(&self, model_id: &str) -> usize {
        if let Some(count) = self.model_overloaded.get(model_id) {
            return count.load(Ordering::Acquire);
        }
        self.model_alias_index
            .get(model_id)
            .and_then(|resolved| {
                self.model_overloaded
                    .get(resolved.canonical_id.as_ref())
                    .map(|count| count.load(Ordering::Acquire))
            })
            .unwrap_or(0)
    }

    /// Move one worker in or out of `model_id`'s overloaded count, returning
    /// the updated count. Feeds the gauge only — the shed verdict walks the
    /// caller's candidate pool, since a per-model counter cannot describe a
    /// type/transport-narrowed sub-pool.
    fn adjust_model_overloaded(&self, model_id: &str, overloaded: bool) -> usize {
        let entry = self
            .model_overloaded
            .entry(model_id.to_string())
            .or_default();
        if overloaded {
            entry.fetch_add(1, Ordering::AcqRel) + 1
        } else {
            // Saturating: a double-clear must never wrap the counter into a
            // permanent all-overloaded verdict for the model.
            entry
                .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                    Some(current.saturating_sub(1))
                })
                .unwrap_or(0)
                .saturating_sub(1)
        }
    }

    /// Resolve an alias to its canonical model ID without copying the string.
    ///
    /// Returns `None` for canonical model IDs, the `unknown` wildcard, and
    /// unknown names. Callers can use the original input when this returns
    /// `None`.
    ///
    /// # Rewriting an outbound request with the result
    ///
    /// Safe only where the alias is a second name for the same model, which is
    /// what a self-hosted worker declares. It is NOT safe for external
    /// providers: `workflow::steps::external::discover_models` groups a
    /// provider's date-stamped variants under the shortest name, so `gpt-4o`
    /// becomes canonical and `gpt-4o-2024-08-06` becomes its alias. Those name
    /// different models — one floats to the provider's current release, the
    /// other is pinned — and substituting one for the other would silently run
    /// a model the client did not ask for.
    ///
    /// External workers reach only the provider routers (the gateway's
    /// router selection gives them priority, and single-router mode picks by
    /// routing mode), none of which rewrite the outbound model. Keep it that
    /// way: canonicalize registry lookups there if needed, never the request
    /// body.
    pub fn resolve_model_alias(&self, model_id: &str) -> Option<Arc<str>> {
        self.resolve_alias(model_id, false)
    }

    /// Resolve a self-hosted alias to its canonical model ID without copying
    /// the string.
    ///
    /// Returns `None` for canonical model IDs, the `unknown` wildcard, unknown
    /// names, and aliases claimed only by external workers. O(1).
    pub fn resolve_self_hosted_model_alias(&self, model_id: &str) -> Option<Arc<str>> {
        self.resolve_alias(model_id, true)
    }

    fn resolve_alias(&self, model_id: &str, self_hosted_only: bool) -> Option<Arc<str>> {
        if model_id == UNKNOWN_MODEL_ID || self.model_index.contains_key(model_id) {
            return None;
        }

        let resolved = self.model_alias_index.get(model_id)?;
        if self_hosted_only && !resolved.self_hosted {
            return None;
        }
        self.model_index
            .contains_key(resolved.canonical_id.as_ref())
            .then(|| Arc::clone(&resolved.canonical_id))
    }

    fn active_aliases(&self, update: &FleetUpdate) -> Vec<PublishedModelAlias> {
        #[cfg(test)]
        ACTIVE_ALIASES_CALLS.with(|c| c.set(c.get() + 1));
        if self.model_alias_index.is_empty() && update.held_aliases.is_empty() {
            return Vec::new();
        }
        let mut held: FxHashSet<&str> = update.held_aliases.iter().map(String::as_str).collect();
        let mut aliases = Vec::with_capacity(self.model_alias_index.len() + held.len());
        let claims = &update.alias_claims;
        for entry in self.model_alias_index.iter() {
            let (alias, resolved) = (entry.key().as_str(), entry.value());
            let was_held = !held.is_empty() && held.remove(alias);
            let canonical_id = &resolved.canonical_id;
            if alias == UNKNOWN_MODEL_ID
                || self.model_index.contains_key(alias)
                || !self.model_index.contains_key(canonical_id.as_ref())
            {
                continue;
            }
            let self_hosted = was_held
                .then(|| claims.self_hosted_for(alias, canonical_id))
                .flatten()
                .unwrap_or(resolved.self_hosted);
            aliases.push(PublishedModelAlias {
                alias: alias.to_owned(),
                canonical_id: Arc::clone(canonical_id),
                self_hosted,
            });
        }
        for alias in held {
            if alias == UNKNOWN_MODEL_ID || self.model_index.contains_key(alias) {
                continue;
            }
            let claimant = claims
                .indexed_claimants_for(alias, None, |id| self.model_index.contains_key(id))
                .next();
            if let Some((canonical_id, self_hosted)) = claimant {
                aliases.push(PublishedModelAlias {
                    alias: alias.to_owned(),
                    canonical_id: Arc::from(canonical_id),
                    self_hosted,
                });
            }
        }
        aliases
    }

    /// Return all workers of a given type as an immutable shared slice.
    ///
    /// Unified with [`Self::get_by_model`] on `Arc<[_]>` so callers can
    /// treat all worker collections uniformly. Builds a fresh slice per
    /// call (one boxed-slice allocation).
    pub fn get_by_type(&self, worker_type: WorkerType) -> Arc<[Arc<dyn Worker>]> {
        let workers: Vec<Arc<dyn Worker>> = self
            .type_workers
            .get(&worker_type)
            .map(|ids| ids.iter().filter_map(|id| self.get(id)).collect())
            .unwrap_or_default();
        Arc::from(workers.into_boxed_slice())
    }

    /// Return all workers using a given connection mode (HTTP or gRPC).
    ///
    /// Returned as an immutable shared slice for uniformity with the other
    /// collection getters. Builds a fresh slice per call.
    pub fn get_by_connection(&self, connection_mode: ConnectionMode) -> Arc<[Arc<dyn Worker>]> {
        let workers: Vec<Arc<dyn Worker>> = self
            .connection_workers
            .get(&connection_mode)
            .map(|ids| ids.iter().filter_map(|id| self.get(id)).collect())
            .unwrap_or_default();
        Arc::from(workers.into_boxed_slice())
    }

    /// Return every prefill worker, regardless of which model they serve.
    ///
    /// Thin wrapper over [`Self::get_by_type`] with `WorkerType::Prefill`.
    pub fn get_prefill_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        self.get_by_type(WorkerType::Prefill)
    }

    /// Return every decode worker, regardless of which model they serve.
    ///
    /// Thin wrapper over [`Self::get_by_type`] with `WorkerType::Decode`.
    pub fn get_decode_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        self.get_by_type(WorkerType::Decode)
    }

    /// Return workers matching every supplied filter.
    ///
    /// Filters:
    /// - `model_id`: scope to a single model (uses the O(1) model index)
    /// - `worker_type`: `Regular` / `Prefill` / `Decode`
    /// - `connection_mode`: `Http` / `Grpc`
    /// - `runtime_type`: one `RuntimeType` variant
    /// - `healthy_only`: skip workers whose `is_healthy()` is false
    ///
    /// Only workers that pass every filter are cloned; the source collection
    /// (the per-model index slice, or the worker map when `model_id` is `None`)
    /// is iterated by reference rather than cloned wholesale first. Returns an
    /// owned `Vec` because each call applies a unique filter combination.
    pub fn get_workers_filtered(
        &self,
        model_id: Option<&str>,
        worker_type: Option<WorkerType>,
        connection_mode: Option<ConnectionMode>,
        runtime_type: Option<RuntimeType>,
        healthy_only: bool,
    ) -> Vec<Arc<dyn Worker>> {
        let matches = |w: &Arc<dyn Worker>| {
            if let Some(ref wtype) = worker_type {
                if *w.worker_type() != *wtype {
                    return false;
                }
            }
            if let Some(ref conn) = connection_mode {
                if w.connection_mode() != conn {
                    return false;
                }
            }
            if let Some(ref rt) = runtime_type {
                if w.metadata().spec.runtime_type != *rt {
                    return false;
                }
            }
            !healthy_only || w.is_healthy()
        };

        // Clone only the workers that pass: scope to the O(1) model index when a
        // model is given, otherwise iterate the worker map directly. Avoids the
        // per-request O(total workers) clone that fetching the full set first
        // would incur.
        if let Some(model) = model_id {
            self.get_by_model(model)
                .iter()
                .filter(|w| matches(w))
                .cloned()
                .collect()
        } else {
            self.workers
                .iter()
                .filter(|entry| matches(entry.value()))
                .map(|entry| entry.value().clone())
                .collect()
        }
    }

    /// Return an owned snapshot of every registered worker.
    ///
    /// Allocates a fresh `Vec` by cloning each Arc. Intended for cold
    /// paths (admin endpoints, diagnostics). Hot routing paths should
    /// prefer [`Self::get_by_model`].
    pub fn get_all(&self) -> Vec<Arc<dyn Worker>> {
        self.workers
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Return every worker paired with its ID.
    ///
    /// Used by bootstrap/reconcile paths that need to correlate workers
    /// with their IDs.
    pub fn get_all_with_ids(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        self.workers
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect()
    }

    /// Return every worker's URL as a freshly allocated `Vec`.
    ///
    /// Used by admin endpoints and tests.
    pub fn get_all_urls(&self) -> Vec<String> {
        self.workers
            .iter()
            .map(|entry| entry.value().url().to_string())
            .collect()
    }

    /// Return every worker's URL paired with its optional API key.
    ///
    /// Used by the gateway when proxying to upstream workers that require
    /// per-worker credentials.
    pub fn get_all_urls_with_api_key(&self) -> Vec<(String, Option<String>)> {
        self.workers
            .iter()
            .map(|entry| {
                (
                    entry.value().url().to_string(),
                    entry.value().api_key().cloned(),
                )
            })
            .collect()
    }

    /// Return a side-effect-free descriptor snapshot for reconcile paths.
    ///
    /// Each `WorkerDescriptor` captures the fields a subscriber needs to
    /// rebuild its in-memory state from scratch (e.g. health scheduling
    /// after `RecvError::Lagged`) without re-reading the worker objects.
    pub fn reconcile_snapshot(&self) -> Vec<WorkerDescriptor> {
        self.workers
            .iter()
            .map(|entry| {
                let worker = entry.value();
                WorkerDescriptor {
                    worker_id: entry.key().clone(),
                    status: worker.status(),
                    disable_health_check: worker.metadata().health_config.disable_health_check,
                    check_interval_secs: worker.metadata().health_config.check_interval_secs,
                }
            })
            .collect()
    }

    /// Return the set of model IDs that currently have at least one
    /// worker serving them.
    ///
    /// Skips model entries whose worker slice has become empty (those are
    /// eventually evicted by the removal path).
    pub fn get_models(&self) -> Vec<String> {
        self.model_index
            .iter()
            .filter(|entry| !entry.value().members().is_empty())
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// Counts the models the published fleet ([`Self::global_generation`])
    /// shows: each worker's cards and its primary model, `unknown` once for
    /// untagged workers. The count rises before that fleet is published and
    /// falls after, so a reader of the fleet that reads the count next is
    /// never told fewer models than the fleet shows. A worker that a batch
    /// holds back from the fleet, and that the index may route to already,
    /// adds its models when it enters ([`Self::batch_membership`]).
    pub fn model_count(&self) -> usize {
        self.fleet_models.load(Ordering::Relaxed)
    }

    /// The published fleet, and whether a write has made a regular HTTP worker
    /// or alias routable through the live indexes before this fleet shows it.
    /// The flag is read first: a publication swaps in the fleet showing that
    /// write before it clears the flag.
    pub fn fleet_and_held_back_body_edit(&self) -> (Arc<G>, bool) {
        let held_back = self.unpublished_body_edit.load(Ordering::SeqCst);
        #[cfg(test)]
        self.pause_between_fleet_reads();
        (self.global_generation(), held_back)
    }

    #[cfg(test)]
    fn pause_hook(pause: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>) {
        if let Some((reached, resume)) = pause {
            let _ = reached.send(());
            let _ = resume.recv_timeout(std::time::Duration::from_secs(10));
        }
    }

    #[cfg(test)]
    fn pause_between_fleet_reads(&self) {
        let pause = self.transition_test_hooks.lock().between_fleet_reads.take();
        Self::pause_hook(pause);
    }

    #[cfg(test)]
    fn pause_at_hook(
        &self,
        slot: impl FnOnce(
            &mut TransitionTestHooks,
        ) -> &mut Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    ) {
        let pause = slot(&mut self.transition_test_hooks.lock()).take();
        if let Some((reached, resume)) = pause {
            reached.send(()).expect("pause observer is listening");
            resume
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("test releases the paused registry operation");
        }
    }

    /// Counts the keys of the model index that hold a worker, as
    /// [`Self::get_models`] lists them, without locking the index.
    pub fn indexed_model_count(&self) -> usize {
        self.indexed_models.load(Ordering::Relaxed)
    }

    /// O(1) member count and minimum interval override for `key`.
    ///
    /// Matches canonical model IDs only (does not consult `model_alias_index`).
    /// Emits no events.
    pub(crate) fn load_group_summary(&self, key: &WorkerGroupKey) -> WorkerGroupSummary {
        self.model_group_summaries
            .get(&key.model_id)
            .and_then(|groups| {
                groups
                    .get(&(key.worker_type, key.connection_mode))
                    .map(GroupSummaryEntry::summary)
            })
            .unwrap_or_default()
    }

    /// All non-empty canonical load groups currently tracked in the model index.
    ///
    /// Reads per-shard summary entries without scanning worker lists. Emits no events.
    pub(crate) fn load_group_keys(&self) -> Vec<WorkerGroupKey> {
        let mut keys = Vec::new();
        for entry in &self.model_group_summaries {
            let model_id = entry.key();
            for (&(worker_type, connection_mode), summary) in entry.value() {
                if summary.member_count > 0 {
                    keys.push(WorkerGroupKey {
                        model_id: model_id.clone(),
                        worker_type,
                        connection_mode,
                    });
                }
            }
        }
        keys
    }

    fn with_indexed_models<R>(
        &self,
        worker: &Arc<dyn Worker>,
        f: impl FnOnce(&FxHashSet<String>) -> R,
    ) -> Option<R> {
        let entry = self
            .worker_indexed_models
            .get(&Arc::as_ptr(worker).addr())?;
        let (stored, models) = entry.value();
        same_worker_weak(stored, worker).then(|| f(models))
    }

    /// Canonical load groups whose `model_index` entries currently hold `worker`.
    ///
    /// Reads the index as registration wrote it (unaffected by [`Self::refresh_models`])
    /// and returns empty once `worker` has been unlinked. Emits no events.
    pub(crate) fn indexed_group_keys(&self, worker: &Arc<dyn Worker>) -> Vec<WorkerGroupKey> {
        self.with_indexed_models(worker, |models| {
            let worker_type = *worker.worker_type();
            let connection_mode = *worker.connection_mode();
            models
                .iter()
                .map(|model_id| WorkerGroupKey {
                    model_id: model_id.clone(),
                    worker_type,
                    connection_mode,
                })
                .collect()
        })
        .unwrap_or_default()
    }

    fn indexed_model_ids(&self, worker: &Arc<dyn Worker>) -> Option<Arc<[String]>> {
        self.with_indexed_models(worker, |models| {
            (!models.is_empty()).then(|| models.iter().cloned().collect())
        })
        .flatten()
    }

    /// Returns `true` for the model IDs listed by [`Self::get_models`]
    /// and their registered aliases.
    ///
    /// [`Self::get_models`] lists canonical IDs only, so a membership test
    /// written against it rejects every alias. An endpoint that asks whether
    /// a model can be served uses this instead. `contains_model("unknown")`
    /// returns `true` when a worker is indexed under `unknown`.
    pub fn contains_model(&self, model_id: &str) -> bool {
        if self.model_has_workers(model_id) {
            return true;
        }
        self.model_alias_index
            .get(model_id)
            .is_some_and(|resolved| self.model_has_workers(resolved.canonical_id.as_ref()))
    }

    /// Whether `model_id` itself is directly served in `model_index`, ignoring
    /// `model_alias_index`. O(1).
    pub fn contains_canonical_model(&self, model_id: &str) -> bool {
        self.model_has_workers(model_id)
    }

    fn model_has_workers(&self, canonical_id: &str) -> bool {
        self.model_index
            .get(canonical_id)
            .is_some_and(|workers| !workers.members().is_empty())
    }

    /// The value of the `model` label on the request metric families for a
    /// request that names `model_id`: the id itself while a worker serves it
    /// (an alias included), else [`metrics_labels::MODEL_OTHER`], so a client
    /// cannot mint label values with names the gateway does not serve.
    /// [`UNKNOWN_MODEL_ID`], the gateway's own wildcard for a request that
    /// names no model and is routed to every worker, keeps its own value: it
    /// is one fixed label, and the recorders of that traffic that run after
    /// routing write it as it is. Routing keeps the request's own id; only
    /// the label is bounded.
    pub fn metric_model_label<'a>(&self, model_id: &'a str) -> &'a str {
        if model_id == UNKNOWN_MODEL_ID || self.contains_model(model_id) {
            model_id
        } else {
            metrics_labels::MODEL_OTHER
        }
    }

    /// Return the number of registered workers.
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// Return `true` when no workers are registered.
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Return a consolidated snapshot of registry statistics.
    ///
    /// Iterates the `workers` map once, counting totals per worker type,
    /// connection mode, circuit-breaker state, and health status. Used by
    /// `/v1/stats` and monitoring dashboards.
    pub fn stats(&self) -> WorkerRegistryStats {
        let total_workers = self.workers.len();
        let total_models = self.indexed_model_count();

        let mut healthy_count = 0;
        let mut total_load = 0;
        let mut regular_count = 0;
        let mut encode_count = 0;
        let mut prefill_count = 0;
        let mut decode_count = 0;
        let mut http_count = 0;
        let mut grpc_count = 0;
        let mut zmq_count = 0;
        let mut cb_open_count = 0;
        let mut cb_half_open_count = 0;

        // Iterate DashMap directly to avoid cloning all workers via get_all()
        for entry in self.workers.iter() {
            let worker = entry.value();
            if worker.is_healthy() {
                healthy_count += 1;
            }
            total_load += worker.load();

            match worker.worker_type() {
                WorkerType::Regular => regular_count += 1,
                WorkerType::Encode => encode_count += 1,
                WorkerType::Prefill => prefill_count += 1,
                WorkerType::Decode => decode_count += 1,
            }

            match worker.connection_mode() {
                ConnectionMode::Http => http_count += 1,
                ConnectionMode::Grpc => grpc_count += 1,
                ConnectionMode::Zmq => zmq_count += 1,
            }

            match worker.circuit_breaker_state() {
                CircuitState::Open => cb_open_count += 1,
                CircuitState::HalfOpen => cb_half_open_count += 1,
                CircuitState::Closed => {}
            }
        }

        WorkerRegistryStats {
            total_workers,
            total_models,
            healthy_workers: healthy_count,
            unhealthy_workers: total_workers.saturating_sub(healthy_count),
            total_load,
            regular_workers: regular_count,
            encode_workers: encode_count,
            prefill_workers: prefill_count,
            decode_workers: decode_count,
            http_workers: http_count,
            grpc_workers: grpc_count,
            zmq_workers: zmq_count,
            circuit_breaker_open: cb_open_count,
            circuit_breaker_half_open: cb_half_open_count,
        }
    }

    /// Return `(regular_count, pd_count)` using the type index directly.
    ///
    /// Avoids allocating the full worker list the way [`Self::stats`] does.
    /// `pd_count` is any worker that is not `Regular`.
    pub fn get_worker_distribution(&self) -> (usize, usize) {
        // Use the existing type_workers index for O(1) lookup
        let regular_count = self
            .type_workers
            .get(&WorkerType::Regular)
            .map(|v| v.len())
            .unwrap_or(0);

        let total_workers = self.workers.len();
        let pd_count = total_workers.saturating_sub(regular_count);

        (regular_count, pd_count)
    }

    // ───────────────────────────────────────────────────────────────────
    // 4. Read — config
    // ───────────────────────────────────────────────────────────────────

    /// Get the retry config stored for a model, if any.
    ///
    /// Returns `None` when the model group has none: no worker of the group
    /// carries a retry override and no host wrote a config, and a reader
    /// falls back to the router's own settings. Of several workers that
    /// carry an override, the newest registration gives the config; it ends
    /// with that worker's removal or with a replacement that carries none.
    /// A worker imported from a peer gives none, whatever its spec carries.
    /// When retries are disabled for the group, the stored `max_retries` is
    /// always 1.
    pub fn get_retry_config(&self, model_id: &str) -> Option<RetryConfig> {
        if self.retry_overrides_stored.load(Ordering::Relaxed) == 0 {
            return None;
        }
        self.model_retry_configs
            .get(model_id)
            .map(|entry| entry.value().config.clone())
    }

    /// True when any per-model retry override still allows retries; the
    /// content-blind streamed path cannot know the model, so it must assume
    /// the strictest override. Reads the count the writes of the overrides
    /// keep: no walk of the map, no lock, no allocation.
    pub fn any_model_retry_override_enables_retries(&self) -> bool {
        self.retry_overrides_allowing.load(Ordering::Relaxed) > 0
    }

    /// Keep the counts of stored overrides and of those that allow a retry
    /// in step with one write of `model_retry_configs`: `before` is the entry
    /// the write replaces or removes, `after` the entry it stores. Called
    /// inside the guard of that entry, so no other write of it falls between
    /// the map and the counts.
    fn count_retry_allowance(&self, before: Option<&ModelRetry>, after: Option<&ModelRetry>) {
        match (before.is_some(), after.is_some()) {
            (false, true) => {
                self.retry_overrides_stored.fetch_add(1, Ordering::Relaxed);
            }
            (true, false) => {
                self.retry_overrides_stored.fetch_sub(1, Ordering::Relaxed);
            }
            (false, false) | (true, true) => {}
        }
        let allows =
            |entry: Option<&ModelRetry>| entry.is_some_and(|stored| stored.config.max_retries > 1);
        match (allows(before), allows(after)) {
            (false, true) => {
                self.retry_overrides_allowing
                    .fetch_add(1, Ordering::Relaxed);
            }
            (true, false) => {
                self.retry_overrides_allowing
                    .fetch_sub(1, Ordering::Relaxed);
            }
            (false, false) | (true, true) => {}
        }
    }

    // ───────────────────────────────────────────────────────────────────
    // 5. Write — mutation primitives
    //
    // Every method in this section holds the per-worker mutation lock
    // (`worker_mutation_locks`) and emits exactly one `WorkerEvent` before
    // releasing the lock. New mutation methods MUST follow this pattern.
    // Manual publish at each call site is intentional — there are only a
    // handful of mutation methods, and the simplicity beats a generic
    // helper layer.
    //
    // Status. A registered worker's status is written under the worker's
    // mutation lock by two primitives. `transition_under_lock` is the one
    // transition: it looks the worker up, checks the revision when the
    // caller names one, writes a status that differs from the current one,
    // runs `on_status_changed` and publishes `StatusChanged`, so no two
    // writers interleave and no subscriber sees one worker's events out of
    // order. `demote_before_removal` is the one other write, the removal's
    // silent NotReady over Ready, a step of `remove_inner` under the same
    // lock; it publishes nothing. A registration's replacement
    // (`register_or_replace_clearing_drain`) starts Pending where it
    // inherited Draining: a silent step of `replace_as` under that lock,
    // ahead of its `Replaced` event. A registration of another worker
    // (`register_or_replace_starting_anew`) starts Pending whatever it
    // inherited but Draining, by a second silent step there, with its
    // probes counted anew. The registry has no opinion on which
    // edges are legal: the callers own the rules (the registry enforces
    // none). A rule that depends on the worker's current status is decided
    // in the primitive's closure, under the lock, so the status it reads is
    // the one the write lands on; decided outside, another writer's status
    // landing between the read and the write was written over (a probe's
    // `Failed` by the mesh hint's `Ready`, a probe's `NotReady` by the drain
    // step's `Draining`). A writer whose target does not depend on the
    // current status names it outright. This table is the whole set of
    // them:
    //
    //   writer                     edge(s)                          through
    //   health probes              Pending/NotReady/Failed -> Ready `apply_if_revision`
    //   (WorkerManager)            Pending/NotReady -> Failed       (decided under the lock)
    //                              Ready -> NotReady
    //   connect signal             any but Draining -> Ready        `apply_if_revision`
    //   (WorkerManager)            (a ZMQ handshake, or a worker
    //                              without health checks; a probed
    //                              worker's signal moves its probe)
    //   mesh health hint           Pending/NotReady -> Ready        `transition_under_lock`
    //   (`on_remote_worker_state`) Ready -> NotReady                (decided under the lock)
    //   drain step                 Ready -> Draining                `apply_if_revision`
    //   (removal workflow)                                          (decided under the lock)
    //   activation step            Pending/NotReady/Failed -> Ready `apply_if_revision`
    //   (registration workflow)                                     (decided under the lock)
    //   property update that       any but Draining -> Ready        `apply_if_revision`
    //   turns health checks off                                     (decided under the lock)
    //   removal (`remove_inner`)   Ready -> NotReady, no event      `demote_before_removal`
    //   registration               Draining -> Pending, no event    in `replace_as`
    //   (`register_or_replace_clearing_drain`)
    //   registration of another    any but Draining -> Pending,     in `replace_as`
    //   worker                     no event
    //   (`register_or_replace_starting_anew`)
    //
    // One status write is not a transition and stays outside: a mesh
    // import's status is set at its construction, before registration. The
    // revision-checked writers discard an outcome that lost a race with a
    // same-URL `replace()`.
    // ───────────────────────────────────────────────────────────────────

    /// Register a new worker (create-only).
    ///
    /// Returns the new `WorkerId` on success, or `None` if a worker with
    /// the same URL is already registered and active. A URL that was
    /// pre-reserved via [`Self::reserve_id_for_url`] but has no worker yet
    /// is treated as a new registration (reuses the reserved ID).
    ///
    /// Emits [`WorkerEvent::Registered`] on success. Holds the per-worker
    /// mutation lock through the index updates, origin record and queuing
    /// of the event. A batch releases events in order after publication,
    /// so a concurrent same-ID event cannot overtake `Registered`.
    pub fn register(&self, worker: Arc<dyn Worker>) -> Option<WorkerId> {
        self.register_inner(worker, WorkerOrigin::Local, true)
    }

    /// Register or replace a worker (upsert).
    ///
    /// Returns the resulting `WorkerId`. Used by internal callers (K8s
    /// discovery, startup) that need idempotent registration. If the URL
    /// is new (or pre-reserved), behaves like [`Self::register`] and emits
    /// [`WorkerEvent::Registered`]. If the URL already has an active
    /// worker, delegates to [`Self::replace`] and emits
    /// [`WorkerEvent::Replaced`].
    ///
    /// Holds the per-worker mutation lock for the duration of the
    /// underlying `register` or `replace` call.
    pub fn register_or_replace(&self, worker: Arc<dyn Worker>) -> WorkerId {
        self.upsert(worker, ReplacementStatus::Inherit)
    }

    /// [`Self::register_or_replace`] for a registration of the URL: over a
    /// worker that reads `Draining` the replacement reads `Pending`, and over
    /// a `Failed` worker it resets probe counters and takes the new worker's
    /// admission status when that is not `Failed`. Both are written under the
    /// per-worker mutation lock ahead of [`WorkerEvent::Replaced`], with no
    /// `StatusChanged` event, so the worker is admitted as any new worker is
    /// and a removal pinned to the worker it replaced leaves it. Every other
    /// writer leaves a draining worker as it is: an update, an import and
    /// [`Self::register_or_replace`] keep the mark and go with the removal.
    pub fn register_or_replace_clearing_drain(&self, worker: Arc<dyn Worker>) -> WorkerId {
        self.upsert(
            worker,
            ReplacementStatus::AdmitRegistration { clear_drain: true },
        )
    }

    /// [`Self::register_or_replace`] for a registration of the URL as
    /// another worker than the one that stands there: the replacement is
    /// admitted anew. Its probe counters are reset and it reads `Pending`,
    /// unless it reads `Draining`. Both are written under the per-worker
    /// mutation lock, ahead of the [`WorkerEvent::Replaced`] event (the
    /// worker in it reads so), and no `StatusChanged` is published. So no
    /// probe of the worker it replaced counts for it, and none readies it.
    /// The requests in flight and the circuit breaker pass on as at every
    /// replacement. With `clear_drain` a removal's `Draining` mark is
    /// cleared too, as [`Self::register_or_replace_clearing_drain`] clears
    /// it.
    pub fn register_or_replace_starting_anew(
        &self,
        worker: Arc<dyn Worker>,
        clear_drain: bool,
    ) -> WorkerId {
        self.upsert(worker, ReplacementStatus::StartAnew { clear_drain })
    }

    /// The upsert behind [`Self::register_or_replace`],
    /// [`Self::register_or_replace_clearing_drain`] and
    /// [`Self::register_or_replace_starting_anew`].
    fn upsert(&self, worker: Arc<dyn Worker>, status_policy: ReplacementStatus) -> WorkerId {
        // Try to create first — succeeds for fresh URLs and pre-reserved IDs
        // (where url_to_id has an entry but workers does not).
        if let Some(id) = self.register(worker.clone()) {
            return id;
        }
        #[cfg(any(test, feature = "test-util"))]
        self.pause_upsert();

        // URL exists with an active worker — replace it. This is the "node
        // claims this URL" path (startup workflows, K8s discovery): if a
        // mesh import won the race for the URL, the local registration must
        // take ownership back, else the worker is never published and a peer
        // tombstone could delete a locally-configured worker. The promotion
        // happens inside replace_inner, under the per-worker mutation lock.
        if let Some(existing_id) = self.url_to_id.get(worker.url()).map(|e| e.clone()) {
            #[cfg(any(test, feature = "test-util"))]
            self.pause_upsert();
            if !self.replace_as(
                Replacement::Registration,
                &existing_id,
                Arc::clone(&worker),
                Some(WorkerOrigin::Local),
                None,
                None,
                status_policy,
            ) {
                tracing::warn!(
                    "register_or_replace: worker {} was removed during replace",
                    existing_id.as_str()
                );
                #[cfg(any(test, feature = "test-util"))]
                self.pause_upsert();
                // A replacement is refused where no worker stands under the
                // id or the worker there serves another URL. A worker of
                // another URL would refuse it again, so that id is returned
                // as it was. Otherwise the removal of the worker ended
                // behind the read of the binding (a reservation may hold the
                // URL by now, and a worker of this URL may have entered
                // under the id since): the worker handed in is not dropped,
                // the upsert starts over and replaces what stands by then.
                let another_url_stands = self
                    .workers
                    .get(&existing_id)
                    .is_some_and(|standing| standing.url() != worker.url());
                if !another_url_stands {
                    return self.upsert(worker, status_policy);
                }
            }
            return existing_id;
        }

        // The registration was refused and the URL now reads free: a removal
        // of the worker that stood there ended in between. Another caller
        // may have bound the URL since, so nothing is cleared here: the
        // upsert starts over and meets what stands by then. Each start over
        // takes one more removal by another caller.
        #[cfg(any(test, feature = "test-util"))]
        self.pause_upsert();
        self.upsert(worker, status_policy)
    }

    /// Test support for the interleaving proofs of [`Self::upsert`]: takes
    /// the next pause a test laid, reports in and waits to be let go.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::expect_used,
        reason = "test support: a hook nobody observes must fail the test that set it"
    )]
    fn pause_upsert(&self) {
        let pause = self.transition_test_hooks.lock().upsert_pauses.pop_front();
        if let Some((reached, resume)) = pause {
            reached.send(()).expect("upsert observer is listening");
            resume
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("test releases the paused upsert");
        }
    }

    /// Replace an existing worker with a new one (overwrite-then-diff).
    ///
    /// Updates the worker object in-place and diffs the model index to avoid
    /// a transient gap where the worker is missing from indexes. Leaves the
    /// origin untouched; callers that claim the worker for this node use
    /// [`Self::replace_claiming_local`] instead.
    ///
    /// Returns `true` if the worker was replaced, `false` if the ID was
    /// not found or the URL would change (URL changes require
    /// remove + register instead).
    ///
    /// Emits [`WorkerEvent::Replaced`] on success. Holds the per-worker
    /// mutation lock through the diff and queuing of the event.
    pub fn replace(&self, worker_id: &WorkerId, new_worker: Arc<dyn Worker>) -> bool {
        self.replace_inner(worker_id, new_worker, None, None, None)
    }

    /// Replace an existing worker and claim local ownership of its URL.
    ///
    /// Same as [`Self::replace`], plus the origin promotion that
    /// [`Self::register_or_replace`] performs: the caller configures this
    /// worker on this node, so the worker must be published to the mesh and
    /// must not be deleted by a peer tombstone.
    ///
    /// Used by a metadata update of `/workers/{worker_id}`, which answers 202
    /// and registers later, so other writes for the same URL can land in
    /// between (a `PUT` goes through
    /// [`Self::replace_claiming_local_unless_draining`]). Both
    /// preconditions are checked under the per-worker mutation lock and the
    /// call returns `false` if either fails:
    ///
    /// - `worker_id` still exists — a `DELETE` (or `DELETE` + `POST`) makes
    ///   the late write fail instead of resurrecting a deleted worker or
    ///   overwriting a newly created one.
    /// - the worker is still at `expected_revision` — a second `PUT` that
    ///   finished first makes the older, slower one fail instead of silently
    ///   restoring the older specification.
    /// When the replacement disables health checks, its status is moved to
    /// `Ready` (unless `Draining`) under the same mutation lock before
    /// [`WorkerEvent::Replaced`] is published, so a claimed `Failed` worker
    /// with checks disabled is never scheduled for removal.
    pub fn replace_claiming_local(
        &self,
        worker_id: &WorkerId,
        new_worker: Arc<dyn Worker>,
        expected_revision: u64,
    ) -> bool {
        self.replace_as(
            Replacement::Carry,
            worker_id,
            new_worker,
            Some(WorkerOrigin::Local),
            Some(Expected {
                revision: expected_revision,
                refuse_draining: false,
            }),
            None,
            ReplacementStatus::Carry {
                ready_if_unprobed: true,
            },
        )
    }

    /// [`Self::replace_claiming_local`] for `PUT /workers/{worker_id}`: it
    /// also returns `false` when the worker reads `Draining`, checked under
    /// the same lock. A removal's mark leaves the revision as it is, so a
    /// `PUT` answered before the mark would otherwise write its replacement
    /// onto a worker that is leaving. Over a `Failed` worker it resets probe
    /// counters and takes the new worker's admission status ahead of
    /// [`WorkerEvent::Replaced`].
    pub fn replace_claiming_local_unless_draining(
        &self,
        worker_id: &WorkerId,
        new_worker: Arc<dyn Worker>,
        expected_revision: u64,
    ) -> bool {
        self.replace_as(
            Replacement::Registration,
            worker_id,
            new_worker,
            Some(WorkerOrigin::Local),
            Some(Expected {
                revision: expected_revision,
                refuse_draining: true,
            }),
            None,
            ReplacementStatus::AdmitRegistration { clear_drain: false },
        )
    }

    /// [`Self::replace_as`] for a rebuild that carries the replaced worker's
    /// settings on.
    fn replace_inner(
        &self,
        worker_id: &WorkerId,
        new_worker: Arc<dyn Worker>,
        promote_origin: Option<WorkerOrigin>,
        expected: Option<Expected>,
        import: Option<ImportRecord>,
    ) -> bool {
        self.replace_as(
            Replacement::Carry,
            worker_id,
            new_worker,
            promote_origin,
            expected,
            import,
            ReplacementStatus::Inherit,
        )
    }

    /// Core replacement shared by [`Self::replace`] and
    /// [`Self::register_or_replace`]. `promote_origin` is applied under the
    /// per-worker mutation lock, before the `Replaced` event, so consumers
    /// observing the event see the final origin (the outbound mesh sync
    /// publishes a claimed worker immediately) and a concurrent `remove()`
    /// cannot orphan the entry. `import` names the publication a mesh
    /// import is rebuilt to: the import's origin and record are read again
    /// under the lock (`import_rebuild_wanted`: a local claim, or a
    /// publication at or past this version, that landed in between aborts
    /// the replacement, as a removal does for `remove_inner`; a replacement
    /// without a usable spec keeps an import built from one), and the record
    /// is written before the lock is released, so the compare and the write
    /// are one step. `expected` is what the caller asks of the worker it
    /// replaces ([`Expected`]), tested under the same lock: a miss aborts
    /// the replacement. `replacement` tells the settle of the models' retry
    /// settings whether a registration resolved the worker: a rebuild that
    /// carries an import on stays an import there, whatever origin it is
    /// promoted to. `status_policy` controls how the inherited lifecycle
    /// status is adjusted under the lock ahead of [`WorkerEvent::Replaced`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the one core of every replacement: each argument is one choice of its caller"
    )]
    fn replace_as(
        &self,
        replacement: Replacement,
        worker_id: &WorkerId,
        new_worker: Arc<dyn Worker>,
        promote_origin: Option<WorkerOrigin>,
        expected: Option<Expected>,
        import: Option<ImportRecord>,
        status_policy: ReplacementStatus,
    ) -> bool {
        // Serialize concurrent replacements for the same worker ID.
        // Lock is held only during the in-memory diff (no I/O, microseconds).
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();
        let _guard = lock.lock();

        if let Some(record) = import {
            if !self.import_rebuild_wanted(worker_id, record) {
                drop(_guard);
                self.forget_lock_of_missing(worker_id, lock);
                return false;
            }
        }

        let old_worker = match self.workers.get(worker_id) {
            Some(entry) => entry.clone(),
            None => {
                drop(_guard);
                self.forget_lock_of_missing(worker_id, lock);
                return false;
            }
        };

        // Each replacement bumps the revision (see `inherit_shared_state_from`
        // below), so a caller that captured the revision before it started can
        // detect that another replacement landed first and give up.
        if let Some(Expected {
            revision: expected,
            refuse_draining,
        }) = expected
        {
            let current = old_worker.revision();
            if current != expected {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    worker_url = old_worker.redacted_url(),
                    expected,
                    current,
                    "Aborting replacement: worker was replaced before the lock was acquired"
                );
                return false;
            }
            // Under the lock the removal's drain writes its mark under.
            if refuse_draining && old_worker.status() == WorkerStatus::Draining {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    worker_url = old_worker.redacted_url(),
                    "Aborting replacement: a removal is draining the worker"
                );
                return false;
            }
        }

        // URL changes are not supported via replace — use remove + register instead
        if old_worker.url() != new_worker.url() {
            tracing::error!(
                old_url = old_worker.redacted_url(),
                new_url = new_worker.redacted_url(),
                "replace() does not support URL changes"
            );
            return false;
        }

        // Capture before deindexing untracks `old_worker`, so the monitor
        // event names every group it leaves.
        let old_indexed_models = self.indexed_model_ids(&old_worker);

        // Read before `new_worker` is current, so no refresh of its cards
        // falls between the fleet's read of them and the index's.
        let (new_model_ids, new_alias_claims) = registration_models(&new_worker);
        let new_models: HashSet<String> = new_model_ids.into_iter().collect();
        let new_self_hosted = is_self_hosted(new_worker.as_ref());

        // Release the verdict while `old_worker` is still the current handle
        // and before the swap: the replacement inherits the shared runtime,
        // and a flag carried onto a possibly different model set would leak
        // its counter. The next poll re-derives the verdict for the URL.
        let entering = Some(Arc::clone(&new_worker));
        let intended_status = new_worker.status();
        let health_check_disabled = new_worker.metadata().health_config.disable_health_check;
        let mut promote_to_ready = false;
        let prepare = || {
            if !new_worker.inherit_shared_state_from(&*old_worker) {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    worker_url = old_worker.redacted_url(),
                    "replace() did not preserve shared mutable worker state"
                );
            }
            let reset_probes = || {
                if let Some(state) = new_worker.runtime_state() {
                    state.consecutive_failures_reset();
                    state.consecutive_successes_reset();
                    state.total_pending_probes_reset();
                }
            };
            // Non-Ready adjustments land before the registry swap; promotions
            // to Ready wait until routing indexes are updated below (still
            // under the mutation lock and ahead of `WorkerEvent::Replaced`), so
            // no live index lists a failed predecessor as Ready under its old
            // models. A generation a reader loaded before the swap still holds
            // the predecessor, which reads Ready with the shared runtime.
            match status_policy {
                ReplacementStatus::Inherit => {}
                ReplacementStatus::StartAnew { clear_drain } => {
                    reset_probes();
                    if clear_drain || new_worker.status() != WorkerStatus::Draining {
                        new_worker.set_status(WorkerStatus::Pending);
                    }
                }
                ReplacementStatus::AdmitRegistration { clear_drain } => {
                    if clear_drain && new_worker.status() == WorkerStatus::Draining {
                        new_worker.set_status(WorkerStatus::Pending);
                    } else if new_worker.status() == WorkerStatus::Failed
                        && intended_status != WorkerStatus::Failed
                    {
                        reset_probes();
                        if intended_status == WorkerStatus::Ready {
                            promote_to_ready = true;
                        } else {
                            new_worker.set_status(intended_status);
                        }
                    }
                }
                ReplacementStatus::Carry { ready_if_unprobed } => {
                    if ready_if_unprobed
                        && health_check_disabled
                        && new_worker.status() != WorkerStatus::Draining
                    {
                        reset_probes();
                        if new_worker.status() != WorkerStatus::Ready {
                            promote_to_ready = true;
                        }
                    }
                }
            }
        };
        let (left, mut update) =
            self.leave_with_flag_lowered(worker_id, Some(&old_worker), entering, prepare);
        self.note_entering(&mut update, new_worker.as_ref(), left.is_some());

        // The old instance stays alive in the handles that hold it (a load
        // guard taken before the replacement) and writes under the URL until
        // they go: the series store keeps its witness, so a later removal of
        // the URL drops those writes until the old instance is gone too.
        Metrics::worker_replaced(old_worker.url(), Arc::downgrade(&old_worker));
        // A replacement of another type, mode or primary model leaves one
        // pool group and joins another, in this one step.
        self.pool_sizes
            .replaced(old_worker.as_ref(), new_worker.as_ref());

        // The replacement's series are its own from here: its HTTP/2 flag,
        // and the breaker it ends with, the adopted one or one of its own.
        // Its build wrote none, so a replacement that never got here left
        // the old worker's series as they stood.
        new_worker.publish_series();

        // The replacement owns its handshake driver. Release any binds the
        // retired instance still holds while waiting for the engine.
        old_worker.abort_background_tasks();

        let old_models: HashSet<String> = self.models_left_by(&old_worker).into_iter().collect();

        // Diff model indexes: remove stale, add new.
        // The origin the replacement enters the index under: the one this
        // call promotes it to, else the one the worker holds. A rebuild that
        // carries an import on enters as the import it replaces, whatever
        // origin this call promotes it to: no registration resolved its
        // settings, so it still gives its models none.
        let carries_an_import =
            replacement == Replacement::Carry && self.marked_as_import(&old_models, &old_worker);
        let entered_origin = if carries_an_import {
            WorkerOrigin::Mesh
        } else {
            promote_origin
                .or_else(|| self.origin_of(worker_id))
                .unwrap_or(WorkerOrigin::Local)
        };
        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.before_model_deindex);
        for removed_model in old_models.difference(&new_models) {
            // The index write settles the model's retry settings on the
            // workers it keeps, inside its guard: a model the replacement
            // leaves with no worker keeps none.
            self.remove_worker_from_model_index(removed_model, &old_worker);
        }
        for added_model in new_models.difference(&old_models) {
            self.add_worker_to_model_index(added_model, new_worker.clone(), entered_origin);
            self.drop_alias_shadowed_by_model(&mut update, added_model);
        }
        // For models that stayed the same, update the worker reference in the index
        for kept_model in old_models.intersection(&new_models) {
            self.add_worker_to_model_index(kept_model, new_worker.clone(), entered_origin);
            self.drop_alias_shadowed_by_model(&mut update, kept_model);
        }

        // Update alias claims after canonical indexes so collision checks and
        // alias reconciliation see the final worker set for each canonical model.
        let added_claims = self.filter_alias_claims(new_alias_claims);
        let old_claims = update.alias_claims.replace_worker(
            worker_id.clone(),
            new_self_hosted,
            added_claims.clone(),
        );
        for (alias, canonical_id) in old_claims {
            self.reconcile_alias_after_release(&mut update, &alias, &canonical_id);
        }
        for (alias, canonical_id) in added_claims {
            self.activate_model_alias(&mut update, &alias, &canonical_id, true);
        }
        self.membership_changed(update, left.is_some());

        self.warn_on_sampling_defaults_divergence_for_worker(&new_worker);

        if old_worker.worker_type() != new_worker.worker_type() {
            if let Some(mut type_workers) = self.type_workers.get_mut(old_worker.worker_type()) {
                type_workers.remove(worker_id);
            }
            self.type_workers
                .entry(*new_worker.worker_type())
                .or_default()
                .insert(worker_id.clone());
        }

        if old_worker.connection_mode() != new_worker.connection_mode() {
            if let Some(mut conn_workers) = self
                .connection_workers
                .get_mut(old_worker.connection_mode())
            {
                conn_workers.remove(worker_id);
            }
            self.connection_workers
                .entry(*new_worker.connection_mode())
                .or_default()
                .insert(worker_id.clone());
        }

        if let Some(origin) = promote_origin {
            self.worker_origins.insert(worker_id.clone(), origin);
            // A claimed import is this node's worker from here on; the
            // publication it was built from no longer matters, except for
            // its version. The claim publishes the key at the shared
            // runtime's revision, which restarts at zero with the process
            // (a node back under its name claims its earlier life's key at
            // revision 1, whatever that life reached), and a peer follows a
            // publication only above the version it recorded for the
            // import. The revision is raised past the record's version
            // before the `Replaced` event, so the claim outranks every
            // version this node saw for the key: the record's version is
            // the latest it imported. A later publication of the earlier
            // life that a peer saw first reaches this node after the claim
            // and is answered by the worker-sync adapter, which raises the
            // revision past it and publishes the worker again.
            if let Some((_, record)) = self.import_records.remove(worker_id) {
                new_worker.raise_revision_to(record.version + 1);
            }
        }
        if let Some(record) = import {
            // The rebuild says what the import is built from now. A claim or
            // a removal in between dropped the record, and it must not come
            // back: `alter` writes an existing entry only.
            self.import_records.alter(worker_id, |_, _| record);
        }

        if promote_to_ready {
            new_worker.set_status(WorkerStatus::Ready);
            Self::on_status_changed(&new_worker, WorkerStatus::Ready);
        }

        self.announce_with_models(
            WorkerEvent::Replaced {
                worker_id: worker_id.clone(),
                old: old_worker,
                new: new_worker,
            },
            old_indexed_models,
        );

        true
    }

    /// Atomically transition a worker's lifecycle status and emit a
    /// `StatusChanged` event if it actually changed.
    ///
    /// This is a pure mutation primitive — the registry has no opinion on
    /// when a worker should transition. The caller (typically
    /// `WorkerManager`) owns the state machine logic.
    ///
    /// The per-worker mutation lock guarantees:
    ///   1. The status read, write, and event emission are atomic per
    ///      worker.
    ///   2. Two concurrent calls cannot interleave to publish events out
    ///      of order for the same worker.
    ///
    /// Returns `Some((old, new))` if the status changed, `None` if the
    /// worker is gone or the status was already `new_status`.
    ///
    /// Emits [`WorkerEvent::StatusChanged`] on transition.
    pub fn transition_status(
        &self,
        worker_id: &WorkerId,
        new_status: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.transition_status_inner(worker_id, None, new_status)
    }

    /// Same as [`Self::transition_status`], but becomes a no-op if the
    /// currently installed worker revision no longer matches
    /// `expected_revision`.
    ///
    /// Used by health probes that must discard stale probe outcomes
    /// after a same-URL `replace()`.
    ///
    /// Emits [`WorkerEvent::StatusChanged`] on transition. Holds the
    /// per-worker mutation lock.
    pub fn transition_status_if_revision(
        &self,
        worker_id: &WorkerId,
        expected_revision: u64,
        new_status: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.transition_status_inner(worker_id, Some(expected_revision), new_status)
    }

    /// Apply a worker-local mutation while holding the per-worker lock
    /// and optionally queue a `StatusChanged` event under the same lock.
    ///
    /// Used by `WorkerManager` so counter mutation and revision-checked
    /// status transitions cannot race a same-URL `replace()`, and by the
    /// drain step, whose Ready check is the closure's. The closure returns
    /// `(result, Option<new_status>)`; a transition is emitted only when
    /// the candidate status differs from the current one. A caller whose
    /// target depends on the current status reads it in the closure: that
    /// read is under the lock, so no other writer lands between it and the
    /// write.
    ///
    /// Returns `None` when the worker is gone or the revision no longer
    /// matches. Otherwise returns `Some((result, transition))` where
    /// `transition` is `Some((old, new))` if a `StatusChanged` event was
    /// emitted.
    ///
    /// Emits [`WorkerEvent::StatusChanged`] only when the candidate
    /// status differs. Holds the per-worker mutation lock for the whole
    /// closure.
    pub fn apply_if_revision<T, F>(
        &self,
        worker_id: &WorkerId,
        expected_revision: u64,
        f: F,
    ) -> Option<(T, Option<(WorkerStatus, WorkerStatus)>)>
    where
        F: FnOnce(&Arc<dyn Worker>) -> (T, Option<WorkerStatus>),
    {
        self.transition_under_lock(worker_id, Some(expected_revision), f)
    }

    /// The one place a registered worker's status transitions. Under the
    /// worker's mutation lock: the worker is looked up (gone -> `None`), its
    /// revision checked when the caller names one (moved on -> `None`), `f`
    /// runs with the worker and answers a result and the status it wants;
    /// a status that differs from the current one is written, followed by
    /// [`Self::on_status_changed`] and one `StatusChanged` event, all before
    /// the lock is released. Returns the result and the transition, if any.
    /// A caller whose target depends on the current status reads it in
    /// `f`, under the lock, never before the call: a status read outside
    /// the lock may be gone by the time the write lands.
    /// Other status writes reach a registered worker without publishing
    /// `StatusChanged`: the removal's [`Self::demote_before_removal`], and
    /// `replace_as`'s `ReplacementStatus` adjustments (clearing `Draining`,
    /// laying `Pending` on `StartAnew`, resetting `Failed` to admission status
    /// on registration replacements, and promoting to `Ready` when a local
    /// replacement disables health checks — promotions to `Ready` run
    /// [`Self::on_status_changed`] after index updates, ahead of `Replaced`).
    fn transition_under_lock<T, F>(
        &self,
        worker_id: &WorkerId,
        expected_revision: Option<u64>,
        f: F,
    ) -> Option<(T, Option<(WorkerStatus, WorkerStatus)>)>
    where
        F: FnOnce(&Arc<dyn Worker>) -> (T, Option<WorkerStatus>),
    {
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();

        #[cfg(any(test, feature = "test-util"))]
        #[expect(
            clippy::expect_used,
            reason = "test support: a hook nobody observes must fail the test that set it"
        )]
        {
            let pause = self.transition_test_hooks.lock().before_lock.take();
            if let Some((reached, resume)) = pause {
                reached.send(()).expect("transition observer is listening");
                resume
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .expect("test releases the paused transition");
            }
        }

        let _guard = lock.lock();

        let Some(worker) = self.workers.get(worker_id).map(|entry| entry.clone()) else {
            drop(_guard);
            self.forget_lock_of_missing(worker_id, lock);
            return None;
        };
        if expected_revision.is_some_and(|revision| worker.revision() != revision) {
            return None;
        }

        let old_status = worker.status();
        let (result, candidate_status) = f(&worker);
        let transition = match candidate_status {
            Some(new_status) if new_status != old_status => {
                worker.set_status(new_status);
                Self::on_status_changed(&worker, new_status);
                self.announce(WorkerEvent::StatusChanged {
                    worker_id: worker_id.clone(),
                    worker: worker.clone(),
                    old_status,
                    new_status,
                });
                Some((old_status, new_status))
            }
            _ => None,
        };

        Some((result, transition))
    }

    /// The removal's demotion, under the worker's mutation lock in
    /// `remove_inner`: a Ready worker about to leave `self.workers` is made
    /// ineligible first, so routing snapshots that still hold it see it so
    /// by the time the removal becomes visible. No event: the `Removed`
    /// event that follows is the one subscribers act on, and a
    /// `StatusChanged` beside it would be a second notice of the same exit.
    fn demote_before_removal(worker: &Arc<dyn Worker>) {
        if worker.status() == WorkerStatus::Ready {
            worker.set_status(WorkerStatus::NotReady);
        }
    }

    // ───────────────────────────────────────────────────────────────────
    // 6. Update — config (no event)
    // ───────────────────────────────────────────────────────────────────

    /// Write a host's own retry config for a model group (last write wins).
    ///
    /// No registration calls this: the registry settles a group's config on
    /// the retry overrides its workers carry, at every change of them. A
    /// config written here stands until a worker that carries an override
    /// enters the group, or the group's last worker leaves.
    /// If `enabled` is false, `max_retries` is normalised to 1 before
    /// storage. Holds no registry locks. Emits no events.
    pub fn set_model_retry_config(&self, model_id: &str, mut config: RetryConfig, enabled: bool) {
        if !enabled {
            config.max_retries = 1;
        }
        let written = ModelRetry {
            config,
            derived: false,
        };
        match self.model_retry_configs.entry(model_id.to_string()) {
            Entry::Occupied(mut stored) => {
                self.count_retry_allowance(Some(stored.get()), Some(&written));
                stored.insert(written);
            }
            Entry::Vacant(vacant) => {
                self.count_retry_allowance(None, Some(&written));
                vacant.insert(written);
            }
        }
    }

    /// Settle a model group's retry settings on `members`, the workers a
    /// change of its index entry leaves; `entered` is the worker the change
    /// added.
    ///
    /// The two writers of an entry's members call this inside the entry's
    /// guard, so the settings and the workers they come from change as one
    /// step: no registration, replacement or removal of another worker of
    /// the group falls between them. The newest member whose spec carries a
    /// retry override gives the settings (a replacement is the newest); where
    /// no member carries one the settled entry goes, and a reader falls back
    /// to the router's own settings.
    ///
    /// A host's own write ([`Self::set_model_retry_config`]) is replaced
    /// only by a worker with an override that enters, and goes with the
    /// group's last worker.
    ///
    /// A member imported from a peer gives no settings: an import is built
    /// without resolved resilience settings, so the node keeps reading its
    /// own until a worker registered on it carries an override. A rebuild
    /// that carries an import on stays one; a registration at its address
    /// does not.
    ///
    /// Lock order: an entry of `model_index`, and inside it one of
    /// `model_imports`, then one of `model_retry_configs`; nothing takes
    /// them the other way.
    fn settle_model_retry(
        &self,
        model_id: &str,
        members: &[Arc<dyn Worker>],
        entered: Option<(&Arc<dyn Worker>, WorkerOrigin)>,
    ) {
        let imports = self.settle_model_imports(model_id, members, entered);
        if members.is_empty() {
            self.model_retry_configs.remove_if(model_id, |_, stored| {
                self.count_retry_allowance(Some(stored), None);
                true
            });
            return;
        }
        let newest = members.iter().rev().find(|member| {
            Self::carries_retry_override(member.as_ref())
                && !imports.iter().any(|import| Arc::ptr_eq(import, member))
        });
        let Some(newest) = newest else {
            self.model_retry_configs.remove_if(model_id, |_, stored| {
                if stored.derived {
                    self.count_retry_allowance(Some(stored), None);
                }
                stored.derived
            });
            return;
        };
        let resolved = newest.resilience();
        let mut config = resolved.retry.clone();
        if !resolved.retry_enabled {
            config.max_retries = 1;
        }
        let settled = ModelRetry {
            config,
            derived: true,
        };
        match self.model_retry_configs.entry(model_id.to_string()) {
            Entry::Occupied(mut stored) => {
                let entered_gives = entered.is_some_and(|(worker, origin)| {
                    origin != WorkerOrigin::Mesh && Self::carries_retry_override(worker.as_ref())
                });
                if stored.get().derived || entered_gives {
                    self.count_retry_allowance(Some(stored.get()), Some(&settled));
                    stored.insert(settled);
                }
            }
            Entry::Vacant(vacant) => {
                self.count_retry_allowance(None, Some(&settled));
                vacant.insert(settled);
            }
        }
    }

    /// Keep the model's imported members in step with `members`, the workers
    /// a change of its index entry leaves, and return them. Called inside
    /// the entry's guard; `entered` is the worker the change added, with
    /// the origin it enters under. A model that never held an import costs
    /// one probe.
    fn settle_model_imports(
        &self,
        model_id: &str,
        members: &[Arc<dyn Worker>],
        entered: Option<(&Arc<dyn Worker>, WorkerOrigin)>,
    ) -> Vec<Arc<dyn Worker>> {
        let entered_import = match entered {
            Some((worker, WorkerOrigin::Mesh)) => Some(worker),
            _ => None,
        };
        if entered_import.is_none() && !self.model_imports.contains_key(model_id) {
            return Vec::new();
        }
        let mut imports = self
            .model_imports
            .remove(model_id)
            .map(|(_, imports)| imports)
            .unwrap_or_default();
        imports.retain(|import| members.iter().any(|member| Arc::ptr_eq(member, import)));
        if let Some(worker) = entered_import {
            if !imports.iter().any(|import| Arc::ptr_eq(import, worker)) {
                imports.push(Arc::clone(worker));
            }
        }
        if !imports.is_empty() {
            self.model_imports
                .insert(model_id.to_string(), imports.clone());
        }
        imports
    }

    /// Whether `worker` stands marked as an import of one of `models`. A
    /// mark is read under the guard of its model's index entry, the guard
    /// the settle writes it under.
    fn marked_as_import(&self, models: &HashSet<String>, worker: &Arc<dyn Worker>) -> bool {
        models.iter().any(|model_id| {
            self.model_index.get(model_id).is_some_and(|_entry| {
                self.model_imports
                    .get(model_id)
                    .is_some_and(|imports| imports.iter().any(|import| Arc::ptr_eq(import, worker)))
            })
        })
    }

    /// Whether a worker's spec carries a retry override.
    fn carries_retry_override(worker: &dyn Worker) -> bool {
        let overrides = &worker.metadata().spec.resilience;
        overrides.max_retries.is_some()
            || overrides.initial_backoff_ms.is_some()
            || overrides.max_backoff_ms.is_some()
            || overrides.backoff_multiplier.is_some()
            || overrides.jitter_factor.is_some()
            || overrides.disable_retry.is_some()
    }

    /// Write refreshed model cards only if `worker` is still the current handle.
    ///
    /// The cards the worker holds already write nothing and publish nothing:
    /// a refresh that repeats them leaves every answer a snapshot keeps as
    /// it is. Other cards are stored in place, so rotations and tables keyed
    /// by the handle stand, and each model snapshot that holds the worker is
    /// published again over the same list, with the global one: what a host's
    /// value of a generation keeps from its workers' cards is read again by
    /// the next request.
    /// The model index and registration-time alias claims stay as registration
    /// or replacement wrote them, so the worker is found by its handle, not by
    /// its refreshed cards.
    ///
    /// Returns whether the cards changed. Emits no events.
    pub fn refresh_models(&self, worker: &Arc<dyn Worker>, models: Vec<ModelCard>) -> bool {
        if worker.models() == models {
            return false;
        }
        let empty = {
            let mut edge = self.hold_overload_edge();
            if !self.is_current_handle(worker) {
                return false;
            }
            // A fleet build reads the cards twice, for its count and its
            // value, under the publication lock: they change under it too.
            let mut publication = self.global_routing_update.lock();
            worker.set_models(models);
            publication.cards_changed = true;
            drop(publication);
            worker
                .is_overloaded()
                .then(|| self.update_overload_counts(&mut edge, worker, true))
        };
        self.forget_emptied_overload_counts(empty);
        #[cfg(test)]
        {
            let pause = self.transition_test_hooks.lock().after_card_write.take();
            Self::pause_hook(pause);
        }
        let holding = self.indexed_under(worker);
        // As in add_worker_to_model_index: a replaced snapshot drops after
        // its shard guard, not under it.
        let mut previous = Vec::with_capacity(holding.len());
        for model_id in &holding {
            if let Some(mut entry) = self.model_index.get_mut(model_id) {
                previous.push(Self::published_again(&mut entry));
            }
        }
        drop(previous);
        self.publish_global(self.global_routing_update.lock());
        true
    }

    /// Publishes every model's snapshot again over the same list, with the
    /// global one. Each model's value is built from the one it replaces by
    /// [`Generation::again`], and the global one by
    /// [`Generation::again_fleet`], which falls back to `again`. What they
    /// build anew is read again by the next request; the defaults build the
    /// whole value again ([`Generation::of`], or [`Generation::of_fleet`]
    /// for a fleet value that takes aliases). Such a fleet value keeps what
    /// `again` keeps only where the host overrides `again_fleet` as well.
    /// No worker is written and no list changes.
    ///
    /// For a host that changes what its values keep, with no membership
    /// change at hand. The cost is one [`Generation::again`] call for every
    /// model a worker serves, plus the global snapshot (and one read of
    /// every alias where `of_fleet` builds it), so a host calls it at such a
    /// change of its own and at no request. The generation without a member
    /// is built once with the registry and is not published again.
    ///
    /// Emits no events.
    pub fn publish_again(&self) {
        // As in add_worker_to_model_index: a replaced snapshot drops after
        // its shard guard, not under it.
        let mut previous = Vec::with_capacity(self.model_index.len());
        for mut entry in self.model_index.iter_mut() {
            let next = Arc::new(entry.again());
            previous.push(std::mem::replace(&mut *entry, next));
        }
        drop(previous);
        self.publish_global_again(self.global_routing_update.lock());
    }

    /// One model's snapshot published again over the list it holds. Answers
    /// the snapshot it replaced, for its caller to drop behind the shard
    /// guard.
    fn published_again(entry: &mut Arc<G>) -> Arc<G> {
        let members = Arc::clone(entry.members());
        std::mem::replace(entry, Arc::new(G::of(members)))
    }

    /// The models whose index entry holds `worker`, by its handle.
    ///
    /// The index is written from a worker's model list as it registers or
    /// takes another's place, and a refresh of the list leaves the index as
    /// it is ([`Self::refresh_models`]). So the entries that hold a worker
    /// are read from the index, and not from its list of the minute.
    fn indexed_under(&self, worker: &Arc<dyn Worker>) -> Vec<String> {
        self.model_index
            .iter()
            .filter(|entry| {
                entry
                    .members()
                    .iter()
                    .any(|member| Arc::ptr_eq(member, worker))
            })
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// The models a removal or a replacement takes `worker` out of: the ones
    /// it lists now, and every one whose index entry still holds it. A
    /// refresh of its list can leave out a model the index keeps, and the
    /// lookup by that model would hand the worker out past its removal.
    fn models_left_by(&self, worker: &Arc<dyn Worker>) -> Vec<String> {
        let mut model_ids = worker_model_ids(worker);
        for held in self.indexed_under(worker) {
            if !model_ids.contains(&held) {
                model_ids.push(held);
            }
        }
        model_ids
    }

    /// Reserve (or retrieve) a stable UUID for a worker URL.
    ///
    /// Used by `WorkerService::create_worker()` to return a worker ID in
    /// the 202 response before the async workflow runs. The workflow's
    /// `register_or_replace()` call will find the pre-reserved entry and
    /// create the worker under this ID. Idempotent — repeated calls for
    /// the same URL return the same ID. Emits no events.
    pub fn reserve_id_for_url(&self, url: &str) -> WorkerId {
        self.url_to_id.entry(url.to_string()).or_default().clone()
    }

    /// Drop a reservation from [`Self::reserve_id_for_url`] whose worker never
    /// registered, so a failed AddWorker does not orphan the entry (#1533).
    /// A URL that already has a live worker is left untouched.
    pub fn release_reservation(&self, url: &str) {
        self.url_to_id
            .remove_if(url, |_, id| !self.workers.contains_key(id));
    }

    // ───────────────────────────────────────────────────────────────────
    // 7. Remove
    // ───────────────────────────────────────────────────────────────────

    /// Remove a worker by ID and clean up every index entry.
    ///
    /// Returns `Some(worker)` if the ID existed, `None` otherwise. Tears
    /// down the URL mapping, per-worker mutation lock, origin record,
    /// model/type/connection indexes, and per-model retry config when the
    /// last worker for a model is removed. Clears per-worker Prometheus
    /// metrics; mesh tombstoning rides the `Removed` event.
    ///
    /// Emits [`WorkerEvent::Removed`] on success. Holds the per-worker
    /// mutation lock for the whole teardown so it cannot race a
    /// concurrent `replace()`.
    pub fn remove(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.remove_inner(worker_id, None, None, false)
    }

    /// Remove the worker only while `condition` reads true of the worker as
    /// it stands, the read and the removal under the same per-worker lock.
    /// The removal workflow's final step removes the incarnation it drained
    /// (the pinned revision, or a rebuild of it that still reads `Draining`
    /// under a mark entered at or below that revision, inherited through a
    /// rebuild nothing re-activated) and leaves a replacement that stands on
    /// its own.
    /// Returns `None` when the worker is gone or the condition reads false.
    pub fn remove_if<F>(&self, worker_id: &WorkerId, mut condition: F) -> Option<Arc<dyn Worker>>
    where
        F: Fn(&Arc<dyn Worker>) -> bool,
    {
        self.remove_inner(worker_id, None, Some(&mut condition), false)
    }

    /// Core removal shared by [`Self::remove`], [`Self::remove_remote`] and
    /// [`Self::remove_if`]. When `expect_origin` is set, the origin is
    /// re-checked after the per-worker mutation lock is acquired and the
    /// removal aborts on a mismatch — a lock-free pre-check alone races
    /// `replace_inner`'s promotion (check Mesh, block on the lock, promotion
    /// lands, then delete a now locally-owned worker). When `condition` is
    /// set, it is read from the worker under the same lock and the removal
    /// returns `None` unless it holds.
    fn remove_inner(
        &self,
        worker_id: &WorkerId,
        expect_origin: Option<WorkerOrigin>,
        condition: Option<RemovalCondition<'_>>,
        keep_reservation: bool,
    ) -> Option<Arc<dyn Worker>> {
        // Acquire the same per-worker lock used by replace() to prevent
        // remove racing with a concurrent replace that has already snapshot
        // the old worker and is about to re-insert.
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();
        let _guard = lock.lock();

        if let Some(condition) = condition {
            let held = self.get(worker_id);
            let holds = held.as_ref().map(condition);
            if holds != Some(true) {
                drop(_guard);
                self.forget_lock_of_missing(worker_id, lock);
                return None;
            }
        }

        if let Some(expected) = expect_origin {
            if self.origin_of(worker_id) != Some(expected) {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    "Aborting removal: worker origin changed before the lock was acquired"
                );
                drop(_guard);
                self.forget_lock_of_missing(worker_id, lock);
                return None;
            }
        }

        // Release the overload count and demote the worker before it leaves
        // `self.workers` — stale-handle writes are dropped after removal, so
        // clearing afterwards would leak the count, and routing snapshots
        // that still hold this worker must already see it ineligible by the
        // time the removal becomes visible.
        let leaving = self
            .workers
            .get(worker_id)
            .map(|entry| Arc::clone(entry.value()));
        // Capture while `worker_id` is still in `self.workers` under its
        // mutation lock, so `release_reservation` and a same-URL registration
        // cannot evict `leaving` from `worker_indexed_models` first.
        let indexed_models = leaving
            .as_ref()
            .and_then(|worker| self.indexed_model_ids(worker));
        let (removed, mut update) =
            self.leave_with_flag_lowered(worker_id, leaving.as_ref(), None, || {
                if let Some(worker) = &leaving {
                    Self::demote_before_removal(worker);
                }
            });
        if let Some(worker) = removed {
            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.after_worker_leave);
            // Retire the URL's series while the URL still maps to this id: a
            // registration of the same URL cannot slip in between and have its
            // fresh series retired under it.
            Metrics::remove_worker_metrics(worker.url(), Arc::downgrade(&worker));
            // Its pool group gives it up in the same step.
            self.pool_sizes.left(worker.as_ref());
            if !keep_reservation {
                self.url_to_id
                    .remove_if(worker.url(), |_, id| id == worker_id);
                self.worker_mutation_locks.remove(worker_id);
            }
            #[cfg(feature = "workflow")]
            self.release_empty_zmq_group(&worker);
            self.worker_origins.remove(worker_id);
            self.import_records.remove(worker_id);

            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.before_model_deindex);
            for model_id in self.models_left_by(&worker) {
                // The index write settles the model's retry settings on the
                // workers it keeps, inside its guard: none once the last
                // worker leaves.
                self.remove_worker_from_model_index(&model_id, &worker);
            }
            for (alias, canonical_id) in update.alias_claims.remove_worker(worker_id) {
                self.reconcile_alias_after_release(&mut update, &alias, &canonical_id);
            }
            self.membership_changed(update, false);
            if let Some(mut type_workers) = self.type_workers.get_mut(worker.worker_type()) {
                type_workers.remove(worker_id);
            }

            if let Some(mut conn_workers) =
                self.connection_workers.get_mut(worker.connection_mode())
            {
                conn_workers.remove(worker_id);
            }

            // Release background work owned by this instance — notably the ZMQ
            // handshake driver, whose bound sockets would otherwise block a
            // re-registration at the same URL until it times out.
            worker.abort_background_tasks();

            // Mesh tombstoning rides the `Removed` event below: the
            // outbound sync loop deletes `worker:{id}` for local workers.

            self.announce_with_models(
                WorkerEvent::Removed {
                    worker_id: worker_id.clone(),
                    worker: worker.clone(),
                },
                indexed_models,
            );

            Some(worker)
        } else {
            drop(update);
            drop(_guard);
            self.forget_lock_of_missing(worker_id, lock);
            None
        }
    }

    /// Gives up `lock`, the mutation lock of `worker_id` that a call has
    /// released, and takes its entry out of the map when no worker stands
    /// under the id and no other call holds it. Only the removal that finds
    /// a worker drops its entry, so one a later call makes would stay.
    fn forget_lock_of_missing(&self, worker_id: &WorkerId, lock: Arc<parking_lot::Mutex<()>>) {
        // Dropped first: of several late calls the last one out then finds
        // the map's reference alone.
        drop(lock);
        if self.workers.contains_key(worker_id) {
            return;
        }
        // References are made under the map's entry lock only, so the map's
        // alone means no call holds this lock or waits on it.
        self.worker_mutation_locks
            .remove_if(worker_id, |_, current| Arc::strong_count(current) == 1);
    }

    /// Remove a worker by URL.
    ///
    /// Thin wrapper over [`Self::remove`] that first resolves the URL to
    /// a `WorkerId`. Returns `None` if no worker is registered at this
    /// URL. Emits [`WorkerEvent::Removed`] on success via the underlying
    /// `remove()` call.
    ///
    /// Only *reads* the `url_to_id` mapping here — the actual removal is
    /// performed inside `remove()` while the per-worker mutation lock is
    /// held. Pre-removing the mapping would open a race where a
    /// concurrent `register()` could reclaim the URL under a new
    /// `WorkerId` before `remove()` takes the lock, and the subsequent
    /// teardown would then delete the new mapping.
    pub fn remove_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        let worker_id = self.resolve_url_to_id(url)?;
        self.remove(&worker_id)
    }

    /// Remove a mesh-imported worker in response to a remote tombstone.
    ///
    /// Removes only when the worker's origin is [`WorkerOrigin::Mesh`],
    /// re-verified under the per-worker mutation lock so a concurrent
    /// local claim (`register_or_replace` promoting the origin) cannot
    /// slip between the check and the removal. A locally-owned worker is
    /// never removed by a peer's tombstone — only the owning node retires
    /// its own key, so a remote tombstone for a local worker is anomalous
    /// and is refused with a warning. Returns the removed worker, or
    /// `None` if the id is unknown or locally owned.
    pub fn remove_remote(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        match self.origin_of(worker_id) {
            Some(WorkerOrigin::Mesh) => {
                self.remove_inner(worker_id, Some(WorkerOrigin::Mesh), None, false)
            }
            Some(WorkerOrigin::Local) => {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    "Refusing remote tombstone for locally-owned worker"
                );
                None
            }
            None => None,
        }
    }

    // ───────────────────────────────────────────────────────────────────
    // 8. Internal helpers
    // ───────────────────────────────────────────────────────────────────

    /// The models whose policy `worker` keeps: every model it serves
    /// ([`worker_model_ids`]), every model its registration listed,
    /// which a refresh of its model list can leave out while the model
    /// index keeps them, and its primary model, which names the policy its
    /// registration built. A model's policy goes once no worker of this node
    /// serves it (see [`Self::serves_model_locally`]), so a workflow that
    /// takes `worker` away asks after each of them.
    pub fn policy_model_ids(worker: &Arc<dyn Worker>) -> Vec<String> {
        let mut model_ids = worker_model_ids(worker);
        let registered = worker.metadata().spec.models.all().iter();
        for model_id in registered
            .map(|card| card.id.as_str())
            .chain([worker.model_id()])
        {
            if !model_ids.iter().any(|known| known == model_id) {
                model_ids.push(model_id.to_string());
            }
        }
        model_ids
    }

    fn sampling_defaults_label(worker: &Arc<dyn Worker>) -> Option<&str> {
        worker
            .metadata()
            .spec
            .labels
            .get(DEFAULT_SAMPLING_PARAMS_LABEL)
            .map(String::as_str)
            .filter(|value| !value.is_empty())
    }

    fn sampling_defaults_values_for_group(
        &self,
        model_id: &str,
        worker_type: WorkerType,
    ) -> Vec<String> {
        self.get_workers_filtered(
            Some(model_id),
            Some(worker_type),
            Some(ConnectionMode::Grpc),
            None,
            false,
        )
        .into_iter()
        .filter_map(|worker| Self::sampling_defaults_label(&worker).map(str::to_owned))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
    }

    fn warn_on_sampling_defaults_divergence_for_worker(&self, worker: &Arc<dyn Worker>) {
        if *worker.connection_mode() != ConnectionMode::Grpc {
            return;
        }

        if !matches!(
            *worker.worker_type(),
            WorkerType::Regular | WorkerType::Decode
        ) {
            return;
        }

        if Self::sampling_defaults_label(worker).is_none() {
            return;
        }

        let worker_type = *worker.worker_type();
        for model_id in worker_model_ids(worker) {
            let values = self.sampling_defaults_values_for_group(&model_id, worker_type);
            if values.len() > 1 {
                tracing::warn!(
                    model_id = %model_id,
                    worker_type = %worker_type,
                    connection_mode = %ConnectionMode::Grpc,
                    worker_url = %worker.redacted_url(),
                    observed_values = ?values,
                    "Divergent default sampling params reported by workers in the same routing group"
                );
            }
        }
    }

    /// Core registration logic shared by local and mesh paths.
    ///
    /// The per-worker lock covers the origin record, insert, index updates
    /// and queuing of `Registered` ahead of later events for this worker.
    ///
    /// `origin` records whether this is a local workflow registration or a
    /// mesh import; the outbound mesh sync consults it so imported workers
    /// are never re-published (which would version-bump the CRDT in a loop).
    fn register_inner(
        &self,
        worker: Arc<dyn Worker>,
        origin: WorkerOrigin,
        use_reservation: bool,
    ) -> Option<WorkerId> {
        // Resolve (or reserve) the worker_id from url_to_id. The entry
        // API is atomic per bucket, so concurrent callers either reuse
        // the same existing_id or serialize on vacant insertion.
        let worker_id = match self.url_to_id.entry(worker.url().to_string()) {
            Entry::Occupied(_) if !use_reservation => return None,
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let new_id = WorkerId::new();
                entry.insert(new_id.clone());
                new_id
            }
        };

        // Acquire the per-worker mutation lock BEFORE making the worker
        // visible in `workers`. The lock is keyed on `worker_id`, so
        // concurrent registrations for the same URL serialize here.
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();
        let _guard = lock.lock();

        // Read before the worker is current, so no refresh of its cards
        // falls between the fleet's read of them and the index's.
        let (model_ids, alias_claims) = registration_models(&worker);
        let self_hosted = is_self_hosted(worker.as_ref());
        let mut update = self.global_routing_update.lock();

        // The id was read before these locks were held. A removal that ended
        // in between gave the URL up, and a worker laid under that id would
        // be one no URL reaches: the registration binds the URL again.
        if self
            .url_to_id
            .get(worker.url())
            .is_none_or(|bound| *bound != worker_id)
        {
            drop(update);
            drop(_guard);
            self.forget_lock_of_missing(&worker_id, lock);
            return self.register_inner(worker, origin, use_reservation);
        }

        // Under both locks, reject if the URL already has an active worker.
        // Checking under `global_routing_update` also serializes against a
        // mesh reimport that reused this ID under a fresh mutation lock.
        if self.workers.contains_key(&worker_id) {
            return None;
        }

        // Record origin BEFORE the worker becomes visible in `workers`:
        // lock-free readers resolve workers by URL the moment the insert
        // lands, and a visible worker with no origin would be treated as
        // mesh-imported (peer state could mutate a local worker's status).
        self.worker_origins.insert(worker_id.clone(), origin);
        let left = self.workers.insert(worker_id.clone(), Arc::clone(&worker));
        self.note_entering(&mut update, worker.as_ref(), left.is_some());

        // The worker's series are kept for the time its address is
        // registered (see `metrics::series`), and building a worker writes
        // none of them: they start here, where the worker enters.
        Metrics::worker_registered(worker.url());
        worker.publish_series();
        worker.republish_state();
        // Its pool group counts it from here.
        self.pool_sizes.entered(worker.as_ref());

        // The worker's request counter starts at zero with its registration,
        // so a worker that gets no traffic shows as such.
        Metrics::init_worker_requests(worker.url(), worker.model_id());

        // Update model index for O(1) lookups using copy-on-write.
        for model_id in model_ids {
            self.add_worker_to_model_index(&model_id, worker.clone(), origin);
            // Run after the model index so alias checks below see the model IDs
            // this worker just contributed, and never while an index entry is held.
            self.drop_alias_shadowed_by_model(&mut update, &model_id);
            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.after_model_index_write);
        }
        let added_claims = self.filter_alias_claims(alias_claims);
        update
            .alias_claims
            .add_worker(worker_id.clone(), self_hosted, added_claims.clone());
        for (alias, canonical_id) in added_claims {
            self.activate_model_alias(&mut update, &alias, &canonical_id, true);
        }
        self.membership_changed(update, left.is_some());
        self.warn_on_sampling_defaults_divergence_for_worker(&worker);

        // Update type index (clone needed for DashMap key ownership)
        self.type_workers
            .entry(*worker.worker_type())
            .or_default()
            .insert(worker_id.clone());

        // Update connection mode index (clone needed for DashMap key ownership)
        self.connection_workers
            .entry(*worker.connection_mode())
            .or_default()
            .insert(worker_id.clone());

        self.announce(WorkerEvent::Registered {
            worker_id: worker_id.clone(),
            worker: worker.clone(),
        });

        Some(worker_id)
    }

    /// Append `worker` to the copy-on-write model index slice for `model_id`.
    /// Replaces any existing entry with the same URL so updates via replace()
    /// do not leave duplicate rows. The model's retry settings are settled on
    /// the new slice inside the entry's guard ([`Self::settle_model_retry`]),
    /// which reads `origin` to tell an import.
    fn add_worker_to_model_index(
        &self,
        model_id: &str,
        worker: Arc<dyn Worker>,
        origin: WorkerOrigin,
    ) {
        // The replaced snapshot (and its cached projections) must not drop
        // under the shard write guard: capture it and let it fall after the
        // entry expression releases the lock.
        let mut previous = None;
        self.model_index
            .entry(model_id.to_string())
            .and_modify(|existing| {
                let mut evicted = Vec::new();
                let mut new_workers = Vec::with_capacity(existing.members().len() + 1);
                for member in existing.members().iter() {
                    if member.url() == worker.url() {
                        evicted.push(member);
                    } else {
                        new_workers.push(Arc::clone(member));
                    }
                }
                new_workers.push(worker.clone());
                self.settle_model_retry(model_id, &new_workers, Some((&worker, origin)));
                let next = Arc::new(G::of(Arc::from(new_workers.into_boxed_slice())));
                self.record_group_index_add(model_id, &worker, &evicted);
                // An entry a removal emptied and has not evicted yet takes
                // its first worker again.
                if existing.members().is_empty() {
                    self.indexed_models.fetch_add(1, Ordering::Relaxed);
                }
                previous = Some(std::mem::replace(existing, next));
            })
            .or_insert_with(|| {
                self.settle_model_retry(
                    model_id,
                    std::slice::from_ref(&worker),
                    Some((&worker, origin)),
                );
                let first = Arc::new(G::of(Arc::from(
                    vec![Arc::clone(&worker)].into_boxed_slice(),
                )));
                self.record_group_index_add(model_id, &worker, &[]);
                self.indexed_models.fetch_add(1, Ordering::Relaxed);
                first
            });
        drop(previous);
    }

    fn record_group_index_add(
        &self,
        model_id: &str,
        added: &Arc<dyn Worker>,
        evicted: &[&Arc<dyn Worker>],
    ) {
        let added_group = (*added.worker_type(), *added.connection_mode());
        let added_override = added.metadata().spec.load_monitor_interval_secs;
        {
            let mut groups = self
                .model_group_summaries
                .entry(model_id.to_string())
                .or_default();
            groups.entry(added_group).or_default().add(added_override);
            for old in evicted {
                let old_group = (*old.worker_type(), *old.connection_mode());
                let old_override = old.metadata().spec.load_monitor_interval_secs;
                if let Some(entry) = groups.get_mut(&old_group) {
                    if entry.remove(old_override, 1) {
                        groups.remove(&old_group);
                    }
                }
            }
        }
        for old in evicted {
            if !Arc::ptr_eq(old, added) {
                self.untrack_worker_indexed_model(old, model_id);
            }
        }
        self.track_worker_indexed_model(added, model_id);
    }

    fn record_group_index_remove(&self, model_id: &str, worker: &Arc<dyn Worker>, count: usize) {
        let group = (*worker.worker_type(), *worker.connection_mode());
        let override_secs = worker.metadata().spec.load_monitor_interval_secs;
        let mut remove_model = false;
        if let Some(mut groups) = self.model_group_summaries.get_mut(model_id) {
            if let Some(entry) = groups.get_mut(&group) {
                if entry.remove(override_secs, count) {
                    groups.remove(&group);
                }
            }
            remove_model = groups.is_empty();
        }
        if remove_model {
            self.model_group_summaries
                .remove_if(model_id, |_, groups| groups.is_empty());
        }
        self.untrack_worker_indexed_model(worker, model_id);
    }

    fn track_worker_indexed_model(&self, worker: &Arc<dyn Worker>, model_id: &str) {
        let ptr = Arc::as_ptr(worker).addr();
        self.worker_indexed_models
            .entry(ptr)
            .and_modify(|(stored, models)| {
                if same_worker_weak(stored, worker) {
                    models.insert(model_id.to_string());
                } else {
                    *stored = Arc::downgrade(worker);
                    models.clear();
                    models.insert(model_id.to_string());
                }
            })
            .or_insert_with(|| {
                let mut models = FxHashSet::default();
                models.insert(model_id.to_string());
                (Arc::downgrade(worker), models)
            });
    }

    fn untrack_worker_indexed_model(&self, worker: &Arc<dyn Worker>, model_id: &str) {
        let ptr = Arc::as_ptr(worker).addr();
        let mut empty = false;
        if let Some(mut entry) = self.worker_indexed_models.get_mut(&ptr) {
            let (stored, models) = entry.value_mut();
            if same_worker_weak(stored, worker) {
                models.remove(model_id);
                empty = models.is_empty();
            }
        }
        if empty {
            self.worker_indexed_models
                .remove_if(&ptr, |_, (stored, models)| {
                    same_worker_weak(stored, worker) && models.is_empty()
                });
        }
    }

    /// Group synchronous writes on this thread, so a pass that adds or
    /// removes several workers builds the fleet once. The batch ends before
    /// the caller can yield. Its new aliases wait for that fleet too. Until
    /// then, what a held-back worker adds to [`Self::model_count`] and
    /// [`Self::fleet_and_held_back_body_edit`] is counted when it enters,
    /// as the index may route to it. A replacement, whose retired handle
    /// shares the entering one's runtime, or a competing writer publishes
    /// the changes so far.
    pub fn batch_membership<T>(&self, count: usize, write: impl FnOnce() -> T) -> T {
        let _batch = if count > 1 {
            let mut update = self.global_routing_update.lock();
            update.batch.is_none().then(|| {
                update.batch = Some(current().id());
                MembershipBatch(self)
            })
        } else {
            None
        };
        write()
    }

    fn note_entering(&self, update: &mut FleetUpdate, worker: &dyn Worker, will_publish: bool) {
        add_models_shown(worker, &mut update.shown);
        self.fleet_models
            .fetch_max(update.shown.len(), Ordering::Relaxed);
        if RoutingPool::HttpRegular.matches(worker)
            && (will_publish || !update.batching_here() || worker.mutates_request())
        {
            self.unpublished_body_edit.store(true, Ordering::SeqCst);
        }
    }

    fn membership_changed(&self, mut update: MutexGuard<'_, FleetUpdate>, replaced: bool) {
        update.changed = true;
        if replaced || !update.batching_here() {
            self.publish_global(update);
        }
    }

    #[cfg_attr(
        not(any(test, feature = "test-util")),
        expect(unused_mut, reason = "only a test build counts the fleet's builds")
    )]
    fn publish_global_again(&self, mut update: MutexGuard<'_, FleetUpdate>) {
        if update.changed || update.cards_changed {
            return self.publish_global(update);
        }
        let next = {
            let current = self.global_routing_snapshot.load();
            current
                .again_fleet(|| self.active_aliases(&update))
                .unwrap_or_else(|| current.again())
        };
        let previous = self.global_routing_snapshot.swap(Arc::new(next));
        #[cfg(any(test, feature = "test-util"))]
        {
            update.builds += 1;
        }
        drop(update);
        drop(previous);
    }

    fn publish_global(&self, mut update: MutexGuard<'_, FleetUpdate>) {
        let members = if update.changed {
            self.workers
                .iter()
                .map(|entry| Arc::clone(entry.value()))
                .collect()
        } else {
            Arc::clone(self.global_routing_snapshot.load().members())
        };
        update.shown = models_shown_by(&members);
        let models = update.shown.len();
        self.fleet_models.fetch_max(models, Ordering::Relaxed);
        let next = match G::of_fleet(&members, || self.active_aliases(&update)) {
            Some(generation) => generation,
            None => G::of(members),
        };
        let previous = self.global_routing_snapshot.swap(Arc::new(next));
        self.fleet_models.store(models, Ordering::Relaxed);
        self.flush_held_aliases(&mut update);
        self.unpublished_body_edit.store(false, Ordering::SeqCst);
        update.changed = false;
        update.cards_changed = false;
        #[cfg(any(test, feature = "test-util"))]
        {
            update.builds += 1;
        }
        for (event, indexed_models) in std::mem::take(&mut update.events) {
            self.send_event(event, indexed_models);
        }
        drop(update);
        drop(previous);
    }

    fn announce(&self, event: WorkerEvent) {
        self.announce_with_models(event, None);
    }

    fn announce_with_models(&self, event: WorkerEvent, indexed_models: Option<Arc<[String]>>) {
        let mut update = self.global_routing_update.lock();
        if update.changed {
            if update.batching_here() {
                update.events.push((event, indexed_models));
                return;
            }
            self.publish_global(update);
        } else {
            drop(update);
        }
        self.send_event(event, indexed_models);
    }

    fn send_event(&self, event: WorkerEvent, indexed_models: Option<Arc<[String]>>) {
        let _ = self.monitor_event_tx.send((event.clone(), indexed_models));
        let _ = self.event_tx.send(event);
    }

    /// The last complete generation of all registered workers.
    pub fn global_generation(&self) -> Arc<G> {
        self.global_routing_snapshot.load_full()
    }

    /// How many fleet generations this registry has built.
    #[cfg(any(test, feature = "test-util"))]
    pub fn fleet_builds(&self) -> usize {
        self.global_routing_update.lock().builds
    }

    /// Drop `worker` from the copy-on-write model index slice for
    /// `model_id`, by its handle. Evicts the whole model entry when empty.
    ///
    /// By handle and not by URL: a removal frees its URL ahead of its walk
    /// of the index, so a registration of the same URL can stand in the
    /// slice already, and it keeps its place.
    fn remove_worker_from_model_index(&self, model_id: &str, worker: &Arc<dyn Worker>) {
        let mut should_remove_entry = false;
        // As in add_worker_to_model_index: the replaced snapshot drops after
        // the shard guard, not under it.
        let mut previous = None;

        if let Some(mut entry) = self.model_index.get_mut(model_id) {
            let mut removed_count = 0usize;
            let new_workers: Vec<Arc<dyn Worker>> = entry
                .members()
                .iter()
                .filter(|w| {
                    if Arc::ptr_eq(w, worker) {
                        removed_count += 1;
                        false
                    } else {
                        true
                    }
                })
                .cloned()
                .collect();
            // Inside the entry's guard, as in add_worker_to_model_index.
            self.settle_model_retry(model_id, &new_workers, None);

            let is_empty = new_workers.is_empty();
            let next = Arc::new(G::of(Arc::from(new_workers.into_boxed_slice())));
            if removed_count > 0 {
                self.record_group_index_remove(model_id, worker, removed_count);
            }
            let replaced = std::mem::replace(&mut *entry, next);
            if is_empty {
                // The entry lost its last worker here, unless another
                // removal emptied it already.
                if !replaced.members().is_empty() {
                    self.indexed_models.fetch_sub(1, Ordering::Relaxed);
                }
                should_remove_entry = true;
            }
            previous = Some(replaced);
        }
        drop(previous);

        if should_remove_entry {
            self.model_index
                .remove_if(model_id, |_, workers| workers.members().is_empty());
        }
    }

    fn filter_alias_claims(&self, claims: Vec<(String, String)>) -> Vec<(String, String)> {
        let mut accepted = Vec::with_capacity(claims.len());
        for (alias, canonical_id) in claims {
            if alias == canonical_id {
                continue;
            }
            if alias == UNKNOWN_MODEL_ID {
                tracing::warn!(
                    alias,
                    canonical_id,
                    "Ignoring model alias reserved for wildcard routing"
                );
                continue;
            }
            if self.model_index.contains_key(&alias) {
                tracing::warn!(
                    alias,
                    canonical_id,
                    "Ignoring model alias that collides with a registered model ID"
                );
                self.model_alias_index.remove(&alias);
                continue;
            }
            accepted.push((alias, canonical_id));
        }
        accepted
    }

    fn flush_held_aliases(&self, update: &mut FleetUpdate) {
        let held = std::mem::take(&mut update.held_aliases);
        let mut seen = FxHashSet::default();
        for alias in &held {
            if !seen.insert(alias.as_str()) {
                continue;
            }
            if let Some(existing) = self
                .model_alias_index
                .get(alias.as_str())
                .map(|entry| Arc::clone(&entry.canonical_id))
            {
                self.activate_model_alias(update, alias, &existing, false);
                continue;
            }
            let targets: Vec<String> = update
                .alias_claims
                .indexed_claimants_for(alias, None, |id| self.model_index.contains_key(id))
                .map(|(id, _)| id.to_owned())
                .collect();
            let Some((winner, losers)) = targets.split_first() else {
                continue;
            };
            self.activate_model_alias(update, alias, winner, false);
            if !losers.is_empty() && self.model_alias_index.contains_key(alias.as_str()) {
                for ignored_canonical_id in losers {
                    tracing::warn!(
                        alias,
                        existing_canonical_id = winner.as_str(),
                        ignored_canonical_id = ignored_canonical_id.as_str(),
                        "Model alias already maps to a different canonical model"
                    );
                }
            }
        }
    }

    fn activate_model_alias(
        &self,
        update: &mut FleetUpdate,
        alias: &str,
        canonical_id: &str,
        defer_if_batching: bool,
    ) {
        let entry = self.model_alias_index.entry(alias.to_string());
        if self.model_index.contains_key(alias) {
            if let Entry::Occupied(entry) = entry {
                entry.remove();
            }
            return;
        }
        let Some(self_hosted) = update.alias_claims.self_hosted_for(alias, canonical_id) else {
            return;
        };

        match entry {
            Entry::Occupied(entry) if entry.get().canonical_id.as_ref() != canonical_id => {
                tracing::warn!(
                    alias,
                    existing_canonical_id = entry.get().canonical_id.as_ref(),
                    ignored_canonical_id = canonical_id,
                    "Model alias already maps to a different canonical model"
                );
            }
            Entry::Occupied(mut entry) => {
                if entry.get().self_hosted != self_hosted {
                    if defer_if_batching && self_hosted && update.batch.is_some() {
                        update.held_aliases.push(alias.to_owned());
                    } else {
                        self.unpublished_body_edit.store(true, Ordering::SeqCst);
                        entry.get_mut().self_hosted = self_hosted;
                    }
                }
            }
            Entry::Vacant(entry) => {
                if defer_if_batching && update.batch.is_some() {
                    update.held_aliases.push(alias.to_owned());
                    return;
                }
                self.unpublished_body_edit.store(true, Ordering::SeqCst);
                entry.insert(ResolvedAlias {
                    canonical_id: Arc::from(canonical_id),
                    self_hosted,
                });
            }
        }
    }

    /// Drop an alias entry and any claims that a newly registered or kept
    /// canonical model ID now shadows, preventing resurrection after removal.
    fn drop_alias_shadowed_by_model(&self, update: &mut FleetUpdate, model_id: &str) {
        update.held_aliases.retain(|alias| alias != model_id);
        let dropped = update.alias_claims.drop_alias(model_id);
        let shadowed = match self.model_alias_index.remove(model_id) {
            Some((_, active)) => vec![active.canonical_id.to_string()],
            None => dropped,
        };
        for shadowed_canonical_id in shadowed {
            tracing::warn!(
                alias = model_id,
                shadowed_canonical_id,
                "Dropping model alias that collides with a registered model ID"
            );
        }
    }

    /// Reconcile `alias` after a worker releases its claim on `canonical_id`.
    fn reconcile_alias_after_release(
        &self,
        update: &mut FleetUpdate,
        alias: &str,
        canonical_id: &str,
    ) {
        let Entry::Occupied(mut entry) = self.model_alias_index.entry(alias.to_string()) else {
            return;
        };
        if entry.get().canonical_id.as_ref() != canonical_id {
            return;
        }
        if let Some(self_hosted) = update.alias_claims.self_hosted_for(alias, canonical_id) {
            if entry.get().self_hosted && !self_hosted {
                entry.get_mut().self_hosted = false;
            }
            return;
        }

        match update
            .alias_claims
            .indexed_claimants_for(alias, Some(canonical_id), |id| {
                self.model_index.contains_key(id)
            })
            .next()
        {
            Some((next_canonical_id, self_hosted)) => {
                tracing::debug!(
                    alias,
                    previous_canonical_id = canonical_id,
                    next_canonical_id,
                    "Handing model alias to another model that declares it"
                );
                // Keep contested aliases routable mid-batch; defer only self-hosted promotion.
                let hold_promotion = self_hosted && update.batch.is_some();
                self.unpublished_body_edit.store(true, Ordering::SeqCst);
                entry.insert(ResolvedAlias {
                    canonical_id: Arc::from(next_canonical_id),
                    self_hosted: self_hosted && !hold_promotion,
                });
                if hold_promotion {
                    update.held_aliases.push(alias.to_owned());
                }
            }
            None => {
                entry.remove();
            }
        }
    }

    /// What goes with a status change besides the status. Run by
    /// [`Self::transition_under_lock`] for every write, so a worker comes
    /// back the same way whichever path promoted it (a connect signal, an
    /// admin path, a health probe).
    fn on_status_changed(worker: &Arc<dyn Worker>, new_status: WorkerStatus) {
        if new_status != WorkerStatus::Ready {
            return;
        }
        // The warm-up slice (cache_aware) counts from here.
        if let Some(state) = worker.runtime_state() {
            state.note_admitted();
        }
        // A worker promoted to Ready does not wait out its circuit breaker's
        // timeout: the failures that opened the breaker belong to the outage
        // its probes just saw end. An open breaker goes half-open now, so
        // the worker takes traffic at once, closes on the usual success
        // threshold and reopens on the first failure if the engine is not
        // back after all; a breaker the outage left closed forgets the
        // failure streak it banked, so the first failure after the return
        // does not open it on the outage's account. A flapping engine gets
        // one trial per promotion, and the next promotion costs it a full
        // demotion first. The breaker logs the transition itself.
        if worker.readmit_circuit_breaker() {
            Metrics::record_worker_cb_health_readmission(worker.url());
        }
    }

    /// Shared backend for [`Self::transition_status`] and
    /// [`Self::transition_status_if_revision`]: the write of
    /// [`Self::transition_under_lock`] with a fixed target status.
    fn transition_status_inner(
        &self,
        worker_id: &WorkerId,
        expected_revision: Option<u64>,
        new_status: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.transition_under_lock(worker_id, expected_revision, |_| ((), Some(new_status)))?
            .1
    }
}

#[cfg(any(test, feature = "test-util"))]
impl<G: Generation> WorkerRegistry<G> {
    /// Test support for the interleaving proofs. Runs `transition` on its
    /// own thread and pauses it at the next status transition's seam: after
    /// whatever the caller did outside the worker's mutation lock, before
    /// the lock is taken. `other_write` then runs on this thread (another
    /// writer's transition, through the registry, so it lands under the
    /// lock), after which `transition` is let go and its result returned.
    /// No sleep determines the ordering.
    #[expect(
        clippy::expect_used,
        reason = "test support: a hook nobody observes must fail the test that set it"
    )]
    pub fn with_another_write_before_the_lock<R: Send>(
        &self,
        transition: impl FnOnce(&Self) -> R + Send,
        other_write: impl FnOnce(&Self),
    ) -> R {
        use std::time::Duration;

        let (reached_tx, reached_rx) = test_mpsc::channel();
        let (resume_tx, resume_rx) = test_mpsc::channel();
        self.transition_test_hooks.lock().before_lock = Some((reached_tx, resume_rx));

        std::thread::scope(|scope| {
            let paused = scope.spawn(|| transition(self));
            reached_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("the transition reaches the lock");
            other_write(self);
            resume_tx
                .send(())
                .expect("the paused transition is waiting");
            paused.join().expect("the transition did not panic")
        })
    }
}

// `Default` delegates to `new()` so there is a single source of truth.
// We cannot `#[derive(Default)]` on `WorkerRegistry` because
// `broadcast::Sender` has no `Default` impl — it needs an explicit
// capacity.
impl<G: Generation> Default for WorkerRegistry<G> {
    fn default() -> Self {
        Self::new()
    }
}

/// What a replacement is to the settle of its models' retry settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Replacement {
    /// A registration: the workflow resolved the worker's settings.
    Registration,
    /// A rebuild that carries the replaced worker's settings on.
    Carry,
}

/// How [`WorkerRegistry::replace_as`] adjusts the inherited lifecycle status
/// under the per-worker mutation lock before publishing `WorkerEvent::Replaced`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplacementStatus {
    /// Keep the replaced worker's status as-is.
    Inherit,
    /// Registration replacement (`Upsert`, `PUT`): clear `Draining` when asked,
    /// and reset `Failed` to the new worker's admission status when not `Failed`.
    AdmitRegistration { clear_drain: bool },
    /// Reset probe counters and start `Pending` (clearing `Draining` when asked).
    StartAnew { clear_drain: bool },
    /// Metadata/settings carry (`PATCH`): keep the replaced worker's status,
    /// forcing `Ready` (unless `Draining`) when health checks are disabled.
    Carry { ready_if_unprobed: bool },
}

/// What a replacement asks of the worker it replaces, tested under the
/// worker's mutation lock.
struct Expected {
    /// The revision the caller read: it moves when another replacement lands.
    revision: u64,
    /// Whether a worker that reads `Draining` is refused too (a `PUT`).
    refuse_draining: bool,
}

/// What a mesh import was last built from: its owner's publication
/// `version`, and whether the spec that publication carried was decoded
/// into the import (`from_spec`) or the import is the minimal worker.
#[derive(Clone, Copy, Debug)]
struct ImportRecord {
    version: u64,
    from_spec: bool,
}

/// What a published state carries as its worker's specification.
enum PublishedSpec {
    /// A `Zmq` connection mode declared by the spec rather than by the URL
    /// scheme: the worker is host-local to its publisher and is not imported.
    HostLocal,
    /// No spec at all: a publisher that could not encode its spec, or one
    /// that predates the field.
    Absent,
    /// A spec this build cannot decode: a newer publisher's field.
    Undecodable(serde_json::Error),
    /// The spec, boxed: it is the one large variant.
    Spec(Box<crate::worker::WorkerSpec>),
}

/// A worker as another node published it: what the registry reads of a
/// remote record. The host's record of a peer's worker may carry more (a
/// published load, the publishing node); the registry reads neither, and
/// the host hands these fields over at its call of
/// [`WorkerRegistry::on_remote_worker_state`].
#[derive(Debug, Clone)]
pub struct RemoteWorkerState {
    /// The publisher's id for the worker, which an import adopts; empty
    /// when the publisher sent none.
    pub worker_id: String,
    /// The model the worker serves: the model of an import built without
    /// a usable spec.
    pub model_id: String,
    /// The worker's address: a record for an address the registry holds
    /// refreshes that worker, one for a new address imports it.
    pub url: String,
    /// Whether the publisher holds the worker healthy.
    pub health: bool,
    /// The publication's version: a higher one under an import's own id
    /// is its owner's replacement of the worker.
    pub version: u64,
    /// The JSON bytes of the worker's `WorkerSpec`; empty when the
    /// publisher sent none.
    pub spec: Vec<u8>,
}

impl<G: Generation> WorkerRegistry<G> {
    /// Sink for inbound mesh worker-state updates. The v2
    /// `WorkerSyncAdapter` calls this for each entry it pulls from
    /// the `worker:` CRDT namespace. A state for a URL this registry
    /// holds refreshes the worker's health, unless it is a newer
    /// publication of a mesh import's own key: then its owner replaced
    /// the worker in place, and the import is rebuilt from the embedded
    /// `WorkerSpec` under its id before the health is read. A state for
    /// a URL this registry does not hold registers a new worker from the
    /// spec (falling back to a minimal builder if the spec is absent or
    /// invalid).
    pub fn on_remote_worker_state(&self, state: &RemoteWorkerState) {
        // ZMQ is a same-host transport: its `ipc://` endpoint names a socket
        // on the publisher's machine, so importing it here would advertise a
        // route that can never reach the engine. Publishers filter these out;
        // this guard also covers peers running older builds.
        if ConnectionMode::from_url(&state.url) == Some(ConnectionMode::Zmq) {
            tracing::debug!(
                url = %Endpoint::redacted_str(&state.url),
                "Ignoring mesh state for host-local ZMQ worker"
            );
            return;
        }

        // If worker already exists at this URL, update its health
        // status from the mesh state. Don't re-register — the existing
        // worker has full config from its creation workflow (an import
        // whose owner replaced the worker is the exception, below).
        // `true` promotes `Pending`/`NotReady` to `Ready`; `false` only
        // demotes from `Ready` to `NotReady`. `Failed` and `Draining`
        // are owned by the local state machine, never by mesh hints — a
        // dead owner's stale `health=true` key replayed by the periodic
        // reconcile would otherwise flap a probe-failed import back into
        // rotation every pass.
        if let Some(existing_id) = self.get_id_by_url(&state.url) {
            // A locally-owned worker's state is published BY this node;
            // a peer's echo of it must never mutate local status — the
            // local health state machine is the single writer.
            if self.origin_of(&existing_id) == Some(WorkerOrigin::Local) {
                tracing::debug!(
                    url = %Endpoint::redacted_str(&state.url),
                    "Ignoring mesh state for locally-owned worker"
                );
                return;
            }
            // An owner that replaces a worker in place (a new model, role,
            // bootstrap port or labels under the same address) publishes
            // the replacement under the same key with a higher version.
            // An import built from the earlier state would otherwise keep
            // that specification for as long as it lives and route what
            // the worker no longer serves. The rebuild goes through the
            // replacement path, so the id, the origin and the shared
            // runtime state (status, breaker, counters) stay; the health
            // hint below then applies to the rebuilt import. The check here
            // is the cheap one, outside the lock; `replace_inner` decides
            // again under the worker's lock (still an import, the recorded
            // version still below this one) and writes the record there, so
            // two publications applied on two tasks leave the import at the
            // higher one, and a local claim in between is never written
            // over.
            if self.is_newer_publication_of_import(&existing_id, state) {
                match Self::importable_spec(state) {
                    PublishedSpec::HostLocal => return,
                    PublishedSpec::Spec(spec) => {
                        let replacement: Arc<dyn Worker> =
                            Arc::new(self.import_from(state, Some(*spec)));
                        let record = ImportRecord {
                            version: state.version,
                            from_spec: true,
                        };
                        if self.replace_inner(&existing_id, replacement, None, None, Some(record)) {
                            tracing::info!(
                                worker_id = %existing_id.as_str(),
                                url = %Endpoint::redacted_str(&state.url),
                                model = %state.model_id,
                                version = state.version,
                                "Rebuilt mesh-synced worker from its owner's replacement"
                            );
                        }
                    }
                    // A replacement without a spec this node can build from
                    // (none at all, or one a newer owner publishes during a
                    // rolling upgrade) rebuilds the import when it is the
                    // minimal worker already (its first state carried no
                    // usable spec either): a minimal-to-minimal rebuild
                    // loses nothing and follows the owner's new model. An
                    // import built from a spec keeps it, the minimal
                    // fallback being a downgrade for it; `replace_inner`
                    // tells the two apart under the lock and records the
                    // version either way, so the pass does not read these
                    // bytes again every interval.
                    PublishedSpec::Absent => self.rebuild_minimal_import(&existing_id, state),
                    PublishedSpec::Undecodable(err) => {
                        tracing::warn!(
                            worker_id = %existing_id.as_str(),
                            url = %Endpoint::redacted_str(&state.url),
                            version = state.version,
                            %err,
                            "the owner's replacement of a mesh-synced worker carries a spec this node cannot decode"
                        );
                        self.rebuild_minimal_import(&existing_id, state);
                    }
                }
            }
            // The status is read and the write decided under the worker's
            // mutation lock, in one step with the write: decided outside
            // it, a probe's `Failed` (or the drain step's `Draining`)
            // landing between the read and the write was written over
            // with the hint's `Ready` (or `NotReady`). The origin is read
            // again under the lock: a local registration claiming the URL
            // in between (`register_or_replace`) replaces the worker and
            // promotes its origin under this same lock, and the hint must
            // not write the replacement's status either. A worker that is
            // gone by the time the lock is taken (`None`) is imported anew
            // below, as before.
            let health = state.health;
            let outcome = self.transition_under_lock(&existing_id, None, |existing| {
                if self.origin_of(&existing_id) == Some(WorkerOrigin::Local) {
                    return ((), None);
                }
                let target = match (health, existing.status()) {
                    (true, WorkerStatus::Pending | WorkerStatus::NotReady) => {
                        Some(WorkerStatus::Ready)
                    }
                    (false, WorkerStatus::Ready) => Some(WorkerStatus::NotReady),
                    _ => None,
                };
                ((), target)
            });
            if outcome.is_some() {
                tracing::debug!(
                    url = %Endpoint::redacted_str(&state.url),
                    healthy = state.health,
                    "Updated health for existing mesh-synced worker"
                );
                return;
            }
        }

        // Decode the spec (and run the transport gate it declares) BEFORE
        // touching any index: a rejected state must leave no trace, or the
        // id reservation below would outlive it and a legitimate worker
        // later arriving at this URL would silently inherit the rejected
        // publisher's id — breaking tombstone routing for it.
        let spec = match Self::importable_spec(state) {
            PublishedSpec::HostLocal => return,
            PublishedSpec::Spec(spec) => Some(*spec),
            PublishedSpec::Absent => None,
            PublishedSpec::Undecodable(err) => {
                tracing::warn!(
                    url = %Endpoint::redacted_str(&state.url),
                    %err,
                    "undecodable WorkerSpec in mesh state; importing minimal worker"
                );
                None
            }
        };

        // Adopt the publisher's worker id for the import so a later
        // tombstone for `worker:{id}` (which carries no value, only the
        // key) resolves to this worker. A pre-existing reservation for
        // the URL wins; the import then lives under the local id and a
        // remote tombstone for it will not resolve directly (rare; the
        // adapter's reconcile pass removes the import once its backing
        // key is gone).
        if !state.worker_id.is_empty() {
            self.url_to_id
                .entry(state.url.clone())
                .or_insert_with(|| WorkerId::from_string(state.worker_id.clone()));
        }

        // New worker — build from the full WorkerSpec if it decoded,
        // otherwise fall back to the minimal builder.
        let spec_applied = spec.is_some();
        let worker: Arc<dyn Worker> = Arc::new(self.import_from(state, spec));

        // A `Mesh` origin keeps the outbound sync from re-publishing the
        // imported state (which would version-bump the CRDT in a loop),
        // but still publishes the local `Registered` event under the
        // per-worker mutation lock so in-process subscribers
        // (WorkerManager's health scheduler, etc.) pick up mesh-imported
        // workers via the same event path as any other registration.
        if let Some(id) = self.register_inner(worker, WorkerOrigin::Mesh, true) {
            let record = ImportRecord {
                version: state.version,
                from_spec: spec_applied,
            };
            self.import_records.insert(id.clone(), record);
            tracing::info!(
                worker_id = %id.as_str(),
                url = %Endpoint::redacted_str(&state.url),
                model = %state.model_id,
                healthy = state.health,
                spec_applied,
                "Registered mesh-synced worker into local registry"
            );
        }
    }

    /// Whether `state` is the owner's newer publication of the key a mesh
    /// import was built from: the import's own key (the import adopted the
    /// publisher's id) carrying a higher version than the one recorded with
    /// the import. A state from another key for the same address (a second
    /// publisher, an orphan key of the owner's earlier life) is not, and
    /// neither is a replay of the version the import already has.
    fn is_newer_publication_of_import(
        &self,
        import_id: &WorkerId,
        state: &RemoteWorkerState,
    ) -> bool {
        state.worker_id == import_id.as_str()
            && self
                .import_records
                .get(import_id)
                .is_some_and(|built_from| state.version > built_from.version)
    }

    /// Rebuild a mesh import from its owner's publication without a usable
    /// spec: the minimal worker, through the replacement path
    /// (`import_rebuild_wanted` keeps an import built from a spec instead).
    fn rebuild_minimal_import(&self, import_id: &WorkerId, state: &RemoteWorkerState) {
        let replacement: Arc<dyn Worker> = Arc::new(self.import_from(state, None));
        let record = ImportRecord {
            version: state.version,
            from_spec: false,
        };
        if self.replace_inner(import_id, replacement, None, None, Some(record)) {
            tracing::info!(
                worker_id = %import_id.as_str(),
                url = %Endpoint::redacted_str(&state.url),
                model = %state.model_id,
                version = state.version,
                "Rebuilt the minimal mesh-synced worker from its owner's replacement"
            );
        }
    }

    /// Under the worker's lock: whether a mesh import is rebuilt to the
    /// publication `record` is for. It is not when the worker was claimed
    /// (no longer an import) or removed, when it has no record (removed and imported
    /// again since the check outside the lock: the new import's record
    /// follows its registration), when a publication at or past that
    /// version rebuilt it first, or when the publication carries no spec this node
    /// can build from and the import was built from one: the minimal
    /// fallback is a downgrade for it, so it keeps its specification and the
    /// version is recorded (the bytes never decode later on this node, and
    /// the owner's next replacement carries a higher version, so the pass
    /// does not read them again every interval). A minimal import is
    /// rebuilt: nothing is lost, and the owner's new model is gained.
    fn import_rebuild_wanted(&self, worker_id: &WorkerId, record: ImportRecord) -> bool {
        match self.origin_of(worker_id) {
            Some(WorkerOrigin::Mesh) => {}
            Some(WorkerOrigin::Local) => {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    "Aborting the rebuild of a mesh-synced worker: it was claimed before the lock was acquired"
                );
                return false;
            }
            // Removed under this lock since the check outside it: the
            // ordinary removal race, and the replacement would find no
            // worker anyway.
            None => {
                tracing::debug!(
                    worker_id = %worker_id.as_str(),
                    "Skipping the rebuild of a mesh-synced worker: it was removed before the lock was acquired"
                );
                return false;
            }
        }
        let Some(built_from) = self
            .import_records
            .get(worker_id)
            .map(|built_from| *built_from)
        else {
            tracing::warn!(
                worker_id = %worker_id.as_str(),
                "Aborting the rebuild of a mesh-synced worker: it was removed and imported again before the lock was acquired"
            );
            return false;
        };
        if built_from.version >= record.version {
            tracing::debug!(
                worker_id = %worker_id.as_str(),
                version = record.version,
                "Skipping the rebuild of a mesh-synced worker: a publication at or past this version rebuilt it before the lock was acquired"
            );
            return false;
        }
        if !record.from_spec && built_from.from_spec {
            self.record_import_version(worker_id, record.version);
            tracing::warn!(
                worker_id = %worker_id.as_str(),
                version = record.version,
                "keeping the mesh-synced worker as built: its owner's replacement carries no spec this node can build from"
            );
            return false;
        }
        true
    }

    /// Record `version` as the publication a mesh import was last kept at,
    /// what it was built from unchanged, when the import holds a record (a
    /// claim or a removal drops it, and a record must not come back for a
    /// worker that is no longer an import): the record never goes backwards,
    /// so two publications applied out of order leave the higher one.
    fn record_import_version(&self, import_id: &WorkerId, version: u64) {
        self.import_records
            .alter(import_id, |_, built_from| ImportRecord {
                version: built_from.version.max(version),
                ..built_from
            });
    }

    /// The `WorkerSpec` a published state carries, decoded, under the
    /// transport gate it declares. The caller says what it does without one:
    /// the import path builds the minimal worker, the rebuild keeps an
    /// import built from a spec as built and rebuilds a minimal one.
    fn importable_spec(state: &RemoteWorkerState) -> PublishedSpec {
        if state.spec.is_empty() {
            return PublishedSpec::Absent;
        }
        match serde_json::from_slice::<crate::worker::WorkerSpec>(&state.spec) {
            Ok(spec) => {
                // Same-host transport declared by the spec rather than by
                // the URL scheme — not routable from this node.
                if spec.connection_mode == ConnectionMode::Zmq {
                    tracing::debug!(
                        url = %Endpoint::redacted_str(&state.url),
                        "Ignoring mesh state for host-local ZMQ worker"
                    );
                    return PublishedSpec::HostLocal;
                }
                // Discovery-owned InferencePool workers (both plaintext and
                // TLS) rely on process-local `PoolBackendTlsRegistry` guards
                // and `BackendTLSPolicy` material that never travel in
                // `WorkerSpec`. Importing them without the peer's live guard
                // would allow stale plaintext or default-client probes/traffic
                // and block local InferencePool discovery as a mesh-owned
                // address; keep all InferencePool workers host-local so each
                // node registers them against its own policy registry.
                if crate::inference_pool::is_inference_pool_spec(&spec) {
                    tracing::debug!(
                        url = %Endpoint::redacted_str(&state.url),
                        "Ignoring mesh state for host-local InferencePool worker"
                    );
                    return PublishedSpec::HostLocal;
                }
                PublishedSpec::Spec(Box::new(spec))
            }
            Err(err) => PublishedSpec::Undecodable(err),
        }
    }

    /// The worker a published state imports as: built from its spec when it
    /// has one, from the minimal builder otherwise, with the status the
    /// state's health says. An explicitly-unhealthy import must not be
    /// routable: the builder defaults `disable_health_check` workers to
    /// `Ready`, so the `false` case needs a forced demotion, not just no
    /// promotion. It connects through the registry's connector.
    fn import_from(
        &self,
        state: &RemoteWorkerState,
        spec: Option<crate::worker::WorkerSpec>,
    ) -> super::identity::basic::BasicWorker {
        use crate::model_card::ModelCard;

        // The builder without a default: an import connects through the
        // registry's own connector.
        let builder: super::identity::builder::BasicWorkerBuilder = match spec {
            Some(spec) => super::identity::builder::BasicWorkerBuilder::from_spec(spec),
            None => super::identity::builder::BasicWorkerBuilder::new(&state.url)
                .model(ModelCard::new(&state.model_id)),
        };
        let worker = match &self.engine_connector {
            Some(connector) => builder.engine_connector(Arc::clone(connector)),
            None => builder,
        }
        .build();
        worker.set_status(if state.health {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        });
        worker
    }
}

/// Collect the unique model IDs advertised by a worker.
///
/// Public so workflow steps can share the same de-duplication rule
/// the registry uses internally when building the model index. Falls
/// back to the worker's primary `model_id()` if the richer
/// `models()` list is empty. Does not touch the registry; emits no
/// events.
pub fn worker_model_ids(worker: &Arc<dyn Worker>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut model_ids: Vec<String> = worker
        .models()
        .into_iter()
        .map(|model| model.id)
        .filter(|model_id| seen.insert(model_id.clone()))
        .collect();

    if model_ids.is_empty() {
        model_ids.push(worker.model_id().to_string());
    }

    model_ids
}

/// The distinct models `members` show.
fn models_shown_by(members: &[Arc<dyn Worker>]) -> FxHashSet<String> {
    let mut models = FxHashSet::<String>::default();
    for worker in members {
        add_models_shown(worker.as_ref(), &mut models);
    }
    models
}

/// Adds the models `worker` shows, as `snapshot::any_model_shown` reads them.
fn add_models_shown(worker: &dyn Worker, models: &mut FxHashSet<String>) {
    snapshot::any_model_shown(worker, &mut |model_id| {
        if !models.contains(model_id) {
            models.insert(model_id.to_owned());
        }
        false
    });
}

/// Statistics for the worker registry
#[derive(Debug, Clone)]
pub struct WorkerRegistryStats {
    /// Total number of registered workers
    pub total_workers: usize,
    /// Number of unique models served
    pub total_models: usize,
    /// Number of workers passing health checks
    pub healthy_workers: usize,
    /// Number of workers failing health checks
    pub unhealthy_workers: usize,
    /// Sum of current load across all workers
    pub total_load: usize,
    /// Number of regular (non-PD) workers
    pub regular_workers: usize,
    /// Number of encode workers (EPD mode)
    pub encode_workers: usize,
    /// Number of prefill workers (PD mode)
    pub prefill_workers: usize,
    /// Number of decode workers (PD mode)
    pub decode_workers: usize,
    /// Number of HTTP-connected workers
    pub http_workers: usize,
    /// Number of gRPC-connected workers
    pub grpc_workers: usize,
    /// Number of ZMQ-connected workers (direct-backend transport)
    pub zmq_workers: usize,
    /// Number of workers with circuit breaker in Open state (not accepting requests)
    pub circuit_breaker_open: usize,
    /// Number of workers with circuit breaker in HalfOpen state (testing recovery)
    pub circuit_breaker_half_open: usize,
}

/// A worker leaves `workers` only in [`WorkerRegistry::leave_with_flag_lowered`],
/// under the hold of the overload edge lock that lowered its flag.
mod overload_edge {
    use std::sync::Arc;

    use rustc_hash::{FxHashMap, FxHashSet};

    use super::{
        worker_model_ids, FleetUpdate, Generation, Metrics, Worker, WorkerId, WorkerRegistry,
    };

    pub(super) type CountedModels = FxHashMap<String, FxHashSet<String>>;

    /// A hold of the overload edge lock, and of no other lock.
    pub(super) struct EdgeHeld<'a> {
        counted: parking_lot::MutexGuard<'a, CountedModels>,
    }

    impl<G: Generation> WorkerRegistry<G> {
        pub(super) fn hold_overload_edge(&self) -> EdgeHeld<'_> {
            EdgeHeld {
                counted: self.overload_transitions.lock(),
            }
        }

        /// A clear reverses exactly what the last rise or refresh counted.
        /// Publish under the same lock so two gauge writes cannot land out of order.
        pub(super) fn update_overload_counts(
            &self,
            edge: &mut EdgeHeld<'_>,
            worker: &Arc<dyn Worker>,
            overloaded: bool,
        ) -> Vec<String> {
            let before = edge.counted.remove(worker.url()).unwrap_or_default();
            let after = if overloaded {
                worker_model_ids(worker).into_iter().collect()
            } else {
                FxHashSet::default()
            };
            let left = before.difference(&after).map(|id| (id, false));
            let joined = after.difference(&before).map(|id| (id, true));
            let mut empty = Vec::new();
            for (id, added) in left.chain(joined) {
                let count = self.adjust_model_overloaded(id, added);
                Metrics::set_workers_overloaded(id, count);
                if count == 0 {
                    empty.push(id.clone());
                }
            }
            if overloaded {
                edge.counted.insert(worker.url().to_owned(), after);
            }
            empty
        }

        pub(super) fn leave_with_flag_lowered(
            &self,
            worker_id: &WorkerId,
            leaving: Option<&Arc<dyn Worker>>,
            entering: Option<Arc<dyn Worker>>,
            prepare: impl FnOnce(),
        ) -> (
            Option<Arc<dyn Worker>>,
            parking_lot::MutexGuard<'_, FleetUpdate>,
        ) {
            let mut edge = self.hold_overload_edge();
            let veto = |w: &Arc<dyn Worker>| w.runtime_state().filter(|r| r.is_overloaded());
            let pair = leaving.and_then(veto).zip(entering.as_ref().and_then(veto));
            let independent = pair.is_some_and(|(a, b)| !Arc::ptr_eq(&a, &b));
            let empty = match &entering {
                Some(w) if independent => Some(self.update_overload_counts(&mut edge, w, true)),
                _ => leaving.and_then(|w| self.apply_overload_edge(&mut edge, w, false)),
            };
            prepare();
            let (left, update) = self.write_worker_entry(&edge, worker_id, entering);
            drop(edge);
            self.forget_emptied_overload_counts(empty);
            (left, update)
        }

        fn write_worker_entry(
            &self,
            _edge: &EdgeHeld<'_>,
            worker_id: &WorkerId,
            entering: Option<Arc<dyn Worker>>,
        ) -> (
            Option<Arc<dyn Worker>>,
            parking_lot::MutexGuard<'_, FleetUpdate>,
        ) {
            let update = self.global_routing_update.lock();
            let left = match &entering {
                Some(worker) => self.workers.insert(worker_id.clone(), Arc::clone(worker)),
                None => self.workers.remove(worker_id).map(|(_, worker)| worker),
            };
            (left, update)
        }
    }
}

#[cfg(test)]
mod generation_tests;
#[cfg(test)]
mod overload_flag_tests;
#[cfg(test)]
mod tests;
