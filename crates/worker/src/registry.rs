//! Worker registry with model-based indexing; the model index uses immutable Arc snapshots for
//! lock-free reads.

#[cfg(any(test, feature = "test-util"))]
use std::sync::mpsc as test_mpsc;
use std::{
    cell::RefCell,
    collections::{btree_map, hash_map::Entry as HashMapEntry, BTreeMap, BTreeSet, HashSet},
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, Weak,
    },
    thread::{current, LocalKey, ThreadId},
};

use arc_swap::ArcSwap;
use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::MutexGuard;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use tokio::sync::{broadcast, mpsc, watch, Notify};
use uuid::Uuid;

pub use self::{
    alias_claims::PublishedModelAlias,
    snapshot::{
        url_fingerprint, InferencePoolCounts, PoolMemberIndex, RoutingPool, RoutingSnapshot,
    },
};
use self::{
    alias_claims::{is_self_hosted, registration_models, AliasClaims, ResolvedAlias},
    overload_edge::{CountedModels, EdgeHeld},
};
use crate::{
    connection::engine::EngineConnector,
    health::{circuit_breaker::CircuitState, liveness},
    identity::{
        basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
        endpoint::Endpoint,
        sampling_defaults::DEFAULT_SAMPLING_PARAMS_LABEL,
    },
    labels::shadow_set,
    metrics::writers::Metrics,
    metrics_labels,
    model_card::ModelCard,
    registry::event::{WorkerEvent, WorkerSignal},
    runtime::{ReadinessNotifyDefer, WorkerRuntime},
    settings::RetryConfig,
    worker::{ProviderType, WorkerGroupKey, WorkerStatus},
    UNKNOWN_MODEL_ID,
};

mod alias_claims;
pub mod event;
mod pool;
pub(crate) mod snapshot;
#[cfg(feature = "workflow")]
mod zmq_ranks;

/// Unique identifier for a worker.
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
    /// Create an id from a fresh time-ordered UUID (v7).
    pub fn new() -> Self {
        Self(Uuid::now_v7().to_string())
    }

    /// Wrap `s` as an id as it is, without checking that it is a UUID.
    pub fn from_string(s: String) -> Self {
        Self(s)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for WorkerId {
    fn default() -> Self {
        Self::new()
    }
}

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

/// A worker's id, status and health-check settings, copied for a subscriber that starts late or
/// fell behind the event stream.
#[derive(Debug, Clone)]
pub struct WorkerDescriptor {
    pub worker_id: WorkerId,
    pub status: WorkerStatus,
    pub disable_health_check: bool,
    pub check_interval_secs: u64,
}

/// A superseded value can fall during a registry write: its destructor must take no registry lock
/// and call nothing of the registry.
pub trait Generation: std::fmt::Debug + Send + Sync + 'static {
    /// Fallback for [`Self::of_model`] under the model index guard (and for the fleet value
    /// when [`Self::of_fleet`] returns `None`).
    /// Only the worker crate reads members here: its routing projection and
    /// [`by_worker_type`](crate::runtime::PoolRoutingSummary::by_worker_type).
    /// Each attaches a pool's `PoolRoutingSummary` without blocking (using a
    /// nonblocking `try_lock` with a lock-free pending handoff). Take no
    /// blocking lock and call nothing of the registry.
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self;

    /// Build the value for the model index key `model_id`, under the same guard rules as
    /// [`Self::of`]. Return `None` to fall back to [`Self::of`].
    fn of_model(_model_id: &str, _members: &Arc<[Arc<dyn Worker>]>) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Return `None` to fall back to [`Self::of`]; runs under the fleet publication guard: take no
    /// blocking lock and call nothing of the registry.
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

    /// Return `None` to fall back to [`Self::again`]; runs under the same guard rules as
    /// [`Self::of`]. The default calls [`Self::of_model`].
    fn again_model(&self, model_id: &str) -> Option<Self>
    where
        Self: Sized,
    {
        Self::of_model(model_id, self.members())
    }

    /// Rebuild for [`WorkerRegistry::refresh_models`] over unchanged members whose cards changed,
    /// under the model index guard (same rules as [`Self::of`]: no blocking lock, no registry
    /// calls). Keep only spec-derived facts and rebuild anything read from cards; return `None` to
    /// fall back to [`Self::of_model`], which staged refreshes always use.
    fn refreshed_model(&self, _model_id: &str) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Return `None` to fall back to [`Self::again`]; runs under the fleet publication guard: take
    /// no blocking lock and call nothing of the registry.
    fn again_fleet(&self, aliases: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self>
    where
        Self: Sized,
    {
        Self::of_fleet(self.members(), aliases)
    }

    /// The generation's members, as [`Self::of`] took them.
    fn members(&self) -> &Arc<[Arc<dyn Worker>]>;
}

#[derive(Debug)]
struct ModelRetry {
    config: RetryConfig,
    derived: bool,
}

/// The registry's maps hash with `FxBuildHasher` because their keys are the server's own: a
/// request's model string is only looked up, never inserted.
type ModelIndex<G> = Arc<DashMap<String, Arc<G>, FxBuildHasher>>;

/// Iterating a map costs one lock and one allocation per shard, so the count must not follow the
/// CPUs the process sees, as the library's default does.
const MODEL_MAP_SHARDS: usize = 16;

fn capped_shard_amount(parallelism: NonZeroUsize) -> usize {
    parallelism
        .get()
        .saturating_mul(4)
        .min(16)
        .next_power_of_two()
}

type ModelAliasIndex<G> = Arc<DashMap<String, ResolvedAlias<G>, FxBuildHasher>>;

type ModelImports = Arc<DashMap<String, Vec<Arc<dyn Worker>>, FxBuildHasher>>;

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
type WorkerRegisteredModels = DashMap<usize, (Weak<dyn Worker>, Arc<[Arc<str>]>), FxBuildHasher>;

fn same_worker_weak(weak: &Weak<dyn Worker>, worker: &Arc<dyn Worker>) -> bool {
    weak.strong_count() > 0 && std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(worker))
}

type RemovalCondition<'a> = &'a mut dyn FnMut(&Arc<dyn Worker>) -> bool;

pub(crate) type MonitorEvent = (WorkerEvent, Option<Arc<[String]>>);

#[derive(Clone, Debug)]
struct PendingReadyPromotion {
    id: u64,
    worker_id: WorkerId,
    worker: Arc<dyn Worker>,
    expected_status: WorkerStatus,
    status_epoch: Option<u64>,
}

#[derive(Debug, Default)]
struct FleetUpdate {
    batch: Option<ThreadId>,
    atomic_batch: bool,
    flushing_atomic_events: bool,
    changed: bool,
    cards_changed: bool,
    pending_body_edit: bool,
    shown: FxHashSet<String>,
    events: Vec<MonitorEvent>,
    held_aliases: Vec<String>,
    alias_claims: AliasClaims,
    pending_models: FxHashMap<String, Vec<Arc<dyn Worker>>>,
    pending_aliases: FxHashSet<String>,
    pending_ready_promotions: Vec<PendingReadyPromotion>,
    next_promotion_id: u64,
    pending_sampling_checks: Vec<Arc<dyn Worker>>,
    #[cfg(any(test, feature = "test-util"))]
    builds: usize,
}

impl FleetUpdate {
    fn batching_here(&self) -> bool {
        self.batch.is_some_and(|id| id == current().id())
    }

    fn has_pending_index_work(&self) -> bool {
        !self.pending_models.is_empty() || !self.pending_aliases.is_empty()
    }

    fn staging_indexes(&self) -> bool {
        self.atomic_batch || self.has_pending_index_work()
    }
}

const PROMOTIONS_NONE: u8 = 0;
const PROMOTIONS_QUEUED: u8 = 1;
const PROMOTIONS_DRAINABLE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AliasFlush {
    Done,
    Pinned,
    DeferAfterInstall,
}

type DepthTable = LocalKey<RefCell<Vec<(usize, usize)>>>;

thread_local! {
    static ATOMIC_GATE_READ_DEPTH: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static MUTATION_LOCK_DEPTH: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    static IN_PROMOTION_FLUSH: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

fn depth_has(table: &'static DepthTable, key: usize) -> bool {
    table
        .try_with(|depths| depths.borrow().iter().any(|(k, _)| *k == key))
        .unwrap_or(false)
}

fn depth_inc(table: &'static DepthTable, key: usize) -> bool {
    table
        .try_with(|depths| {
            let mut depths = depths.borrow_mut();
            if let Some((_, depth)) = depths.iter_mut().find(|(k, _)| *k == key) {
                *depth += 1;
            } else {
                depths.push((key, 1));
            }
        })
        .is_ok()
}

fn depth_dec(table: &'static DepthTable, key: usize) {
    let _ = table.try_with(|depths| {
        let mut depths = depths.borrow_mut();
        if let Some(pos) = depths.iter().position(|(k, _)| *k == key) {
            depths[pos].1 -= 1;
            if depths[pos].1 == 0 {
                depths.swap_remove(pos);
            }
        }
    });
}

/// Exclusive write gate for [`WorkerRegistry::batch_membership_atomic`]: normal writers share the
/// read lock concurrently; an atomic batch takes the write lock outside per-worker locks.
#[derive(Debug, Default)]
struct AtomicGate {
    lock: parking_lot::RwLock<()>,
    owner: parking_lot::Mutex<Option<ThreadId>>,
}

struct WriteGuard<'a> {
    gate_addr: usize,
    counted: bool,
    // Field drop order: `Drop::drop` updates read depth and releases `_lock` before `_defer`
    // drains deferred readiness notifications outside the gate.
    _lock: Option<parking_lot::RwLockReadGuard<'a, ()>>,
    _defer: ReadinessNotifyDefer,
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        if self.counted {
            depth_dec(&ATOMIC_GATE_READ_DEPTH, self.gate_addr);
        }
        self._lock.take();
    }
}

struct AtomicGuard<'a> {
    gate: &'a AtomicGate,
    // Field drop order: `Drop::drop` clears `owner`, `_lock` releases the gate, then `_defer`
    // drains deferred readiness notifications outside the gate.
    _lock: parking_lot::RwLockWriteGuard<'a, ()>,
    _defer: ReadinessNotifyDefer,
}

impl Drop for AtomicGuard<'_> {
    fn drop(&mut self) {
        *self.gate.owner.lock() = None;
    }
}

impl AtomicGate {
    fn enter_write(&self) -> WriteGuard<'_> {
        let _defer = WorkerRuntime::defer_readiness_notifications();
        let gate_addr = std::ptr::from_ref(self).addr();
        if *self.owner.lock() == Some(current().id()) {
            return WriteGuard {
                gate_addr,
                counted: false,
                _lock: None,
                _defer,
            };
        }
        // Reentrant on the same thread: a `remove_inner` condition (ZMQ rank expansion) writes
        // under this guard and would otherwise park behind a queued atomic batch writer.
        let nested = ATOMIC_GATE_READ_DEPTH
            .try_with(|depths| {
                let mut depths = depths.borrow_mut();
                if let Some((_, depth)) = depths.iter_mut().find(|(a, _)| *a == gate_addr) {
                    *depth += 1;
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if nested {
            return WriteGuard {
                gate_addr,
                counted: true,
                _lock: None,
                _defer,
            };
        }
        let lock = self.lock.read();
        let counted = depth_inc(&ATOMIC_GATE_READ_DEPTH, gate_addr);
        WriteGuard {
            gate_addr,
            counted,
            _lock: Some(lock),
            _defer,
        }
    }

    fn enter_atomic(&self) -> Option<AtomicGuard<'_>> {
        let me = current().id();
        if *self.owner.lock() == Some(me) {
            return None;
        }
        let gate_addr = std::ptr::from_ref(self).addr();
        let reading = depth_has(&ATOMIC_GATE_READ_DEPTH, gate_addr);
        let holding_mutation = depth_has(&MUTATION_LOCK_DEPTH, gate_addr);
        assert!(
            !reading && !holding_mutation,
            "batch_membership_atomic cannot nest inside a same-registry write or worker-lock callback"
        );
        let _defer = WorkerRuntime::defer_readiness_notifications();
        let _lock = self.lock.write();
        *self.owner.lock() = Some(me);
        Some(AtomicGuard {
            gate: self,
            _lock,
            _defer,
        })
    }
}

struct MembershipBatch<'a, G: Generation>(&'a WorkerRegistry<G>);

impl<G: Generation> Drop for MembershipBatch<'_, G> {
    fn drop(&mut self) {
        let _drain = DrainPromotionsGuard::new(self.0);
        let _write = self.0.atomic_gate.enter_write();
        let mut update = self.0.global_routing_update.lock();
        update.batch = None;
        if (update.changed || update.cards_changed || update.has_pending_index_work())
            && !update.atomic_batch
        {
            self.0.publish_global(update);
        }
    }
}

struct AtomicMembershipBatch<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    // Field drop order: `Drop::drop` flushes and publishes before `_gate` releases waiters.
    _gate: AtomicGuard<'a>,
}

impl<G: Generation> Drop for AtomicMembershipBatch<'_, G> {
    fn drop(&mut self) {
        self.registry.finish_atomic_batch();
    }
}

struct MutationLockGuard<'a> {
    guard: Option<MutexGuard<'a, ()>>,
    key: usize,
    counted: bool,
}

impl Drop for MutationLockGuard<'_> {
    fn drop(&mut self) {
        self.guard.take();
        if self.counted {
            depth_dec(&MUTATION_LOCK_DEPTH, self.key);
        }
    }
}

/// Drains deferred Ready promotions after a write or mutation-lock path releases its locks and
/// gate, keeping readiness notifications deferred until the drain finishes so a panicking observer
/// cannot bypass promotion recovery. Declare before `_write`, `lock`, and `update`.
struct DrainPromotionsGuard<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    active: bool,
    // Field drop order: `Drop::drop` runs the drain while `_defer` is still held, then `_defer`
    // dispatches deferred readiness observers outside all registry locks.
    _defer: ReadinessNotifyDefer,
}

impl<'a, G: Generation> DrainPromotionsGuard<'a, G> {
    fn new(registry: &'a WorkerRegistry<G>) -> Self {
        Self {
            registry,
            active: true,
            _defer: WorkerRuntime::defer_readiness_notifications(),
        }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl<G: Generation> Drop for DrainPromotionsGuard<'_, G> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if std::thread::panicking() {
            use std::panic::{catch_unwind, AssertUnwindSafe};

            let _ = catch_unwind(AssertUnwindSafe(|| {
                self.registry.drain_ready_promotions_if_published();
            }));
        } else {
            self.registry.drain_ready_promotions_if_published();
        }
    }
}

struct InPromotionFlushGuard {
    key: usize,
    counted: bool,
}

impl Drop for InPromotionFlushGuard {
    fn drop(&mut self) {
        if self.counted {
            depth_dec(&IN_PROMOTION_FLUSH, self.key);
        }
    }
}

struct FlushEventsGuard<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    active: bool,
}

impl<G: Generation> Drop for FlushEventsGuard<'_, G> {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut update = self.registry.global_routing_update.lock();
        if !update.flushing_atomic_events {
            return;
        }
        if !update.changed
            && !update.cards_changed
            && !update.atomic_batch
            && !update.has_pending_index_work()
            && update.pending_ready_promotions.is_empty()
        {
            for (event, indexed_models) in std::mem::take(&mut update.events) {
                self.registry.send_event(event, indexed_models);
            }
        }
        update.flushing_atomic_events = false;
        self.registry.sync_pending_promotions_flag(&update);
    }
}

struct MutationLock<'a, G: Generation> {
    // Field drop order: release `lock`, reap an orphaned map entry, then drain `_defer`.
    lock: Arc<parking_lot::Mutex<()>>,
    reap: MutationLockReap<'a, G>,
    _defer: ReadinessNotifyDefer,
}

impl<G: Generation> MutationLock<'_, G> {
    fn lock(&self) -> MutationLockGuard<'_> {
        let guard = self.lock.lock();
        let key = self.reap.registry.gate_addr();
        let counted = depth_inc(&MUTATION_LOCK_DEPTH, key);
        MutationLockGuard {
            guard: Some(guard),
            key,
            counted,
        }
    }

    fn release_if_unreserved(self, url: &str) {
        let Self {
            lock,
            mut reap,
            _defer,
        } = self;
        drop(lock);
        // Reap if the kept reservation was dropped after `update` released;
        // `lock` goes first so a release after this read sees the map's ref alone.
        let still_reserved = reap
            .registry
            .url_to_id
            .get(url)
            .is_some_and(|bound| *bound == *reap.worker_id);
        if still_reserved {
            reap.reap = false;
        }
        drop(reap);
        drop(_defer);
    }
}

struct MutationLockReap<'a, G: Generation> {
    registry: &'a WorkerRegistry<G>,
    worker_id: &'a WorkerId,
    reap: bool,
}

impl<G: Generation> Drop for MutationLockReap<'_, G> {
    fn drop(&mut self) {
        if self.reap {
            self.registry.reap_lock_of_missing(self.worker_id);
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Debug, Default)]
struct TransitionTestHooks {
    before_lock: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    upsert_pauses: std::collections::VecDeque<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    between_fleet_reads: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    after_card_write: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_refresh_gate: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_model_index_write: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_model_deindex: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_secondary_deindex: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_worker_leave: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_worker_insert: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_worker_insert: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_atomic_model_flush: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_atomic_empty_remove: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    after_alias_resolve: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    before_atomic_event_flush: Option<(test_mpsc::Sender<()>, test_mpsc::Receiver<()>)>,
    #[cfg(test)]
    on_reservation_lock_contended: Option<test_mpsc::Sender<bool>>,
}

pub(crate) struct ProbeSnapshot {
    pub(crate) worker: Arc<dyn Worker>,
    pub(crate) status: WorkerStatus,
    pub(crate) revision: u64,
    pub(crate) origin: Option<WorkerOrigin>,
}

type ExternalUrls = [Arc<Vec<Arc<str>>>; UNREGISTERED_PROV];
type PublishedExternalUrls = FxHashMap<Arc<str>, (Weak<dyn Worker>, usize)>;

/// Sets of shadow workers by their names.
pub type ShadowSets<G> = FxHashMap<Arc<str>, Arc<G>>;

#[derive(Debug)]
pub struct WorkerRegistry<G> {
    workers: Arc<DashMap<WorkerId, Arc<dyn Worker>>>,

    model_index: ModelIndex<G>,

    model_group_summaries: ModelGroupSummaries,

    worker_indexed_models: WorkerIndexedModels,
    worker_registered_models: WorkerRegisteredModels,
    peers: parking_lot::RwLock<peers::PeerSnapshot>,

    indexed_models: AtomicUsize,
    fleet_models: AtomicUsize,
    unpublished_body_edit: AtomicBool,

    atomic_gate: AtomicGate,
    has_pending_ready_promotions: AtomicU8,
    global_routing_update: parking_lot::Mutex<FleetUpdate>,
    global_routing_snapshot: ArcSwap<G>,
    shadow_sets: ArcSwap<FxHashMap<String, Arc<ShadowSets<G>>>>,
    empty_generation: Arc<G>,

    /// Lock order: `global_routing_update` precedes an entry of this map, which precedes
    /// `model_index`; never take them in the reverse order.
    model_alias_index: ModelAliasIndex<G>,

    #[cfg(any(test, feature = "test-util"))]
    transition_test_hooks: parking_lot::Mutex<TransitionTestHooks>,

    type_workers: Arc<DashMap<WorkerType, WorkerIdIndex>>,

    connection_workers: Arc<DashMap<ConnectionMode, WorkerIdIndex>>,

    url_to_id: Arc<DashMap<String, WorkerId, FxBuildHasher>>,

    ranked_dp_bases: DashMap<String, usize, FxBuildHasher>,

    worker_mutation_locks: Arc<DashMap<WorkerId, Arc<parking_lot::Mutex<()>>>>,

    model_overloaded: Arc<DashMap<String, AtomicUsize, FxBuildHasher>>,

    pool_sizes: pool::PoolSizes,

    overload_shed: Arc<AtomicBool>,

    overload_transitions: Arc<parking_lot::Mutex<CountedModels>>,

    overload_edges: Arc<AtomicU64>,

    /// Per-scope external readiness epochs with an in-flight writer count in the low 20 bits.
    external_readiness_generation: Box<[AtomicU64; READINESS_SLOTS]>,

    healthy_external_urls: ArcSwap<ExternalUrls>,
    external_urls_update: parking_lot::Mutex<PublishedExternalUrls>,

    model_retry_configs: Arc<DashMap<String, ModelRetry, FxBuildHasher>>,

    retry_overrides_allowing: AtomicUsize,

    retry_overrides_stored: AtomicUsize,

    model_imports: ModelImports,

    worker_origins: Arc<DashMap<WorkerId, WorkerOrigin>>,

    import_records: Arc<DashMap<WorkerId, ImportRecord>>,

    event_tx: broadcast::Sender<WorkerEvent>,

    monitor_event_tx: broadcast::Sender<MonitorEvent>,

    refreshes: watch::Sender<u64>,

    connect_signal_tx: mpsc::UnboundedSender<WorkerSignal>,

    connect_signal_rx: parking_lot::Mutex<Option<mpsc::UnboundedReceiver<WorkerSignal>>>,

    connect_signal_home: Notify,

    engine_connector: Option<Arc<dyn EngineConnector>>,
}

impl<G: Generation> WorkerRegistry<G> {
    pub fn new() -> Self {
        // Unbounded so a worker's detached handshake task never blocks on a busy manager; signals
        // must stay rare, since nothing drains them while no manager loop runs.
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
            worker_registered_models: DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            ),
            peers: parking_lot::RwLock::default(),
            indexed_models: AtomicUsize::new(0),
            fleet_models: AtomicUsize::new(0),
            unpublished_body_edit: AtomicBool::new(false),
            atomic_gate: AtomicGate::default(),
            has_pending_ready_promotions: AtomicU8::new(PROMOTIONS_NONE),
            global_routing_update: parking_lot::Mutex::default(),
            global_routing_snapshot: ArcSwap::from(Arc::clone(&empty_generation)),
            shadow_sets: ArcSwap::default(),
            empty_generation,
            model_alias_index: Arc::new(DashMap::with_hasher(FxBuildHasher)),
            #[cfg(any(test, feature = "test-util"))]
            transition_test_hooks: parking_lot::Mutex::new(TransitionTestHooks::default()),
            type_workers: Arc::new(DashMap::new()),
            connection_workers: Arc::new(DashMap::with_shard_amount(capped_shards)),
            url_to_id: Arc::new(DashMap::with_hasher(FxBuildHasher)),
            ranked_dp_bases: DashMap::with_hasher_and_shard_amount(FxBuildHasher, capped_shards),
            worker_mutation_locks: Arc::new(DashMap::with_shard_amount(capped_shards)),
            model_overloaded: Arc::new(DashMap::with_hasher_and_shard_amount(
                FxBuildHasher,
                capped_shards,
            )),
            pool_sizes: pool::PoolSizes::default(),
            overload_shed: Arc::new(AtomicBool::new(false)),
            overload_transitions: Arc::default(),
            overload_edges: Arc::new(AtomicU64::new(0)),
            external_readiness_generation: Box::new(std::array::from_fn(|_| AtomicU64::new(0))),
            healthy_external_urls: ArcSwap::default(),
            external_urls_update: parking_lot::Mutex::default(),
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
            // A lagged subscriber forces a full state resync, so the capacity should comfortably
            // exceed realistic worker counts.
            event_tx: broadcast::Sender::new(1024),
            monitor_event_tx: broadcast::Sender::new(1024),
            refreshes: watch::channel(0).0,
            connect_signal_tx,
            connect_signal_rx: parking_lot::Mutex::new(Some(connect_signal_rx)),
            connect_signal_home: Notify::new(),
            engine_connector: None,
        }
    }

    /// Set the engine connector that workers imported from mesh peers connect through.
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

    /// Whether a worker this node owns serves the canonical model `model_id`.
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

    /// Late subscribers miss past events; combine with [`Self::reconcile_snapshot`] on startup and
    /// on `RecvError::Lagged`.
    pub fn subscribe_events(&self) -> broadcast::Receiver<WorkerEvent> {
        self.event_tx.subscribe()
    }

    pub(crate) fn subscribe_monitor_events(&self) -> broadcast::Receiver<MonitorEvent> {
        self.monitor_event_tx.subscribe()
    }

    pub(crate) fn subscribe_model_refreshes(&self) -> watch::Receiver<u64> {
        self.refreshes.subscribe()
    }

    /// A sender through which a worker signals the manager's loop, such as when its backend
    /// connection completes.
    pub fn connect_signal_sender(&self) -> mpsc::UnboundedSender<WorkerSignal> {
        self.connect_signal_tx.clone()
    }

    /// `Some` for the one loop that holds it, `None` while another does; the loop must hand it back
    /// ([`Self::return_connect_signal_receiver`]) at its end.
    pub(crate) fn take_connect_signal_receiver(
        &self,
    ) -> Option<mpsc::UnboundedReceiver<WorkerSignal>> {
        self.connect_signal_rx.lock().take()
    }

    pub(crate) fn return_connect_signal_receiver(
        &self,
        receiver: mpsc::UnboundedReceiver<WorkerSignal>,
    ) {
        *self.connect_signal_rx.lock() = Some(receiver);
        self.connect_signal_home.notify_one();
    }

    /// A hand-back nobody awaited is kept for the next await, so a loop that takes nothing on
    /// waking awaits again.
    pub(crate) async fn connect_signal_receiver_returned(&self) {
        self.connect_signal_home.notified().await;
    }

    /// True if any registered ZMQ worker is still `Pending`, waiting on its connect signal rather
    /// than a health poll to reach `Ready`.
    pub fn has_workers_awaiting_connect_signal(&self) -> bool {
        self.get_by_connection(ConnectionMode::Zmq)
            .iter()
            .any(|w| w.status() == WorkerStatus::Pending)
    }

    /// Look up a worker by its ID.
    pub fn get(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.workers.get(worker_id).map(|entry| entry.clone())
    }

    /// Under the worker's mutation lock, which a replacement holds to change revision and status,
    /// so the fields read describe one instance.
    pub(crate) fn snapshot_for_probe(&self, worker_id: &WorkerId) -> Option<ProbeSnapshot> {
        let lock = self.mutation_lock_for(worker_id);
        let _guard = lock.lock();

        let worker = self.workers.get(worker_id).map(|entry| entry.clone())?;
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

    /// Look up a live worker by its URL; a URL without a scheme also matches its `http://` or
    /// `grpc://` form.
    pub fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.resolve_url_to_id(url).and_then(|id| self.get(&id))
    }

    /// Whether any live ranked DP worker uses `base` as its `dp_base_url`.
    pub(crate) fn has_ranked_dp_base(&self, base: &str) -> bool {
        self.ranked_dp_bases.contains_key(base)
    }

    fn ranked_dp_base(worker: &dyn Worker) -> Option<&str> {
        let spec = &worker.metadata().spec;
        spec.url_is_ranked().then(|| spec.dp_base_url.as_deref())?
    }

    fn increment_ranked_dp_base(&self, base: &str) {
        match self.ranked_dp_bases.get_mut(base) {
            Some(mut count) => *count += 1,
            None => *self.ranked_dp_bases.entry(base.to_string()).or_insert(0) += 1,
        }
    }

    fn decrement_ranked_dp_base(&self, base: &str) {
        self.ranked_dp_bases.remove_if_mut(base, |_, count| {
            *count = count.saturating_sub(1);
            *count == 0
        });
    }

    /// Look up a live worker's id by its URL; a URL without a scheme also matches its `http://` or
    /// `grpc://` form.
    pub fn get_id_by_url(&self, url: &str) -> Option<WorkerId> {
        self.resolve_url_to_id(url)
    }

    /// The id `url` maps to, a reservation from [`Self::reserve_id_for_url`] included, where
    /// [`Self::get_id_by_url`] answers for live workers alone.
    pub fn get_id_by_url_or_reservation(&self, url: &str) -> Option<WorkerId> {
        self.url_to_id.get(url).map(|id| id.clone())
    }

    /// Skips ids present in `url_to_id` but missing from `workers`: a reservation for a bare URL
    /// can shadow the canonical `http://`/`grpc://` entry.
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
    pub fn get_url_by_id(&self, worker_id: &WorkerId) -> Option<String> {
        if let Some(worker) = self.get(worker_id) {
            return Some(worker.url().to_string());
        }
        self.url_to_id
            .iter()
            .find_map(|entry| (entry.value() == worker_id).then(|| entry.key().clone()))
    }

    const EMPTY_WORKERS: &'static [Arc<dyn Worker>] = &[];

    /// Return all workers serving a canonical model or alias.
    pub fn get_by_model(&self, model_id: &str) -> Arc<[Arc<dyn Worker>]> {
        self.model_generation(model_id).map_or_else(
            || Arc::from(Self::EMPTY_WORKERS),
            |g| Arc::clone(g.members()),
        )
    }

    /// Return workers directly serving `model_id` in `model_index`, ignoring `model_alias_index`.
    pub fn get_canonical_by_model(&self, model_id: &str) -> Arc<[Arc<dyn Worker>]> {
        self.model_index
            .get(model_id)
            .map(|workers| Arc::clone(workers.members()))
            .unwrap_or_else(|| Arc::clone(self.empty_generation.members()))
    }

    /// The model's generation, an alias looked up as its canonical model; `None` for a model no
    /// worker serves.
    pub fn model_generation(&self, model_id: &str) -> Option<Arc<G>> {
        // Bind the clone via a `let` so the shard `Ref` drops at the end of the statement: what a
        // host builds from the value must not run under the shard read guard.
        let snapshot = self.canonical_model_generation(model_id);
        if snapshot.is_some() {
            return snapshot;
        }
        let mut prev: Option<Arc<str>> = None;
        for _ in 0..2 {
            let missed = {
                let Some(resolved) = self.model_alias_index.get(model_id) else {
                    return prev
                        .is_some()
                        .then(|| self.canonical_model_generation(model_id))
                        .flatten();
                };
                #[cfg(test)]
                self.pause_at_hook(|h| &mut h.after_alias_resolve);
                if let Some(pinned) = &resolved.pinned {
                    return Some(Arc::clone(pinned));
                }
                if let Some(snapshot) =
                    self.canonical_model_generation(resolved.canonical_id.as_ref())
                {
                    return Some(snapshot);
                }
                Arc::clone(&resolved.canonical_id)
            };
            if prev.as_deref().is_some_and(|p| p == missed.as_ref()) {
                return None;
            }
            prev = Some(missed);
        }
        None
    }

    /// Canonical-only generation lookup (`model_index` only, ignoring aliases).
    pub fn canonical_model_generation(&self, model_id: &str) -> Option<Arc<G>> {
        let snapshot = self
            .model_index
            .get(model_id)
            .map(|workers| Arc::clone(workers.value()));
        snapshot
    }

    /// The model's generation (alias-aware): the global one for [`UNKNOWN_MODEL_ID`], the shared
    /// empty one for a model nobody serves.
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

    /// Whether an all-overloaded candidate pool is refused (`true`) or steered to its least-loaded
    /// worker (the default).
    pub fn overload_shed_enabled(&self) -> bool {
        self.overload_shed.load(Ordering::Relaxed)
    }

    /// Set `--worker-overload-shed` for every router reading this registry.
    pub fn set_overload_shed(&self, shed: bool) {
        self.overload_shed.store(shed, Ordering::Relaxed);
    }

    /// Call this instead of [`Worker::set_overloaded`]; a verdict for a handle removed or replaced
    /// meanwhile is dropped.
    pub fn set_worker_overloaded(&self, worker: &Arc<dyn Worker>, overloaded: bool) -> bool {
        if worker.is_overloaded() == overloaded {
            return false;
        }
        let _defer = WorkerRuntime::defer_readiness_notifications();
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

    fn forget_emptied_overload_counts(&self, empty: Option<Vec<String>>) {
        for model_id in empty.into_iter().flatten() {
            self.model_overloaded
                .remove_if(&model_id, |_, count| count.load(Ordering::Acquire) == 0);
        }
    }

    /// Flag transitions since the registry was built, including each flag lowered by a clear,
    /// removal or replacement.
    pub fn overload_edges(&self) -> u64 {
        self.overload_edges.load(Ordering::Relaxed)
    }

    /// O(1) readiness token for external workers matching `scope`; `None` while a matching
    /// transition is in flight. Unchanged by card-only refreshes and non-matching transitions.
    pub fn external_readiness_generation(&self, scope: ExternalReadinessScope) -> Option<u64> {
        let load = |p: usize| {
            let seq = self.external_readiness_generation[scope.0 + p].load(Ordering::Acquire);
            (seq & (READINESS_EPOCH_STEP - 1) == 0).then_some(seq >> READINESS_IN_FLIGHT_BITS)
        };
        if scope.1 == ALL_PROVIDERS_MASK {
            return load(ANY_PROV);
        }
        (0..ANY_PROV)
            .filter(|&p| scope.1 & (1 << p) != 0)
            .try_fold(0u64, |sum, p| Some(sum.wrapping_add(load(p)?)))
    }

    /// URLs of the healthy external workers that reach a provider of `scope` (the worker's own
    /// provider, its URL's, or the one all its declared models share): one shared list for each
    /// kind of provider in `scope`. Reads no worker.
    pub fn healthy_external_urls(
        &self,
        scope: ExternalReadinessScope,
    ) -> impl Iterator<Item = Arc<Vec<Arc<str>>>> {
        let urls = self.healthy_external_urls.load_full();
        let mask = scope.1 | ((scope.1 >> UNREGISTERED_PROV) & 1);
        (0..UNREGISTERED_PROV)
            .filter(move |p| mask & (1 << p) != 0)
            .map(move |p| Arc::clone(&urls[p]))
    }

    /// Lists the published fleet's external workers anew and indexes them by URL for readiness
    /// updates, under the lock that the publication took before the swap.
    fn list_external_urls(&self, mut published: MutexGuard<'_, PublishedExternalUrls>) {
        published.clear();
        let mut urls = ExternalUrls::default();
        for worker in self.global_generation().members().iter() {
            let spec = &worker.metadata().spec;
            if spec.runtime_type == RuntimeType::External {
                let reached = spec.reached_provider();
                let slot = prov_slot(reached.as_ref().or_else(|| worker.registered_provider()));
                let url: Arc<str> = worker.url().into();
                published.insert(Arc::clone(&url), (Arc::downgrade(worker), slot));
                if worker.is_healthy() {
                    Arc::make_mut(&mut urls[slot]).push(url);
                }
            }
        }
        self.healthy_external_urls.store(Arc::new(urls));
    }

    /// Updates `url` in its published provider slot from the published worker's status now.
    fn update_external_url(&self, url: &str) {
        let published = self.external_urls_update.lock();
        if let Some((key, (worker, slot))) = published.get_key_value(url) {
            if let Some(worker) = worker.upgrade() {
                let mut urls = ExternalUrls::clone(&self.healthy_external_urls.load());
                let listed = Arc::make_mut(&mut urls[*slot]);
                listed.retain(|listed_url| &**listed_url != url);
                if worker.is_healthy() {
                    listed.push(Arc::clone(key));
                }
                self.healthy_external_urls.store(Arc::new(urls));
                drop(published);
                drop(worker);
            }
        }
    }

    /// Every status write to a registered worker goes through here, or the external readiness
    /// token misses a `Ready` edge.
    fn set_worker_status(
        &self,
        worker: &dyn Worker,
        predecessor: Option<&dyn Worker>,
        new_status: WorkerStatus,
    ) {
        let guard = ((worker.status() == WorkerStatus::Ready)
            != (new_status == WorkerStatus::Ready))
            .then(|| {
                let (mut touched, mut len) = ([0u16; 48], 0usize);
                for w in [Some(worker), predecessor].into_iter().flatten() {
                    if w.metadata().spec.runtime_type != RuntimeType::External {
                        continue;
                    }
                    let (wt, cm, prov) = (
                        wt_slot(*w.worker_type()),
                        cm_slot(*w.connection_mode()),
                        prov_slot(w.default_provider()),
                    );
                    let registered = w.registered_provider();
                    let registered = registered.map_or(UNREGISTERED_PROV, |p| prov_slot(Some(p)));
                    for wi in [wt, ANY_WT] {
                        for ci in [cm, ANY_CM] {
                            for ri in 0..=usize::from(w.is_realtime_capable()) {
                                for pi in [prov, registered, ANY_PROV] {
                                    let idx = readiness_slot(wi, ci, ri, pi);
                                    if !touched[..len].contains(&(idx as u16)) {
                                        touched[len] = idx as u16;
                                        len += 1;
                                        self.external_readiness_generation[idx]
                                            .fetch_add(READINESS_EPOCH_STEP + 1, Ordering::AcqRel);
                                    }
                                }
                            }
                        }
                    }
                }
                ReadinessTransitionGuard(&self.external_readiness_generation, touched, len)
            });
        worker.set_status(new_status);
        // The token's guard ends here, ahead of the list's update, which can wait for a publication.
        let touched = guard.is_some_and(|guard| guard.2 > 0);
        if touched {
            self.update_external_url(worker.url());
        }
    }

    /// Whether `worker` is still the live registered instance at its URL (`Arc::ptr_eq`).
    ///
    /// Identity is pointer-based: in-place status updates (such as draining) preserve the handle,
    /// whereas any registry rebuild (`PATCH /workers`, relabel, or mesh re-import) installs a new
    /// `Arc` and counts as a replacement.
    pub fn is_current_handle(&self, worker: &Arc<dyn Worker>) -> bool {
        let Some(worker_id) = self.url_to_id.get(worker.url()).map(|id| id.clone()) else {
            return false;
        };
        self.workers
            .get(&worker_id)
            .is_some_and(|current| Arc::ptr_eq(current.value(), worker))
    }

    /// Lower the overload flag on every registered worker, returning how many were lowered.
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

    /// Workers of `model_id` currently flagged overloaded.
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

    /// Never rewrite an outbound request body with the result for external providers: their
    /// date-stamped variants become aliases that name different models.
    pub fn resolve_model_alias(&self, model_id: &str) -> Option<Arc<str>> {
        self.resolve_alias(model_id, false)
    }

    /// The canonical model a self-hosted alias names; `None` for a canonical model, an unknown name
    /// or an external provider's alias.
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
        // While pinned to a deferred generation, `model_index[canonical_id]` still holds its
        // previous generation; return `None` so callers keep the alias and hit `pinned`.
        if resolved.pinned.is_some() {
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

    /// Return all workers of a given type as an immutable shared slice, without shadow workers.
    pub fn get_by_type(&self, worker_type: WorkerType) -> Arc<[Arc<dyn Worker>]> {
        let workers: Vec<Arc<dyn Worker>> = self
            .type_workers
            .get(&worker_type)
            .map(|ids| {
                let workers = ids.iter().filter_map(|id| self.get(id));
                let live = workers.filter(|w| shadow_set(w.as_ref()).is_none());
                live.collect()
            })
            .unwrap_or_default();
        Arc::from(workers.into_boxed_slice())
    }

    /// Return all workers using a given connection mode (HTTP, gRPC or ZMQ).
    pub fn get_by_connection(&self, connection_mode: ConnectionMode) -> Arc<[Arc<dyn Worker>]> {
        let workers: Vec<Arc<dyn Worker>> = self
            .connection_workers
            .get(&connection_mode)
            .map(|ids| ids.iter().filter_map(|id| self.get(id)).collect())
            .unwrap_or_default();
        Arc::from(workers.into_boxed_slice())
    }

    /// Return every prefill worker, regardless of which model they serve.
    pub fn get_prefill_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        self.get_by_type(WorkerType::Prefill)
    }

    /// Return every decode worker, regardless of which model they serve.
    pub fn get_decode_workers(&self) -> Arc<[Arc<dyn Worker>]> {
        self.get_by_type(WorkerType::Decode)
    }

    /// Return workers matching every supplied filter.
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
    pub fn get_all(&self) -> Vec<Arc<dyn Worker>> {
        self.workers
            .iter()
            .map(|entry| entry.value().clone())
            .collect()
    }

    /// Return every worker paired with its ID.
    pub fn get_all_with_ids(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        self.workers
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect()
    }

    /// Return every worker's URL as a freshly allocated `Vec`.
    pub fn get_all_urls(&self) -> Vec<String> {
        self.workers
            .iter()
            .map(|entry| entry.value().url().to_string())
            .collect()
    }

    /// Return every worker's URL paired with its optional API key.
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

    /// Return each registered worker's id, status and health-check settings, for a subscriber
    /// rebuilding its view of the registry.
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

    /// Return the set of model IDs that currently have at least one worker serving them.
    pub fn get_models(&self) -> Vec<String> {
        self.model_index
            .iter()
            .filter(|entry| !entry.value().members().is_empty())
            .map(|entry| entry.key().clone())
            .collect()
    }

    /// Counts the models the published fleet ([`Self::global_generation`]) shows: each worker's
    /// cards and its primary model, `unknown` once for untagged workers.
    pub fn model_count(&self) -> usize {
        self.fleet_models.load(Ordering::Relaxed)
    }

    /// The flag says whether a write has made a regular HTTP worker or alias routable before the
    /// fleet shows it. The flag is read first: a publication swaps in the fleet showing that write
    /// before it clears the flag.
    pub fn fleet_and_held_back_body_edit(&self) -> (Arc<G>, bool) {
        let held_back = self.unpublished_body_edit.load(Ordering::SeqCst);
        #[cfg(test)]
        self.pause_between_fleet_reads();
        (self.global_generation(), held_back)
    }

    #[cfg(any(test, feature = "test-util"))]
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

    /// Counts the keys of the model index that hold a worker, as [`Self::get_models`] lists them,
    /// without locking the index.
    pub fn indexed_model_count(&self) -> usize {
        self.indexed_models.load(Ordering::Relaxed)
    }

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

    pub fn registered_models(&self, worker: &Arc<dyn Worker>) -> Option<Arc<[Arc<str>]>> {
        let entry = self
            .worker_registered_models
            .get(&Arc::as_ptr(worker).addr())?;
        let (stored, models) = entry.value();
        same_worker_weak(stored, worker).then(|| Arc::clone(models))
    }

    fn record_registered_models<'a>(
        &self,
        worker: &Arc<dyn Worker>,
        model_ids: impl IntoIterator<Item = &'a str>,
    ) -> Arc<[Arc<str>]> {
        let ptr = Arc::as_ptr(worker).addr();
        let models: Arc<[Arc<str>]> = model_ids
            .into_iter()
            .filter(|id| !id.is_empty() && *id != UNKNOWN_MODEL_ID)
            .map(Arc::from)
            .collect();
        self.worker_registered_models
            .insert(ptr, (Arc::downgrade(worker), Arc::clone(&models)));
        models
    }

    fn forget_registered_models(&self, worker: &Arc<dyn Worker>) {
        let ptr = Arc::as_ptr(worker).addr();
        self.worker_registered_models
            .remove_if(&ptr, |_, (stored, _)| same_worker_weak(stored, worker));
    }

    fn indexed_model_ids(&self, worker: &Arc<dyn Worker>) -> Option<Arc<[String]>> {
        self.with_indexed_models(worker, |models| {
            (!models.is_empty()).then(|| models.iter().cloned().collect())
        })
        .flatten()
    }

    /// Returns `true` for the model IDs listed by [`Self::get_models`] and their registered
    /// aliases.
    pub fn contains_model(&self, model_id: &str) -> bool {
        if self.model_has_workers(model_id) {
            return true;
        }
        self.model_alias_index
            .get(model_id)
            .is_some_and(|resolved| {
                resolved
                    .pinned
                    .as_ref()
                    .is_some_and(|g| !g.members().is_empty())
                    || self.model_has_workers(resolved.canonical_id.as_ref())
            })
    }

    /// Whether `model_id` itself is directly served in `model_index`, ignoring `model_alias_index`.
    pub fn contains_canonical_model(&self, model_id: &str) -> bool {
        self.model_has_workers(model_id)
    }

    fn model_has_workers(&self, canonical_id: &str) -> bool {
        self.model_index
            .get(canonical_id)
            .is_some_and(|workers| !workers.members().is_empty())
    }

    /// The `model` label of request metrics: `model_id` while a worker serves it (an alias
    /// included) or it is [`UNKNOWN_MODEL_ID`], else [`metrics_labels::MODEL_OTHER`].
    pub fn metric_model_label<'a>(&self, model_id: &'a str) -> &'a str {
        if model_id == UNKNOWN_MODEL_ID || self.contains_model(model_id) {
            model_id
        } else {
            metrics_labels::MODEL_OTHER
        }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Return a consolidated snapshot of registry statistics.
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

        let _defer = WorkerRuntime::defer_readiness_notifications();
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

    /// Return `(regular_count, pd_count)`, where `pd_count` counts every worker that is not
    /// regular, encode workers included.
    pub fn get_worker_distribution(&self) -> (usize, usize) {
        let regular_count = self
            .type_workers
            .get(&WorkerType::Regular)
            .map(|v| v.len())
            .unwrap_or(0);

        let total_workers = self.workers.len();
        let pd_count = total_workers.saturating_sub(regular_count);

        (regular_count, pd_count)
    }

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

    /// The content-blind streamed path cannot know the model, so it must assume the strictest
    /// override.
    pub fn any_model_retry_override_enables_retries(&self) -> bool {
        self.retry_overrides_allowing.load(Ordering::Relaxed) > 0
    }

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

    // Mutation methods declare `DrainPromotionsGuard` before `_write`, `lock`, and `update` so
    // deferred Ready promotions drain before readiness observers dispatch, hold the per-worker
    // mutation lock, and emit at most one `WorkerEvent` (batches send after publication).

    /// Register a new local worker under its URL's id, a reserved one included; `None` when a
    /// worker already stands there.
    pub fn register(&self, worker: Arc<dyn Worker>) -> Option<WorkerId> {
        self.register_inner(worker, WorkerOrigin::Local, true)
    }

    /// Register or replace a worker (upsert).
    pub fn register_or_replace(&self, worker: Arc<dyn Worker>) -> WorkerId {
        self.upsert(worker, ReplacementStatus::Inherit)
    }

    /// [`Self::register_or_replace`] that lifts a drain: a `Draining` worker it replaces reads
    /// `Pending`, a `Failed` one starts its probes anew.
    pub fn register_or_replace_clearing_drain(&self, worker: Arc<dyn Worker>) -> WorkerId {
        self.upsert(
            worker,
            ReplacementStatus::AdmitRegistration { clear_drain: true },
        )
    }

    /// [`Self::register_or_replace`] for a registration of the URL as another worker than the one
    /// that stands there: the replacement is admitted anew.
    pub fn register_or_replace_starting_anew(
        &self,
        worker: Arc<dyn Worker>,
        clear_drain: bool,
    ) -> WorkerId {
        self.upsert(worker, ReplacementStatus::StartAnew { clear_drain })
    }

    fn upsert(&self, worker: Arc<dyn Worker>, status_policy: ReplacementStatus) -> WorkerId {
        if let Some(id) = self.register(worker.clone()) {
            return id;
        }
        #[cfg(any(test, feature = "test-util"))]
        self.pause_upsert();

        // If a mesh import won the race for the URL, the local registration must take ownership
        // back, else a peer tombstone could delete a locally-configured worker.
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

        #[cfg(any(test, feature = "test-util"))]
        self.pause_upsert();
        self.upsert(worker, status_policy)
    }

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

    /// Replace the worker under `worker_id` with `new_worker` at the same URL; `false` when it is
    /// gone or the URL differs.
    pub fn replace(&self, worker_id: &WorkerId, new_worker: Arc<dyn Worker>) -> bool {
        self.replace_inner(worker_id, new_worker, None, None, None)
    }

    /// Replace an existing worker and claim local ownership of its URL; `false` when it is gone or
    /// its revision is not `expected_revision`.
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

    /// [`Self::replace_claiming_local`] for `PUT /workers/{worker_id}`, which also returns `false`
    /// when the worker reads `Draining` under its lock.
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
        let _drain = DrainPromotionsGuard::new(self);
        let _write = self.atomic_gate.enter_write();
        let lock = self.mutation_lock_for(worker_id);
        let _guard = lock.lock();

        if let Some(record) = import {
            if !self.import_rebuild_wanted(worker_id, record) {
                return false;
            }
        }

        let Some(old_worker) = self.workers.get(worker_id).map(|entry| entry.clone()) else {
            return false;
        };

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
            if refuse_draining && old_worker.status() == WorkerStatus::Draining {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    worker_url = old_worker.redacted_url(),
                    "Aborting replacement: a removal is draining the worker"
                );
                return false;
            }
        }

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
        let new_self_hosted = is_self_hosted(new_worker.as_ref());

        // Release the verdict while `old_worker` is still the current handle and before the swap,
        // or a flag carried onto a different model set leaks its counter.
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
            // Promotions to Ready wait until routing indexes are updated, so no live index lists a
            // failed predecessor as Ready under its old models.
            let set_status = |status| {
                self.set_worker_status(new_worker.as_ref(), Some(old_worker.as_ref()), status);
            };
            match status_policy {
                ReplacementStatus::Inherit => {}
                ReplacementStatus::StartAnew { clear_drain } => {
                    reset_probes();
                    if clear_drain || new_worker.status() != WorkerStatus::Draining {
                        set_status(WorkerStatus::Pending);
                    }
                }
                ReplacementStatus::AdmitRegistration { clear_drain } => {
                    if clear_drain && new_worker.status() == WorkerStatus::Draining {
                        set_status(WorkerStatus::Pending);
                    } else if new_worker.status() == WorkerStatus::Failed
                        && intended_status != WorkerStatus::Failed
                    {
                        reset_probes();
                        if intended_status == WorkerStatus::Ready {
                            promote_to_ready = true;
                        } else {
                            set_status(intended_status);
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
        self.record_registered_models(&new_worker, new_model_ids.iter().map(String::as_str));
        let new_models: HashSet<String> = new_model_ids.into_iter().collect();
        let (left, mut update) =
            self.leave_with_flag_lowered(worker_id, Some(&old_worker), entering, prepare);
        self.note_entering(&mut update, new_worker.as_ref(), left.is_some());

        Metrics::worker_replaced(old_worker.url(), Arc::downgrade(&old_worker));
        self.pool_sizes
            .replaced(old_worker.as_ref(), new_worker.as_ref());

        new_worker.publish_series();

        if !Arc::ptr_eq(&old_worker, &new_worker) {
            old_worker.abort_background_tasks();
        }
        if *new_worker.connection_mode() == ConnectionMode::Http
            || matches!(status_policy, ReplacementStatus::StartAnew { .. })
            || new_worker.connection_mode() != old_worker.connection_mode()
            || new_worker.metadata().spec.runtime_type != old_worker.metadata().spec.runtime_type
            || new_worker.metadata().base_url() != old_worker.metadata().base_url()
        {
            liveness::retire_engine_stall(&new_worker, "worker replaced");
        }

        let old_models: HashSet<String> = self
            .models_left_by_in(&update, &old_worker)
            .into_iter()
            .collect();

        let carries_an_import = replacement == Replacement::Carry
            && self.marked_as_import(&update, &old_models, &old_worker);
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
            self.unindex_model(&mut update, removed_model, &old_worker);
        }
        for added_model in new_models.difference(&old_models) {
            self.index_model(&mut update, added_model, new_worker.clone(), entered_origin);
            self.drop_alias_shadowed_by_model(&mut update, added_model);
        }
        for kept_model in old_models.intersection(&new_models) {
            self.index_model(&mut update, kept_model, new_worker.clone(), entered_origin);
            self.drop_alias_shadowed_by_model(&mut update, kept_model);
        }

        // Update alias claims after canonical indexes so collision checks and
        // alias reconciliation see the final worker set for each canonical model.
        let added_claims = self.filter_alias_claims(&mut update, new_alias_claims);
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
        update
            .pending_ready_promotions
            .retain(|p| p.worker_id != *worker_id);
        let defer_publish = update.staging_indexes();
        if defer_publish {
            if promote_to_ready {
                let id = update.next_promotion_id;
                update.next_promotion_id += 1;
                update.pending_ready_promotions.push(PendingReadyPromotion {
                    id,
                    worker_id: worker_id.clone(),
                    worker: Arc::clone(&new_worker),
                    expected_status: new_worker.status(),
                    status_epoch: new_worker.runtime_state().map(|s| s.status_epoch()),
                });
                promote_to_ready = false;
            }
            if Self::tracks_sampling_defaults(&new_worker) {
                update.pending_sampling_checks.push(Arc::clone(&new_worker));
            }
        }
        self.sync_pending_promotions_flag(&update);
        self.membership_changed(update, left.is_some());

        if !defer_publish {
            self.warn_on_sampling_defaults_divergence_for_worker(&new_worker);
        }

        if old_worker.worker_type() != new_worker.worker_type() {
            if *old_worker.worker_type() == WorkerType::Decode {
                Metrics::clear_pd_admission_window(old_worker.as_ref(), true);
            }
            if let Some(mut type_workers) = self.type_workers.get_mut(old_worker.worker_type()) {
                type_workers.remove(worker_id);
            }
            self.type_workers
                .entry(*new_worker.worker_type())
                .or_default()
                .insert(worker_id.clone());
        } else if *old_worker.worker_type() == WorkerType::Decode {
            Metrics::carry_pd_admission_window_published(old_worker.as_ref(), new_worker.as_ref());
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
            // The revision is raised past the record's version before the `Replaced` event, since
            // the shared runtime's revision restarts at zero with the process.
            if let Some((_, record)) = self.import_records.remove(worker_id) {
                new_worker.raise_revision_to(record.version + 1);
            }
        }
        if let Some(record) = import {
            // A claim or a removal in between dropped the record and it must not come back: `alter`
            // writes an existing entry only.
            self.import_records.alter(worker_id, |_, _| record);
        }

        if promote_to_ready {
            self.set_worker_status(new_worker.as_ref(), None, WorkerStatus::Ready);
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

    /// Set a worker's lifecycle status under its lock and announce `StatusChanged`; `Some((old,
    /// new))` only when the status changed. Writing the current status still cancels a deferred
    /// Ready promotion.
    pub fn transition_status(
        &self,
        worker_id: &WorkerId,
        new_status: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.transition_status_inner(worker_id, None, new_status)
    }

    /// [`Self::transition_status`] that changes nothing and returns `None` when the worker's
    /// revision is no longer `expected_revision`.
    pub fn transition_status_if_revision(
        &self,
        worker_id: &WorkerId,
        expected_revision: u64,
        new_status: WorkerStatus,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        self.transition_status_inner(worker_id, Some(expected_revision), new_status)
    }

    /// Run `f` on the worker under its lock and set the status `f` returns; `None` when the worker
    /// is gone or its revision is not `expected_revision`. Return `None` from `f` to leave the
    /// status alone: `Some` of the current status cancels a deferred Ready promotion. `f` must not
    /// perform membership writes or start [`Self::batch_membership_atomic`] on this registry.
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

    /// Runs `f` under the worker's mutation lock only while `worker` is still the live object
    /// registered at its URL, serializing against same-URL replacement and removal. `f` must not
    /// perform membership writes or start [`Self::batch_membership_atomic`] on this registry.
    pub fn with_current_worker<R>(
        &self,
        worker: &Arc<dyn Worker>,
        f: impl FnOnce() -> R,
    ) -> Option<R> {
        let worker_id = self.url_to_id.get(worker.url()).map(|id| id.clone())?;
        let mut drain = DrainPromotionsGuard::new(self);
        let lock = self.mutation_lock_for(&worker_id);
        let _guard = lock.lock();
        let current = self
            .workers
            .get(&worker_id)
            .is_some_and(|standing| Arc::ptr_eq(standing.value(), worker));
        if !current {
            drain.disarm();
            drop(_guard);
            drop(lock);
            return None;
        }
        Some(f())
    }

    /// A caller whose target depends on the current status reads it in `f`, under the lock, never
    /// before the call.
    pub(crate) fn transition_under_lock<T, F>(
        &self,
        worker_id: &WorkerId,
        expected_revision: Option<u64>,
        f: F,
    ) -> Option<(T, Option<(WorkerStatus, WorkerStatus)>)>
    where
        F: FnOnce(&Arc<dyn Worker>) -> (T, Option<WorkerStatus>),
    {
        let _drain = DrainPromotionsGuard::new(self);
        let lock = self.mutation_lock_for(worker_id);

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

        let worker = self.workers.get(worker_id).map(|entry| entry.clone())?;
        if expected_revision.is_some_and(|revision| worker.revision() != revision) {
            return None;
        }

        let old_status = worker.status();
        let (result, candidate_status) = f(&worker);
        let transition = match candidate_status {
            Some(new_status) if new_status != old_status => {
                self.set_worker_status(worker.as_ref(), None, new_status);
                Self::on_status_changed(&worker, new_status);
                self.announce(WorkerEvent::StatusChanged {
                    worker_id: worker_id.clone(),
                    worker: worker.clone(),
                    old_status,
                    new_status,
                });
                Some((old_status, new_status))
            }
            Some(_) => {
                if let Some(state) = worker.runtime_state() {
                    state.bump_status_epoch();
                }
                if self.has_pending_ready_promotions.load(Ordering::Acquire) != PROMOTIONS_NONE {
                    let mut update = self.global_routing_update.lock();
                    update
                        .pending_ready_promotions
                        .retain(|p| p.worker_id != *worker_id);
                    self.sync_pending_promotions_flag(&update);
                }
                None
            }
            None => None,
        };

        Some((result, transition))
    }

    fn demote_before_removal(&self, worker: &Arc<dyn Worker>) {
        if worker.status() == WorkerStatus::Ready {
            self.set_worker_status(worker.as_ref(), None, WorkerStatus::NotReady);
        }
    }

    /// Write a host's own retry config for a model group over any stored one; with `enabled` false
    /// it stores `max_retries` 1.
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

    fn marked_as_import(
        &self,
        update: &FleetUpdate,
        models: &HashSet<String>,
        worker: &Arc<dyn Worker>,
    ) -> bool {
        models.iter().any(|model_id| {
            self.has_effective_model(update, model_id)
                && self
                    .model_imports
                    .get(model_id)
                    .is_some_and(|i| i.iter().any(|w| Arc::ptr_eq(w, worker)))
        })
    }

    fn carries_retry_override(worker: &dyn Worker) -> bool {
        let overrides = &worker.metadata().spec.resilience;
        overrides.max_retries.is_some()
            || overrides.initial_backoff_ms.is_some()
            || overrides.max_backoff_ms.is_some()
            || overrides.backoff_multiplier.is_some()
            || overrides.jitter_factor.is_some()
            || overrides.disable_retry.is_some()
    }

    /// Write refreshed model cards if `worker` is still the current handle; `false` when it is not
    /// or the cards are unchanged.
    pub fn refresh_models(&self, worker: &Arc<dyn Worker>, models: Vec<ModelCard>) -> bool {
        // Compared behind the gate: an atomic batch can take back the cards that this call matches.
        let _drain = DrainPromotionsGuard::new(self);
        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.before_refresh_gate);
        let _write = self.atomic_gate.enter_write();
        if worker.models() == models {
            let publication = self.global_routing_update.lock();
            if publication.cards_changed && !publication.atomic_batch {
                self.publish_global(publication);
            }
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
        #[cfg(any(test, feature = "test-util"))]
        {
            let pause = self.transition_test_hooks.lock().after_card_write.take();
            Self::pause_hook(pause);
        }
        let mut update = self.global_routing_update.lock();
        if update.staging_indexes() {
            for model_id in self.indexed_under_in(&update, worker) {
                let _ = self.pending_model_members(&mut update, &model_id);
            }
            if !update.atomic_batch {
                self.publish_global(update);
            }
            return true;
        }
        drop(update);
        let holding = self.indexed_under(worker);
        let mut previous = Vec::with_capacity(holding.len());
        for model_id in &holding {
            if let Some(mut entry) = self.model_index.get_mut(model_id) {
                previous.push(Self::published_again(model_id, &mut entry));
            }
        }
        drop(previous);
        self.publish_global(self.global_routing_update.lock());
        true
    }

    /// Publish every model's generation again over its same workers, and the global generation.
    pub fn publish_again(&self) {
        let _drain = DrainPromotionsGuard::new(self);
        let _write = self.atomic_gate.enter_write();
        let mut update = self.global_routing_update.lock();
        if update.staging_indexes() {
            for entry in self.model_index.iter() {
                update
                    .pending_models
                    .entry(entry.key().clone())
                    .or_insert_with(|| entry.members().to_vec());
            }
            update.cards_changed = true;
            if !update.atomic_batch {
                self.publish_global(update);
            }
            return;
        }
        drop(update);
        let mut previous = Vec::with_capacity(self.model_index.len());
        for mut entry in self.model_index.iter_mut() {
            let next = entry.again_model(entry.key());
            let next = Arc::new(next.unwrap_or_else(|| entry.again()));
            previous.push(std::mem::replace(&mut *entry, next));
        }
        drop(previous);
        self.publish_global_again(self.global_routing_update.lock());
    }

    fn model_value(model_id: &str, members: Arc<[Arc<dyn Worker>]>) -> Arc<G> {
        Arc::new(G::of_model(model_id, &members).unwrap_or_else(|| G::of(members)))
    }

    fn published_again(model_id: &str, entry: &mut Arc<G>) -> Arc<G> {
        let next = entry.refreshed_model(model_id).map(Arc::new);
        let next = next.unwrap_or_else(|| Self::model_value(model_id, Arc::clone(entry.members())));
        std::mem::replace(entry, next)
    }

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

    fn indexed_under_in(&self, update: &FleetUpdate, worker: &Arc<dyn Worker>) -> Vec<String> {
        if update.pending_models.is_empty() {
            return self.indexed_under(worker);
        }
        let has = |m: &[Arc<dyn Worker>]| m.iter().any(|w| Arc::ptr_eq(w, worker));
        self.model_index
            .iter()
            .filter(|e| !update.pending_models.contains_key(e.key()) && has(e.members()))
            .map(|e| e.key().clone())
            .chain(
                update
                    .pending_models
                    .iter()
                    .filter(|(_, m)| has(m))
                    .map(|(id, _)| id.clone()),
            )
            .collect()
    }

    fn models_left_by_in(&self, update: &FleetUpdate, worker: &Arc<dyn Worker>) -> Vec<String> {
        let mut model_ids = worker_model_ids(worker);
        for held in self.indexed_under_in(update, worker) {
            if !model_ids.contains(&held) {
                model_ids.push(held);
            }
        }
        model_ids
    }

    /// Reserve (or retrieve) a stable UUID for a worker URL.
    pub fn reserve_id_for_url(&self, url: &str) -> WorkerId {
        // Under the fleet lock, so a removal mid-teardown cannot hand out the id it is unbinding.
        let _update = self.lock_global_for_reservation();
        self.url_to_id.entry(url.to_string()).or_default().clone()
    }

    /// Drop the id [`Self::reserve_id_for_url`] reserved for `url` unless a worker registered under
    /// it.
    pub fn release_reservation(&self, url: &str) {
        // Read before the lock: an id bound while this call waits is a successor's, not ours.
        if let Some(bound) = self.url_to_id.get(url).map(|id| id.clone()) {
            self.release_reservation_if_id(url, &bound);
        }
    }

    /// Drop `url`'s reservation only while it still maps to `worker_id` and no worker is live.
    pub fn release_reservation_if_id(&self, url: &str, worker_id: &WorkerId) {
        let update = self.lock_global_for_reservation();
        self.drop_unused_reservation(url, worker_id, &update);
    }

    fn drop_unused_reservation(&self, url: &str, worker_id: &WorkerId, _update: &FleetUpdate) {
        let released = self.url_to_id.remove_if(url, |_, id| {
            id == worker_id && !self.workers.contains_key(id)
        });
        if released.is_some() {
            self.worker_mutation_locks
                .remove_if(worker_id, |_, lock| Arc::strong_count(lock) == 1);
        }
    }

    #[cfg(not(test))]
    fn lock_global_for_reservation(&self) -> MutexGuard<'_, FleetUpdate> {
        self.global_routing_update.lock()
    }

    /// Remove a worker by ID and clean up every index entry.
    pub fn remove(&self, worker_id: &WorkerId) -> Option<Arc<dyn Worker>> {
        self.remove_inner(worker_id, None, None, false)
    }

    /// Remove the worker only while `condition` holds of it, read under the per-worker lock that
    /// the removal takes.
    pub fn remove_if<F>(&self, worker_id: &WorkerId, mut condition: F) -> Option<Arc<dyn Worker>>
    where
        F: Fn(&Arc<dyn Worker>) -> bool,
    {
        self.remove_inner(worker_id, None, Some(&mut condition), false)
    }

    /// With `expect_origin`, the origin is re-checked under the mutation lock: a lock-free
    /// pre-check alone races `replace_as`'s promotion to Local.
    fn remove_inner(
        &self,
        worker_id: &WorkerId,
        expect_origin: Option<WorkerOrigin>,
        condition: Option<RemovalCondition<'_>>,
        keep_reservation: bool,
    ) -> Option<Arc<dyn Worker>> {
        let _drain = DrainPromotionsGuard::new(self);
        let _write = self.atomic_gate.enter_write();
        let lock = self.mutation_lock_for(worker_id);
        let _guard = lock.lock();

        if let Some(condition) = condition {
            let held = self.get(worker_id);
            let holds = held.as_ref().map(condition);
            if holds != Some(true) {
                return None;
            }
        }

        if let Some(expected) = expect_origin {
            if self.origin_of(worker_id) != Some(expected) {
                tracing::warn!(
                    worker_id = %worker_id.as_str(),
                    "Aborting removal: worker origin changed before the lock was acquired"
                );
                return None;
            }
        }

        // Release the overload count and demote the worker before it leaves `self.workers`:
        // stale-handle writes are dropped after removal, so clearing afterwards would leak the
        // count.
        let leaving = self
            .workers
            .get(worker_id)
            .map(|entry| Arc::clone(entry.value()));
        // Capture while `worker_id` is still in `self.workers` under its mutation lock, so
        // `release_reservation` and a same-URL registration cannot evict `leaving` first.
        let indexed_models = leaving
            .as_ref()
            .and_then(|worker| self.indexed_model_ids(worker));
        let (removed, mut update) =
            self.leave_with_flag_lowered(worker_id, leaving.as_ref(), None, || {
                if let Some(worker) = &leaving {
                    self.demote_before_removal(worker);
                }
            });
        if let Some(worker) = removed {
            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.after_worker_leave);
            // Retire the URL's series while the URL still maps to this id, so a same-URL
            // registration cannot have its fresh series retired.
            Metrics::remove_worker_metrics(worker.url(), Arc::downgrade(&worker));
            if *worker.worker_type() == WorkerType::Decode {
                Metrics::clear_pd_admission_window(worker.as_ref(), false);
            }
            self.pool_sizes.left(worker.as_ref());
            if !keep_reservation {
                self.url_to_id
                    .remove_if(worker.url(), |_, id| id == worker_id);
            }
            #[cfg(feature = "workflow")]
            self.release_empty_zmq_group(&worker, &update);
            self.worker_origins.remove(worker_id);
            self.import_records.remove(worker_id);

            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.before_model_deindex);
            for model_id in self.models_left_by_in(&update, &worker) {
                self.unindex_model(&mut update, &model_id, &worker);
            }
            for (alias, canonical_id) in update.alias_claims.remove_worker(worker_id) {
                self.reconcile_alias_after_release(&mut update, &alias, &canonical_id);
            }
            update
                .pending_ready_promotions
                .retain(|p| p.worker_id != *worker_id);
            self.sync_pending_promotions_flag(&update);
            self.membership_changed(update, false);
            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.before_secondary_deindex);
            if let Some(mut type_workers) = self.type_workers.get_mut(worker.worker_type()) {
                type_workers.remove(worker_id);
            }

            if let Some(mut conn_workers) =
                self.connection_workers.get_mut(worker.connection_mode())
            {
                conn_workers.remove(worker_id);
            }

            // The ZMQ handshake driver's bound sockets would otherwise block a re-registration at
            // the same URL until it times out.
            worker.abort_background_tasks();

            self.announce_with_models(
                WorkerEvent::Removed {
                    worker_id: worker_id.clone(),
                    worker: worker.clone(),
                },
                indexed_models,
            );

            // Keep the lock mapped through secondary index cleanup and event publication so a
            // same-id mesh re-import serializes behind teardown before reaping.
            drop(_guard);
            if keep_reservation {
                lock.release_if_unreserved(worker.url());
            } else {
                drop(lock);
            }

            Some(worker)
        } else {
            None
        }
    }

    fn mutation_lock_for<'a>(&'a self, worker_id: &'a WorkerId) -> MutationLock<'a, G> {
        let defer = WorkerRuntime::defer_readiness_notifications();
        let lock = self
            .worker_mutation_locks
            .entry(worker_id.clone())
            .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
            .clone();
        MutationLock {
            lock,
            reap: MutationLockReap {
                registry: self,
                worker_id,
                reap: true,
            },
            _defer: defer,
        }
    }

    fn reap_lock_of_missing(&self, worker_id: &WorkerId) {
        if self.workers.contains_key(worker_id) {
            return;
        }
        // References are made under the map's entry lock only, so the map's
        // alone means no call holds this lock or waits on it.
        self.worker_mutation_locks
            .remove_if(worker_id, |_, current| {
                Arc::strong_count(current) == 1 && !self.workers.contains_key(worker_id)
            });
    }

    /// Only reads `url_to_id`: pre-removing the mapping would let a concurrent `register()` reclaim
    /// the URL and the teardown then delete the new mapping.
    pub fn remove_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        let worker_id = self.resolve_url_to_id(url)?;
        self.remove(&worker_id)
    }

    /// Remove a mesh-imported worker on a peer's tombstone; `None`, and nothing removed, when this
    /// node owns the worker.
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

    /// The models whose policy `worker` keeps: the models it serves, the models its registration
    /// listed and its primary model.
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

    fn tracks_sampling_defaults(worker: &Arc<dyn Worker>) -> bool {
        *worker.connection_mode() == ConnectionMode::Grpc
            && matches!(
                *worker.worker_type(),
                WorkerType::Regular | WorkerType::Decode
            )
            && Self::sampling_defaults_label(worker).is_some()
    }

    fn warn_sampling_defaults_group(
        &self,
        model_id: &str,
        worker_type: WorkerType,
        worker: &Arc<dyn Worker>,
    ) {
        let values = self.sampling_defaults_values_for_group(model_id, worker_type);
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

    fn warn_on_sampling_defaults_divergence_for_worker(&self, worker: &Arc<dyn Worker>) {
        if !Self::tracks_sampling_defaults(worker) {
            return;
        }

        let worker_type = *worker.worker_type();
        for model_id in worker_model_ids(worker) {
            self.warn_sampling_defaults_group(&model_id, worker_type, worker);
        }
    }

    fn register_inner(
        &self,
        worker: Arc<dyn Worker>,
        origin: WorkerOrigin,
        use_reservation: bool,
    ) -> Option<WorkerId> {
        let _drain = DrainPromotionsGuard::new(self);
        let _write = self.atomic_gate.enter_write();
        let worker_id = match self.url_to_id.entry(worker.url().to_string()) {
            Entry::Occupied(_) if !use_reservation => return None,
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => {
                let new_id = WorkerId::new();
                entry.insert(new_id.clone());
                new_id
            }
        };

        // Acquire the per-worker mutation lock BEFORE making the worker visible in `workers`;
        // concurrent registrations for the same URL serialize here.
        let lock = self.mutation_lock_for(&worker_id);
        let _guard = lock.lock();

        // Read before the worker is current, so no refresh of its cards
        // falls between the fleet's read of them and the index's.
        let (model_ids, alias_claims) = registration_models(&worker);
        let self_hosted = is_self_hosted(worker.as_ref());
        let mut edge = worker
            .runtime_state()
            .is_some_and(|r| r.is_overloaded())
            .then(|| self.hold_overload_edge());
        let mut update = self.global_routing_update.lock();

        // A removal between the id read and these locks gave the URL up; a worker laid under that
        // id would be unreachable, so the registration binds the URL again.
        if self
            .url_to_id
            .get(worker.url())
            .is_none_or(|bound| *bound != worker_id)
        {
            drop(update);
            drop(edge);
            drop(_guard);
            drop(lock);
            drop(_write);
            drop(_drain);
            return self.register_inner(worker, origin, use_reservation);
        }

        // Checking under `global_routing_update` also serializes against a mesh reimport that
        // reused this ID under a fresh mutation lock.
        if self.workers.contains_key(&worker_id) {
            return None;
        }
        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.before_worker_insert);

        let empty = edge.as_mut().map(|edge| {
            self.overload_edges.fetch_add(1, Ordering::Relaxed);
            self.update_overload_counts(edge, &worker, true)
        });
        // Before the worker becomes visible: with no origin it would read as mesh-imported, and a
        // load publish that sees the handle must find all of its models.
        self.worker_origins.insert(worker_id.clone(), origin);
        let registered =
            self.record_registered_models(&worker, model_ids.iter().map(String::as_str));
        // Before the worker is visible: a reader that takes it from a snapshot keeps the handles it
        // builds then, and a still-retired address hands out no-op ones.
        Metrics::worker_registered(worker.url());
        if let Some(state) = worker.runtime_state() {
            state.reactivate_routing_key_metrics();
        }
        let left = self.workers.insert(worker_id.clone(), Arc::clone(&worker));
        drop(edge);
        self.forget_emptied_overload_counts(empty);
        if let Some(old) = &left {
            if !Arc::ptr_eq(old, &worker) {
                self.forget_registered_models(old);
            }
        }
        let peer = Some((&worker, registered, !model_ids.is_empty()));
        self.peers.write().update(left.as_ref(), peer);
        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.after_worker_insert);
        self.note_entering(&mut update, worker.as_ref(), left.is_some());

        worker.publish_series();
        worker.republish_state();
        self.pool_sizes.entered(worker.as_ref());
        if let Some(base) = Self::ranked_dp_base(worker.as_ref()) {
            self.increment_ranked_dp_base(base);
        }

        Metrics::init_worker_requests(worker.url(), worker.model_id());

        for model_id in model_ids {
            self.index_model(&mut update, &model_id, worker.clone(), origin);
            // Run after the model index so alias checks below see the model IDs
            // this worker just contributed, and never while an index entry is held.
            self.drop_alias_shadowed_by_model(&mut update, &model_id);
            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.after_model_index_write);
        }
        let added_claims = self.filter_alias_claims(&mut update, alias_claims);
        update
            .alias_claims
            .add_worker(worker_id.clone(), self_hosted, added_claims.clone());
        for (alias, canonical_id) in added_claims {
            self.activate_model_alias(&mut update, &alias, &canonical_id, true);
        }
        let defer_publish = update.staging_indexes();
        if defer_publish && Self::tracks_sampling_defaults(&worker) {
            update.pending_sampling_checks.push(Arc::clone(&worker));
        }
        self.membership_changed(update, left.is_some());
        if !defer_publish {
            self.warn_on_sampling_defaults_divergence_for_worker(&worker);
        }

        self.type_workers
            .entry(*worker.worker_type())
            .or_default()
            .insert(worker_id.clone());

        self.connection_workers
            .entry(*worker.connection_mode())
            .or_default()
            .insert(worker_id.clone());

        self.announce(WorkerEvent::Registered {
            worker_id: worker_id.clone(),
            worker: worker.clone(),
        });

        drop(_guard);
        drop(lock);
        Some(worker_id)
    }

    fn add_worker_to_model_index(
        &self,
        model_id: &str,
        worker: Arc<dyn Worker>,
        origin: WorkerOrigin,
    ) {
        // The replaced snapshot (and its cached projections) must not drop under the shard write
        // guard.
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
                let next = Self::model_value(model_id, Arc::from(new_workers.into_boxed_slice()));
                self.record_group_index_add(model_id, &worker, &evicted);
                // An entry a removal emptied and has not evicted yet takes its first worker again.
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
                let first = Self::model_value(model_id, Arc::from([Arc::clone(&worker)]));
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

    fn pending_model_members<'a>(
        &self,
        update: &'a mut FleetUpdate,
        model_id: &str,
    ) -> &'a mut Vec<Arc<dyn Worker>> {
        let model_index = &self.model_index;
        update
            .pending_models
            .entry(model_id.to_owned())
            .or_insert_with(|| {
                model_index
                    .get(model_id)
                    .map_or_else(Vec::new, |e| e.members().to_vec())
            })
    }

    fn has_effective_model(&self, update: &FleetUpdate, model_id: &str) -> bool {
        update.pending_models.get(model_id).map_or_else(
            || self.model_index.contains_key(model_id),
            |m| !m.is_empty(),
        )
    }

    fn index_model(
        &self,
        update: &mut FleetUpdate,
        model_id: &str,
        worker: Arc<dyn Worker>,
        origin: WorkerOrigin,
    ) {
        if !update.staging_indexes() {
            self.add_worker_to_model_index(model_id, worker, origin);
            return;
        }
        let members = self.pending_model_members(update, model_id);
        members.retain(|member| member.url() != worker.url());
        members.push(worker.clone());
        self.settle_model_retry(model_id, members, Some((&worker, origin)));
    }

    fn unindex_model(&self, update: &mut FleetUpdate, model_id: &str, worker: &Arc<dyn Worker>) {
        if !update.staging_indexes() {
            self.remove_worker_from_model_index(model_id, worker);
            return;
        }
        if !update.pending_models.contains_key(model_id) && !self.model_index.contains_key(model_id)
        {
            return;
        }
        let members = self.pending_model_members(update, model_id);
        members.retain(|member| !Arc::ptr_eq(member, worker));
        self.settle_model_retry(model_id, members, None);
    }

    fn sync_group_index(
        &self,
        model_id: &str,
        old_members: &[Arc<dyn Worker>],
        new_members: &[Arc<dyn Worker>],
    ) {
        if new_members.is_empty() {
            self.model_group_summaries.remove(model_id);
            for old in old_members {
                self.untrack_worker_indexed_model(old, model_id);
            }
            return;
        }
        let mut groups: FxHashMap<(WorkerType, ConnectionMode), GroupSummaryEntry> =
            FxHashMap::default();
        let mut new_ptrs = FxHashSet::with_capacity_and_hasher(new_members.len(), FxBuildHasher);
        for member in new_members {
            let group = (*member.worker_type(), *member.connection_mode());
            let override_secs = member.metadata().spec.load_monitor_interval_secs;
            groups.entry(group).or_default().add(override_secs);
            new_ptrs.insert(Arc::as_ptr(member).addr());
        }
        self.model_group_summaries
            .insert(model_id.to_owned(), groups);
        let mut old_ptrs = FxHashSet::with_capacity_and_hasher(old_members.len(), FxBuildHasher);
        for old in old_members {
            let ptr = Arc::as_ptr(old).addr();
            old_ptrs.insert(ptr);
            if !new_ptrs.contains(&ptr) {
                self.untrack_worker_indexed_model(old, model_id);
            }
        }
        for member in new_members {
            if !old_ptrs.contains(&Arc::as_ptr(member).addr()) {
                self.track_worker_indexed_model(member, model_id);
            }
        }
    }

    /// Group synchronous writes on this thread, so a pass that adds or removes several workers
    /// builds the fleet once.
    pub fn batch_membership<T>(&self, count: usize, write: impl FnOnce() -> T) -> T {
        let _batch = if count > 1 {
            let mut update = self.global_routing_update.lock();
            (update.batch.is_none() && !update.atomic_batch).then(|| {
                update.batch = Some(current().id());
                MembershipBatch(self)
            })
        } else {
            None
        };
        write()
    }

    fn gate_addr(&self) -> usize {
        std::ptr::from_ref(&self.atomic_gate).addr()
    }

    /// Group synchronous writes on this thread so model indexes, aliases and the fleet publish
    /// once at batch end, including replacements. Nested calls share an outer atomic batch;
    /// calling with `count > 1` inside a same-registry write or worker-lock callback
    /// ([`Self::remove_if`], [`Self::with_current_worker`], [`Self::apply_if_revision`], or
    /// status-transition callbacks) panics before acquiring the gate or running `write`.
    pub fn batch_membership_atomic<T>(&self, count: usize, write: impl FnOnce() -> T) -> T {
        let _batch = (count > 1)
            .then(|| self.atomic_gate.enter_atomic())
            .flatten()
            .map(|gate| {
                let mut update = self.global_routing_update.lock();
                if update.changed || update.cards_changed || update.has_pending_index_work() {
                    self.publish_global(update);
                    update = self.global_routing_update.lock();
                } else if !update.pending_ready_promotions.is_empty() {
                    self.flush_promotions_and_events(update, None, Vec::new());
                    update = self.global_routing_update.lock();
                } else if !update.events.is_empty() && !update.flushing_atomic_events {
                    for (event, indexed_models) in std::mem::take(&mut update.events) {
                        self.send_event(event, indexed_models);
                    }
                    self.sync_pending_promotions_flag(&update);
                }
                update.atomic_batch = true;
                self.sync_pending_promotions_flag(&update);
                AtomicMembershipBatch {
                    registry: self,
                    _gate: gate,
                }
            });
        write()
    }

    fn sync_pending_promotions_flag(&self, update: &FleetUpdate) {
        let ready_to_drain = !update.changed
            && !update.cards_changed
            && !update.atomic_batch
            && !update.flushing_atomic_events
            && !update.has_pending_index_work();
        let state = if ready_to_drain
            && (!update.pending_ready_promotions.is_empty() || !update.events.is_empty())
        {
            PROMOTIONS_DRAINABLE
        } else if !update.pending_ready_promotions.is_empty() {
            PROMOTIONS_QUEUED
        } else {
            PROMOTIONS_NONE
        };
        self.has_pending_ready_promotions
            .store(state, Ordering::Release);
    }

    fn finish_atomic_batch(&self) {
        let mut update = self.global_routing_update.lock();
        update.atomic_batch = false;
        let cards_refreshed = update.cards_changed;
        let will_publish_fleet = update.changed || update.cards_changed;
        let previous = self.flush_pending_model_indexes(&mut update, will_publish_fleet);

        let previous_fleet = if will_publish_fleet {
            Some(self.publish_global_snapshot(&mut update))
        } else {
            self.flush_held_aliases(&mut update);
            self.sync_pending_promotions_flag(&update);
            None
        };
        let sampling_workers = std::mem::take(&mut update.pending_sampling_checks);

        if update.pending_ready_promotions.is_empty() {
            if !update.flushing_atomic_events {
                for (event, indexed_models) in std::mem::take(&mut update.events) {
                    self.send_event(event, indexed_models);
                }
                self.sync_pending_promotions_flag(&update);
            }
            drop(update);
            drop(previous_fleet);
            drop(previous);
        } else {
            self.flush_promotions_and_events(update, previous_fleet, previous);
        }
        self.notify_model_refresh(cards_refreshed);

        self.run_pending_sampling_checks(sampling_workers);
    }

    fn flush_pending_model_indexes(
        &self,
        update: &mut FleetUpdate,
        will_publish_fleet: bool,
    ) -> Vec<Arc<G>> {
        if !update.has_pending_index_work() {
            if update.pending_body_edit && will_publish_fleet {
                self.unpublished_body_edit.store(true, Ordering::SeqCst);
                update.pending_body_edit = false;
            }
            return Vec::new();
        }

        // Build all non-empty model generations before draining staged maps so an unwind leaves
        // pending index work intact for the next publication.
        let mut built_models = Vec::with_capacity(update.pending_models.len());
        let mut emptied_models = FxHashSet::default();
        for (model_id, members) in &update.pending_models {
            if members.is_empty() {
                emptied_models.insert(model_id.clone());
            } else {
                let next = Self::model_value(model_id, Arc::from(members.as_slice()));
                built_models.push((model_id.clone(), next));
            }
        }

        update.pending_models.clear();
        let pending_aliases = std::mem::take(&mut update.pending_aliases);
        let pending_body_edit = std::mem::take(&mut update.pending_body_edit);

        if pending_body_edit && will_publish_fleet {
            self.unpublished_body_edit.store(true, Ordering::SeqCst);
        }

        let built_keys: FxHashSet<&str> = built_models.iter().map(|(id, _)| id.as_str()).collect();
        let will_be_live = |id: &str| {
            !emptied_models.contains(id)
                && (built_keys.contains(id) || self.model_index.contains_key(id))
        };
        let mut deferred_keys = FxHashSet::default();
        for alias in &pending_aliases {
            let Some(current) = self
                .model_alias_index
                .get(alias.as_str())
                .map(|entry| Arc::clone(&entry.canonical_id))
            else {
                continue;
            };
            if !built_keys.contains(current.as_ref()) {
                continue;
            }
            let loses_alias = will_be_live(alias)
                || update
                    .alias_claims
                    .indexed_claimants_for(alias, None, &will_be_live)
                    .next()
                    .is_none_or(|(winner, _)| winner != current.as_ref());
            if loses_alias {
                deferred_keys.insert(current.to_string());
            }
        }

        let mut previous = Vec::with_capacity(built_models.len() + emptied_models.len());
        let mut deferred_models: FxHashMap<String, Arc<G>> = FxHashMap::default();
        let mut install_model = |model_id: String, next: Arc<G>| {
            let prev = self.model_index.insert(model_id.clone(), Arc::clone(&next));
            let old_members = prev.as_ref().map_or(&[][..], |g| g.members());
            if old_members.is_empty() {
                self.indexed_models.fetch_add(1, Ordering::Relaxed);
            }
            self.sync_group_index(&model_id, old_members, next.members());
            if let Some(old) = prev {
                previous.push(old);
            }
        };
        for (model_id, next) in built_models {
            if deferred_keys.contains(&model_id) {
                deferred_models.insert(model_id, next);
            } else {
                install_model(model_id, next);
            }
        }

        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.after_atomic_model_flush);

        let mut pinned_aliases = Vec::new();
        let mut deferred_aliases = Vec::new();
        let mut deferred_handoffs = Vec::new();
        let is_live = |id: &str| {
            !emptied_models.contains(id)
                && (deferred_models.contains_key(id) || self.model_index.contains_key(id))
        };
        for alias in pending_aliases {
            match self.reconcile_alias_atomic(
                update,
                &alias,
                will_publish_fleet,
                &is_live,
                &deferred_models,
                true,
            ) {
                AliasFlush::Done => {}
                AliasFlush::Pinned => pinned_aliases.push(alias),
                AliasFlush::DeferAfterInstall => deferred_aliases.push(alias),
            }
        }
        if !emptied_models.is_empty() && !update.held_aliases.is_empty() {
            let handoffs: Vec<String> = update
                .held_aliases
                .iter()
                .filter(|alias| emptied_models.contains(alias.as_str()))
                .cloned()
                .collect();
            for alias in handoffs {
                if let Some((winner, _)) = update
                    .alias_claims
                    .indexed_claimants_for(&alias, None, &is_live)
                    .next()
                {
                    if deferred_models.contains_key(winner) {
                        deferred_handoffs.push((alias, winner.to_owned()));
                    } else if let Entry::Vacant(slot) = self.model_alias_index.entry(alias) {
                        slot.insert(ResolvedAlias {
                            canonical_id: Arc::from(winner),
                            self_hosted: false,
                            pinned: None,
                        });
                    }
                }
            }
        }

        #[cfg(test)]
        self.pause_at_hook(|h| &mut h.before_atomic_empty_remove);

        for (model_id, next) in deferred_models {
            install_model(model_id, next);
        }
        let no_deferred: FxHashMap<String, Arc<G>> = FxHashMap::default();
        let is_live_final =
            |id: &str| !emptied_models.contains(id) && self.model_index.contains_key(id);
        for alias in deferred_aliases {
            self.reconcile_alias_atomic(
                update,
                &alias,
                will_publish_fleet,
                &is_live_final,
                &no_deferred,
                false,
            );
        }
        for (alias, winner) in deferred_handoffs {
            if let Entry::Vacant(slot) = self.model_alias_index.entry(alias) {
                slot.insert(ResolvedAlias {
                    canonical_id: Arc::from(winner),
                    self_hosted: false,
                    pinned: None,
                });
            }
        }
        for alias in pinned_aliases {
            let dropped = self
                .model_alias_index
                .get_mut(&alias)
                .and_then(|mut entry| entry.pinned.take());
            drop(dropped);
        }
        for model_id in emptied_models {
            if let Some((_, old)) = self.model_index.remove(&model_id) {
                if !old.members().is_empty() {
                    self.indexed_models.fetch_sub(1, Ordering::Relaxed);
                }
                self.sync_group_index(&model_id, old.members(), &[]);
                previous.push(old);
            }
        }

        previous
    }

    fn run_pending_sampling_checks(&self, sampling_workers: Vec<Arc<dyn Worker>>) {
        if sampling_workers.is_empty() {
            return;
        }
        let mut checked = FxHashSet::default();
        for worker in sampling_workers {
            if !self.is_current_handle(&worker) {
                continue;
            }
            let worker_type = *worker.worker_type();
            for model_id in worker_model_ids(&worker) {
                if checked.insert((model_id.clone(), worker_type)) {
                    self.warn_sampling_defaults_group(&model_id, worker_type, &worker);
                }
            }
        }
    }

    fn reconcile_alias_atomic(
        &self,
        update: &mut FleetUpdate,
        alias: &str,
        will_publish_fleet: bool,
        is_live: &impl Fn(&str) -> bool,
        deferred_models: &FxHashMap<String, Arc<G>>,
        allow_defer: bool,
    ) -> AliasFlush {
        let Entry::Occupied(mut entry) = self.model_alias_index.entry(alias.to_string()) else {
            return AliasFlush::Done;
        };
        if is_live(alias) {
            entry.remove();
            return AliasFlush::Done;
        }
        match update
            .alias_claims
            .indexed_claimants_for(alias, None, is_live)
            .next()
        {
            Some((winner, self_hosted)) => {
                let current = entry.get().canonical_id.as_ref();
                if current == winner {
                    if entry.get().self_hosted && !self_hosted {
                        entry.get_mut().self_hosted = false;
                    } else if !entry.get().self_hosted && self_hosted {
                        if will_publish_fleet {
                            update.held_aliases.push(alias.to_owned());
                        } else {
                            entry.get_mut().self_hosted = true;
                        }
                    }
                    AliasFlush::Done
                } else if allow_defer
                    && deferred_models.contains_key(winner)
                    && !deferred_models.contains_key(current)
                {
                    AliasFlush::DeferAfterInstall
                } else {
                    let hold_promotion = self_hosted && will_publish_fleet;
                    let pinned = deferred_models.get(winner).map(Arc::clone);
                    let was_pinned = pinned.is_some();
                    entry.insert(ResolvedAlias {
                        canonical_id: Arc::from(winner),
                        self_hosted: self_hosted && !hold_promotion,
                        pinned,
                    });
                    if hold_promotion {
                        update.held_aliases.push(alias.to_owned());
                    }
                    if was_pinned {
                        AliasFlush::Pinned
                    } else {
                        AliasFlush::Done
                    }
                }
            }
            None => {
                entry.remove();
                AliasFlush::Done
            }
        }
    }

    fn note_entering(&self, update: &mut FleetUpdate, worker: &dyn Worker, will_publish: bool) {
        add_models_shown(worker, &mut update.shown);
        if update.staging_indexes() {
            if RoutingPool::HttpRegular.matches(worker) {
                update.pending_body_edit = true;
            }
            return;
        }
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
        self.sync_pending_promotions_flag(&update);
        if !update.atomic_batch && (replaced || !update.batching_here()) {
            self.publish_global(update);
        }
    }

    #[cfg_attr(
        not(any(test, feature = "test-util")),
        expect(unused_mut, reason = "only a test build counts the fleet's builds")
    )]
    fn publish_global_again(&self, mut update: MutexGuard<'_, FleetUpdate>) {
        if update.changed || update.cards_changed || update.has_pending_index_work() {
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

    fn publish_global_snapshot(&self, update: &mut FleetUpdate) -> Arc<G> {
        let members = if update.changed {
            self.workers
                .iter()
                .filter(|entry| shadow_set(entry.value().as_ref()).is_none())
                .map(|entry| Arc::clone(entry.value()))
                .collect()
        } else {
            Arc::clone(self.global_routing_snapshot.load().members())
        };
        self.publish_shadow_sets();
        update.shown = models_shown_by(&members);
        let models = update.shown.len();
        // Raised before the swap and lowered after, so a reader that loads the fleet and then
        // `model_count` is never told fewer models than the fleet shows.
        self.fleet_models.fetch_max(models, Ordering::Relaxed);
        let next = match G::of_fleet(&members, || self.active_aliases(update)) {
            Some(generation) => generation,
            None => G::of(members),
        };
        // Held from before the swap through the listing, so that no readiness update lists a URL
        // by the outgoing fleet's entry after the swap.
        let published = update.changed.then(|| self.external_urls_update.lock());
        let previous = self.global_routing_snapshot.swap(Arc::new(next));
        #[cfg(test)]
        generation_tests::run_after_fleet_swap_hook();
        if let Some(published) = published {
            self.list_external_urls(published);
        }
        self.fleet_models.store(models, Ordering::Relaxed);
        self.flush_held_aliases(update);
        self.unpublished_body_edit.store(false, Ordering::SeqCst);
        update.changed = false;
        update.cards_changed = false;
        self.sync_pending_promotions_flag(update);
        #[cfg(any(test, feature = "test-util"))]
        {
            update.builds += 1;
        }
        previous
    }

    fn publish_shadow_sets(&self) {
        let mut sets = BTreeMap::<(String, Arc<str>), Vec<Arc<dyn Worker>>>::new();
        for entry in self.workers.iter() {
            let worker = entry.value();
            // No set has an empty name, so a worker with one gets nothing.
            let name = shadow_set(worker.as_ref()).filter(|name| !name.is_empty());
            let Some(name) = name else { continue };
            for model in worker_model_ids(worker) {
                let members = sets.entry((model, Arc::from(name))).or_default();
                members.push(Arc::clone(worker));
            }
        }
        let mut published = FxHashMap::<_, ShadowSets<G>>::default();
        for ((model, name), members) in sets {
            let members = Self::model_value(&model, members.into());
            published.entry(model).or_default().insert(name, members);
        }
        let published = published.into_iter();
        let published = published.map(|(model, sets)| (model, Arc::new(sets)));
        self.shadow_sets.store(Arc::new(published.collect()));
    }

    /// The sets of shadow workers that serve `model_id`, or `None` where it has none.
    pub fn shadow_sets(&self, model_id: &str) -> Option<Arc<ShadowSets<G>>> {
        self.shadow_sets.load().get(model_id).cloned()
    }

    /// Whether a shadow worker stands at `base_url`, as itself or as one of its ranks.
    pub fn has_shadow_at(&self, base_url: &str) -> bool {
        let sets = self.shadow_sets.load();
        let mut sets = sets.values().flat_map(|sets| sets.values());
        sets.any(|set| set.members().iter().any(|w| w.base_url() == base_url))
    }

    fn notify_model_refresh(&self, refreshed: bool) {
        if refreshed {
            self.refreshes.send_modify(|n| *n = n.wrapping_add(1));
        }
    }

    fn publish_global(&self, mut update: MutexGuard<'_, FleetUpdate>) {
        let cards_refreshed = update.cards_changed;
        let previous_models = self.flush_pending_model_indexes(&mut update, true);
        let previous = self.publish_global_snapshot(&mut update);
        let sampling_workers = std::mem::take(&mut update.pending_sampling_checks);
        if update.flushing_atomic_events {
            drop(update);
            drop(previous);
            drop(previous_models);
            self.notify_model_refresh(cards_refreshed);
            self.run_pending_sampling_checks(sampling_workers);
            return;
        }
        if update.pending_ready_promotions.is_empty() {
            for (event, indexed_models) in std::mem::take(&mut update.events) {
                self.send_event(event, indexed_models);
            }
            self.sync_pending_promotions_flag(&update);
            drop(update);
            drop(previous);
            drop(previous_models);
        } else {
            self.flush_promotions_and_events(update, Some(previous), previous_models);
        }
        self.notify_model_refresh(cards_refreshed);
        self.run_pending_sampling_checks(sampling_workers);
    }

    /// Drains pending Ready promotions and their queued events once the fleet is published and
    /// this thread holds no per-worker mutation lock. Invoked automatically by
    /// [`DrainPromotionsGuard`] after locks and the atomic gate drop, while readiness observer
    /// notifications remain deferred.
    fn drain_ready_promotions_if_published(&self) {
        let key = self.gate_addr();
        if self.has_pending_ready_promotions.load(Ordering::Acquire) != PROMOTIONS_DRAINABLE
            || depth_has(&MUTATION_LOCK_DEPTH, key)
            || depth_has(&IN_PROMOTION_FLUSH, key)
        {
            return;
        }
        let mut update = self.global_routing_update.lock();
        if update.changed
            || update.cards_changed
            || update.atomic_batch
            || update.flushing_atomic_events
            || update.has_pending_index_work()
        {
            return;
        }
        if update.pending_ready_promotions.is_empty() {
            if !update.events.is_empty() {
                for (event, indexed_models) in std::mem::take(&mut update.events) {
                    self.send_event(event, indexed_models);
                }
                self.sync_pending_promotions_flag(&update);
            }
            return;
        }
        self.flush_promotions_and_events(update, None, Vec::new());
    }

    fn flush_promotions_and_events(
        &self,
        mut update: MutexGuard<'_, FleetUpdate>,
        previous_fleet: Option<Arc<G>>,
        previous_models: Vec<Arc<G>>,
    ) {
        let key = self.gate_addr();
        let holding_mutation_lock = depth_has(&MUTATION_LOCK_DEPTH, key);
        let in_flush = depth_has(&IN_PROMOTION_FLUSH, key);
        if update.flushing_atomic_events
            || update.changed
            || update.cards_changed
            || update.atomic_batch
            || update.has_pending_index_work()
            || holding_mutation_lock
            || in_flush
        {
            drop(update);
            drop(previous_fleet);
            drop(previous_models);
            return;
        }
        update.flushing_atomic_events = true;
        self.sync_pending_promotions_flag(&update);
        let mut guard = FlushEventsGuard {
            registry: self,
            active: true,
        };
        let mut to_promote = update.pending_ready_promotions.clone();
        drop(update);
        drop(previous_fleet);
        drop(previous_models);

        let _reset = InPromotionFlushGuard {
            key,
            counted: depth_inc(&IN_PROMOTION_FLUSH, key),
        };

        loop {
            for promo in to_promote.drain(..) {
                let lock = self.mutation_lock_for(&promo.worker_id);
                let _guard = lock.lock();
                let still_pending = {
                    let mut update = self.global_routing_update.lock();
                    let found = update
                        .pending_ready_promotions
                        .iter()
                        .position(|p| p.id == promo.id)
                        .map(|pos| {
                            update.pending_ready_promotions.swap_remove(pos);
                        })
                        .is_some();
                    self.sync_pending_promotions_flag(&update);
                    found
                };
                if still_pending
                    && self
                        .workers
                        .get(&promo.worker_id)
                        .is_some_and(|current| Arc::ptr_eq(current.value(), &promo.worker))
                    && promo.worker.status() == promo.expected_status
                    && promo.worker.runtime_state().map(|s| s.status_epoch()) == promo.status_epoch
                {
                    self.set_worker_status(promo.worker.as_ref(), None, WorkerStatus::Ready);
                    Self::on_status_changed(&promo.worker, WorkerStatus::Ready);
                }
            }

            #[cfg(test)]
            self.pause_at_hook(|h| &mut h.before_atomic_event_flush);

            let mut update = self.global_routing_update.lock();
            let published = !update.changed
                && !update.cards_changed
                && !update.atomic_batch
                && !update.has_pending_index_work();
            if published && !update.pending_ready_promotions.is_empty() {
                to_promote.clone_from(&update.pending_ready_promotions);
                drop(update);
                continue;
            }
            if published {
                for (event, indexed_models) in std::mem::take(&mut update.events) {
                    self.send_event(event, indexed_models);
                }
            }
            update.flushing_atomic_events = false;
            self.sync_pending_promotions_flag(&update);
            guard.active = false;
            break;
        }
    }

    fn announce(&self, event: WorkerEvent) {
        self.announce_with_models(event, None);
    }

    fn announce_with_models(&self, event: WorkerEvent, indexed_models: Option<Arc<[String]>>) {
        let mut update = self.global_routing_update.lock();
        if let WorkerEvent::StatusChanged { worker_id, .. } = &event {
            update
                .pending_ready_promotions
                .retain(|p| p.worker_id != *worker_id);
            self.sync_pending_promotions_flag(&update);
        }
        let unpublished = update.changed || update.cards_changed || update.has_pending_index_work();
        if update.atomic_batch
            || update.flushing_atomic_events
            || !update.pending_ready_promotions.is_empty()
        {
            update.events.push((event, indexed_models));
            if unpublished
                && !update.atomic_batch
                && !update.flushing_atomic_events
                && !update.batching_here()
            {
                self.publish_global(update);
            }
            return;
        }
        if unpublished {
            update.events.push((event, indexed_models));
            if update.batching_here() {
                return;
            }
            self.publish_global(update);
        } else {
            for (queued, queued_models) in std::mem::take(&mut update.events) {
                self.send_event(queued, queued_models);
            }
            self.send_event(event, indexed_models);
            self.sync_pending_promotions_flag(&update);
            drop(update);
        }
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

    /// By handle and not by URL: a registration of the same URL can stand in the slice already, and
    /// it keeps its place.
    fn remove_worker_from_model_index(&self, model_id: &str, worker: &Arc<dyn Worker>) {
        let mut should_remove_entry = false;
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
            self.settle_model_retry(model_id, &new_workers, None);

            let is_empty = new_workers.is_empty();
            let next = Self::model_value(model_id, Arc::from(new_workers.into_boxed_slice()));
            if removed_count > 0 {
                self.record_group_index_remove(model_id, worker, removed_count);
            }
            let replaced = std::mem::replace(&mut *entry, next);
            if is_empty {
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

    fn filter_alias_claims(
        &self,
        update: &mut FleetUpdate,
        claims: Vec<(String, String)>,
    ) -> Vec<(String, String)> {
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
            if self.has_effective_model(update, &alias) {
                tracing::warn!(
                    alias,
                    canonical_id,
                    "Ignoring model alias that collides with a registered model ID"
                );
                if update.staging_indexes() {
                    update.pending_aliases.insert(alias);
                } else {
                    self.model_alias_index.remove(&alias);
                }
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
        if defer_if_batching && update.staging_indexes() {
            if self.has_effective_model(update, alias) {
                update.pending_aliases.insert(alias.to_owned());
            } else if update
                .alias_claims
                .self_hosted_for(alias, canonical_id)
                .is_some()
            {
                update.held_aliases.push(alias.to_owned());
                update.pending_body_edit = true;
            }
            return;
        }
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
                    pinned: None,
                });
            }
        }
    }

    fn drop_alias_shadowed_by_model(&self, update: &mut FleetUpdate, model_id: &str) {
        update.held_aliases.retain(|alias| alias != model_id);
        let dropped = update.alias_claims.drop_alias(model_id);
        let active = if update.staging_indexes() {
            update.pending_aliases.insert(model_id.to_owned());
            self.model_alias_index
                .get(model_id)
                .map(|a| a.canonical_id.to_string())
        } else {
            self.model_alias_index
                .remove(model_id)
                .map(|(_, a)| a.canonical_id.to_string())
        };
        for shadowed_canonical_id in active.map_or(dropped, |id| vec![id]) {
            tracing::warn!(
                alias = model_id,
                shadowed_canonical_id,
                "Dropping model alias that collides with a registered model ID"
            );
        }
    }

    fn reconcile_alias_after_release(
        &self,
        update: &mut FleetUpdate,
        alias: &str,
        canonical_id: &str,
    ) {
        if update.staging_indexes() {
            update.pending_aliases.insert(alias.to_owned());
            update.pending_body_edit = true;
            return;
        }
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
                let hold_promotion = self_hosted && update.batch.is_some();
                self.unpublished_body_edit.store(true, Ordering::SeqCst);
                entry.insert(ResolvedAlias {
                    canonical_id: Arc::from(next_canonical_id),
                    self_hosted: self_hosted && !hold_promotion,
                    pinned: None,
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

    fn on_status_changed(worker: &Arc<dyn Worker>, new_status: WorkerStatus) {
        if new_status != WorkerStatus::Ready {
            return;
        }
        if let Some(state) = worker.runtime_state() {
            state.note_admitted();
        }
        if worker.readmit_circuit_breaker() {
            Metrics::record_worker_cb_health_readmission(worker.url());
        }
    }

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
    /// Run `transition` on another thread, pause it before it takes the worker's lock, run
    /// `other_write`, then let it finish and return its result.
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

    pub fn pause_after_card_write(
        &self,
        reached: test_mpsc::Sender<()>,
        resume: test_mpsc::Receiver<()>,
    ) {
        self.transition_test_hooks.lock().after_card_write = Some((reached, resume));
    }
}

impl<G: Generation> Default for WorkerRegistry<G> {
    fn default() -> Self {
        Self::new()
    }
}

const READINESS_IN_FLIGHT_BITS: u32 = 20;
const READINESS_EPOCH_STEP: u64 = 1u64 << READINESS_IN_FLIGHT_BITS;
const ANY_WT: usize = 4;
const ANY_CM: usize = 3;
const RT_SLOTS: usize = 2;
const NAMED_PROVIDERS: [ProviderType; 4] = [
    ProviderType::OpenAI,
    ProviderType::XAI,
    ProviderType::Anthropic,
    ProviderType::Gemini,
];
const CUSTOM_PROV: usize = NAMED_PROVIDERS.len() + 1;
const UNREGISTERED_PROV: usize = CUSTOM_PROV + 1;
const ANY_PROV: usize = UNREGISTERED_PROV + 1;
const ALL_PROVIDERS_MASK: u8 = (1 << UNREGISTERED_PROV) - 1;
const READINESS_SLOTS: usize = (ANY_WT + 1) * (ANY_CM + 1) * RT_SLOTS * (ANY_PROV + 1);

const fn readiness_slot(wt: usize, cm: usize, rt: usize, prov: usize) -> usize {
    (((wt * (ANY_CM + 1) + cm) * RT_SLOTS + rt) * (ANY_PROV + 1)) + prov
}

/// Eligibility scope for [`WorkerRegistry::external_readiness_generation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExternalReadinessScope(usize, u8);

impl ExternalReadinessScope {
    /// Scope matching external workers that pass the request's non-model eligibility filters.
    pub fn new(
        worker_type: Option<WorkerType>,
        connection_mode: Option<ConnectionMode>,
        require_realtime_capable: bool,
        takes_provider: impl Fn(Option<&ProviderType>) -> bool,
        include_custom_providers: bool,
    ) -> Self {
        let mut providers = (u8::from(takes_provider(None)) << prov_slot(None))
            | (u8::from(include_custom_providers) << CUSTOM_PROV);
        for prov in &NAMED_PROVIDERS {
            providers |= u8::from(takes_provider(Some(prov))) << prov_slot(Some(prov));
        }
        let wt = worker_type.map_or(ANY_WT, wt_slot);
        let cm = connection_mode.map_or(ANY_CM, cm_slot);
        Self(
            readiness_slot(wt, cm, usize::from(require_realtime_capable), 0),
            providers,
        )
    }

    /// The same scope with "no provider" read as [`Worker::registered_provider`] has it.
    pub fn by_registered_provider(self) -> Self {
        Self(self.0, (self.1 & !1) | ((self.1 & 1) << UNREGISTERED_PROV))
    }
}

const fn wt_slot(wt: WorkerType) -> usize {
    match wt {
        WorkerType::Regular => 0,
        WorkerType::Prefill => 1,
        WorkerType::Decode => 2,
        WorkerType::Encode => 3,
    }
}

const fn cm_slot(cm: ConnectionMode) -> usize {
    match cm {
        ConnectionMode::Http => 0,
        ConnectionMode::Grpc => 1,
        ConnectionMode::Zmq => 2,
    }
}

const fn prov_slot(provider: Option<&ProviderType>) -> usize {
    match provider {
        None => 0,
        Some(ProviderType::OpenAI) => 1,
        Some(ProviderType::XAI) => 2,
        Some(ProviderType::Anthropic) => 3,
        Some(ProviderType::Gemini) => 4,
        Some(ProviderType::Custom(_)) => CUSTOM_PROV,
    }
}

struct ReadinessTransitionGuard<'a>(&'a [AtomicU64; READINESS_SLOTS], [u16; 48], usize);

impl Drop for ReadinessTransitionGuard<'_> {
    fn drop(&mut self) {
        for &idx in &self.1[..self.2] {
            self.0[idx as usize].fetch_sub(1, Ordering::Release);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Replacement {
    Registration,
    Carry,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplacementStatus {
    Inherit,
    AdmitRegistration { clear_drain: bool },
    StartAnew { clear_drain: bool },
    Carry { ready_if_unprobed: bool },
}

struct Expected {
    revision: u64,
    refuse_draining: bool,
}

#[derive(Clone, Copy, Debug)]
struct ImportRecord {
    version: u64,
    from_spec: bool,
}

enum PublishedSpec {
    HostLocal,
    Absent,
    Undecodable(serde_json::Error),
    Spec(Box<crate::worker::WorkerSpec>),
}

/// A worker as another node published it: what the registry reads of a remote record.
#[derive(Debug, Clone)]
pub struct RemoteWorkerState {
    pub worker_id: String,
    pub model_id: String,
    pub url: String,
    pub health: bool,
    pub version: u64,
    pub spec: Vec<u8>,
}

impl<G: Generation> WorkerRegistry<G> {
    /// Import or update a worker another node published; ZMQ workers and workers this node owns are
    /// left alone.
    pub fn on_remote_worker_state(&self, state: &RemoteWorkerState) {
        // ZMQ is a same-host transport: its `ipc://` endpoint names a socket on the publisher's
        // machine; this guard also covers peers running older builds.
        if ConnectionMode::from_url(&state.url) == Some(ConnectionMode::Zmq) {
            tracing::debug!(
                url = %Endpoint::redacted_str(&state.url),
                "Ignoring mesh state for host-local ZMQ worker"
            );
            return;
        }

        // `Failed` and `Draining` are owned by the local state machine, never by mesh hints, or a
        // dead owner's stale `health=true` replay would flap an import back into rotation.
        if let Some(existing_id) = self.get_id_by_url(&state.url) {
            // A peer's echo of a locally-owned worker must never mutate local status: the local
            // health state machine is the single writer.
            if self.origin_of(&existing_id) == Some(WorkerOrigin::Local) {
                tracing::debug!(
                    url = %Endpoint::redacted_str(&state.url),
                    "Ignoring mesh state for locally-owned worker"
                );
                return;
            }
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
            // The status is read and the write decided under the worker's mutation lock, and the
            // origin read again there, so a concurrent probe or local claim is not written over.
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

        // Decode the spec before touching any index: a rejected state's id reservation would
        // otherwise be inherited by a legitimate worker later arriving at this URL.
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

        // Adopt the publisher's worker id so a later tombstone for `worker:{id}`, which carries
        // only the key, resolves to this worker.
        if !state.worker_id.is_empty() {
            self.url_to_id
                .entry(state.url.clone())
                .or_insert_with(|| WorkerId::from_string(state.worker_id.clone()));
        }

        let spec_applied = spec.is_some();
        let worker: Arc<dyn Worker> = Arc::new(self.import_from(state, spec));

        // A `Mesh` origin keeps the outbound sync from re-publishing the imported state, which
        // would version-bump the CRDT in a loop.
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

    fn record_import_version(&self, import_id: &WorkerId, version: u64) {
        self.import_records
            .alter(import_id, |_, built_from| ImportRecord {
                version: built_from.version.max(version),
                ..built_from
            });
    }

    fn importable_spec(state: &RemoteWorkerState) -> PublishedSpec {
        if state.spec.is_empty() {
            return PublishedSpec::Absent;
        }
        match serde_json::from_slice::<crate::worker::WorkerSpec>(&state.spec) {
            Ok(spec) => {
                if spec.connection_mode == ConnectionMode::Zmq {
                    tracing::debug!(
                        url = %Endpoint::redacted_str(&state.url),
                        "Ignoring mesh state for host-local ZMQ worker"
                    );
                    return PublishedSpec::HostLocal;
                }
                // InferencePool workers rely on process-local TLS guards and policy material that
                // never travel in `WorkerSpec`, so they stay host-local.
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

    /// The builder defaults `disable_health_check` workers to `Ready`, so an explicitly-unhealthy
    /// import needs a forced demotion.
    fn import_from(
        &self,
        state: &RemoteWorkerState,
        spec: Option<crate::worker::WorkerSpec>,
    ) -> super::identity::basic::BasicWorker {
        use crate::model_card::ModelCard;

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

/// The unique ids of the worker's model cards, or its primary model alone when it has none.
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

fn models_shown_by(members: &[Arc<dyn Worker>]) -> FxHashSet<String> {
    let mut models = FxHashSet::<String>::default();
    for worker in members {
        add_models_shown(worker.as_ref(), &mut models);
    }
    models
}

fn add_models_shown(worker: &dyn Worker, models: &mut FxHashSet<String>) {
    snapshot::any_model_shown(worker, &mut |model_id| {
        if !models.contains(model_id) {
            models.insert(model_id.to_owned());
        }
        false
    });
}

#[derive(Debug, Clone)]
pub struct WorkerRegistryStats {
    pub total_workers: usize,
    pub total_models: usize,
    pub healthy_workers: usize,
    pub unhealthy_workers: usize,
    pub total_load: usize,
    pub regular_workers: usize,
    pub encode_workers: usize,
    pub prefill_workers: usize,
    pub decode_workers: usize,
    pub http_workers: usize,
    pub grpc_workers: usize,
    pub zmq_workers: usize,
    pub circuit_breaker_open: usize,
    pub circuit_breaker_half_open: usize,
}

/// A worker leaves `workers` only in [`WorkerRegistry::leave_with_flag_lowered`],
/// under the hold of the overload edge lock that lowered its flag.
mod overload_edge {
    use std::sync::{atomic::Ordering, Arc};

    use rustc_hash::{FxHashMap, FxHashSet};

    use super::{
        shadow_set, worker_model_ids, FleetUpdate, Generation, Metrics, Worker, WorkerId,
        WorkerRegistry,
    };

    pub(super) type CountedModels = FxHashMap<String, FxHashSet<String>>;

    pub(super) struct EdgeHeld<'a> {
        counted: parking_lot::MutexGuard<'a, CountedModels>,
    }

    impl<G: Generation> WorkerRegistry<G> {
        pub(super) fn hold_overload_edge(&self) -> EdgeHeld<'_> {
            EdgeHeld {
                counted: self.overload_transitions.lock(),
            }
        }

        /// Publish under the same lock so two gauge writes cannot land out of order.
        pub(super) fn update_overload_counts(
            &self,
            edge: &mut EdgeHeld<'_>,
            worker: &Arc<dyn Worker>,
            overloaded: bool,
        ) -> Vec<String> {
            let before = edge.counted.remove(worker.url()).unwrap_or_default();
            let after = if overloaded && shadow_set(worker.as_ref()).is_none() {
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
            let leaving_veto = leaving.and_then(veto);
            let entering_veto = entering.as_ref().and_then(veto);
            let same = leaving_veto
                .as_ref()
                .zip(entering_veto.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(a, b));
            let (leaving_veto, entering_veto) =
                (leaving_veto.is_some(), entering_veto.is_some() && !same);
            let mut empty = match (&entering, leaving_veto, entering_veto) {
                (Some(w), true, true) => Some(self.update_overload_counts(&mut edge, w, true)),
                (_, _, true) => None,
                _ => leaving.and_then(|w| self.apply_overload_edge(&mut edge, w, false)),
            };
            prepare();
            // After `prepare` swaps in the predecessor's clear runtime; `Worker::set_overloaded`
            // publishes the flag on it so its `available` code is not trusted.
            if let Some(w) = entering.as_ref().filter(|_| !leaving_veto && entering_veto) {
                w.set_overloaded(true);
                self.overload_edges.fetch_add(1, Ordering::Relaxed);
                empty = Some(self.update_overload_counts(&mut edge, w, true));
            } else if empty.is_none() {
                empty = match entering.as_ref().filter(|w| veto(w).is_some()) {
                    Some(w) => Some(self.update_overload_counts(&mut edge, w, true)),
                    None => leaving
                        .filter(|w| edge.counted.contains_key(w.url()))
                        .map(|w| self.update_overload_counts(&mut edge, w, false)),
                };
            }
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
            let current = self.workers.get(worker_id).map(|e| Arc::clone(e.value()));
            let old_base = current.as_deref().and_then(Self::ranked_dp_base);
            let new_base = entering.as_deref().and_then(Self::ranked_dp_base);
            // Retire the old base before the entry changes and count the new one after it, so the
            // index never names a base no live rank carries; while it lags, a 404 only masks more.
            if old_base != new_base {
                if let Some(base) = old_base {
                    self.decrement_ranked_dp_base(base);
                }
            }
            let left = match &entering {
                Some(worker) => self.workers.insert(worker_id.clone(), Arc::clone(worker)),
                None => self.workers.remove(worker_id).map(|(_, worker)| worker),
            };
            if old_base != new_base {
                if let Some(base) = new_base {
                    self.increment_ranked_dp_base(base);
                }
            }
            if let Some(old) = &left {
                if !entering.as_ref().is_some_and(|w| Arc::ptr_eq(old, w)) {
                    self.forget_registered_models(old);
                }
            }
            let next = entering.as_ref().and_then(|w| {
                self.registered_models(w)
                    .map(|m| (w, m, shadow_set(w.as_ref()).is_none()))
            });
            self.peers.write().update(left.as_ref(), next);
            (left, update)
        }
    }
}

mod peers {
    use Ordering::Relaxed;

    use super::*;

    const FAST: usize = 2;
    const REPAIR: usize = 16;
    const FALLBACK: usize = 14;
    const MISS_CAP: usize = 32;
    type W = Arc<dyn Worker>;
    type Models = Arc<[Arc<str>]>;
    type Key = (WorkerType, Option<u64>, u8);
    type Bucket = (Vec<W>, FxHashMap<usize, usize>, Arc<AtomicUsize>);
    type ByModel = FxHashMap<Arc<str>, FxHashMap<Key, Bucket>>;
    type ByWorker = FxHashMap<usize, (Key, Models)>;
    type Cursor = (usize, Option<Arc<AtomicUsize>>, u8, usize, usize);
    type Out = (Vec<Cursor>, Vec<W>, Vec<(usize, Option<usize>, usize)>);

    fn ptr(w: &W) -> usize {
        Arc::as_ptr(w).cast::<()>().addr()
    }

    fn edit(b: &mut Bucket, worker: Option<&W>, p: usize) -> bool {
        if let Some(w) = worker {
            b.1.entry(p).or_insert_with(|| {
                b.0.push(Arc::clone(w));
                b.0.len() - 1
            });
        } else if let Some(at) = b.1.remove(&p) {
            b.0.swap_remove(at);
            if let Some(m) = b.0.get(at) {
                b.1.insert(ptr(m), at);
            }
        }
        b.0.is_empty()
    }

    /// Live non-shadow peer buckets keyed by model (`""` = fleet) and `(role, scope, wire)`.
    #[derive(Debug, Default)]
    pub(super) struct PeerSnapshot(pub(super) u64, ByModel, ByWorker);

    impl PeerSnapshot {
        pub(super) fn update(&mut self, old: Option<&W>, new: Option<(&W, Models, bool)>) {
            old.into_iter().for_each(|o| self.remove(ptr(o)));
            let Some((w, models, live)) = new else { return };
            let (p, (scope, wires)) = (ptr(w), w.peer_scope());
            self.remove(p);
            if !live {
                return;
            }
            let key = (*w.worker_type(), scope, wires & 7);
            for m in [Arc::from("")].into_iter().chain(models.iter().cloned()) {
                let b = self.1.entry(m).or_default().entry(key).or_default();
                edit(b, Some(w), p);
            }
            self.2.insert(p, (key, models));
            self.0 = self.0.wrapping_add(1);
        }

        fn remove(&mut self, p: usize) {
            let Some((key, models)) = self.2.remove(&p) else {
                return;
            };
            for m in [""].into_iter().chain(models.iter().map(AsRef::as_ref)) {
                if let Some(by_k) = self.1.get_mut(m) {
                    if by_k.get_mut(&key).is_some_and(|b| edit(b, None, p)) {
                        by_k.remove(&key);
                    }
                    if by_k.is_empty() {
                        self.1.remove(m);
                    }
                }
            }
            self.0 = self.0.wrapping_add(1);
        }

        fn probe(
            &self,
            (k, m, lc): (usize, &str, Option<&[AtomicUsize; 16]>),
            (role, gw, need, skip): (WorkerType, u64, u8, &[usize]),
            mut rep: Option<(&FxHashSet<usize>, &mut usize)>,
            accept: &mut impl FnMut(&W) -> bool,
            (cs, ws, ms): &mut Out,
        ) -> bool {
            let Some(by_k) = self.1.get(m) else {
                return false;
            };
            let (need, mut bs) = (need & 7, Vec::new());
            for (fi, s) in [None, Some(gw)].into_iter().enumerate() {
                for w in (need..8).filter(|&w| w & need == need) {
                    let b = by_k
                        .get(&(role, s, w))
                        .filter(|b| rep.is_none() || b.0.len() > FAST);
                    if let Some(b) = b {
                        bs.push(((fi * 8 + usize::from(w)) as u8, b));
                    }
                }
            }
            let n_w = bs.iter().filter(|(_, b)| b.0.len() > FAST).count();
            let per = (REPAIR / n_w.max(1)).max(1);
            for (bit, b) in bs {
                let (len, wide) = (b.0.len(), b.0.len() > FAST);
                let base = usize::from(wide)
                    * (lc.map_or(&*b.2, |x| &x[usize::from(bit)]).load(Relaxed) % len);
                let (start, n) = match rep {
                    Some(_) => ((base + FAST) % len, per.min(len - FAST)),
                    None => (base, FAST.min(len)),
                };
                let ci = wide.then(|| {
                    cs.push((k, lc.is_none().then(|| Arc::clone(&b.2)), bit, base, 0));
                    cs.len() - 1
                });
                let mut stepped = 0;
                for i in 0..n {
                    if rep.as_ref().is_some_and(|(_, c)| **c == 0) {
                        break;
                    }
                    stepped += 1;
                    let (at, w) = ((start + i) % len, &b.0[(start + i) % len]);
                    let p = ptr(w);
                    if skip.contains(&p) {
                        continue;
                    }
                    if !rep.as_ref().is_some_and(|(r, _)| r.contains(&p)) && accept(w) {
                        ws.push(Arc::clone(w));
                        ms.push((k, ci, at));
                    } else if let Some((_, cap)) = &mut rep {
                        **cap = cap.saturating_sub(1);
                    }
                }
                if let Some(i) = ci {
                    cs[i].4 = (start + stepped) % len;
                }
            }
            n_w > 0
        }
    }

    impl<G: Generation> WorkerRegistry<G> {
        /// Bounded two-pass lookup of standing unvetoed peers covering `list` and each live
        /// registered model of a multi-model worker, dropping the peer lock before `resolve` and `vetoed`.
        pub fn standing_peers<T: Copy + Eq>(
            &self,
            (cur, list, model, gw, need): (&W, &[W], &str, u64, u8),
            (skip, (list_b, list_fb)): (&[usize], &([AtomicUsize; 16], AtomicUsize)),
            mut accept: impl FnMut(&W, bool) -> bool,
            resolve: impl Fn(&[W]) -> Vec<Option<T>>,
            vetoed: impl Fn(T) -> bool,
        ) -> Option<Vec<T>> {
            if list.len() <= 1 {
                return None;
            }
            let canon = (model != UNKNOWN_MODEL_ID).then(|| {
                self.resolve_model_alias(model)
                    .or_else(|| cur.canonical_model_id(model).map(Arc::from))
            });
            let list_m = canon.as_ref().map_or("", |c| c.as_deref().unwrap_or(model));
            let reg = self.registered_models(cur);
            let ms = reg.as_deref().filter(|m| m.len() > 1).unwrap_or(&[]);
            let mut slots = vec![(None, false); 1 + ms.len()];
            let (spec, mut rej, mut gen0) = (
                (*cur.worker_type(), gw, need, skip),
                FxHashSet::default(),
                0,
            );
            for repair in [false, true] {
                let (mut out, mut upto, mut k0) = (Out::default(), slots.len(), 0);
                {
                    let peers = self.peers.read();
                    if repair && peers.0 != gen0 {
                        return None;
                    }
                    gen0 = peers.0;
                    let mut caps = [REPAIR, MISS_CAP];
                    for (k, slot) in slots.iter_mut().enumerate().filter(|(_, s)| s.0.is_none()) {
                        let before = out.1.len();
                        let m = if k == 0 { list_m } else { ms[k - 1].as_ref() };
                        let rep = repair.then_some((&rej, &mut caps[usize::from(k > 0)]));
                        let tgt = (k, m, (k == 0).then_some(list_b));
                        slot.1 = peers.probe(tgt, spec, rep, &mut |w| accept(w, k == 0), &mut out);
                        if k == 0 {
                            k0 = out.1.len();
                        } else if out.1.len() == before && (repair || !slot.1) {
                            upto = k + 1;
                            break;
                        }
                    }
                }
                let (cs, mut ws, mut meta) = out;
                if repair && slots[0].0.is_none() {
                    let len = list.len();
                    let s = (len > FALLBACK).then(|| list_fb.fetch_add(FALLBACK, Relaxed) % len);
                    for o in (0..FALLBACK.min(len)).map(|i| &list[(s.unwrap_or(0) + i) % len]) {
                        let p = ptr(o);
                        let new = !skip.contains(&p) && !rej.contains(&p);
                        if new && ws[..k0].iter().all(|w| ptr(w) != p) && accept(o, false) {
                            ws.push(Arc::clone(o));
                            meta.push((0, None, 0));
                        }
                    }
                }
                let (ids, mut won) = (resolve(&ws), vec![None; upto]);
                for ((w, &(k, ci, at)), id) in ws.iter().zip(&meta).zip(ids) {
                    if slots[k].0.is_some() {
                        continue;
                    }
                    match id.filter(|&id| (k == 0 || self.is_current_handle(w)) && !vetoed(id)) {
                        Some(id) => (slots[k].0, won[k]) = (Some(id), ci.map(|i| (i, at))),
                        None => _ = rej.insert(ptr(w)),
                    }
                }
                for (ci, (k, arc, bit, base, end)) in cs.into_iter().enumerate() {
                    let next = won[k].filter(|&(w, _)| w == ci).map_or(end, |(_, at)| at);
                    if (slots[k].0.is_some() || repair) && next != base {
                        let cur = arc.as_deref().unwrap_or_else(|| &list_b[usize::from(bit)]);
                        cur.store(next, Relaxed);
                    }
                }
                if let Some(beside) = slots.iter().map(|s| s.0).collect::<Option<Vec<_>>>() {
                    return Some(beside);
                }
                if !repair && slots[1..upto].iter().any(|&(a, w)| a.is_none() && !w) {
                    return None;
                }
            }
            None
        }
    }
}

#[cfg(test)]
mod generation_tests;
#[cfg(test)]
mod overload_flag_tests;
#[cfg(test)]
mod tests;
