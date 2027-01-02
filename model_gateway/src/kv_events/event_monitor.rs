use std::{fmt, sync::Arc};

use dashmap::{mapref::entry::Entry, DashMap};
use smg_grand_central::engine::{CacheIndex, CacheIndexes};
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint},
    load::monitor::WorkerMonitor,
    metrics::writers::{KvIndexChainStats, Metrics},
    periodic_task::PeriodicTask,
    registry::{Generation, WorkerRegistry},
};
use tracing::warn;

use super::index_backend::KvIndex;
use crate::{engine_host::normalize_model_key, policies::PolicyRegistry};

mod admission;
#[cfg(test)]
#[path = "../../tests/unit/kv_events/event_monitor/gateway_tests.rs"]
mod gateway_tests;
mod index_sink;
mod recovery;

use index_sink::{IndexSink, OpenRow, PendingEngine};
// Kept at this path for the submodules' `event_monitor::port` imports.
use smg_worker::kv_events::port;
pub use smg_worker::kv_events::SubscriptionKind;
use smg_worker::kv_events::{
    port::KvEventSink, KvEventCollector, KvEventFeed, KvEventHost, KvEventOpen, MemberEnroll,
};

const STATS_INTERVAL_SECS: u64 = 30;

/// Hybrid engines publish partial entries at a fraction of the block, so the size of record is the
/// largest block the events carried; a seed is replaced by the first stored block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvBlockSize {
    pub(crate) tokens: usize,
    pub(crate) from_events: bool,
}

/// Manages KV cache event subscriptions: one tokio task per gRPC engine feeds the
/// backend's KV cache event stream into a [`KvIndex`] shared by the workers of a `model_id`.
pub struct KvEventMonitor {
    /// `Arc` so the stats task shares the map without the monitor: `PeriodicTask` joins its thread
    /// on drop, so a task owning the last monitor reference would join itself.
    pub(crate) indexers: Arc<DashMap<String, Arc<KvIndex>>>,
    block_sizes: Arc<DashMap<String, KvBlockSize>>,
    collector: crate::sync_barrier::SyncBox<KvEventCollector<IndexHost>>,
    sink: Arc<IndexSink>,
    stats_task: parking_lot::Mutex<Option<PeriodicTask>>,
}

struct IndexHost {
    indexers: Arc<DashMap<String, Arc<KvIndex>>>,
    block_sizes: Arc<DashMap<String, KvBlockSize>>,
    sink: Arc<IndexSink>,
    shared_engines: bool,
}

/// What `enroll` hands a task: the model's index as the enroll found or made it, the one
/// the task feeds. Dropped unopened, it takes back the engine's pending entry.
struct Enrolled {
    index: Arc<KvIndex>,
    pending: Option<PendingEngine>,
}

impl KvEventHost for IndexHost {
    type Sink = OpenRow;
    type Ticket = Enrolled;

    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) -> Enrolled {
        let (indexer, created) = match self.indexers.entry(model.to_string()) {
            Entry::Occupied(entry) => (Arc::clone(entry.get()), false),
            Entry::Vacant(entry) => {
                let index = Arc::new(KvIndex::chain());
                entry.insert(Arc::clone(&index));
                (index, true)
            }
        };
        if created {
            KvEventMonitor::publish_index(model, &indexer);
        }
        if let Some(bs) = worker.metadata().spec.kv_block_size {
            if bs > 0 {
                self.sink
                    .set_block_size(model, u32::try_from(bs).unwrap_or(u32::MAX));
            } else {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker.url()),
                    "Worker reports kv_block_size=0, ignoring"
                );
            }
        }
        Enrolled {
            index: indexer,
            pending: (self.shared_engines && worker.dp_rank().is_some())
                .then(|| self.sink.prepare_engine(worker.base_url())),
        }
    }

    fn open(
        &self,
        ticket: Enrolled,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<OpenRow>> {
        let (url, rank) = (worker.url(), worker.dp_rank());
        let Enrolled { index, pending } = ticket;
        match self
            .sink
            .open_with_worker(index, model, url, rank, Arc::clone(worker), pending)
        {
            Ok(row) => Some(row.into_feed()),
            Err(e) => {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker.url()),
                    model_id = model,
                    error = %e,
                    "No row in the model's KV index for this worker: its KV events are not read, \
                     and cache-aware routing sees nothing of its cache, until a row frees"
                );
                Metrics::record_kv_event_subscription_failure(worker.url(), "intern_failed");
                None
            }
        }
    }

    fn open_stream(
        &self,
        ticket: Enrolled,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> KvEventOpen<OpenRow> {
        self.open(ticket, worker, model)
            .map_or(KvEventOpen::LoadsOnly, KvEventOpen::Feed)
    }

    fn enroll_member(&self, engine: &str, worker: &Arc<dyn Worker>, model: &str) -> bool {
        let _ = self.enroll_member_checked(engine, worker, model);
        false
    }

    fn enroll_member_checked(
        &self,
        engine: &str,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> MemberEnroll {
        if let Some(bs) = worker.metadata().spec.kv_block_size.filter(|&bs| bs > 0) {
            self.sink
                .set_block_size(model, u32::try_from(bs).unwrap_or(u32::MAX));
        }
        self.sink.enroll_member_with_worker(
            engine,
            worker.url(),
            worker.dp_rank(),
            Arc::clone(worker),
        )
    }

    fn take_refused_members(&self, engine: &str) -> Vec<String> {
        self.sink.take_refused_members(engine)
    }

    fn remove_member(&self, engine: &str, worker_url: &str) {
        let _ = self.remove_member_count(engine, worker_url);
    }

    fn remove_member_count(&self, engine: &str, worker_url: &str) -> usize {
        self.sink.remove_member_count(engine, worker_url)
    }

    fn model_left(&self, model: &str) {
        self.indexers.remove(model);
        self.block_sizes.remove(model);
        KvEventMonitor::publish_dropped_index(model);
    }
}

impl KvEventMonitor {
    /// A monitor whose models get chain indexes.
    pub fn new() -> Self {
        let indexers = Arc::new(DashMap::new());
        let block_sizes = Arc::new(DashMap::new());
        let sink = Arc::new(IndexSink::new(Arc::clone(&block_sizes)));
        let host = Arc::new(IndexHost {
            indexers: Arc::clone(&indexers),
            sink: Arc::clone(&sink),
            block_sizes: Arc::clone(&block_sizes),
            shared_engines: true,
        });
        Self {
            indexers,
            block_sizes,
            collector: crate::sync_barrier::SyncBox::new(KvEventCollector::new(host)),
            sink,
            stats_task: parking_lot::Mutex::new(None),
        }
    }

    /// Route the load records on every worker's event stream to the worker monitor (once; a later
    /// call is ignored).
    pub fn set_load_sink<G: Generation>(&self, monitor: &Arc<WorkerMonitor<G>>) {
        self.collector.set_load_sink(monitor);
    }

    /// Makes each worker's add check the registry first, so a worker it no longer holds under its
    /// URL gets no stream; a later call is ignored.
    pub fn set_worker_registry<G: Generation>(&self, registry: &Arc<WorkerRegistry<G>>) {
        self.collector.set_worker_registry(registry);
    }

    /// The chain index's `stats` walks its run headers, so this runs on a 30 s cadence and never on
    /// a request.
    fn publish_stats(indexers: &DashMap<String, Arc<KvIndex>>) {
        for entry in indexers {
            Self::publish_index(entry.key(), entry.value());
        }
    }

    fn chain_counters(stats: &kv_index::ChainIndexStats) -> KvIndexChainStats {
        KvIndexChainStats {
            runs_live: stats.runs_live,
            blocks_live: stats.blocks_live,
            arena_bytes: stats.arena_bytes,
            arena_free_bytes: stats.arena_free_bytes,
            arena_chunk_bytes: stats.arena_chunk_bytes,
            slab_bytes: stats.slab_bytes,
            moved_hashes: stats.moved_hashes,
            engine_conflicts: stats.engine_conflicts,
            cap_refusals: stats.cap_refusals,
        }
    }

    fn publish_index(model_id: &str, index: &KvIndex) {
        Metrics::set_kv_index_size(model_id, index.current_size(), index.entry_count());
        if let Some(stats) = index.chain_stats() {
            Metrics::set_kv_index_chain_stats(model_id, &Self::chain_counters(&stats));
        }
    }

    /// A series keeps its last value and the periodic publication sees only existing indexes, so a
    /// dropped model's gauges are zeroed here.
    fn publish_dropped_index(model_id: &str) {
        Metrics::set_kv_index_size(model_id, 0, 0);
        Metrics::set_kv_index_chain_stats(model_id, &KvIndexChainStats::default());
        // 0, a size no block has, says no block size is known.
        Metrics::set_kv_block_size(model_id, 0);
    }

    /// Starts a periodic task that publishes every model's index size and shape as gauges.
    pub fn start_stats_task(&self) {
        let indexers = Arc::clone(&self.indexers);
        let task = PeriodicTask::spawn(STATS_INTERVAL_SECS, "KvIndexStats", move || {
            Self::publish_stats(&indexers);
        });
        *self.stats_task.lock() = Some(task);
    }

    /// Start a worker's stream: its KV events into the model's `KvIndex` (`Events`), or its load
    /// records alone (`Loads`).
    pub async fn on_worker_added(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        self.collector.on_worker_added(worker, kind).await;
    }

    /// Start or restart a worker's stream from a retryable step; caller retires stalls on terminal failure.
    pub async fn on_worker_added_retrying(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        self.collector.on_worker_added_retrying(worker, kind).await;
    }

    /// From here on a worker that is numbered joins the peer groups that `policies` answers for it.
    pub(crate) fn follow_peers(&self, policies: &Arc<PolicyRegistry>) {
        let policies = Arc::downgrade(policies);
        let groups_of = move |worker: &dyn Worker| {
            let policies = policies.upgrade();
            policies.map_or_else(Vec::new, |policies| policies.peer_groups(worker))
        };
        let _ = self.sink.peer_groups.set(Box::new(groups_of));
    }

    /// Puts `worker` into its peer groups again, for an edit of the spec or a change of the worker.
    /// One that `workers` replaced since is left to its successor.
    pub(crate) fn regroup_peer<G: Generation>(
        &self,
        workers: &WorkerRegistry<G>,
        worker: &Arc<dyn Worker>,
    ) {
        workers.with_current_worker(worker, || {
            if let Some(index) = self.get_indexer(normalize_model_key(worker.model_id())) {
                self.sink.join_peers(&index, worker.as_ref());
            }
        });
    }

    /// Moves a registered worker's stream to the kind `desired` answers, if it has another.
    pub async fn reconcile_worker(
        &self,
        worker: &Arc<dyn Worker>,
        desired: impl FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>,
    ) {
        self.collector.reconcile_worker(worker, desired).await;
    }
    /// Like [`Self::reconcile_worker`], for retryable callers that retire stalls on terminal end.
    pub async fn reconcile_worker_retrying(
        &self,
        worker: &Arc<dyn Worker>,
        desired: impl FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>,
    ) {
        let c = &self.collector;
        c.reconcile_worker_retrying(worker, desired).await;
    }

    /// Ends the KV event stream under `worker_url`, unless that stream belongs to the worker the
    /// registry now holds under the URL.
    pub async fn on_worker_removed(&self, worker_url: &str) {
        self.collector.on_worker_removed(worker_url).await;
    }

    /// For a worker that streams nothing, ends the stream an earlier worker left under its URL.
    pub async fn on_worker_added_without_stream(&self, worker: &Arc<dyn Worker>) {
        self.collector.on_worker_added_without_stream(worker).await;
    }

    /// Retire inherited engine-reported stalls for registered workers that have not joined a slot.
    pub fn retire_unstarted_stalls(&self, workers: &[Arc<dyn Worker>]) {
        self.collector.retire_unstarted_stalls(workers);
    }

    /// Retire inherited engine-reported stalls for registered unjoined workers under the slot lock.
    pub async fn retire_unstarted_stalls_async(&self, workers: &[Arc<dyn Worker>]) {
        self.collector.retire_unstarted_stalls_async(workers).await;
    }

    /// Ends every worker's stream and drops every model's index and block size.
    pub async fn stop(&self) {
        self.collector.stop().await;
        self.indexers.clear();
        self.block_sizes.clear();
    }

    /// The ids under a URL's slot: the active subscription's, or the
    /// reservation's of a removal under way.
    #[cfg(test)]
    async fn slot_ids(&self, worker_url: &str) -> (Option<u64>, Option<u64>) {
        self.collector.slot_ids(worker_url).await
    }

    /// Whether the task under a URL's slot has ended.
    #[cfg(test)]
    async fn task_ended(&self, worker_url: &str) -> bool {
        self.collector.task_ended(worker_url).await
    }

    #[cfg(test)]
    async fn strand_reservation(&self, worker_url: &str) {
        self.collector.strand_reservation(worker_url).await;
    }

    /// The model's index, for `CacheAwarePolicy` queries.
    pub fn get_indexer(&self, model_id: &str) -> Option<Arc<KvIndex>> {
        self.indexers.get(model_id).map(|r| Arc::clone(&r))
    }

    /// The model's block size, learned from events or set via `set_block_size`.
    pub fn block_size(&self, model_id: &str) -> Option<usize> {
        self.block_sizes.get(model_id).map(|v| v.tokens)
    }

    /// Sets the model's block size unless one is already known, from events or an earlier call.
    pub fn set_block_size(&self, model_id: &str, block_size: usize) {
        self.block_sizes
            .entry(model_id.to_string())
            .or_insert(KvBlockSize {
                tokens: block_size,
                from_events: false,
            });
    }
}

impl CacheIndexes for KvEventMonitor {
    /// Returns the index also while it holds no block; the engine asks
    /// [`CacheIndex::holds_a_block`] at each decision and treats an empty index as no index.
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        let index = self.get_indexer(normalize_model_key(model))?;
        Some(index as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        let tokens = Self::block_size(self, normalize_model_key(model))?;
        u32::try_from(tokens).ok().filter(|&tokens| tokens > 0)
    }
}

/// Hooks for benchmarks and integration tests that install a model's index and feed it events
/// through a subscription's apply path, without a stream.
#[cfg(any(test, feature = "test-util"))]
pub mod bench_support {
    use std::sync::Arc;

    use kv_index::WorkerIdExhausted;
    use smg_grpc_client::common_proto::KvEventBatch;
    use smg_worker::kv_events::apply::{apply_events, WorkerIndexState};

    use super::KvEventMonitor;
    use crate::kv_events::index_backend::{KvIndex, WorkerBlocks};

    impl KvEventMonitor {
        /// Make `index` the model's index, as a worker's first subscription would; a later
        /// subscription for the model shares it.
        pub fn set_index(&self, model_id: &str, index: Arc<KvIndex>) {
            self.indexers.insert(model_id.to_string(), index);
        }
    }

    /// One worker's feed into an index.
    pub struct IndexFeed {
        worker: u32,
        state: WorkerIndexState<WorkerBlocks>,
    }

    impl IndexFeed {
        /// Intern `worker_url` in `index` and start with empty state.
        pub fn new(index: &KvIndex, worker_url: &str) -> Result<Self, WorkerIdExhausted> {
            Ok(Self {
                worker: index.intern_worker(worker_url)?,
                state: WorkerIndexState::default(),
            })
        }

        pub fn worker_id(&self) -> u32 {
            self.worker
        }

        /// Apply every event of `batch`, as an admitted batch is applied.
        pub fn apply(&mut self, index: &KvIndex, batch: &KvEventBatch) {
            apply_events(&batch.events, self.worker, index, &mut self.state);
        }

        /// The worker leaves: its blocks go with it.
        pub fn remove(self, index: &KvIndex) {
            index.remove_worker(self.worker, self.state.blocks);
        }
    }
}

impl Default for KvEventMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for KvEventMonitor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvEventMonitor")
            .field("models", &self.indexers.len())
            .field("block_sizes", &self.block_sizes.len())
            .finish()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/kv_events/event_monitor/tests.rs"]
mod tests;
