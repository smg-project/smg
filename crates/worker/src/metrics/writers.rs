//! The worker's own metric writers and the string interner every writer of the gateway shares.

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, Weak,
    },
};

use arc_swap::{ArcSwap, Guard};
use dashmap::DashMap;
use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use once_cell::sync::Lazy;
use rustc_hash::FxBuildHasher;

use super::series;
use crate::{identity::basic::Worker, metrics::intern_model_label};

/// `smg_kv_event_lag_seconds`, named for the exporter's bucket list: without
/// buckets of its own the recorder renders a histogram as a summary.
pub const KV_EVENT_LAG_SECONDS: &str = "smg_kv_event_lag_seconds";
/// `smg_kv_event_apply_seconds`, named for the exporter's bucket list.
pub const KV_EVENT_APPLY_SECONDS: &str = "smg_kv_event_apply_seconds";
/// `smg_pd_admission_window`, shared by gateway writers and registry role-change cleanup.
pub const PD_ADMISSION_WINDOW: &str = "smg_pd_admission_window";

// Interned strings are never freed; only intern low-cardinality, server-controlled
// labels (model IDs, worker URLs, normalized paths), never user-controlled input.

static STRING_INTERNER: Lazy<DashMap<String, Arc<str>, FxBuildHasher>> =
    Lazy::new(|| DashMap::with_hasher(FxBuildHasher));

/// Intern a string, returning a cheaply-cloneable `Arc<str>`.
pub fn intern_string(s: &str) -> Arc<str> {
    if let Some(entry) = STRING_INTERNER.get(s) {
        return Arc::clone(entry.value());
    }

    STRING_INTERNER
        .entry(s.to_string())
        .or_insert_with(|| Arc::from(s))
        .clone()
}

const TABLED_RANKS: usize = 16;

fn rank_label(dp_rank: i32) -> Arc<str> {
    static FIRST: Lazy<[Arc<str>; TABLED_RANKS]> =
        Lazy::new(|| std::array::from_fn(|rank| Arc::from(rank.to_string())));
    usize::try_from(dp_rank)
        .ok()
        .and_then(|rank| FIRST.get(rank))
        .map_or_else(|| intern_string(&dp_rank.to_string()), Arc::clone)
}

/// `disagg_mode` is engine-reported, so a role outside the engines' own spellings gets a fresh
/// label rather than an interned one: the interner never frees.
pub(crate) fn pd_role_label(role: &str) -> Arc<str> {
    static PREFILL: Lazy<Arc<str>> = Lazy::new(|| Arc::from("prefill"));
    static DECODE: Lazy<Arc<str>> = Lazy::new(|| Arc::from("decode"));
    static ENCODE: Lazy<Arc<str>> = Lazy::new(|| Arc::from("encode"));
    static NULL: Lazy<Arc<str>> = Lazy::new(|| Arc::from("null"));
    match role {
        "prefill" => Arc::clone(&PREFILL),
        "decode" => Arc::clone(&DECODE),
        "encode" => Arc::clone(&ENCODE),
        "null" => Arc::clone(&NULL),
        other => Arc::from(other),
    }
}

#[cfg(any(test, feature = "test-util"))]
pub fn interner_size() -> usize {
    STRING_INTERNER.len()
}

/// Whether `s` is a label the interner holds.
#[cfg(any(test, feature = "test-util"))]
pub fn is_interned(s: &str) -> bool {
    STRING_INTERNER.contains_key(s)
}

/// The handles a worker's request, circuit-breaker and engine-load records go through, held by what
/// writes them (the worker, its breaker, its routing-key load), so a record hashes no address.
pub struct WorkerHandles {
    url: String,
    kept: ArcSwap<handles::Kept>,
    pd_window_published: AtomicBool,
}

impl WorkerHandles {
    /// An empty set for the worker at `url`: a handle is built by the first record that needs it,
    /// so the series that exist are the ones written.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            kept: ArcSwap::new(handles::Kept::none()),
            pd_window_published: AtomicBool::new(false),
        }
    }

    pub(crate) fn mark_pd_window_published(&self) {
        self.pd_window_published.store(true, Ordering::Release);
    }

    pub(crate) fn take_pd_window_published(&self) -> bool {
        self.pd_window_published.swap(false, Ordering::AcqRel)
    }

    /// The worker URL the set's series carry.
    pub fn url(&self) -> &str {
        &self.url
    }

    fn kept(&self) -> Option<Guard<Arc<handles::Kept>>> {
        handles::keep_handles().then(|| handles::Kept::current(&self.kept))
    }
}

impl fmt::Debug for WorkerHandles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerHandles")
            .field("url", &self.url)
            .finish_non_exhaustive()
    }
}

mod handles {
    use std::{
        cell::RefCell,
        sync::{
            atomic::{AtomicU64, Ordering},
            Arc, OnceLock,
        },
    };

    use arc_swap::{ArcSwap, Guard};
    use metrics::{Counter, Gauge, Histogram};
    use once_cell::sync::Lazy;
    use parking_lot::Mutex;
    use rustc_hash::FxHashMap;

    use super::{intern_model_label, intern_string, pd_role_label, rank_label};
    #[cfg(test)]
    pub(super) use crate::metrics::handles::force_on_this_thread;
    pub(super) use crate::metrics::handles::{is_sentinel, keep_handles, kept, nested};
    use crate::metrics::MAX_LABEL_BYTES;

    pub(super) const MAX_KEPT_PD_ROLES: usize = 8;

    #[derive(Default)]
    pub(super) struct EngineRankHandles {
        pub(super) core: Option<EngineCoreHandles>,
        pub(super) kv_capacity: Option<Gauge>,
        pd: Vec<EnginePdHandles>,
    }

    #[derive(Default)]
    pub(super) struct KvEventHandles {
        pub(super) batches: FxHashMap<&'static str, Counter>,
        pub(super) blocks: FxHashMap<&'static str, Counter>,
        pub(super) index_blocks: Option<Gauge>,
        pub(super) apply: Option<Histogram>,
        pub(super) lag: Option<Histogram>,
    }

    pub(super) struct EngineLabels {
        worker: Arc<str>,
        model: Arc<str>,
        dp_rank: Arc<str>,
    }

    impl EngineLabels {
        fn new(worker_url: &str, model_id: &str, dp_rank: i32) -> Self {
            Self {
                worker: intern_string(worker_url),
                model: intern_model_label(model_id),
                dp_rank: rank_label(dp_rank),
            }
        }
    }

    pub(super) fn engine_labels<'l>(
        slot: &'l mut Option<EngineLabels>,
        worker_url: &str,
        model_id: &str,
        dp_rank: i32,
    ) -> &'l EngineLabels {
        slot.get_or_insert_with(|| EngineLabels::new(worker_url, model_id, dp_rank))
    }

    pub(super) struct EngineCoreHandles {
        pub(super) role: Arc<str>,
        pub(super) registered: &'static str,
        pub(super) running: Gauge,
        pub(super) waiting: Gauge,
        pub(super) waiting_uncached_tokens: Gauge,
        pub(super) token_usage: Gauge,
        pub(super) gen_throughput: Gauge,
        pub(super) cache_hit_rate: Gauge,
    }

    pub(super) struct EnginePdHandles {
        pub(super) role: Arc<str>,
        pub(super) kv_transfer_latency: Option<Gauge>,
        pub(super) kv_transfer_speed: Option<Gauge>,
        pub(super) prefill_queue: Option<Gauge>,
        pub(super) decode_queue: Option<Gauge>,
    }

    impl EngineRankHandles {
        pub(super) fn pd(&mut self, role: &str) -> Option<&mut EnginePdHandles> {
            if role.len() > MAX_LABEL_BYTES {
                return None;
            }
            if let Some(index) = self.pd.iter().position(|kept| kept.role.as_ref() == role) {
                return self.pd.get_mut(index);
            }
            if self.pd.len() >= MAX_KEPT_PD_ROLES {
                return None;
            }
            self.pd.reserve_exact(1);
            self.pd.push(EnginePdHandles::new(pd_role_label(role)));
            self.pd.last_mut()
        }
    }

    impl EngineCoreHandles {
        pub(super) fn new(labels: &EngineLabels, registered: &'static str) -> Self {
            let role = intern_string(registered);
            Self {
                running: engine_gauge("smg_engine_running_requests", labels, &role),
                waiting: engine_gauge("smg_engine_waiting_requests", labels, &role),
                waiting_uncached_tokens: engine_gauge(
                    "smg_engine_waiting_uncached_tokens",
                    labels,
                    &role,
                ),
                token_usage: engine_gauge("smg_engine_token_usage", labels, &role),
                gen_throughput: engine_gauge("smg_engine_gen_throughput", labels, &role),
                cache_hit_rate: engine_gauge("smg_engine_cache_hit_rate", labels, &role),
                role,
                registered,
            }
        }
    }

    impl EnginePdHandles {
        pub(super) fn new(role: Arc<str>) -> Self {
            Self {
                role,
                kv_transfer_latency: None,
                kv_transfer_speed: None,
                prefill_queue: None,
                decode_queue: None,
            }
        }
    }

    pub(super) fn engine_gauge(
        name: &'static str,
        labels: &EngineLabels,
        role: &Arc<str>,
    ) -> Gauge {
        metrics::gauge!(
            name,
            "worker" => Arc::clone(&labels.worker),
            "model" => Arc::clone(&labels.model),
            "dp_rank" => Arc::clone(&labels.dp_rank),
            "role" => Arc::clone(role),
        )
    }

    pub(super) fn engine_pd_gauge(
        name: &'static str,
        labels: &EngineLabels,
        role: &Arc<str>,
    ) -> Gauge {
        metrics::gauge!(
            name,
            "worker" => Arc::clone(&labels.worker),
            "role" => Arc::clone(role),
            "dp_rank" => Arc::clone(&labels.dp_rank),
        )
    }

    /// A label the interner refused (its sentinel) keeps nothing (`None`).
    pub(super) fn engine_rank<'m>(
        by_model: &'m mut FxHashMap<Arc<str>, FxHashMap<i32, EngineRankHandles>>,
        model_id: &str,
        dp_rank: i32,
    ) -> Option<&'m mut EngineRankHandles> {
        if !by_model.contains_key(model_id) {
            let label = intern_model_label(model_id);
            if !kept(by_model.len(), &label) {
                return None;
            }
            by_model.insert(label, FxHashMap::default());
        }
        let ranks = by_model.get_mut(model_id)?;
        Some(ranks.entry(dp_rank).or_default())
    }

    /// Moved on by every worker removal, and by a registration when a kept handle may be a no-op
    /// one; holders drop per-worker handles kept under an earlier generation at their next record.
    static WORKER_SET_GENERATION: AtomicU64 = AtomicU64::new(0);

    pub(super) fn worker_set_changed() {
        WORKER_SET_GENERATION.fetch_add(1, Ordering::AcqRel);
    }

    /// Held by a registration from the store's answer to the move it asks for: the store answers
    /// once, so no other registration may end in between.
    pub(super) static REGISTRATION: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    pub(super) struct Kept {
        generation: u64,
        pub(super) requests: OnceLock<Counter>,
        pub(super) requests_active: OnceLock<Gauge>,
        pub(super) routing_keys_active: OnceLock<Gauge>,
        pub(super) cb_failures: OnceLock<Gauge>,
        pub(super) cb_successes: OnceLock<Gauge>,
        pub(super) cb_outcome_success: OnceLock<Counter>,
        pub(super) cb_outcome_failure: OnceLock<Counter>,
        pub(super) engine_loads: Mutex<FxHashMap<Arc<str>, FxHashMap<i32, EngineRankHandles>>>,
    }

    impl Kept {
        pub(super) fn none() -> Arc<Self> {
            static NONE: Lazy<Arc<Kept>> = Lazy::new(|| {
                Arc::new(Kept {
                    generation: u64::MAX,
                    ..Kept::default()
                })
            });
            Arc::clone(&NONE)
        }

        pub(super) fn current(slot: &ArcSwap<Self>) -> Guard<Arc<Self>> {
            let generation = WORKER_SET_GENERATION.load(Ordering::Acquire);
            let kept = slot.load();
            // A set kept under a later generation than this read is newer,
            // not stale (`none()`'s `u64::MAX` is neither).
            if kept.generation != u64::MAX && kept.generation >= generation {
                return kept;
            }
            Self::install(slot, &kept, generation)
        }

        #[cold]
        #[inline(never)]
        fn install(
            slot: &ArcSwap<Self>,
            kept: &Guard<Arc<Self>>,
            generation: u64,
        ) -> Guard<Arc<Self>> {
            let _ = slot.compare_and_swap(
                kept,
                Arc::new(Self {
                    generation,
                    ..Self::default()
                }),
            );
            slot.load()
        }
    }

    pub(super) struct ByWorker<V> {
        generation: u64,
        by_worker: FxHashMap<String, V>,
    }

    impl<V> Default for ByWorker<V> {
        fn default() -> Self {
            Self {
                generation: 0,
                by_worker: FxHashMap::default(),
            }
        }
    }

    impl<V> ByWorker<V> {
        pub(super) fn current(&mut self) -> &mut FxHashMap<String, V> {
            let generation = WORKER_SET_GENERATION.load(Ordering::Acquire);
            if self.generation != generation {
                self.by_worker.clear();
                self.generation = generation;
            }
            &mut self.by_worker
        }
    }

    impl<V: Default> ByWorker<V> {
        pub(super) fn for_worker(&mut self, worker_url: &str) -> &mut V {
            nested(self.current(), worker_url)
        }
    }

    thread_local! {
        pub(super) static KV_EVENTS: RefCell<ByWorker<KvEventHandles>> = RefCell::new(ByWorker::default());
    }

    #[cfg(test)]
    pub(super) fn reset() {
        force_on_this_thread(None);
        KV_EVENTS.with_borrow_mut(|kept| *kept = ByWorker::default());
    }

    #[cfg(test)]
    mod tests {
        use std::collections::HashMap;

        use super::*;
        use crate::metrics::handles::MAX_KEPT_PER_MAP;

        #[test]
        fn kept_handles_go_when_the_worker_set_changes() {
            // The generation is process-wide and other tests bump it: read the steady state off one
            // `current` call, with no second call in between.
            let slot = ArcSwap::new(Kept::none());
            let kept = Kept::current(&slot);
            assert!(kept.requests.set(Counter::noop()).is_ok());
            worker_set_changed();
            assert!(Kept::current(&slot).requests.get().is_none());
        }

        #[test]
        fn engine_rank_handles_are_made_once_per_model_and_rank() {
            let mut by_model = FxHashMap::default();
            for (model, rank) in [("m", 0), ("m", 1), ("m", 0), ("m2", 0), ("m", 1)] {
                assert!(engine_rank(&mut by_model, model, rank).is_some());
            }
            assert_eq!(by_model.len(), 2, "one map per model label");
            assert_eq!(by_model.get("m").map(HashMap::len), Some(2));
            assert_eq!(by_model.get("m2").map(HashMap::len), Some(1));
        }

        #[test]
        fn engine_rank_keeps_nothing_past_the_cap() {
            let mut by_model = FxHashMap::default();
            for held in 0..MAX_KEPT_PER_MAP {
                by_model.insert(Arc::from(format!("held-{held}")), FxHashMap::default());
            }
            assert!(engine_rank(&mut by_model, "one-more-model", 0).is_none());
            assert_eq!(by_model.len(), MAX_KEPT_PER_MAP);
        }

        #[test]
        fn engine_pd_handles_keep_one_slot_per_role_across_alternations() {
            let mut rank = EngineRankHandles::default();
            for role in ["prefill", "decode", "encode"] {
                let slot = rank.pd(role).expect("role within cap");
                slot.kv_transfer_latency = Some(Gauge::noop());
            }
            assert_eq!(rank.pd.len(), 3);
            for role in ["prefill", "decode", "encode", "prefill", "decode"] {
                let slot = rank.pd(role).expect("kept role stays cached");
                assert!(
                    slot.kv_transfer_latency.is_some(),
                    "{role} slot was evicted"
                );
            }
            assert_eq!(rank.pd.len(), 3);
        }

        #[test]
        fn engine_pd_handles_keep_nothing_past_the_cap() {
            let mut rank = EngineRankHandles::default();
            for held in 0..MAX_KEPT_PD_ROLES {
                let slot = rank
                    .pd(&format!("pd-cap-held-{held}"))
                    .expect("role within cap");
                slot.prefill_queue = Some(Gauge::noop());
            }
            assert!(rank.pd("pd-cap-overflow").is_none());
            assert_eq!(rank.pd.len(), MAX_KEPT_PD_ROLES);
            for held in 0..MAX_KEPT_PD_ROLES {
                let slot = rank
                    .pd(&format!("pd-cap-held-{held}"))
                    .expect("existing kept role stays cached");
                assert!(slot.prefill_queue.is_some());
            }
        }

        #[test]
        fn engine_pd_handles_skip_roles_longer_than_max_label_bytes() {
            let mut rank = EngineRankHandles::default();
            let oversized = "x".repeat(MAX_LABEL_BYTES + 1);
            assert!(rank.pd(&oversized).is_none());
            assert!(rank.pd.is_empty());

            let at_cap = "x".repeat(MAX_LABEL_BYTES);
            assert!(rank.pd(&at_cap).is_some());
            assert_eq!(rank.pd.len(), 1);
        }
    }
}

/// Describes the series this module writes.
pub fn describe_series() {
    describe_gauge!(
        "smg_worker_pool_size",
        "Current worker pool size by worker_type, connection_mode and the worker's primary model"
    );
    describe_counter!(
        "smg_pd_rendezvous_failures_total",
        "PD rendezvous failures by side (the worker type of the side whose rendezvous failed) and phase: a bootstrap port that refused the registration probe (probe) or the same probe run when a decode side's engine failed a request without a reason (request, on the prefill side whose port it is), and the failures the engines report on the gRPC path when the sides never met (bootstrap) or the KV handoff after they met failed (transfer)"
    );
    describe_gauge!(
        "smg_worker_requests_active",
        "Currently running requests per worker"
    );
    describe_counter!(
        "smg_worker_requests_total",
        "Requests dispatched to a worker by worker (URL) and model, counted at each send"
    );
    describe_gauge!(
        "smg_worker_health",
        "Worker health status (1=healthy, 0=unhealthy)"
    );
    describe_gauge!(
        "smg_worker_http2",
        "Whether the router speaks HTTP/2 to the worker (1=HTTP/2, 0=HTTP/1.1)"
    );
    describe_counter!(
        "smg_worker_health_checks_total",
        "Health check results by worker_type and result"
    );
    describe_counter!(
        "smg_kv_event_subscription_failures_total",
        "KV event subscription failures by worker and reason: a failed task (panic, join_error) \
         or a row the model's KV index refused (intern_failed); a refused retry counts again"
    );
    describe_counter!(
        "smg_kv_event_subscriptions_total",
        "KV event streams connected, by worker; a reconnect counts again"
    );
    describe_counter!(
        "smg_kv_event_stream_errors_total",
        "KV event streams that failed after connecting, by worker and error (the gRPC \
         status code: out_of_range, unavailable, data_loss, ...)"
    );
    describe_gauge!(
        "smg_kv_events_unavailable",
        "1 while a worker's backend serves no KV events (SubscribeKvEvents answered \
         UNIMPLEMENTED or FAILED_PRECONDITION: the engine's publisher is off or its \
         relay failed to connect), 0 once events connect again or the worker leaves, \
         by worker. Cache-aware routing is blind to such a worker's cache"
    );
    describe_counter!(
        "smg_kv_event_batches_total",
        "KV event batches by worker and disposition (applied, stale, snapshot, load_only, \
         other_rank, not_indexed: a batch of events on a stream opened for load records alone, \
         one whose rank fits no rank, or, on the controller, one for a row the model's KV index \
         refused)"
    );
    describe_counter!(
        "smg_engine_load_polls_total",
        "Load-monitor tick decisions by worker and mode: poll (no pushed load record on file), \
         fallback (pushed records older than the tick interval, or a recovery poll of a worker \
         whose pushed load is fresh), skipped_fresh_push (the worker's KV-event stream pushed \
         its load within the interval; no GetLoads RPC)"
    );
    describe_counter!(
        "smg_engine_load_values_dropped_total",
        "Named values of pushed load records and polled load answers dropped at the report's \
         bounds, by worker: an entry past the first 64 of a list, an empty name, a name over \
         63 bytes, a unit over 31 bytes, a value that is not finite, a name the list states \
         again, an entry of an answer that is no named value"
    );
    describe_counter!(
        "smg_kv_event_gaps_total",
        "KV event sequence gaps by worker and outcome (replay_requested, \
         unrecovered_kept, unrecovered_cleared)"
    );
    describe_counter!(
        "smg_kv_event_missed_batches_total",
        "KV event batches the publisher skipped and could not replay, by worker"
    );
    describe_counter!(
        "smg_kv_event_resyncs_total",
        "KV event rank resyncs by worker and reason (out_of_range, data_loss, \
         publisher_restart, gap_cleared, snapshot, member_joined)"
    );
    describe_histogram!(
        KV_EVENT_LAG_SECONDS,
        "Age of a KV event batch when applied: now minus the publisher timestamp, by worker"
    );
    describe_counter!(
        "smg_kv_event_parentless_stores_total",
        "Stores whose parent block the index did not hold for the worker (a parent evicted, \
         dropped, or cleared), left out of the index, by worker"
    );
    describe_counter!(
        "smg_kv_event_parentless_blocks_total",
        "Blocks of the parent-less stores, by worker"
    );
    describe_counter!(
        "smg_kv_event_sub_block_stores_total",
        "Stores of blocks narrower than the worker's block of record (a hybrid engine's \
         prefix entries at its hash granularity), left out of the index, by worker"
    );
    describe_counter!(
        "smg_kv_event_sub_block_blocks_total",
        "Blocks of the sub-block stores, by worker"
    );
    describe_counter!(
        "smg_kv_event_cap_refused_stores_total",
        "Stores the KV index declined because a run's child table or hash array would outgrow \
         an arena chunk (the fan-out and run-length caps), by worker"
    );
    describe_counter!(
        "smg_kv_event_cap_refused_blocks_total",
        "Blocks the declined stores left out of the index, by worker"
    );
    describe_counter!(
        "smg_kv_event_blocks_total",
        "Blocks named by applied KV events, by worker and op (stored, removed; snapshot: \
         the live set a relay state snapshot listed)"
    );
    describe_histogram!(
        KV_EVENT_APPLY_SECONDS,
        "Time to apply one KV event batch to the index, by worker"
    );
    describe_gauge!(
        "smg_kv_event_degraded_ranks",
        "KV event ranks whose index may be stale after an unreplayed gap or a partial relay \
         snapshot, or, on the controller, whose row the model's KV index refused, by worker"
    );
    describe_gauge!(
        "smg_kv_index_memberships",
        "Blocks the KV index holds across a model's workers (a block two workers hold \
         counts twice), by model; published every 30 s"
    );
    describe_gauge!(
        "smg_kv_index_entries",
        "Distinct entries in the KV index, by model: distinct blocks on a chain"
    );
    describe_gauge!(
        "smg_kv_index_runs_live",
        "Runs linked in the chain index, by model (blocks_live over runs_live is the \
         mean run length; a falling ratio under steady traffic is fragmentation)"
    );
    describe_gauge!(
        "smg_kv_index_blocks_live",
        "Content hashes held by the chain index's live runs, by model"
    );
    describe_gauge!(
        "smg_kv_index_arena_bytes",
        "Bytes the chain index's word arena has handed out (hash arrays, child tables, \
         free lists included), by model"
    );
    describe_gauge!(
        "smg_kv_index_arena_free_bytes",
        "Bytes of the chain index's word arena sitting in free lists, by model"
    );
    describe_gauge!(
        "smg_kv_index_arena_chunk_bytes",
        "Bytes the chain index's word arena holds from the allocator: whole 8 MiB chunks, \
         each kept once taken, by model"
    );
    describe_gauge!(
        "smg_kv_index_slab_bytes",
        "Bytes the chain index's run slab holds from the allocator, by model"
    );
    describe_gauge!(
        "smg_kv_index_moved_hashes",
        "Stores that moved a held engine hash to another place in the chain index \
         (cumulative), by model"
    );
    describe_gauge!(
        "smg_kv_index_engine_conflicts",
        "Stored blocks whose engine hash differed from the one the chain index holds for \
         the block, a fleet whose engines do not name content alike (cumulative), by model"
    );
    describe_gauge!(
        "smg_kv_index_cap_refusals",
        "Stores the chain index declined because a run's child table or hash array would \
         outgrow an arena chunk (the fan-out and run-length caps) or the arena or the run slab \
         is at its end (cumulative), by model"
    );
    describe_gauge!(
        "smg_kv_index_blocks",
        "Blocks the index holds for a worker, as the index counts them; \
         set when a KV event batch is applied, when the worker's state is reset \
         and when the worker is removed"
    );
    describe_gauge!(
        "smg_workers_overloaded",
        "Workers currently flagged overloaded and excluded from routing, by model"
    );
    describe_gauge!(
        "smg_worker_stalled",
        "Liveness veto on a worker: 1 while routing skips it, by worker and reason"
    );
    describe_gauge!(
        "smg_worker_state",
        "Routing state of a worker: 1 on the series of its current state and reason, 0 on a series it left; state is available or excluded, reason the first fact of the routing decision that excludes the worker (pending, not_ready, failed, draining: its status; overloaded: the load monitor's veto; unreachable, wedged: the liveness veto, or for unreachable a transport cooldown; circuit_open: its breaker) or none while it is available"
    );
    describe_counter!(
        "smg_worker_stall_transitions_total",
        "Times the liveness veto was set on a worker, by worker and reason"
    );
    describe_gauge!(
        "smg_worker_routing_keys_active",
        "Sticky routing keys currently held by a worker"
    );
    describe_gauge!(
        "smg_worker_cb_state",
        "Circuit breaker state per worker (0=closed, 1=open, 2=half_open)"
    );
    describe_counter!(
        "smg_worker_cb_transitions_total",
        "Circuit breaker state transitions by worker, from, to"
    );
    describe_counter!(
        "smg_worker_cb_outcomes_total",
        "Circuit breaker outcomes by worker and outcome (success/failure)"
    );
    describe_gauge!(
        "smg_worker_cb_consecutive_failures",
        "Current consecutive failure count per worker"
    );
    describe_gauge!(
        "smg_worker_cb_consecutive_successes",
        "Current consecutive success count per worker"
    );
    describe_counter!(
        "smg_worker_cb_health_readmissions_total",
        "Times a worker's open circuit breaker went half-open because the worker's health \
         returned (its promotion to Ready) rather than at the breaker's timeout, by worker"
    );
    describe_gauge!(
        "smg_engine_running_requests",
        "Engine-reported running requests by worker, model, dp_rank, role"
    );
    describe_gauge!(
        "smg_engine_waiting_requests",
        "Engine-reported waiting requests by worker, model, dp_rank, role"
    );
    describe_gauge!(
        "smg_engine_waiting_uncached_tokens",
        "Prompt tokens of waiting requests not served from the prefix cache, from the worker load report (may be a servicer estimate), by worker, model, dp_rank, role: 0 also when the load report omits them"
    );
    describe_gauge!(
        "smg_engine_token_usage",
        "Engine-reported KV token usage ratio (0.0-1.0) by worker, model, dp_rank, role"
    );
    describe_gauge!(
        "smg_engine_gen_throughput",
        "Engine-reported generation throughput (tokens/s) by worker, model, dp_rank, role"
    );
    describe_gauge!(
        "smg_engine_cache_hit_rate",
        "Engine-reported prefix cache hit rate (0.0-1.0) by worker, model, dp_rank, role"
    );
    describe_gauge!(
        "smg_engine_kv_capacity_tokens",
        "Engine-reported KV cache capacity in tokens by worker, model, dp_rank, role: the denominator of smg_engine_token_usage; absent while the engine has not reported it (a record that carries only the core figures keeps the last reported value); divided by smg_kv_block_size_tokens it is the engine's total KV blocks"
    );
    describe_gauge!(
        "smg_kv_block_size_tokens",
        "Tokens per KV block of a model as the gateway knows it: seeded from a worker's registration, replaced by the size of the first block its KV event stream stores, 0 once the model's last subscription ended and no size is known"
    );
    describe_gauge!(
        "smg_engine_pd_kv_transfer_latency_ms",
        "Engine-reported PD KV transfer latency (ms) by worker, role, dp_rank"
    );
    describe_gauge!(
        "smg_engine_pd_kv_transfer_speed_gb_s",
        "Engine-reported PD KV transfer speed (GB/s) by worker, role, dp_rank"
    );
    describe_gauge!(
        "smg_engine_pd_prefill_queue_reqs",
        "Engine-reported PD prefill queue depth by worker, role, dp_rank"
    );
    describe_gauge!(
        "smg_engine_pd_decode_queue_reqs",
        "Engine-reported PD decode queue depth by worker, role, dp_rank"
    );
}

/// The chain index's shape and memory as [`Metrics::set_kv_index_chain_stats`] publishes them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvIndexChainStats {
    pub runs_live: usize,
    pub blocks_live: usize,
    pub arena_bytes: usize,
    pub arena_free_bytes: usize,
    pub arena_chunk_bytes: usize,
    pub slab_bytes: usize,
    pub moved_hashes: usize,
    pub engine_conflicts: usize,
    pub cap_refusals: usize,
}

/// The worker's metric writers.
pub struct Metrics;

impl Metrics {
    /// Count a PD rendezvous failure by `side`, the worker type whose rendezvous failed, and
    /// `phase`, the step that failed.
    pub fn record_pd_rendezvous_failure(side: &'static str, phase: &'static str) {
        counter!(
            "smg_pd_rendezvous_failures_total",
            "leg" => side,
            "phase" => phase
        )
        .increment(1);
    }

    pub fn set_worker_pool_size(
        worker_type: &'static str,
        connection_mode: &'static str,
        model_id: &str,
        size: usize,
    ) {
        let model = intern_model_label(model_id);
        gauge!(
            "smg_worker_pool_size",
            "worker_type" => worker_type,
            "connection_mode" => connection_mode,
            "model" => model
        )
        .set(size as f64);
    }

    pub fn record_worker_health_check(worker_type: &'static str, result: &'static str) {
        counter!(
            "smg_worker_health_checks_total",
            "worker_type" => worker_type,
            "result" => result
        )
        .increment(1);
    }

    /// Set the count of workers a model currently has vetoed by the absolute overload guard.
    pub fn set_workers_overloaded(model_id: &str, count: usize) {
        let model = intern_model_label(model_id);
        gauge!("smg_workers_overloaded", "model" => model).set(count as f64);
    }

    /// A request dispatched to a worker (each attempt, each PD side), counted at the send.
    pub fn record_worker_request(worker: &dyn Worker) {
        let (worker_url, model_id) = (worker.url(), worker.model_id());
        let Some(kept) = worker.metric_handles().and_then(WorkerHandles::kept) else {
            Self::worker_requests(worker_url, intern_model_label(model_id)).increment(1);
            return;
        };
        if let Some(counter) = kept.requests.get() {
            counter.increment(1);
            return;
        }
        // A label the interner refused is used and not kept, so its sentinel's series is not pinned
        // to this worker for its life.
        let model = intern_model_label(model_id);
        let refused = handles::is_sentinel(&model);
        let counter = Self::worker_requests(worker_url, model);
        counter.increment(1);
        if !refused {
            let _ = kept.requests.set(counter);
        }
    }

    /// A worker registered: its request counter exists from zero, so a worker that gets no traffic
    /// shows as such instead of being absent.
    pub fn init_worker_requests(worker_url: &str, model_id: &str) {
        Self::worker_requests(worker_url, intern_model_label(model_id)).increment(0);
    }

    fn worker_requests(worker_url: &str, model: Arc<str>) -> metrics::Counter {
        counter!(
            "smg_worker_requests_total",
            "worker" => intern_string(worker_url),
            "model" => model
        )
    }

    pub fn set_worker_requests_active(worker: &WorkerHandles, count: usize) {
        Self::set_worker_gauge(
            worker,
            |kept| &kept.requests_active,
            count as f64,
            || {
                gauge!(
                    "smg_worker_requests_active",
                    "worker" => intern_string(&worker.url)
                )
            },
        );
    }

    fn set_worker_gauge(
        worker: &WorkerHandles,
        slot: impl FnOnce(&handles::Kept) -> &OnceLock<metrics::Gauge>,
        value: f64,
        build: impl FnOnce() -> metrics::Gauge,
    ) {
        let kept = worker.kept();
        Self::set_kept_gauge(kept.as_deref().map(Arc::as_ref), slot, value, build);
    }

    fn set_kept_gauge(
        kept: Option<&handles::Kept>,
        slot: impl FnOnce(&handles::Kept) -> &OnceLock<metrics::Gauge>,
        value: f64,
        build: impl FnOnce() -> metrics::Gauge,
    ) {
        match kept {
            Some(kept) => slot(kept).get_or_init(build).set(value),
            None => build().set(value),
        }
    }

    pub fn set_worker_routing_keys_active(worker: &WorkerHandles, count: usize) {
        Self::set_worker_gauge(
            worker,
            |kept| &kept.routing_keys_active,
            count as f64,
            || {
                gauge!(
                    "smg_worker_routing_keys_active",
                    "worker" => intern_string(&worker.url)
                )
            },
        );
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn reset_worker_routing_keys_active_plain(worker_url: &str) {
        gauge!(
            "smg_worker_routing_keys_active",
            "worker" => worker_url.to_owned()
        )
        .set(0.0);
    }

    /// Flip the liveness veto gauge for a worker; count the transition when the veto is set.
    pub fn set_worker_stalled(worker_url: &str, reason: &'static str, stalled: bool) {
        let worker = intern_string(worker_url);
        gauge!(
            "smg_worker_stalled",
            "worker" => Arc::clone(&worker),
            "reason" => reason
        )
        .set(if stalled { 1.0 } else { 0.0 });
        if stalled {
            counter!(
                "smg_worker_stall_transitions_total",
                "worker" => worker,
                "reason" => reason
            )
            .increment(1);
        }
    }

    /// 0 when the model's last subscription ended and no size is known.
    pub fn set_kv_block_size(model_id: &str, tokens: usize) {
        gauge!(
            "smg_kv_block_size_tokens",
            "model" => intern_model_label(model_id)
        )
        .set(tokens as f64);
    }

    /// Set one `smg_worker_state` series of a worker: 1 on the state and reason it is on, 0 on the
    /// pair it left.
    pub fn set_worker_state(
        worker_url: &str,
        state: &'static str,
        reason: &'static str,
        current: bool,
    ) {
        gauge!(
            "smg_worker_state",
            "worker" => intern_string(worker_url),
            "state" => state,
            "reason" => reason
        )
        .set(if current { 1.0 } else { 0.0 });
    }

    pub fn set_worker_health(worker_url: &str, healthy: bool) {
        let worker_interned = intern_string(worker_url);
        gauge!(
            "smg_worker_health",
            "worker" => worker_interned
        )
        .set(if healthy { 1.0 } else { 0.0 });
    }

    pub fn set_worker_http2(worker_url: &str, http2: bool) {
        let worker_interned = intern_string(worker_url);
        gauge!(
            "smg_worker_http2",
            "worker" => worker_interned
        )
        .set(if http2 { 1.0 } else { 0.0 });
    }

    /// An `increment(0)` creates a series and leaves an existing one alone, so a worker added again
    /// keeps its counts.
    pub fn init_kv_event_series(worker_url: &str) {
        Self::init_kv_event_counters(worker_url);
        gauge!("smg_kv_event_degraded_ranks", "worker" => intern_string(worker_url)).set(0.0);
    }

    pub(crate) fn init_kv_event_counters(worker_url: &str) {
        let worker = intern_string(worker_url);
        for outcome in [
            "replay_requested",
            "unrecovered_kept",
            "unrecovered_cleared",
        ] {
            counter!(
                "smg_kv_event_gaps_total",
                "worker" => Arc::clone(&worker),
                "outcome" => outcome
            )
            .increment(0);
        }
        counter!("smg_kv_event_missed_batches_total", "worker" => Arc::clone(&worker)).increment(0);
        for reason in [
            "out_of_range",
            "data_loss",
            "publisher_restart",
            "gap_cleared",
            "snapshot",
            "member_joined",
        ] {
            counter!(
                "smg_kv_event_resyncs_total",
                "worker" => Arc::clone(&worker),
                "reason" => reason
            )
            .increment(0);
        }
        for reason in ["panic", "join_error", "intern_failed"] {
            counter!(
                "smg_kv_event_subscription_failures_total",
                "worker" => Arc::clone(&worker),
                "reason" => reason
            )
            .increment(0);
        }
        counter!("smg_kv_event_parentless_stores_total", "worker" => Arc::clone(&worker))
            .increment(0);
        counter!("smg_kv_event_parentless_blocks_total", "worker" => Arc::clone(&worker))
            .increment(0);
        counter!("smg_kv_event_sub_block_stores_total", "worker" => Arc::clone(&worker))
            .increment(0);
        counter!("smg_kv_event_sub_block_blocks_total", "worker" => Arc::clone(&worker))
            .increment(0);
        counter!("smg_kv_event_cap_refused_stores_total", "worker" => Arc::clone(&worker))
            .increment(0);
        counter!("smg_kv_event_cap_refused_blocks_total", "worker" => worker).increment(0);
    }

    /// Record a KV event subscription failure: a failed task, or a row the
    /// model's index refused (`intern_failed`), where a refused retry counts again.
    pub fn record_kv_event_subscription_failure(worker_url: &str, reason: &'static str) {
        let worker_interned = intern_string(worker_url);
        counter!(
            "smg_kv_event_subscription_failures_total",
            "worker" => worker_interned,
            "reason" => reason
        )
        .increment(1);
    }

    pub(crate) fn kv_event_join_error_counter(worker_url: &str) -> metrics::Counter {
        counter!(
            "smg_kv_event_subscription_failures_total",
            "worker" => intern_string(worker_url),
            "reason" => "join_error"
        )
    }

    /// Count a KV event stream connecting, the first time and at every reconnect.
    pub fn record_kv_event_subscription(worker_url: &str) {
        counter!(
            "smg_kv_event_subscriptions_total",
            "worker" => intern_string(worker_url)
        )
        .increment(1);
    }

    /// Count a KV event stream that failed after it connected, by the error's gRPC status code.
    pub fn record_kv_event_stream_error(worker_url: &str, error: &'static str) {
        counter!(
            "smg_kv_event_stream_errors_total",
            "worker" => intern_string(worker_url),
            "error" => error
        )
        .increment(1);
    }

    pub(crate) fn kv_events_unavailable_gauge(worker_url: &str) -> metrics::Gauge {
        gauge!("smg_kv_events_unavailable", "worker" => intern_string(worker_url))
    }

    /// Set whether a worker's backend serves no KV events (`UNIMPLEMENTED` or a latched
    /// `FAILED_PRECONDITION` relay failure).
    pub fn set_kv_events_unavailable(worker_url: &str, unavailable: bool) {
        gauge!("smg_kv_events_unavailable", "worker" => intern_string(worker_url))
            .set(if unavailable { 1.0 } else { 0.0 });
    }

    /// Count the named values a pushed load record or a polled answer stated that the report
    /// dropped at a bound.
    pub fn record_engine_load_values_dropped(worker_url: &str, dropped: usize) {
        counter!(
            "smg_engine_load_values_dropped_total",
            "worker" => intern_string(worker_url)
        )
        .increment(dropped as u64);
    }

    /// One load-monitor tick decision for a worker (see `PollMode`).
    pub fn record_engine_load_poll(worker_url: &str, mode: &'static str) {
        counter!(
            "smg_engine_load_polls_total",
            "worker" => intern_string(worker_url),
            "mode" => mode
        )
        .increment(1);
    }

    fn with_kv_event_handles(worker_url: &str, record: impl FnOnce(&mut handles::KvEventHandles)) {
        if handles::keep_handles() {
            handles::KV_EVENTS.with_borrow_mut(|kept| record(kept.for_worker(worker_url)));
        } else {
            record(&mut handles::KvEventHandles::default());
        }
    }

    /// Count a KV event batch by what the subscriber did with it.
    pub fn record_kv_event_batch(worker_url: &str, disposition: &'static str) {
        Self::with_kv_event_handles(worker_url, |kept| {
            Self::count_kv_event_batch(kept, worker_url, disposition);
        });
    }

    pub(crate) fn record_kv_event_applied(
        worker_url: &str,
        stored_op: &'static str,
        stored_blocks: usize,
        removed_blocks: usize,
        lag: Option<f64>,
        disposition: &'static str,
    ) {
        Self::record_kv_event_batch_complete(
            worker_url,
            stored_op,
            stored_blocks,
            removed_blocks,
            lag,
            disposition,
            None,
            None,
        );
    }

    /// Record one batch's KV-event series through one lookup of the worker's handles: applied
    /// blocks, lag, disposition, and the apply time and index-blocks gauge when given.
    #[expect(
        clippy::too_many_arguments,
        reason = "combines the batch's four event metrics with apply latency and index blocks into one TLS handle lookup"
    )]
    pub fn record_kv_event_batch_complete(
        worker_url: &str,
        stored_op: &'static str,
        stored_blocks: usize,
        removed_blocks: usize,
        lag: Option<f64>,
        disposition: &'static str,
        apply_seconds: Option<f64>,
        index_blocks: Option<usize>,
    ) {
        Self::with_kv_event_handles(worker_url, |kept| {
            if stored_blocks > 0 {
                Self::count_kv_event_blocks(kept, worker_url, stored_op, stored_blocks);
            }
            if removed_blocks > 0 {
                Self::count_kv_event_blocks(kept, worker_url, "removed", removed_blocks);
            }
            if let Some(seconds) = lag {
                Self::observe_kv_event_lag(kept, worker_url, seconds);
            }
            Self::count_kv_event_batch(kept, worker_url, disposition);
            if let Some(seconds) = apply_seconds {
                Self::observe_kv_event_apply(kept, worker_url, seconds);
            }
            if let Some(blocks) = index_blocks {
                Self::set_kv_index_blocks_in(kept, worker_url, blocks);
            }
        });
    }

    fn observe_kv_event_apply(kept: &mut handles::KvEventHandles, worker_url: &str, seconds: f64) {
        kept.apply
            .get_or_insert_with(
                || histogram!(KV_EVENT_APPLY_SECONDS, "worker" => intern_string(worker_url)),
            )
            .record(seconds);
    }

    fn set_kv_index_blocks_in(kept: &mut handles::KvEventHandles, worker_url: &str, blocks: usize) {
        kept.index_blocks
            .get_or_insert_with(
                || gauge!("smg_kv_index_blocks", "worker" => intern_string(worker_url)),
            )
            .set(blocks as f64);
    }

    fn count_kv_event_batch(
        kept: &mut handles::KvEventHandles,
        worker_url: &str,
        disposition: &'static str,
    ) {
        kept.batches
            .entry(disposition)
            .or_insert_with(|| {
                counter!(
                    "smg_kv_event_batches_total",
                    "worker" => intern_string(worker_url),
                    "disposition" => disposition
                )
            })
            .increment(1);
    }

    /// Count a sequence gap and the batches it skipped.
    pub fn record_kv_event_gap(worker_url: &str, outcome: &'static str, missed: u64) {
        let worker_interned = intern_string(worker_url);
        counter!(
            "smg_kv_event_gaps_total",
            "worker" => Arc::clone(&worker_interned),
            "outcome" => outcome
        )
        .increment(1);
        if missed > 0 {
            counter!("smg_kv_event_missed_batches_total", "worker" => worker_interned)
                .increment(missed);
        }
    }

    /// Count the batches of a gap that no replay will bring, its pending replay dropped.
    pub fn record_kv_event_missed_batches(worker_url: &str, missed: u64) {
        if missed > 0 {
            counter!("smg_kv_event_missed_batches_total", "worker" => intern_string(worker_url))
                .increment(missed);
        }
    }

    /// Count a rank resync (its index state dropped) by reason.
    pub fn record_kv_event_resync(worker_url: &str, reason: &'static str) {
        counter!(
            "smg_kv_event_resyncs_total",
            "worker" => intern_string(worker_url),
            "reason" => reason
        )
        .increment(1);
    }

    /// Observe how old a batch was when it was applied.
    pub fn record_kv_event_lag(worker_url: &str, seconds: f64) {
        Self::with_kv_event_handles(worker_url, |kept| {
            Self::observe_kv_event_lag(kept, worker_url, seconds);
        });
    }

    fn observe_kv_event_lag(kept: &mut handles::KvEventHandles, worker_url: &str, seconds: f64) {
        kept.lag
            .get_or_insert_with(
                || histogram!(KV_EVENT_LAG_SECONDS, "worker" => intern_string(worker_url)),
            )
            .record(seconds);
    }

    /// Count the blocks an applied batch's events named (`stored` or `removed`), before the
    /// monitor's tier and group filters: the rate the index is offered.
    pub fn record_kv_event_blocks(worker_url: &str, op: &'static str, blocks: usize) {
        Self::with_kv_event_handles(worker_url, |kept| {
            Self::count_kv_event_blocks(kept, worker_url, op, blocks);
        });
    }

    fn count_kv_event_blocks(
        kept: &mut handles::KvEventHandles,
        worker_url: &str,
        op: &'static str,
        blocks: usize,
    ) {
        kept.blocks
            .entry(op)
            .or_insert_with(|| {
                counter!(
                    "smg_kv_event_blocks_total",
                    "worker" => intern_string(worker_url),
                    "op" => op
                )
            })
            .increment(blocks as u64);
    }

    /// Count the stores a batch left out of the index because their parent block was not held,
    /// and the blocks they carried.
    pub fn record_kv_event_parentless(worker_url: &str, stores: u64, blocks: u64) {
        let worker = intern_string(worker_url);
        counter!("smg_kv_event_parentless_stores_total", "worker" => worker.clone())
            .increment(stores);
        counter!("smg_kv_event_parentless_blocks_total", "worker" => worker).increment(blocks);
    }

    /// Count the stores a batch had declined at an arena cap (a run's fan-out or length) and the
    /// blocks they left out of the index.
    pub fn record_kv_event_cap_refused(worker_url: &str, stores: u64, blocks: u64) {
        let worker = intern_string(worker_url);
        counter!("smg_kv_event_cap_refused_stores_total", "worker" => worker.clone())
            .increment(stores);
        counter!("smg_kv_event_cap_refused_blocks_total", "worker" => worker).increment(blocks);
    }

    /// Count the stores a batch left out of the index as narrower than the worker's block of
    /// record, and the blocks they carried.
    pub fn record_kv_event_sub_block(worker_url: &str, stores: u64, blocks: u64) {
        let worker = intern_string(worker_url);
        counter!("smg_kv_event_sub_block_stores_total", "worker" => worker.clone())
            .increment(stores);
        counter!("smg_kv_event_sub_block_blocks_total", "worker" => worker).increment(blocks);
    }

    /// Time to apply one batch to the index.
    pub fn record_kv_event_apply(worker_url: &str, seconds: f64) {
        Self::with_kv_event_handles(worker_url, |kept| {
            Self::observe_kv_event_apply(kept, worker_url, seconds);
        });
    }

    /// Set the count of the worker's ranks whose index may be stale.
    pub fn set_kv_event_degraded_ranks(worker_url: &str, count: usize) {
        gauge!("smg_kv_event_degraded_ranks", "worker" => intern_string(worker_url))
            .set(count as f64);
    }

    /// Never called from the lookup path, so routing reads nothing that writes.
    pub fn set_kv_index_blocks(worker_url: &str, blocks: usize) {
        Self::with_kv_event_handles(worker_url, |kept| {
            Self::set_kv_index_blocks_in(kept, worker_url, blocks);
        });
    }

    /// Publish a model's KV index size: memberships across workers and distinct entries.
    pub fn set_kv_index_size(model_id: &str, memberships: usize, entries: usize) {
        let model = intern_string(model_id);
        gauge!("smg_kv_index_memberships", "model" => model.clone()).set(memberships as f64);
        gauge!("smg_kv_index_entries", "model" => model).set(entries as f64);
    }

    /// Publish the chain index's shape and memory for a model, from the counters its holder copied:
    /// live runs and blocks, arena and slab bytes, moved hashes and engine conflicts.
    pub fn set_kv_index_chain_stats(model_id: &str, stats: &KvIndexChainStats) {
        let model = intern_string(model_id);
        gauge!("smg_kv_index_runs_live", "model" => model.clone()).set(stats.runs_live as f64);
        gauge!("smg_kv_index_blocks_live", "model" => model.clone()).set(stats.blocks_live as f64);
        gauge!("smg_kv_index_arena_bytes", "model" => model.clone()).set(stats.arena_bytes as f64);
        gauge!("smg_kv_index_arena_free_bytes", "model" => model.clone())
            .set(stats.arena_free_bytes as f64);
        gauge!("smg_kv_index_arena_chunk_bytes", "model" => model.clone())
            .set(stats.arena_chunk_bytes as f64);
        gauge!("smg_kv_index_slab_bytes", "model" => model.clone()).set(stats.slab_bytes as f64);
        gauge!("smg_kv_index_moved_hashes", "model" => model.clone())
            .set(stats.moved_hashes as f64);
        gauge!("smg_kv_index_engine_conflicts", "model" => model.clone())
            .set(stats.engine_conflicts as f64);
        gauge!("smg_kv_index_cap_refusals", "model" => model).set(stats.cap_refusals as f64);
    }

    /// Set circuit breaker state (0=closed, 1=open, 2=half_open)
    pub fn set_worker_cb_state(worker: &str, state_code: u8) {
        let worker_interned = intern_string(worker);
        gauge!(
            "smg_worker_cb_state",
            "worker" => worker_interned
        )
        .set(state_code as f64);
    }

    /// Record circuit breaker state transition.
    pub fn record_worker_cb_transition(worker: &str, from: &'static str, to: &'static str) {
        let worker_interned = intern_string(worker);
        counter!(
            "smg_worker_cb_transitions_total",
            "worker" => worker_interned,
            "from" => from,
            "to" => to
        )
        .increment(1);
    }

    /// Publish a circuit breaker transition counter at zero, so the series exists before the
    /// breaker first makes that transition.
    pub fn init_worker_cb_transition(worker: &str, from: &'static str, to: &'static str) {
        let worker_interned = intern_string(worker);
        counter!(
            "smg_worker_cb_transitions_total",
            "worker" => worker_interned,
            "from" => from,
            "to" => to
        )
        .absolute(0);
    }

    /// Count a circuit breaker outcome of `worker`, through the handle it keeps when handles are
    /// kept.
    pub fn record_worker_cb_outcome(worker: &WorkerHandles, outcome: &'static str) {
        Self::count_worker_cb_outcome(worker.kept().as_deref().map(Arc::as_ref), worker, outcome);
    }

    pub(crate) fn record_worker_cb_outcome_and_counts(
        worker: &WorkerHandles,
        outcome: &'static str,
        failures: u32,
        successes: u32,
    ) {
        let kept = worker.kept();
        let kept = kept.as_deref().map(Arc::as_ref);
        Self::count_worker_cb_outcome(kept, worker, outcome);
        Self::set_kept_gauge(
            kept,
            |kept| &kept.cb_failures,
            f64::from(failures),
            || Self::worker_cb_failures_gauge(worker),
        );
        Self::set_kept_gauge(
            kept,
            |kept| &kept.cb_successes,
            f64::from(successes),
            || Self::worker_cb_successes_gauge(worker),
        );
    }

    fn count_worker_cb_outcome(
        kept: Option<&handles::Kept>,
        worker: &WorkerHandles,
        outcome: &'static str,
    ) {
        let build = || {
            counter!(
                "smg_worker_cb_outcomes_total",
                "worker" => intern_string(&worker.url),
                "outcome" => outcome
            )
        };
        match (kept, outcome) {
            (Some(kept), crate::metrics_labels::CB_SUCCESS) => {
                kept.cb_outcome_success.get_or_init(build).increment(1);
            }
            (Some(kept), crate::metrics_labels::CB_FAILURE) => {
                kept.cb_outcome_failure.get_or_init(build).increment(1);
            }
            _ => build().increment(1),
        }
    }

    /// Record an open circuit breaker put on trial (half-open) by the worker's return to health
    /// rather than by its timeout.
    pub fn record_worker_cb_health_readmission(worker: &str) {
        let worker_interned = intern_string(worker);
        counter!(
            "smg_worker_cb_health_readmissions_total",
            "worker" => worker_interned
        )
        .increment(1);
    }

    /// Publish the health-readmission counter at zero, so the series exists before the worker's
    /// first return.
    pub fn init_worker_cb_health_readmissions(worker: &str) {
        let worker_interned = intern_string(worker);
        counter!(
            "smg_worker_cb_health_readmissions_total",
            "worker" => worker_interned
        )
        .absolute(0);
    }

    /// Set circuit breaker consecutive failures.
    pub fn set_worker_cb_consecutive_failures(worker: &WorkerHandles, count: u32) {
        Self::set_worker_gauge(
            worker,
            |kept| &kept.cb_failures,
            f64::from(count),
            || Self::worker_cb_failures_gauge(worker),
        );
    }

    /// Set circuit breaker consecutive successes.
    pub fn set_worker_cb_consecutive_successes(worker: &WorkerHandles, count: u32) {
        Self::set_worker_gauge(
            worker,
            |kept| &kept.cb_successes,
            f64::from(count),
            || Self::worker_cb_successes_gauge(worker),
        );
    }

    fn worker_cb_failures_gauge(worker: &WorkerHandles) -> metrics::Gauge {
        gauge!(
            "smg_worker_cb_consecutive_failures",
            "worker" => intern_string(&worker.url)
        )
    }

    fn worker_cb_successes_gauge(worker: &WorkerHandles) -> metrics::Gauge {
        gauge!(
            "smg_worker_cb_consecutive_successes",
            "worker" => intern_string(&worker.url)
        )
    }

    /// Re-export a worker's `GetLoads` snapshot as `smg_engine_*` gauges: every current rank
    /// (`!verdict_excluded`) the report carries.
    pub fn record_engine_load(
        worker: &dyn Worker,
        model_id: &str,
        role: &'static str,
        response: &crate::worker::WorkerLoadResponse,
    ) {
        if response.ranks_are_dp_ranks() {
            for load in response.current_ranks() {
                Self::record_engine_rank_load(worker, model_id, role, load);
            }
            return;
        }
        Self::record_engine_rank_metrics(worker, model_id, role, &response.rank_load_metrics());
    }

    pub(crate) fn record_engine_rank_metrics(
        worker: &dyn Worker,
        model_id: &str,
        role: &'static str,
        ranks: &BTreeMap<i32, crate::worker::RankLoadMetrics<'_>>,
    ) {
        for (&dp_rank, agg) in ranks {
            let view = RankMetricsView {
                num_running_reqs: agg.num_running_reqs,
                num_waiting_reqs: agg.num_waiting_reqs,
                num_waiting_uncached_tokens: agg.num_waiting_uncached_tokens,
                token_usage: agg.token_usage,
                gen_throughput: agg.gen_throughput,
                cache_hit_rate: agg.cache_hit_rate,
                kv_capacity_tokens: agg.kv_capacity_tokens,
                pd: &agg.pd,
            };
            Self::record_engine_rank_view(worker, model_id, role, dp_rank, &view);
        }
    }

    /// Re-export one rank's figures as its `smg_engine_*` gauges, unless the rank is
    /// `verdict_excluded`.
    pub fn record_engine_rank_load(
        worker: &dyn Worker,
        model_id: &str,
        role: &'static str,
        load: &crate::worker::SchedulerLoadSnapshot,
    ) {
        if load.verdict_excluded {
            return;
        }
        let pd = load
            .disagg_mode
            .as_deref()
            .map(|mode| crate::worker::RankPdLoad {
                role: mode,
                kv_transfer_latency_ms: load.kv_transfer_latency_ms,
                kv_transfer_speed_gb_s: load.kv_transfer_speed_gb_s,
                prefill_queue_reqs: load.prefill_queue_reqs.map(i64::from),
                decode_queue_reqs: load.decode_queue_reqs.map(i64::from),
            });
        let view = RankMetricsView {
            num_running_reqs: i64::from(load.num_running_reqs),
            num_waiting_reqs: i64::from(load.num_waiting_reqs),
            num_waiting_uncached_tokens: i64::from(load.num_waiting_uncached_tokens),
            token_usage: load.token_usage,
            gen_throughput: load.gen_throughput,
            cache_hit_rate: load.cache_hit_rate,
            kv_capacity_tokens: (load.max_total_num_tokens > 0)
                .then_some(i64::from(load.max_total_num_tokens)),
            pd: pd.as_slice(),
        };
        Self::record_engine_rank_view(worker, model_id, role, load.dp_rank, &view);
    }

    fn record_engine_rank_view(
        worker: &dyn Worker,
        model_id: &str,
        role: &'static str,
        dp_rank: i32,
        view: &RankMetricsView<'_>,
    ) {
        let worker_url = worker.url();
        if let Some(kept) = worker.metric_handles().and_then(WorkerHandles::kept) {
            let mut kept_loads = kept.engine_loads.lock();
            let by_model = &mut *kept_loads;
            let rank = match by_model.get_mut(model_id) {
                Some(ranks) => Some(ranks.entry(dp_rank).or_default()),
                None => handles::engine_rank(by_model, model_id, dp_rank),
            };
            if let Some(rank) = rank {
                Self::set_engine_rank_gauges(Some(rank), worker_url, model_id, role, dp_rank, view);
                return;
            }
        }
        Self::set_engine_rank_gauges(None, worker_url, model_id, role, dp_rank, view);
    }

    fn set_engine_rank_gauges(
        mut rank: Option<&mut handles::EngineRankHandles>,
        worker_url: &str,
        model_id: &str,
        role: &'static str,
        dp_rank: i32,
        view: &RankMetricsView<'_>,
    ) {
        let mut unkept_core = None;
        let mut unkept_kv_capacity = None;
        let (core_slot, kv_capacity_slot) = match rank.as_deref_mut() {
            Some(rank) => (&mut rank.core, &mut rank.kv_capacity),
            None => (&mut unkept_core, &mut unkept_kv_capacity),
        };
        // A worker of another role at the URL is another registration, which drops the kept
        // handles: one that still names another role here is not this writer's.
        if core_slot
            .as_ref()
            .is_some_and(|core| !std::ptr::eq(core.registered, role) && core.role.as_ref() != role)
        {
            *core_slot = None;
            *kv_capacity_slot = None;
        }
        let mut labels = None;
        let core = core_slot.get_or_insert_with(|| {
            handles::EngineCoreHandles::new(
                handles::engine_labels(&mut labels, worker_url, model_id, dp_rank),
                role,
            )
        });
        core.running.set(view.num_running_reqs as f64);
        core.waiting.set(view.num_waiting_reqs as f64);
        core.waiting_uncached_tokens
            .set(view.num_waiting_uncached_tokens as f64);
        core.token_usage.set(view.token_usage);
        core.gen_throughput.set(view.gen_throughput);
        core.cache_hit_rate.set(view.cache_hit_rate);
        if let Some(capacity) = view.kv_capacity_tokens {
            kv_capacity_slot
                .get_or_insert_with(|| {
                    handles::engine_gauge(
                        "smg_engine_kv_capacity_tokens",
                        handles::engine_labels(&mut labels, worker_url, model_id, dp_rank),
                        &core.role,
                    )
                })
                .set(capacity as f64);
        }

        for pd_load in view.pd {
            if rank_pd_mask(pd_load) == 0 {
                continue;
            }
            let mut unkept_pd;
            let pd = match rank.as_deref_mut().and_then(|rank| rank.pd(pd_load.role)) {
                Some(kept) => kept,
                None => {
                    unkept_pd = handles::EnginePdHandles::new(pd_role_label(pd_load.role));
                    &mut unkept_pd
                }
            };
            for (slot, name, value) in [
                (
                    &mut pd.kv_transfer_latency,
                    "smg_engine_pd_kv_transfer_latency_ms",
                    pd_load.kv_transfer_latency_ms,
                ),
                (
                    &mut pd.kv_transfer_speed,
                    "smg_engine_pd_kv_transfer_speed_gb_s",
                    pd_load.kv_transfer_speed_gb_s,
                ),
                (
                    &mut pd.prefill_queue,
                    "smg_engine_pd_prefill_queue_reqs",
                    pd_load.prefill_queue_reqs.map(|n| n as f64),
                ),
                (
                    &mut pd.decode_queue,
                    "smg_engine_pd_decode_queue_reqs",
                    pd_load.decode_queue_reqs.map(|n| n as f64),
                ),
            ] {
                if let Some(value) = value {
                    slot.get_or_insert_with(|| {
                        handles::engine_pd_gauge(
                            name,
                            handles::engine_labels(&mut labels, worker_url, model_id, dp_rank),
                            &pd.role,
                        )
                    })
                    .set(value);
                }
            }
        }
    }

    /// A worker registered at `worker_url`: its series record again if the address was retired by
    /// an earlier removal.
    pub fn worker_registered(worker_url: &str) {
        let _registering = handles::REGISTRATION.lock();
        if series::installed().is_some_and(|store| store.activate(worker_url)) {
            handles::worker_set_changed();
        }
    }

    /// `worker` was replaced at `worker_url`: a later removal of the address also drops its writes
    /// until no handle holds it.
    pub fn worker_replaced(worker_url: &str, worker: Weak<dyn Worker>) {
        if let Some(store) = series::installed() {
            store.replaced(worker_url, worker);
        }
    }

    /// Drops the series labelled `worker_url`, whose registration was removed, and its later
    /// writes until the address registers again or no handle holds `worker`; also retires
    /// `worker`'s routing-key gauge (resetting it to zero on a plain recorder when previously
    /// published) until that handle is registered again.
    pub fn remove_worker_metrics(worker_url: &str, worker: Weak<dyn Worker>) {
        let store = series::installed();
        #[cfg(feature = "runtime")]
        if let Some(live) = worker.upgrade() {
            if let Some(state) = live.runtime_state() {
                state.retire_routing_key_metrics(store.is_none());
            }
        }
        if let Some(store) = store {
            store.retire(worker_url, worker);
        }
        handles::worker_set_changed();
        STRING_INTERNER.remove(worker_url);
    }

    /// Records `smg_pd_admission_window` for `worker` and marks its metric handles so
    /// plain-recorder cleanup resets only previously published gauges.
    pub fn set_pd_admission_window(worker: &dyn Worker, window: Option<u16>) {
        if let Some(handles) = worker.metric_handles() {
            handles.mark_pd_window_published();
        }
        let label = intern_string(worker.url());
        gauge!(PD_ADMISSION_WINDOW, "worker" => label).set(window.map_or(0.0, f64::from));
    }

    /// Drops `smg_pd_admission_window` from the per-worker series store, or resets it to zero on a
    /// plain recorder when `worker` previously published a window gauge.
    pub(crate) fn clear_pd_admission_window(worker: &dyn Worker, remove_from_series: bool) {
        let store = series::installed().map(Arc::as_ref);
        if remove_from_series || store.is_none() {
            Self::clear_pd_admission_window_with(worker, store);
        }
    }

    /// Transfers the `smg_pd_admission_window` published flag across a same-URL Decode-to-Decode
    /// replacement so plain-recorder removal resets the gauge even before republication runs.
    pub(crate) fn carry_pd_admission_window_published(old: &dyn Worker, new: &dyn Worker) {
        if old
            .metric_handles()
            .is_some_and(WorkerHandles::take_pd_window_published)
        {
            if let Some(handles) = new.metric_handles() {
                handles.mark_pd_window_published();
            }
        }
    }

    fn clear_pd_admission_window_with(worker: &dyn Worker, store: Option<&series::WorkerSeries>) {
        let published = worker
            .metric_handles()
            .is_some_and(WorkerHandles::take_pd_window_published);
        if let Some(store) = store {
            store.remove_gauge(PD_ADMISSION_WINDOW, worker.url());
        } else if published {
            gauge!(PD_ADMISSION_WINDOW, "worker" => worker.url().to_owned()).set(0.0);
        }
    }

    /// Callers pass an existing `Arc<str>` URL label so clearing never re-interns a removed
    /// worker's URL.
    pub(crate) fn clear_engine_rank_gauges(
        worker_url: &Arc<str>,
        model: &Arc<str>,
        dp_rank: i32,
        role: &'static str,
        core: bool,
        capacity: bool,
    ) {
        let dp_rank = rank_label(dp_rank);
        if core {
            for name in [
                "smg_engine_running_requests",
                "smg_engine_waiting_requests",
                "smg_engine_waiting_uncached_tokens",
                "smg_engine_token_usage",
                "smg_engine_gen_throughput",
                "smg_engine_cache_hit_rate",
            ] {
                gauge!(
                    name,
                    "worker" => Arc::clone(worker_url),
                    "model" => Arc::clone(model),
                    "dp_rank" => Arc::clone(&dp_rank),
                    "role" => role,
                )
                .set(-1.0);
            }
        }
        if capacity {
            gauge!(
                "smg_engine_kv_capacity_tokens",
                "worker" => Arc::clone(worker_url),
                "model" => Arc::clone(model),
                "dp_rank" => dp_rank,
                "role" => role,
            )
            .set(-1.0);
        }
    }

    pub(crate) fn clear_engine_pd_gauges(
        worker_url: &Arc<str>,
        role: &Arc<str>,
        dp_rank: i32,
        mask: u8,
    ) {
        let dp_rank = rank_label(dp_rank);
        for (bit, name) in [
            "smg_engine_pd_kv_transfer_latency_ms",
            "smg_engine_pd_kv_transfer_speed_gb_s",
            "smg_engine_pd_prefill_queue_reqs",
            "smg_engine_pd_decode_queue_reqs",
        ]
        .into_iter()
        .enumerate()
        {
            if mask & (1 << bit) != 0 {
                gauge!(
                    name,
                    "worker" => Arc::clone(worker_url),
                    "role" => Arc::clone(role),
                    "dp_rank" => Arc::clone(&dp_rank),
                )
                .set(-1.0);
            }
        }
    }
}

struct RankMetricsView<'a> {
    num_running_reqs: i64,
    num_waiting_reqs: i64,
    num_waiting_uncached_tokens: i64,
    token_usage: f64,
    gen_throughput: f64,
    cache_hit_rate: f64,
    kv_capacity_tokens: Option<i64>,
    pd: &'a [crate::worker::RankPdLoad<'a>],
}

fn pd_bitmask(present: [bool; 4]) -> u8 {
    u8::from(present[0])
        | (u8::from(present[1]) << 1)
        | (u8::from(present[2]) << 2)
        | (u8::from(present[3]) << 3)
}

pub(crate) fn engine_pd_mask(load: &crate::worker::SchedulerLoadSnapshot) -> u8 {
    pd_bitmask([
        load.kv_transfer_latency_ms.is_some(),
        load.kv_transfer_speed_gb_s.is_some(),
        load.prefill_queue_reqs.is_some(),
        load.decode_queue_reqs.is_some(),
    ])
}

pub(crate) fn rank_pd_mask(pd: &crate::worker::RankPdLoad<'_>) -> u8 {
    pd_bitmask([
        pd.kv_transfer_latency_ms.is_some(),
        pd.kv_transfer_speed_gb_s.is_some(),
        pd.prefill_queue_reqs.is_some(),
        pd.decode_queue_reqs.is_some(),
    ])
}

/// `null` is the engines' own spelling of a worker that is neither prefill nor decode.
pub fn registered_engine_role(worker_type: crate::worker::WorkerType) -> &'static str {
    match worker_type {
        crate::worker::WorkerType::Prefill => "prefill",
        crate::worker::WorkerType::Decode => "decode",
        crate::worker::WorkerType::Regular | crate::worker::WorkerType::Encode => "null",
    }
}

#[cfg(test)]
mod tests;
