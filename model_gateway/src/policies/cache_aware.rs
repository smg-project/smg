// Routes by cache affinity; a pick loaded well past the pool's mean spills to LeastLoad's
// expected-wait winner. max_tree_size bounds the sum across cache namespaces.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
#[cfg(test)]
use kv_index::PLACEMENT_HOLDER_CAP;
use kv_index::{
    compute_request_content_hashes, request_prefix_hashes,
    salt::{
        content_hash_with_seed, request_content_hashes_with_media, request_content_hashes_with_seed,
    },
    ContentHash, ModelPlacements, ModelTrees, OverlapScores, TenantId, TokenTree, Tree, XXH3_SEED,
};
use parking_lot::RwLock;
use rand::RngExt;
use serde::{Deserialize, Serialize};
use smg_grand_central::engine::{CacheIndex, TokenPadSpan, TEXT_BYTES_PER_TOKEN};
use smg_worker::{
    health::liveness,
    identity::{
        basic::{RuntimeType, Worker},
        endpoint::Endpoint,
    },
    load::state::{LoadReceiver, LoadSnapshot},
    worker::WorkerLoadResponse,
};
use tracing::{debug, error, warn};

#[cfg(test)]
use super::TEXT_MARKER_LEN;
use super::{
    cost::{
        self, CandidateInputs, OptimisticAccounting, Pick, RequestInputs, WorkerSelectionPolicy,
    },
    least_load::DEFAULT_MEAN_PREFILL_TOKENS,
    normalize_model_key,
    selection_tag::{self, PickClass},
    utils::PeriodicTask,
    CacheAwareConfig, CacheNamespace, LeastLoadPolicy, LoadBalancingPolicy, NamedList,
    SelectWorkerInfo, WorkerRole,
};
use crate::{
    config::CacheIndexKind,
    mesh::adapters::tree_sync::{RepairEntry, TreeDelta, TreeRepairPage, TreeSyncAdapter},
    observability::{cache_trace, metrics::Metrics},
    policies::kv_index::{event_monitor::KvEventMonitor, index_backend::KvIndex},
};

const WARMUP_MISS_BLOCKS: f64 = 4.0;

const DIVERT_SHALLOW_SHARE: f64 = 0.5;

const DIVERT_WINDOW_MS: u64 = 2_000;

const FLEET_SAMPLE: usize = 16;

const POOL_TABLE_REFRESH_MS: u64 = 1_000;

const POOL_TABLES_KEPT: usize = 8;

const MIN_ABSOLUTE_MARGIN: f64 = 4.0;

/// Pushed load streams heartbeat at 1 s backing off to 5 s when idle; 6 s keeps idle peers as spill
/// baselines while rejecting 10 s HTTP polls and failed-fetch carry-over.
const SPILL_REPORT_MAX_AGE: Duration = Duration::from_secs(6);

#[derive(Clone, Copy)]
struct ReportedPoolSummary {
    avg_load: f64,
    count: usize,
    min_backlog: u64,
    all_reported: bool,
}

#[derive(Clone, Copy)]
struct SpillPoolContext<'a> {
    loads: Option<(&'a LoadSnapshot, Instant)>,
    avg_local_load: f64,
    reported: Option<ReportedPoolSummary>,
    sampled_indices: Option<&'a [usize]>,
}

impl<'a> SpillPoolContext<'a> {
    #[cfg(test)]
    fn dark(avg_local_load: f64) -> Self {
        Self {
            loads: None,
            avg_local_load,
            reported: None,
            sampled_indices: None,
        }
    }

    #[inline]
    fn snapshot(self) -> Option<&'a LoadSnapshot> {
        self.loads.map(|(loads, _)| loads)
    }

    #[inline]
    fn all_reported(self) -> bool {
        self.reported.is_some_and(|r| r.all_reported)
    }

    #[inline]
    fn summary_avg_load(self) -> f64 {
        self.reported
            .filter(|r| r.all_reported)
            .map_or(self.avg_local_load, |r| r.avg_load)
    }

    #[inline]
    fn fresh_load(self, worker: &Arc<dyn Worker>) -> Option<FreshRankLoad> {
        self.loads
            .and_then(|(loads, now)| fresh_rank_load_for(loads, now, worker, false))
    }

    #[inline]
    fn adjusted_avg_reported_load(
        self,
        idx: usize,
        local: usize,
        fresh: FreshRankLoad,
        eff: usize,
    ) -> Option<f64> {
        let r = self.reported?;
        let baseline = fresh.effective_load(local, 0.0);
        if fresh.all_fresh
            && eff < baseline
            && self
                .sampled_indices
                .is_none_or(|sample| sample.binary_search(&idx).is_ok())
        {
            Some((r.avg_load - (baseline - eff) as f64 / r.count as f64).max(0.0))
        } else {
            Some(r.avg_load)
        }
    }
}

struct SpillAccumulator {
    local_sum: usize,
    reported_sum: usize,
    reported_count: usize,
    min_backlog: u64,
}

impl SpillAccumulator {
    fn new() -> Self {
        Self {
            local_sum: 0,
            reported_sum: 0,
            reported_count: 0,
            min_backlog: u64::MAX,
        }
    }

    #[inline(always)]
    fn observe(
        &mut self,
        worker: &Arc<dyn Worker>,
        local: usize,
        loads: Option<(&LoadSnapshot, Instant)>,
    ) {
        self.local_sum += local;
        if let Some(fresh) = loads.and_then(|(s, now)| fresh_rank_load_for(s, now, worker, true)) {
            self.reported_sum += fresh.effective_load(local, 0.0);
            self.min_backlog = self.min_backlog.min(fresh.backlog(local));
            self.reported_count += 1;
        }
    }

    fn finish<'a>(
        self,
        eligible_count: usize,
        loads: Option<(&'a LoadSnapshot, Instant)>,
        sampled_indices: Option<&'a [usize]>,
    ) -> SpillPoolContext<'a> {
        SpillPoolContext {
            loads,
            avg_local_load: self.local_sum as f64 / eligible_count as f64,
            reported: (self.reported_count > 0).then(|| ReportedPoolSummary {
                avg_load: self.reported_sum as f64 / self.reported_count as f64,
                count: self.reported_count,
                min_backlog: self.min_backlog,
                all_reported: self.reported_count == eligible_count,
            }),
            sampled_indices,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreshRankLoad {
    running_reqs: u64,
    waiting_reqs: u64,
    queued_tokens: u64,
    local_at_sample: Option<usize>,
    all_fresh: bool,
}

impl FreshRankLoad {
    #[inline]
    fn reported_requests(self) -> usize {
        usize::try_from(self.running_reqs.saturating_add(self.waiting_reqs)).unwrap_or(usize::MAX)
    }

    #[inline]
    fn local_growth(self, local: usize) -> usize {
        self.local_at_sample
            .map_or(0, |baseline| local.saturating_sub(baseline))
    }

    #[inline]
    fn effective_load(self, local: usize, held_tokens: f64) -> usize {
        let reported = if self.all_fresh
            && held_tokens > 0.0
            && self.waiting_reqs > 0
            && (self.queued_tokens as f64) <= held_tokens
        {
            usize::try_from(self.running_reqs).unwrap_or(usize::MAX)
        } else {
            self.reported_requests()
        };
        local.max(reported.saturating_add(self.local_growth(local)))
    }

    #[inline]
    fn backlog(self, local: usize) -> u64 {
        let unaccounted = local
            .saturating_sub(self.reported_requests())
            .max(self.local_growth(local)) as u64;
        self.queued_tokens
            .saturating_add(unaccounted.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS)))
    }
}

/// Must match `LeastLoadPolicy::queued_tokens`: positive `waiting_uncached_tokens` wins, else
/// `waiting_reqs * DEFAULT_MEAN_PREFILL_TOKENS`.
#[inline]
fn resolve_worker_queued_tokens(waiting_reqs: u64, waiting_tokens: u64) -> u64 {
    if waiting_tokens > 0 {
        waiting_tokens
    } else {
        waiting_reqs.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS))
    }
}

fn fresh_rank_load(
    report: &WorkerLoadResponse,
    local_at_sample: Option<usize>,
    now: Instant,
    fallback: Instant,
    rank_fresh_at: Option<&[Option<Instant>]>,
    max_age: Duration,
    require_complete: bool,
) -> Option<FreshRankLoad> {
    let is_dp = report.ranks_are_dp_ranks();
    if report.loads.is_empty() || (require_complete && (!is_dp || !report.lists_every_rank())) {
        return None;
    }
    let pos_u64 = |v: i32| u64::from(v.max(0).cast_unsigned());
    let mut fresh_count = 0usize;
    let mut running_reqs = 0u64;
    let mut waiting_reqs = 0u64;
    let mut waiting_tokens = 0u64;
    // Rollups resolve queued tokens per downstream worker so one token-reporting worker never masks
    // a reqs-only one.
    let mut per_worker: Option<rustc_hash::FxHashMap<Option<&str>, (u64, u64)>> =
        (!is_dp).then(rustc_hash::FxHashMap::default);

    for (i, rank) in report.loads.iter().enumerate() {
        let at = rank_fresh_at
            .and_then(|fresh| fresh.get(i).copied().flatten())
            .or(rank.sampled_at)
            .unwrap_or(fallback);
        if now.saturating_duration_since(at) > max_age {
            if require_complete {
                return None;
            }
            continue;
        }
        fresh_count += 1;
        let rank_waiting = pos_u64(rank.num_waiting_reqs);
        let rank_tokens = pos_u64(rank.num_waiting_uncached_tokens);
        running_reqs = running_reqs.saturating_add(pos_u64(rank.num_running_reqs));
        waiting_reqs = waiting_reqs.saturating_add(rank_waiting);
        if let Some(map) = &mut per_worker {
            let entry = map.entry(rank.worker.as_deref()).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(rank_waiting);
            entry.1 = entry.1.saturating_add(rank_tokens);
        } else {
            waiting_tokens = waiting_tokens.saturating_add(rank_tokens);
        }
    }
    if fresh_count == 0 {
        return None;
    }
    let queued_tokens = match per_worker {
        Some(map) => map.into_values().fold(0u64, |acc, (reqs, tokens)| {
            acc.saturating_add(resolve_worker_queued_tokens(reqs, tokens))
        }),
        None => resolve_worker_queued_tokens(waiting_reqs, waiting_tokens),
    };
    Some(FreshRankLoad {
        running_reqs,
        waiting_reqs,
        queued_tokens,
        local_at_sample,
        all_fresh: is_dp && fresh_count == report.loads.len() && report.lists_every_rank(),
    })
}

#[inline]
fn fresh_rank_load_for(
    loads: &LoadSnapshot,
    now: Instant,
    worker: &Arc<dyn Worker>,
    require_complete: bool,
) -> Option<FreshRankLoad> {
    let (report, sampled_at, local_at_sample, rank_fresh_at) =
        loads.report_fresh_for_worker(worker)?;
    fresh_rank_load(
        report,
        local_at_sample,
        now,
        sampled_at,
        rank_fresh_at,
        SPILL_REPORT_MAX_AGE,
        require_complete,
    )
}

#[inline]
fn over_queue_gate(queued_tokens: u64, min_backlog: u64, held_tokens: f64) -> bool {
    queued_tokens > min_backlog
        && (queued_tokens - min_backlog) as f64
            > held_tokens.max(f64::from(DEFAULT_MEAN_PREFILL_TOKENS))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixUnit {
    Tokens,
    Bytes,
}

impl PrefixUnit {
    /// `units` of this kind in tokens: UTF-8 bytes at [`TEXT_BYTES_PER_TOKEN`]
    /// a token, matching `smg_grand_central`'s untokenized text sizing.
    fn tokens(self, units: f64) -> f64 {
        match self {
            Self::Tokens => units,
            Self::Bytes => units / f64::from(TEXT_BYTES_PER_TOKEN),
        }
    }
}

#[derive(Debug)]
pub struct CacheAwarePolicy {
    config: CacheAwareConfig,
    load_scorer: LeastLoadPolicy,
    selection: WorkerSelectionPolicy,
    accounting: Option<OptimisticAccounting>,
    trees: Arc<ModelTrees>,
    _eviction_task: Option<PeriodicTask>,
    kv_monitor: RwLock<Option<Arc<KvEventMonitor>>>,
    has_load_rx: AtomicBool,
    load_rx: RwLock<Option<LoadReceiver>>,
    warmup_misses: AtomicU64,
    divert_hits: AtomicU64,
    divert_shallow_seen: AtomicBool,
    pool_tables: ArcSwap<Vec<Arc<WorkersTable>>>,
    named_tables: ArcSwap<Vec<Arc<NamedTable>>>,
    misplaced: AtomicU64,
    pool_table_building: AtomicBool,
    mesh_attached: AtomicBool,
    mesh_tree_sync: RwLock<Option<Arc<TreeSyncAdapter>>>,
    placement_index: Arc<ModelPlacements>,
}

impl From<CacheNamespace> for [u32; 2] {
    fn from(namespace: CacheNamespace) -> Self {
        namespace.token_marker()
    }
}

fn hash_token_head(namespace: Option<CacheNamespace>, head: &[u32]) -> u64 {
    kv_index::hash_token_head(namespace, head)
}

fn string_tree_totals(tree: &Tree) -> (usize, usize) {
    let counts = tree.get_tenant_char_count();
    (counts.values().sum(), counts.len())
}

fn token_tree_totals(tree: &TokenTree) -> (usize, usize) {
    let counts = tree.get_tenant_token_counts();
    (counts.values().sum(), counts.len())
}

pub(super) fn evict_trees(trees: &ModelTrees, max_tree_size: usize) {
    let mut total_size: usize = 0;
    let mut string_hashed: usize = 0;
    trees.evict_string_trees(max_tree_size, |model_id, tree| {
        let (size, tenants) = string_tree_totals(tree);
        total_size += size;
        string_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_chars(model_id, size);
        Metrics::set_cache_tree_tenants(model_id, "string", tenants);

        debug!(
            "String tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    let mut total_tokens: usize = 0;
    let mut token_hashed: usize = 0;
    trees.evict_token_trees(max_tree_size, |model_id, tree| {
        let (tokens, tenants) = token_tree_totals(tree);
        total_tokens += tokens;
        token_hashed += tree.hashed_paths();
        Metrics::set_cache_tree_tokens(model_id, tokens);
        Metrics::set_cache_tree_tenants(model_id, "token", tenants);

        debug!(
            "Token tree eviction completed for model {}, max_size: {}",
            model_id, max_tree_size
        );
    });
    // DO NOT call tree.snapshot() here: it clones all edge text every cycle.
    tracing::info!(
        "Tree memory: string_trees={} models / {} chars with 1024 a node / {} hashed paths, \
         token_trees={} models / {} tokens / {} hashed paths",
        trees.string_tree_count(),
        total_size,
        string_hashed,
        trees.token_tree_count(),
        total_tokens,
        token_hashed,
    );
}

impl CacheAwarePolicy {
    pub fn new() -> Self {
        Self::with_config(CacheAwareConfig::default())
    }

    pub fn with_config(mut config: CacheAwareConfig) -> Self {
        // Deepest-first probing assumes sorted, deduped, non-zero boundaries.
        config.cache_boundaries.retain(|&p| p > 0);
        config.cache_boundaries.sort_unstable();
        config.cache_boundaries.dedup();

        let trees = Arc::new(ModelTrees::new(config.block_size));
        let placement_index = Arc::new(ModelPlacements::new());

        let eviction_task = if config.cache_index == CacheIndexKind::Hash {
            (config.eviction_interval_secs > 0).then(|| {
                let placement_clone = Arc::clone(&placement_index);
                let ttl = Duration::from_secs(config.cache_ttl_secs);
                PeriodicTask::spawn(config.eviction_interval_secs, "PlacementSweep", move || {
                    Self::sweep_placement_index(&placement_clone, ttl, Instant::now());
                })
            })
        } else if config.eviction_interval_secs > 0 {
            let trees_clone = Arc::clone(&trees);
            let max_tree_size = config.max_tree_size;

            Some(PeriodicTask::spawn(
                config.eviction_interval_secs,
                "Eviction",
                move || evict_trees(&trees_clone, max_tree_size),
            ))
        } else {
            None
        };

        let selection_policy_name = config
            .selection_policy
            .as_deref()
            .unwrap_or(cost::DEFAULT_POLICY);
        let selection = cost::build(selection_policy_name, config.selection_temperature)
            .unwrap_or_else(|err| {
                error!(%err, "Invalid selection policy; using {}", cost::DEFAULT_POLICY);
                cost::default_policy(config.selection_temperature)
            });
        let accounting = (config.selection_accounting_ttl_ms > 0).then(|| {
            OptimisticAccounting::new(Duration::from_millis(config.selection_accounting_ttl_ms))
        });

        Self {
            config,
            load_scorer: LeastLoadPolicy::new(),
            selection,
            accounting,
            trees,
            _eviction_task: eviction_task,
            kv_monitor: RwLock::new(None),
            has_load_rx: AtomicBool::new(false),
            load_rx: RwLock::new(None),
            warmup_misses: AtomicU64::new(0),
            divert_hits: AtomicU64::new(0),
            divert_shallow_seen: AtomicBool::new(false),
            pool_tables: ArcSwap::from_pointee(Vec::new()),
            named_tables: ArcSwap::from_pointee(Vec::new()),
            misplaced: AtomicU64::new(0),
            pool_table_building: AtomicBool::new(false),
            mesh_attached: AtomicBool::new(false),
            mesh_tree_sync: RwLock::new(None),
            placement_index,
        }
    }

    #[cfg(test)]
    pub fn set_mesh_attached_for_test(&self, attached: bool) {
        self.mesh_attached.store(attached, Ordering::Relaxed);
    }

    fn mesh_attached(&self) -> bool {
        self.mesh_attached.load(Ordering::Relaxed)
    }

    #[inline]
    fn keyed_tokens<'a>(
        &self,
        info: &SelectWorkerInfo,
        tokens: &'a [u32],
    ) -> (Cow<'a, [u32]>, usize) {
        let page_size = self.config.block_size.max(1);
        if info.role == WorkerRole::Prefill {
            if let Ok(Some((marked, marker_len))) = PREFILL_IMAGE_PREFIX.try_with(|prefix| {
                keyed_prefill_tokens(info.cache_namespace, tokens, prefix, page_size)
            }) {
                return (Cow::Owned(marked), marker_len);
            }
        }
        CacheNamespace::keyed_tokens(info.cache_namespace, tokens, page_size)
    }

    #[inline]
    pub(crate) fn keyed_text<'a>(info: &SelectWorkerInfo, text: &'a str) -> (Cow<'a, str>, usize) {
        CacheNamespace::keyed_text(info.cache_namespace, text)
    }

    #[inline]
    fn placement_tokens<'a>(info: &SelectWorkerInfo<'a>) -> Option<&'a [u32]> {
        match info.cache_namespace {
            Some(_) => info.tokens,
            None => info.tokens.map(CacheNamespace::unpartitioned_tokens),
        }
    }

    /// The engines fold the LoRA name and cache salt into their block hashes, so a namespaced
    /// request is hashed under the same seed.
    #[inline]
    fn event_content_hashes(
        info: &SelectWorkerInfo,
        tokens: &[u32],
        block_size: usize,
        dialect: KvMediaDialect,
    ) -> Vec<ContentHash> {
        let seed = info
            .cache_namespace
            .map_or(XXH3_SEED, CacheNamespace::event_seed);
        match dialect {
            KvMediaDialect::VllmExtraKeys if !info.media_spans.is_empty() => {
                request_content_hashes_with_media(tokens, block_size, seed, info.media_spans)
            }
            KvMediaDialect::TokenSpeedPadded if !info.tokenspeed_pads.is_empty() => {
                tokenspeed_padded_content_hashes(tokens, block_size, seed, info.tokenspeed_pads)
            }
            _ => match info.cache_namespace {
                Some(namespace) => {
                    request_content_hashes_with_seed(tokens, block_size, namespace.event_seed())
                }
                None => compute_request_content_hashes(tokens, block_size),
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn config_for_test(&self) -> &CacheAwareConfig {
        &self.config
    }

    #[cfg(test)]
    pub(crate) fn kv_event_monitor_is_set_for_test(&self) -> bool {
        self.kv_monitor.read().is_some()
    }

    #[cfg(test)]
    pub fn mesh_attached_for_test(&self) -> bool {
        self.mesh_attached()
    }

    /// Attach the mesh outbound bridge and raise the mesh flag in one atomic step; pass `None` to
    /// detach and lower it.
    pub fn set_mesh_tree_sync(&self, adapter: Option<Arc<TreeSyncAdapter>>) {
        let attached = adapter.is_some();
        let mut guard = self.mesh_tree_sync.write();
        *guard = adapter;
        // Stored under the guard, so a reader holding the lock sees the flag match the adapter.
        self.mesh_attached.store(attached, Ordering::Relaxed);
    }

    /// Publish one local tree change to the mesh outbound buffer.
    /// No-op when no adapter is attached — cheap check on the hot path.
    /// The `Arc` is cloned out before invoking `on_local_insert` so the
    /// adapter callback never runs under our read lock (avoids a future
    /// deadlock if the adapter path ever wants to write back into any
    /// policy state).
    fn sync_local_insert(&self, model_id: &str, delta: TreeDelta) {
        let adapter = self.mesh_tree_sync.read().as_ref().map(Arc::clone);
        if let Some(adapter) = adapter {
            adapter.on_local_insert(model_id, delta);
        }
    }

    /// Set the KV event monitor, or clear it with `None`; callable at any time after construction.
    pub fn set_kv_event_monitor(&self, monitor: Option<Arc<KvEventMonitor>>) {
        *self.kv_monitor.write() = monitor;
    }

    #[cfg(test)]
    pub(crate) fn has_load_receiver_for_test(&self) -> bool {
        self.load_rx.read().is_some()
    }

    #[cfg(test)]
    pub(crate) fn tree_tenants_for_test(&self, model_id: &str) -> Vec<String> {
        let mut tenants: Vec<String> = self
            .trees
            .string_tree(normalize_model_key(model_id))
            .map(|tree| tree.get_tenant_char_count().into_keys().collect())
            .unwrap_or_default();
        tenants.sort();
        tenants
    }

    fn active_load_snapshot(&self) -> Option<Arc<LoadSnapshot>> {
        if !self.has_load_rx.load(Ordering::Acquire) {
            return None;
        }
        let snapshot = {
            let guard = self.load_rx.read();
            let snapshot = guard.as_ref()?.borrow().clone();
            snapshot
        };
        (!snapshot.is_empty()).then_some(snapshot)
    }

    fn is_kv_imbalanced(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        loads: Option<&LoadSnapshot>,
    ) -> bool {
        if !self.kv_pressure_gate_configured() {
            return false;
        }

        if let Some((min_usage, max_usage)) =
            Self::backend_token_usage_bounds(workers, healthy_indices, loads)
        {
            if max_usage > f64::from(self.config.overload_token_usage_threshold) {
                return true;
            }
            if max_usage - min_usage > f64::from(self.config.balance_token_usage_threshold) {
                return true;
            }
        }
        false
    }

    fn backend_token_usage_bounds(
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        loads: Option<&LoadSnapshot>,
    ) -> Option<(f64, f64)> {
        let loads = loads?;
        let mut bounds: Option<(f64, f64)> = None;
        for &idx in healthy_indices {
            if let Some(load) = loads.get(workers[idx].url()) {
                let usage = load.effective_kv_pressure();
                bounds = Some(match bounds {
                    Some((min, max)) => (min.min(usage), max.max(usage)),
                    None => (usage, usage),
                });
            }
        }
        bounds
    }

    /// Give each worker a root in its model's string and token trees, so they route to it before
    /// it has served a request; a no-op under the hash cache index.
    pub fn init_workers(&self, workers: &[Arc<dyn Worker>]) {
        for worker in workers {
            self.add_worker(worker.as_ref());
        }
    }

    /// Give one worker a root in its model's string and token trees; a no-op under the hash index.
    pub fn add_worker(&self, worker: &dyn Worker) {
        if self.config.cache_index == CacheIndexKind::Hash {
            return;
        }
        let tree_key = normalize_model_key(worker.model_id());
        self.trees.add_tenant(tree_key, worker.url());
    }

    pub fn remove_worker(&self, worker: &dyn Worker) {
        self.remove_worker_by_url(worker.url());
    }

    /// A removed worker's tenant count never grows again, so size-based eviction alone would retain
    /// its subtree forever.
    pub fn remove_worker_by_url(&self, url: &str) {
        self.load_scorer.remove_worker(url);
        self.clear_worker_cache(url);
    }

    pub(crate) fn clear_worker_cache(&self, url: &str) {
        let tenant: TenantId = Arc::from(url);
        self.trees.remove_tenant(&tenant);
        self.placement_index.remove_worker(url);
        if let Some(accounting) = &self.accounting {
            accounting.clear_predictions(url);
        }
    }

    #[cfg(test)]
    pub(crate) fn string_tree(&self, model_id: &str) -> Option<Arc<Tree>> {
        self.trees.string_tree(normalize_model_key(model_id))
    }

    pub(crate) fn remove_workers_from_model(&self, model_id: &str, worker_urls: &HashSet<String>) {
        let model_id = normalize_model_key(model_id);
        let tenants: Vec<TenantId> = worker_urls
            .iter()
            .map(|worker_url| TenantId::from(worker_url.as_str()))
            .collect();
        self.trees.remove_tenants_from_model(model_id, &tenants);
        self.placement_index
            .remove_workers_from_model(model_id, worker_urls);
    }

    #[cfg(test)]
    pub(crate) fn evict_cache(&self, max_size: usize) {
        self.trees.evict_string_trees(max_size, |model_id, _| {
            debug!(
                "String tree eviction for model {}, max_size: {}",
                model_id, max_size
            );
        });
        self.trees.evict_token_trees(max_size, |model_id, _| {
            debug!(
                "Token tree eviction for model {}, max_size: {}",
                model_id, max_size
            );
        });
    }

    /// Select the expected-wait worker (used when KV pressure abandons
    /// affinity), then record only that final dispatch in the local tree.
    /// Handles requests routed by token ids and requests routed by text.
    fn select_worker_fallback(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        healthy_indices: &[usize],
        model_id: &str,
    ) -> Option<usize> {
        let selected = self.select_expected_wait(workers, healthy_indices, info)?;
        let worker_url = workers[selected].url();

        if let Some(tokens) = info.tokens {
            let (keyed, _marker_len) = self.keyed_tokens(info, tokens);
            let tokens: &[u32] = &keyed;
            let tree = self.trees.token_tree(model_id);
            if let Some(tree) = tree {
                let aligned = tree.aligned_len(tokens.len());
                if self.mesh_attached() && aligned > 0 {
                    tree.insert_tokens_with_hash(
                        tokens,
                        worker_url,
                        kv_index::hash_token_path(&tokens[..aligned]),
                    );
                } else {
                    tree.insert_tokens(tokens, worker_url);
                }
            }
        } else if let Some(text) = info.request_text {
            let (keyed, _marker_len) = Self::keyed_text(info, text);
            let text: &str = &keyed;
            let tree = self.trees.string_tree(model_id);

            if let Some(tree) = tree {
                // The empty text ends at the root, which no hash names.
                if self.mesh_attached() && !text.is_empty() {
                    tree.insert_text_with_hash(text, worker_url, kv_index::hash_node_path(text));
                } else {
                    tree.insert_text(text, worker_url);
                }
            } else {
                debug!(
                    "Warning: No string tree found for model '{}', skipping cache update",
                    model_id
                );
            }
        }

        debug!(
            branch = "kv_pressure_expected_wait",
            worker = workers[selected].redacted_url(),
            model_id,
            "Cache-aware selection"
        );
        Some(selected)
    }
}

/// Which local tree, string or token, a hash query targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TreeKind {
    String,
    Token,
}

/// What the policy exposes to the mesh for applying remote tenant inserts to its local trees.
pub trait TreeHandle: Send + Sync + std::fmt::Debug {
    /// Returns `false` when the path was evicted or never seen; the caller is expected to request
    /// repair from a peer.
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool;

    /// Returns `None` if no tree exists locally for that model.
    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>>;

    /// Returns the number of entries applied (mismatched variants are skipped); idempotent for the
    /// same page.
    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize;
}

impl TreeHandle for CacheAwarePolicy {
    fn apply_known_remote_insert(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
        node_hash: u64,
        worker_url: &str,
    ) -> bool {
        // Normalize empty to UNKNOWN_MODEL_ID so lookups match the key every insert site uses.
        let model_id = normalize_model_key(model_id);
        match tree_kind {
            TreeKind::String => {
                let tree = self.trees.string_tree(model_id);
                tree.is_some_and(|tree| tree.insert_tenant_by_hash(node_hash, worker_url))
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree(model_id);
                tree.is_some_and(|tree| tree.insert_tenant_by_hash(node_hash, worker_url))
            }
        }
    }

    fn open_repair_stream(
        &self,
        model_id: &str,
        tree_kind: TreeKind,
    ) -> Option<Box<dyn Iterator<Item = RepairEntry> + Send>> {
        let model_id = normalize_model_key(model_id);
        match tree_kind {
            TreeKind::String => {
                let tree = self.trees.string_tree(model_id)?;
                Some(Box::new(tree.iter_entries().map(|(path, tenants)| {
                    RepairEntry::String { path, tenants }
                })))
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree(model_id)?;
                Some(Box::new(tree.iter_entries().map(|(tokens, tenants)| {
                    RepairEntry::Token { tokens, tenants }
                })))
            }
        }
    }

    fn apply_repair_page(&self, page: &TreeRepairPage) -> usize {
        let model_id = normalize_model_key(&page.model_id);
        let mut applied: usize = 0;
        match page.tree_kind {
            TreeKind::String => {
                let tree = self.trees.string_tree_or_new(model_id);
                for entry in &page.entries {
                    match entry {
                        RepairEntry::String { path, tenants } => {
                            // The path rides with its hash, so a later delta
                            // that names it resolves to this node; a node this
                            // gateway named from its own request keeps that hash
                            // (a repair fills, it never displaces).
                            let path_hash = kv_index::hash_node_path(path);
                            for (tenant, _epoch) in tenants {
                                tree.insert_text_with_hash_unless_named(path, tenant, path_hash);
                            }
                            applied += 1;
                        }
                        RepairEntry::Token { .. } => {
                            warn!(
                                model_id,
                                session_id = %page.session_id,
                                page_index = page.page_index,
                                "RepairEntry variant mismatch: page kind=String but entry kind=Token; skipping",
                            );
                        }
                    }
                }
            }
            TreeKind::Token => {
                let tree = self.trees.token_tree_or_new(model_id);
                for entry in &page.entries {
                    match entry {
                        RepairEntry::Token { tokens, tenants } => {
                            // A request names the sequence it routed, a repair
                            // the page-aligned path the tree holds: the node
                            // keeps the hash this gateway recorded itself and the
                            // repair fills the rest.
                            let path_hash = kv_index::hash_token_path(tokens);
                            for (tenant, _epoch) in tenants {
                                tree.insert_tokens_with_hash_unless_named(
                                    tokens, tenant, path_hash,
                                );
                            }
                            applied += 1;
                        }
                        RepairEntry::String { .. } => {
                            warn!(
                                model_id,
                                session_id = %page.session_id,
                                page_index = page.page_index,
                                "RepairEntry variant mismatch: page kind=Token but entry kind=String; skipping",
                            );
                        }
                    }
                }
            }
        }
        applied
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvMediaDialect {
    Plain,
    VllmExtraKeys,
    TokenSpeedPadded,
}

impl KvMediaDialect {
    const PLAIN_BIT: u8 = 1 << 0;
    const VLLM_BIT: u8 = 1 << 1;
    const TOKENSPEED_BIT: u8 = 1 << 2;

    const fn of(runtime: RuntimeType) -> Self {
        match runtime {
            RuntimeType::Vllm => Self::VllmExtraKeys,
            RuntimeType::TokenSpeed => Self::TokenSpeedPadded,
            RuntimeType::Sglang
            | RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::Generic
            | RuntimeType::External
            | RuntimeType::Unspecified => Self::Plain,
        }
    }

    const fn bit(self) -> u8 {
        match self {
            Self::Plain => Self::PLAIN_BIT,
            Self::VllmExtraKeys => Self::VLLM_BIT,
            Self::TokenSpeedPadded => Self::TOKENSPEED_BIT,
        }
    }

    fn effective(runtime: RuntimeType, info: &SelectWorkerInfo) -> Self {
        match Self::of(runtime) {
            Self::VllmExtraKeys if !info.media_spans.is_empty() => Self::VllmExtraKeys,
            Self::TokenSpeedPadded if !info.tokenspeed_pads.is_empty() => Self::TokenSpeedPadded,
            _ => Self::Plain,
        }
    }

    fn effective_mask(raw: u8, info: &SelectWorkerInfo) -> u8 {
        let mut out = 0u8;
        if raw & Self::PLAIN_BIT != 0 {
            out |= Self::PLAIN_BIT;
        }
        if raw & Self::VLLM_BIT != 0 {
            out |= if info.media_spans.is_empty() {
                Self::PLAIN_BIT
            } else {
                Self::VLLM_BIT
            };
        }
        if raw & Self::TOKENSPEED_BIT != 0 {
            out |= if info.tokenspeed_pads.is_empty() {
                Self::PLAIN_BIT
            } else {
                Self::TOKENSPEED_BIT
            };
        }
        out
    }
}

fn tokenspeed_padded_content_hashes(
    tokens: &[u32],
    block_size: usize,
    seed: u64,
    pads: &[TokenPadSpan],
) -> Vec<ContentHash> {
    if block_size == 0 || tokens.len() < block_size {
        return Vec::new();
    }
    if pads.is_empty() {
        return request_content_hashes_with_seed(tokens, block_size, seed);
    }
    let mut scratch = Vec::new();
    tokens
        .chunks_exact(block_size)
        .enumerate()
        .map(|(block_idx, block)| {
            let block_start = block_idx * block_size;
            let block_end = block_start + block_size;
            let mut touched = false;
            for pad in pads {
                if pad.length == 0 {
                    continue;
                }
                let pad_end = pad.offset.saturating_add(pad.length);
                if pad.offset < block_end && pad_end > block_start {
                    if !touched {
                        scratch.clear();
                        scratch.extend_from_slice(block);
                        touched = true;
                    }
                    let lo = pad.offset.max(block_start) - block_start;
                    let hi = pad_end.min(block_end) - block_start;
                    scratch[lo..hi].fill(pad.pad_value);
                }
            }
            let slice = if touched { &scratch[..] } else { block };
            content_hash_with_seed(slice, seed)
        })
        .collect()
}

struct OverlapCandidate {
    idx: usize,
    raw_score: f64,
    effective_score: f64,
    group_cap: Option<(u32, u32)>,
}

#[derive(Debug)]
struct Rows {
    built_ms: u64,
    /// The weak handle keeps the index's allocation, so the address is never another index's while
    /// the rows live.
    index: Weak<KvIndex>,
    reused: u64,
    id_at: Vec<Option<u32>>,
    row_of: HashMap<u32, u32>,
    fleet_level: usize,
    warming: Vec<u32>,
    thin: Vec<u32>,
    dialects: u8,
}

impl Rows {
    fn read(workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        let warmup = liveness::warmup();
        // Ahead of the ids: one that changes hands under this pass leaves
        // the rows a count the index has moved past.
        let reused = indexer.numbers_reused();
        let mut id_at = Vec::with_capacity(workers.len());
        let mut row_of = HashMap::with_capacity(workers.len());
        let mut sized: Vec<Option<(usize, usize)>> = Vec::with_capacity(workers.len());
        let mut dialects = 0u8;
        for (row, worker) in workers.iter().enumerate() {
            dialects |= KvMediaDialect::of(worker.metadata().spec.runtime_type).bit();
            let id = indexer.worker_id(worker.url());
            id_at.push(id);
            if let Some(id) = id {
                row_of.insert(id, row as u32);
            }
            sized.push(id.map(|id| {
                let indexed = indexer.worker_block_count(id);
                (indexed, worker.warmup_growth(indexed))
            }));
        }
        let mut sizes: Vec<usize> = sized
            .iter()
            .map(|sized| sized.map_or(0, |(indexed, _)| indexed))
            .collect();
        sizes.sort_unstable();
        let fleet_level = sizes.get(sizes.len() / 2).copied().unwrap_or(0);
        let mut thin = Vec::new();
        let mut young = Vec::new();
        if warmup.share > 0.0 {
            for (row, (worker, sized)) in workers.iter().zip(&sized).enumerate() {
                let (indexed, grown) = match sized {
                    Some((indexed, grown)) => (*indexed, Some(*grown)),
                    None => (0, None),
                };
                if !warmup.applies(worker.admitted_age(), grown, indexed, fleet_level) {
                    continue;
                }
                if warmup.is_thin(indexed, fleet_level) {
                    thin.push(row as u32);
                } else {
                    young.push(row as u32);
                }
            }
        }
        let warming = if !thin.is_empty() {
            thin.clone()
        } else if young.len() < workers.len() {
            young
        } else {
            Vec::new()
        };
        Self {
            built_ms: now_ms,
            index: Arc::downgrade(indexer),
            reused,
            id_at,
            row_of,
            fleet_level,
            warming,
            thin,
            dialects,
        }
    }

    fn of_index(&self, indexer: &Arc<KvIndex>) -> bool {
        std::ptr::eq(self.index.as_ptr(), Arc::as_ptr(indexer))
    }

    fn fresh(&self, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.built_ms) < POOL_TABLE_REFRESH_MS
    }

    /// Once the index handed any id out a second time, any id of the rows may be another worker's.
    fn numbered(&self, indexer: &KvIndex) -> bool {
        indexer.numbers_reused() == self.reused
    }
}

#[derive(Debug)]
struct NamedTable {
    /// The weak handle keeps the list's allocation, so the address is never another list's while
    /// the table lives.
    list: Weak<[Arc<dyn Worker>]>,
    rows: Rows,
}

impl NamedTable {
    fn build(list: &Arc<[Arc<dyn Worker>]>, indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        Self {
            list: Arc::downgrade(list),
            rows: Rows::read(list, indexer, now_ms),
        }
    }

    fn key(&self) -> (usize, usize) {
        (
            self.list.as_ptr().cast::<()>() as usize,
            self.rows.index.as_ptr() as usize,
        )
    }

    fn live(&self) -> bool {
        self.list.strong_count() > 0 && self.rows.index.strong_count() > 0
    }
}

#[derive(Debug)]
struct WorkersTable {
    /// The weak handles keep each worker's allocation, so an address the table holds is never
    /// another worker's while the table lives.
    worker_at: Vec<Weak<dyn Worker>>,
    rows: Rows,
}

impl WorkersTable {
    fn build(workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>, now_ms: u64) -> Self {
        Self {
            worker_at: workers.iter().map(Arc::downgrade).collect(),
            rows: Rows::read(workers, indexer, now_ms),
        }
    }

    fn holds(&self, position: usize, worker: &Arc<dyn Worker>) -> bool {
        self.worker_at
            .get(position)
            .is_some_and(|kept| std::ptr::addr_eq(kept.as_ptr(), Arc::as_ptr(worker)))
    }

    /// The slice's address says nothing: a `Vec` built per request repeats one with another list in
    /// it.
    fn describes(&self, workers: &[Arc<dyn Worker>], indexer: &Arc<KvIndex>) -> bool {
        self.rows.of_index(indexer)
            && self.worker_at.len() == workers.len()
            && workers
                .iter()
                .enumerate()
                .all(|(position, worker)| self.holds(position, worker))
    }
}

enum PoolTable<'a> {
    Named {
        table: Arc<NamedTable>,
        named: NamedList<'a>,
        misplaced: &'a AtomicU64,
    },
    Workers(Arc<WorkersTable>),
}

impl PoolTable<'_> {
    fn rows(&self) -> &Rows {
        match self {
            Self::Named { table, .. } => &table.rows,
            Self::Workers(table) => &table.rows,
        }
    }

    fn candidate(&self, id: u32, workers: &[Arc<dyn Worker>]) -> Option<usize> {
        let row = *self.rows().row_of.get(&id)? as usize;
        self.candidate_at(row, workers)
    }

    fn candidate_at(&self, row: usize, workers: &[Arc<dyn Worker>]) -> Option<usize> {
        match self {
            Self::Workers(table) => {
                let same_worker = workers
                    .get(row)
                    .is_some_and(|worker| table.holds(row, worker));
                same_worker.then_some(row)
            }
            Self::Named {
                named, misplaced, ..
            } => {
                let candidate = named.candidate(row)?;
                let same_worker = workers.get(candidate).zip(named.list.get(row)).is_some_and(
                    |(worker, listed)| std::ptr::addr_eq(Arc::as_ptr(worker), Arc::as_ptr(listed)),
                );
                if !same_worker {
                    misplaced.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                Some(candidate)
            }
        }
    }
}

enum Sampled {
    Decided(Option<usize>),
    Scan,
}

#[derive(Clone, Copy)]
enum Gather {
    TopGroup { cap: Option<usize> },
    All { cap: Option<usize> },
}

struct OverlapTuning<'a> {
    overlap_decay: f32,
    selection_temperature: f32,
    waiting_prefill_tokens: Option<&'a LoadSnapshot>,
}

impl LoadBalancingPolicy for CacheAwarePolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        if super::is_pre_admitted() {
            return self.select_worker_pre_admitted(workers, info);
        }
        if let Sampled::Decided(selected) = self.select_worker_sampled(workers, info) {
            return selected;
        }
        self.select_worker_scanned(workers, info)
    }

    fn on_request_complete(&self, worker_url: &str) {
        if let Some(accounting) = &self.accounting {
            accounting.release(worker_url);
        }
        self.selection.on_request_complete(worker_url);
    }

    /// Yes only while the policy books dispatches: its optimistic accounting
    /// stands (`selection_accounting_ttl_ms > 0`) or the picker of its
    /// selection policy acts on a request's end. Else `on_request_complete`
    /// does nothing, and a registry need not walk to it.
    fn hears_request_complete(&self) -> bool {
        self.accounting.is_some() || self.selection.hears_request_complete()
    }

    fn name(&self) -> &'static str {
        "cache_aware"
    }

    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    fn needs_request_text(&self) -> bool {
        true // Cache-aware policy needs request text for cache affinity
    }

    /// With token ids the selection never reads the text (`select_worker` takes the ids first), so
    /// a tokenized request keeps no copy of its prompt for a retry's re-selection.
    fn needs_request_text_with_tokens(&self) -> bool {
        false
    }

    fn set_load_receiver(&self, rx: Option<LoadReceiver>) {
        let has_rx = rx.is_some();
        self.load_scorer.set_load_receiver(rx.clone());
        let mut guard = self.load_rx.write();
        *guard = rx;
        self.has_load_rx.store(has_rx, Ordering::Release);
    }

    fn needs_backend_loads(&self) -> bool {
        true
    }

    fn needs_kv_events(&self) -> bool {
        true
    }

    fn remove_worker(&self, url: &str) {
        // The CacheAware removal path already prunes trees and hash placements; keep this hook off
        // the trees and placements so churn does not repeat the all-model cache scan.
        self.load_scorer.remove_worker(url);
        if let Some(accounting) = &self.accounting {
            accounting.forget_worker(url);
        }
        self.selection.on_worker_removed(url);
    }

    fn reconcile_in_flight(&self, worker_url: &str, in_flight: usize) {
        let released = self
            .accounting
            .as_ref()
            .map_or(0, |accounting| accounting.reconcile(worker_url, in_flight));
        self.selection.reconcile_in_flight(worker_url, in_flight);
        if released > 0 {
            Metrics::record_policy_inflight_reconciled(self.name(), released);
            debug!(
                worker = Endpoint::redacted_url(worker_url).as_str(),
                in_flight, released, "Released bookings whose completion never arrived"
            );
        }
    }

    fn reset(&self) {
        self.load_scorer.reset();
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(crate) type PrefillImagePrefix = Arc<[(usize, [u32; 4])]>;

pub(crate) fn keyed_prefill_tokens(
    namespace: Option<CacheNamespace>,
    tokens: &[u32],
    prefix: &PrefillImagePrefix,
    page_size: usize,
) -> Option<(Vec<u32>, usize)> {
    if prefix.is_empty() {
        return None;
    }
    for (offset, marker) in prefix.iter() {
        tokens.get(*offset..offset.checked_add(marker.len())?)?;
    }
    let (mut keyed, marker_len) = match namespace {
        Some(namespace) => (
            namespace.prefixed_tokens(tokens, page_size),
            CacheNamespace::token_marker_len(page_size),
        ),
        None => (tokens.to_vec(), 0),
    };
    for (offset, marker) in prefix.iter() {
        keyed[marker_len + *offset..marker_len + *offset + marker.len()].copy_from_slice(marker);
    }
    Some((keyed, marker_len))
}

tokio::task_local! {
    static PREFILL_IMAGE_PREFIX: PrefillImagePrefix;
}

pub(crate) fn with_prefill_image_prefix<T>(
    prefix: Option<&PrefillImagePrefix>,
    select: impl FnOnce() -> T,
) -> T {
    match prefix {
        Some(prefix) => PREFILL_IMAGE_PREFIX.sync_scope(Arc::clone(prefix), select),
        None => select(),
    }
}

struct EventIndex<'a> {
    indexer: Arc<KvIndex>,
    block_size: usize,
    model_id: &'a str,
}

impl CacheAwarePolicy {
    fn select_worker_scanned(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let loads = self.active_load_snapshot();
        let load_ctx = loads.as_deref().map(|s| (s, Instant::now()));
        let mut healthy_indices: Vec<usize> = Vec::with_capacity(workers.len());
        let mut spill_acc = SpillAccumulator::new();
        for (idx, worker) in workers.iter().enumerate() {
            let state = worker.routing_state();
            let eligible = info.admits(state);
            if cache_trace::enabled() && !eligible {
                cache_trace::gate(serde_json::json!({
                    "phase": "eligibility", "worker": worker.redacted_url(),
                    "load": state.load, "overloaded": state.overloaded,
                    "eligible": false,
                }));
            }
            if eligible {
                healthy_indices.push(idx);
                spill_acc.observe(worker, state.load, load_ctx);
            }
        }

        if healthy_indices.is_empty() {
            return None;
        }
        let spill = spill_acc.finish(healthy_indices.len(), load_ctx, Some(&healthy_indices));
        self.select_worker_admitted(workers, info, loads.as_deref(), &healthy_indices, spill)
    }

    #[cold]
    fn select_worker_pre_admitted(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        if workers.is_empty() {
            return None;
        }
        let loads = self.active_load_snapshot();
        let load_ctx = loads.as_deref().map(|s| (s, Instant::now()));
        let mut healthy_indices = Vec::with_capacity(workers.len());
        let mut spill_acc = SpillAccumulator::new();
        for (idx, worker) in workers.iter().enumerate() {
            healthy_indices.push(idx);
            spill_acc.observe(worker, worker.load(), load_ctx);
        }
        let spill = spill_acc.finish(healthy_indices.len(), load_ctx, Some(&healthy_indices));
        self.select_worker_admitted(workers, info, loads.as_deref(), &healthy_indices, spill)
    }

    #[inline(always)]
    fn select_worker_admitted(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        loads: Option<&LoadSnapshot>,
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
    ) -> Option<usize> {
        let request_text = info.request_text;
        let request_tokens = info.tokens;

        let model_id = normalize_model_key(workers[healthy_indices[0]].model_id());

        if self.config.cache_index == CacheIndexKind::Hash {
            return self.select_worker_hash(workers, info, healthy_indices, spill, model_id);
        }

        if self.is_kv_imbalanced(workers, healthy_indices, loads) {
            return self.select_worker_fallback(workers, info, healthy_indices, model_id);
        }

        if let Some(tokens) = request_tokens {
            if let Some(index) = self.event_index_for(model_id) {
                self.select_worker_event_driven(
                    workers,
                    tokens,
                    healthy_indices,
                    spill,
                    &index,
                    info,
                )
            } else {
                self.select_worker_with_tokens(
                    workers,
                    tokens,
                    healthy_indices,
                    spill,
                    model_id,
                    info,
                )
            }
        } else {
            let text = request_text.unwrap_or("");
            self.select_worker_with_text(workers, text, healthy_indices, spill, model_id, info)
        }
    }

    fn select_worker_sampled(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Sampled {
        let Some(tokens) = info.tokens else {
            return Sampled::Scan;
        };
        if workers.len() <= 2 * FLEET_SAMPLE
            || self.config.cache_index == CacheIndexKind::Hash
            || self.kv_pressure_gate_configured()
        {
            return Sampled::Scan;
        }
        let pool_model = normalize_model_key(workers[0].model_id());
        let Some(pool_index) = self.event_index_for(pool_model) else {
            return Sampled::Scan;
        };
        let loads = self.active_load_snapshot();
        let load_ctx = loads.as_deref().map(|s| (s, Instant::now()));
        let mut sample = [0usize; FLEET_SAMPLE];
        let mut sampled = 0usize;
        let mut spill_acc = SpillAccumulator::new();
        let mut rng = rand::rng();
        for _ in 0..2 * FLEET_SAMPLE {
            if sampled == FLEET_SAMPLE {
                break;
            }
            let idx = rng.random_range(0..workers.len());
            if sample[..sampled].contains(&idx) {
                continue;
            }
            let state = workers[idx].routing_state();
            if info.admits(state) {
                sample[sampled] = idx;
                sampled += 1;
                spill_acc.observe(&workers[idx], state.load, load_ctx);
            }
        }
        if sampled == 0 {
            return Sampled::Scan;
        }
        let sample = &mut sample[..sampled];
        sample.sort_unstable();
        let spill = spill_acc.finish(sampled, load_ctx, Some(sample));
        let model_id = normalize_model_key(workers[sample[0]].model_id());
        let index = if model_id == pool_model {
            pool_index
        } else {
            let Some(index) = self.event_index_for(model_id) else {
                return Sampled::Scan;
            };
            index
        };
        Sampled::Decided(
            self.select_worker_event_driven(workers, tokens, sample, spill, &index, info),
        )
    }

    fn exact_maximum_decision(&self, tuning: &OverlapTuning<'_>) -> bool {
        self.selection.name() == cost::DEFAULT_POLICY
            && tuning.selection_temperature <= 0.0
            && self.accounting.is_none()
            && (tuning.overlap_decay <= 0.0 || tuning.waiting_prefill_tokens.is_none())
    }

    fn kv_pressure_gate_configured(&self) -> bool {
        self.config.balance_token_usage_threshold < 1.0
            || self.config.overload_token_usage_threshold < 1.0
    }

    fn named_table(
        &self,
        list: &Arc<[Arc<dyn Worker>]>,
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> Arc<NamedTable> {
        let key = (
            Arc::as_ptr(list).cast::<()>() as usize,
            Arc::as_ptr(indexer) as usize,
        );
        let mut rebuilds = false;
        {
            let tables = self.named_tables.load();
            if let Ok(at) = tables.binary_search_by_key(&key, |table| table.key()) {
                let table = &tables[at];
                if (table.rows.fresh(now_ms) && table.rows.numbered(indexer))
                    || self.pool_table_building.swap(true, Ordering::AcqRel)
                {
                    return Arc::clone(table);
                }
                rebuilds = true;
            }
        }
        let table = Arc::new(NamedTable::build(list, indexer, now_ms));
        self.named_tables.rcu(|tables| {
            let mut next: Vec<Arc<NamedTable>> = tables
                .iter()
                .filter(|kept| kept.live() && kept.key() != key)
                .cloned()
                .collect();
            let at = next.partition_point(|kept| kept.key() < key);
            next.insert(at, Arc::clone(&table));
            next
        });
        let misplaced = self.misplaced.swap(0, Ordering::Relaxed);
        if misplaced > 0 {
            let first = list.first();
            warn!(
                misplaced,
                model_id = first.map(|worker| worker.model_id()),
                role = ?first.map(|worker| worker.worker_type()),
                "Callers' positions did not match their named lists; the holders were dropped"
            );
        }
        if rebuilds {
            self.pool_table_building.store(false, Ordering::Release);
        }
        table
    }

    fn workers_table(
        &self,
        workers: &[Arc<dyn Worker>],
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> Arc<WorkersTable> {
        let mut rebuilds = false;
        {
            let tables = self.pool_tables.load();
            if let Some(table) = tables
                .iter()
                .find(|table| table.describes(workers, indexer))
            {
                if (table.rows.fresh(now_ms) && table.rows.numbered(indexer))
                    || self.pool_table_building.swap(true, Ordering::AcqRel)
                {
                    return Arc::clone(table);
                }
                rebuilds = true;
            }
        }
        let table = Arc::new(WorkersTable::build(workers, indexer, now_ms));
        self.pool_tables.rcu(|tables| {
            let mut next: Vec<Arc<WorkersTable>> = tables
                .iter()
                .filter(|kept| !kept.describes(workers, indexer))
                .cloned()
                .collect();
            if next.len() >= POOL_TABLES_KEPT {
                if let Some(oldest) = next
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, kept)| kept.rows.built_ms)
                    .map(|(position, _)| position)
                {
                    next.swap_remove(oldest);
                }
            }
            next.push(Arc::clone(&table));
            next
        });
        if rebuilds {
            self.pool_table_building.store(false, Ordering::Release);
        }
        table
    }

    /// Only the rebuild of a stale table takes the building flag, and only it gives the flag back.
    fn pool_table<'a>(
        &'a self,
        workers: &[Arc<dyn Worker>],
        named: Option<&NamedList<'a>>,
        indexer: &Arc<KvIndex>,
        now_ms: u64,
    ) -> PoolTable<'a> {
        match named {
            Some(named) => PoolTable::Named {
                table: self.named_table(named.list, indexer, now_ms),
                named: *named,
                misplaced: &self.misplaced,
            },
            None => PoolTable::Workers(self.workers_table(workers, indexer, now_ms)),
        }
    }

    fn merge_rows(eligible: &[usize], candidates: &[OverlapCandidate]) -> Vec<usize> {
        let mut rows = Vec::with_capacity(eligible.len() + candidates.len());
        let (mut i, mut j) = (0, 0);
        loop {
            let next = match (eligible.get(i), candidates.get(j)) {
                (Some(&idx), Some(candidate)) if idx < candidate.idx => {
                    i += 1;
                    idx
                }
                (Some(&idx), Some(candidate)) if idx == candidate.idx => {
                    i += 1;
                    j += 1;
                    idx
                }
                (_, Some(candidate)) => {
                    j += 1;
                    candidate.idx
                }
                (Some(&idx), None) => {
                    i += 1;
                    idx
                }
                (None, None) => break,
            };
            rows.push(next);
        }
        rows
    }

    /// `None` also when the indexer is empty (startup, reconnect), so routing falls through to the
    /// approximate token tree.
    fn event_index_for<'a>(&self, model_id: &'a str) -> Option<EventIndex<'a>> {
        let guard = self.kv_monitor.read();
        let monitor = guard.as_ref()?;
        let indexer = monitor.get_indexer(model_id)?;
        if indexer.is_empty() {
            return None;
        }
        let block_size = monitor
            .block_size(model_id)
            .unwrap_or(self.config.block_size);
        Some(EventIndex {
            indexer,
            block_size,
            model_id,
        })
    }

    #[cfg(test)]
    pub(crate) fn kept_tables(&self) -> (usize, usize) {
        (
            self.named_tables.load().len(),
            self.pool_tables.load().len(),
        )
    }

    #[cfg(test)]
    fn has_event_indexer(&self, model_id: &str) -> bool {
        self.event_index_for(model_id).is_some()
    }

    fn waiting_prefill_snapshot<'a>(
        &self,
        spill: SpillPoolContext<'a>,
    ) -> Option<&'a LoadSnapshot> {
        if self.config.overlap_decay > 0.0 {
            spill.snapshot()
        } else {
            None
        }
    }

    fn tree_request(&self, units: usize, avg_load: f64) -> RequestInputs<'static> {
        let block_size = self.config.block_size.max(1);
        RequestInputs {
            prompt_tokens: units,
            block_size,
            request_blocks: (units / block_size).max(1),
            avg_load,
            prefix_hashes: None,
        }
    }

    /// CacheAware must call this exactly once per successful dispatch, after affinity and spill
    /// have fixed the candidates; above `HELD_GUARD_CANDIDATES` scores are read without the write
    /// guard.
    fn select_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        self.load_scorer
            .select_min_expected_wait(workers, candidates, info, self.name())
    }

    fn select_expected_wait_on_holders(
        &self,
        workers: &[Arc<dyn Worker>],
        candidates: &[usize],
        held: &[(usize, f64)],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let credited = self.config.balance_uncached_credit && info.role != WorkerRole::Decode;
        let Some(tokens) = info.tokens.filter(|_| credited) else {
            return self.select_expected_wait(workers, candidates, info);
        };
        let prompt = tokens.len() as u64;
        let floor = u64::from(self.load_scorer.mean_prefill_tokens());
        let uncached = |idx: usize| {
            let held_tokens = held
                .iter()
                .find(|&&(holder, _)| holder == idx)
                .map_or(0.0, |&(_, held_tokens)| held_tokens);
            ((prompt as f64 - held_tokens).max(0.0) as u64)
                .max(floor)
                .min(prompt)
        };
        self.load_scorer.select_min_expected_wait_credited(
            workers,
            candidates,
            info,
            self.name(),
            Some(&uncached),
        )
    }

    fn over_count_pressure_gate(&self, load: f64, avg_load: f64, held_tokens: f64) -> bool {
        load > avg_load * f64::from(self.config.balance_rel_threshold)
            && load > avg_load + self.absolute_margin(avg_load, held_tokens)
    }

    fn absolute_margin(&self, avg_load: f64, held_tokens: f64) -> f64 {
        let configured = self.config.balance_abs_threshold as f64;
        let swing = (2.0 * avg_load.sqrt()).ceil();
        configured.min(
            swing
                .max(MIN_ABSOLUTE_MARGIN)
                .max(self.held_prefix_margin(held_tokens)),
        )
    }

    fn held_prefix_margin(&self, held_tokens: f64) -> f64 {
        let price = self.config.balance_prefix_margin_tokens;
        if price == 0 || held_tokens <= 0.0 {
            return 0.0;
        }
        (held_tokens / f64::from(price)).ceil()
    }

    #[inline]
    fn over_dual_count_gate(
        &self,
        idx: usize,
        local: usize,
        fresh: Option<FreshRankLoad>,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        priced_held: f64,
    ) -> bool {
        let Some(fresh) = fresh else {
            return self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
        };
        let eff = fresh.effective_load(local, held_tokens);
        let reported_over = spill
            .adjusted_avg_reported_load(idx, local, fresh, eff)
            .is_some_and(|avg| self.over_count_pressure_gate(eff as f64, avg, priced_held));
        let local_over = !spill.all_reported()
            && self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
        reported_over || local_over
    }

    fn over_spill_gate(
        &self,
        workers: &[Arc<dyn Worker>],
        idx: usize,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        price_held: bool,
    ) -> bool {
        let worker = &workers[idx];
        let local = worker.load();
        let priced_held = if price_held { held_tokens } else { 0.0 };
        if spill.loads.is_none() {
            return self.over_count_pressure_gate(local as f64, spill.avg_local_load, priced_held);
        }
        let report = spill.fresh_load(worker);
        if self.over_dual_count_gate(idx, local, report, spill, held_tokens, priced_held) {
            return true;
        }
        spill.reported.zip(report).is_some_and(|(r, fresh)| {
            over_queue_gate(fresh.queued_tokens, r.min_backlog, held_tokens)
        })
    }

    fn candidate_requires_spill(
        &self,
        workers: &[Arc<dyn Worker>],
        selected: usize,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        price_held: bool,
    ) -> bool {
        if !cache_trace::enabled() {
            return self.over_spill_gate(workers, selected, spill, held_tokens, price_held);
        }
        self.trace_spill_gate(workers, selected, spill, held_tokens, price_held)
    }

    #[cold]
    fn trace_spill_gate(
        &self,
        workers: &[Arc<dyn Worker>],
        selected: usize,
        spill: SpillPoolContext<'_>,
        held_tokens: f64,
        price_held: bool,
    ) -> bool {
        let worker = &workers[selected];
        let local = worker.load();
        let priced_held = if price_held { held_tokens } else { 0.0 };
        let report = spill.fresh_load(worker);
        let eff = report.map_or(local, |f| f.effective_load(local, held_tokens));
        let count_spill =
            self.over_dual_count_gate(selected, local, report, spill, held_tokens, priced_held);
        let queued = report.map_or(0, |f| f.queued_tokens);
        let min_backlog = spill.reported.map(|r| r.min_backlog);
        let queue_spill = min_backlog.is_some_and(|min| over_queue_gate(queued, min, held_tokens));
        let requires_spill = count_spill || queue_spill;
        let trace_avg = report
            .and_then(|f| spill.adjusted_avg_reported_load(selected, local, f, eff))
            .unwrap_or(spill.avg_local_load);
        cache_trace::gate(serde_json::json!({
            "worker": worker.redacted_url(), "load": eff as f64, "local_load": local,
            "reported_requests": report.map_or(0, FreshRankLoad::reported_requests),
            "average_load": trace_avg, "average_local_load": spill.avg_local_load,
            "relative_threshold": self.config.balance_rel_threshold,
            "absolute_threshold": self.config.balance_abs_threshold,
            "held_tokens": held_tokens,
            "prefix_margin_tokens": self.config.balance_prefix_margin_tokens,
            "absolute_margin": self.absolute_margin(trace_avg, priced_held),
            "queued_tokens": queued, "min_backlog": min_backlog,
            "count_spill": count_spill, "queue_spill": queue_spill, "spill": requires_spill,
        }));
        requires_spill
    }

    fn warmup_slice(
        &self,
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        info: &SelectWorkerInfo,
        spill: SpillPoolContext<'_>,
    ) -> Option<usize> {
        if table.rows().warming.is_empty() {
            return None;
        }
        let warmup = liveness::warmup();
        if warmup.share <= 0.0 {
            return None;
        }
        let mut pick: Option<(usize, usize)> = None;
        let mut tied = 0u32;
        let mut rng = rand::rng();
        for &row in &table.rows().warming {
            let row = row as usize;
            let Some(idx) = table.candidate_at(row, workers) else {
                continue;
            };
            let worker = &workers[idx];
            let state = worker.routing_state();
            if !super::is_pre_admitted() && !info.admits(state) {
                continue;
            }
            let indexed = table.rows().id_at[row].map(|id| indexer.worker_block_count(id));
            // Once the index handed an id out again since the rows were read, the count may be
            // another worker's, so nothing is sliced by it and no baseline booked.
            if !table.rows().numbered(indexer) {
                return None;
            }
            let grown = indexed.map(|indexed| worker.warmup_growth(indexed));
            if !warmup.applies(
                worker.admitted_age(),
                grown,
                indexed.unwrap_or(0),
                table.rows().fleet_level,
            ) {
                continue;
            }
            if self.over_spill_gate(workers, idx, spill, 0.0, false) {
                continue;
            }
            match pick {
                Some((_, load)) if state.load > load => {}
                // Equal loads draw uniformly, so an idle warming fleet does not send every slice to
                // its first worker.
                Some((_, load)) if state.load == load => {
                    tied += 1;
                    if rng.random_range(0..=tied) == 0 {
                        pick = Some((idx, state.load));
                    }
                }
                _ => {
                    pick = Some((idx, state.load));
                    tied = 0;
                }
            }
        }
        let (idx, _) = pick?;
        if !self
            .warmup_misses
            .fetch_add(1, Ordering::Relaxed)
            .is_multiple_of(warmup.period())
        {
            return None;
        }
        self.select_expected_wait(workers, &[idx], info)
    }

    fn warmup_divert(
        &self,
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        info: &SelectWorkerInfo,
        candidates: &[OverlapCandidate],
        overlap_share: f64,
    ) -> Option<usize> {
        if table.rows().thin.is_empty() {
            return None;
        }
        let warmup = liveness::warmup();
        if warmup.divert_every == 0 || warmup.share <= 0.0 {
            return None;
        }
        let shallow = overlap_share <= DIVERT_SHALLOW_SHARE;
        if shallow {
            self.divert_shallow_seen.store(true, Ordering::Relaxed);
        }
        let hits = self
            .divert_hits
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let shallow_seen = self.divert_shallow_seen.load(Ordering::Relaxed);
        let due = (hits >= warmup.divert_every && (shallow || !shallow_seen))
            || hits >= warmup.divert_every.saturating_mul(2);
        if !due {
            return None;
        }
        let deepest: Vec<usize> = if shallow {
            Vec::new()
        } else {
            let best = candidates
                .iter()
                .map(|candidate| candidate.raw_score)
                .fold(0.0_f64, f64::max);
            candidates
                .iter()
                .filter(|candidate| candidate.raw_score >= best)
                .map(|candidate| candidate.idx)
                .collect()
        };
        let holder_load = deepest.iter().map(|&holder| workers[holder].load()).min();
        let now = liveness::now_ms();
        let mut pick: Option<(usize, usize)> = None;
        let mut tied = 0u32;
        let mut rng = rand::rng();
        for &row in &table.rows().thin {
            let row = row as usize;
            let Some(idx) = table.candidate_at(row, workers) else {
                continue;
            };
            let worker = &workers[idx];
            let state = worker.routing_state();
            if !super::is_pre_admitted() && !info.admits(state) {
                continue;
            }
            let indexed = table.rows().id_at[row].map_or(0, |id| indexer.worker_block_count(id));
            if !table.rows().numbered(indexer) {
                return None;
            }
            if !warmup.is_thin(indexed, table.rows().fleet_level) {
                continue;
            }
            if state.load > 0 && now < worker.divert_until_ms() {
                continue;
            }
            if holder_load.is_some_and(|holder_load| state.load >= holder_load)
                && !deepest.contains(&idx)
            {
                continue;
            }
            match pick {
                Some((_, load)) if state.load > load => {}
                Some((_, load)) if state.load == load => {
                    tied += 1;
                    if rng.random_range(0..=tied) == 0 {
                        pick = Some((idx, state.load));
                    }
                }
                _ => {
                    pick = Some((idx, state.load));
                    tied = 0;
                }
            }
        }
        let (idx, _) = pick?;
        self.divert_hits.store(0, Ordering::Relaxed);
        self.divert_shallow_seen.store(false, Ordering::Relaxed);
        workers[idx].note_diverted(now + DIVERT_WINDOW_MS);
        self.select_expected_wait(workers, &[idx], info)
    }

    fn select_final_from_affinity(
        &self,
        workers: &[Arc<dyn Worker>],
        affinity_candidates: &[(usize, f64)],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let decode = info.role == WorkerRole::Decode;
        let priced = self.config.balance_prefix_margin_tokens > 0 && !decode;
        let mut safe_affinity = Vec::with_capacity(affinity_candidates.len());
        let mut all_held_by_price = priced;
        for &(idx, held_tokens) in affinity_candidates {
            let held_tokens = if decode { 0.0 } else { held_tokens };
            if self.candidate_requires_spill(workers, idx, spill, held_tokens, priced) {
                continue;
            }
            safe_affinity.push(idx);
            if all_held_by_price {
                let worker = &workers[idx];
                all_held_by_price = self.over_dual_count_gate(
                    idx,
                    worker.load(),
                    spill.fresh_load(worker),
                    spill,
                    held_tokens,
                    0.0,
                );
            }
        }
        if !safe_affinity.is_empty() {
            if all_held_by_price {
                Metrics::record_cache_aware_prefix_margin_held();
            }
            return self.select_expected_wait_on_holders(
                workers,
                &safe_affinity,
                affinity_candidates,
                info,
            );
        }

        if affinity_candidates.is_empty() {
            let candidates = self.ungated_candidates(workers, healthy_indices, spill);
            return self.select_expected_wait(workers, &candidates, info);
        }
        let spill_candidates: Vec<usize> = healthy_indices
            .iter()
            .copied()
            .filter(|&idx| !self.candidate_requires_spill(workers, idx, spill, 0.0, false))
            .collect();
        let candidates = if spill_candidates.is_empty() {
            healthy_indices
        } else {
            &spill_candidates
        };
        self.select_expected_wait(workers, candidates, info)
    }

    /// The pool mean and the per-worker re-read can disagree under concurrent dispatch, so the
    /// fallback keeps a selection from returning no worker.
    fn ungated_candidates(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
    ) -> Vec<usize> {
        let ungated: Vec<usize> = healthy_indices
            .iter()
            .copied()
            .filter(|&idx| !self.over_spill_gate(workers, idx, spill, 0.0, false))
            .collect();
        if ungated.is_empty() {
            healthy_indices.to_vec()
        } else {
            ungated
        }
    }

    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn resolve_selection(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        candidates: &[OverlapCandidate],
        request: &RequestInputs<'_>,
        unit: PrefixUnit,
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let needs = self.selection.needs();
        let accounting = self.accounting.as_ref();
        let wants_all = needs.all_workers || accounting.is_some();
        if candidates.is_empty() && !wants_all {
            return self.select_final_from_affinity(workers, &[], healthy_indices, spill, info);
        }

        let all_rows: Vec<usize> = if wants_all {
            Self::merge_rows(healthy_indices, candidates)
        } else {
            Vec::new()
        };
        let predicted = match (accounting, request.prefix_hashes) {
            (Some(accounting), Some(hashes)) => accounting.predicted_overlaps(hashes),
            _ => Vec::new(),
        };
        let gather = |idx: usize, raw: f64, effective: f64| {
            let url = workers[idx].url();
            let predicted_blocks = predicted
                .iter()
                .find(|(predicted_url, _)| &**predicted_url == url)
                .map_or(0.0, |(_, blocks)| *blocks);
            let (device_blocks, effective_score) = if predicted_blocks > raw {
                (predicted_blocks, predicted_blocks)
            } else {
                (raw, effective)
            };
            CandidateInputs {
                idx,
                url,
                device_blocks,
                effective_score,
            }
        };
        let inputs: Vec<CandidateInputs<'_>> = if wants_all {
            let mut next = candidates.iter().peekable();
            all_rows
                .iter()
                .map(|&idx| {
                    let (raw, effective) = next
                        .next_if(|candidate| candidate.idx == idx)
                        .map_or((0.0, 0.0), |candidate| {
                            (candidate.raw_score, candidate.effective_score)
                        });
                    gather(idx, raw, effective)
                })
                .collect()
        } else {
            candidates
                .iter()
                .map(|candidate| {
                    gather(
                        candidate.idx,
                        candidate.raw_score,
                        candidate.effective_score,
                    )
                })
                .collect()
        };
        if cache_trace::enabled() {
            if inputs.len() > 32 {
                cache_trace::mark_truncated();
            }
            for candidate in inputs.iter().take(32) {
                cache_trace::score(serde_json::json!({
                    "source": "policy_affinity", "worker": workers[candidate.idx].redacted_url(),
                    "device_blocks": candidate.device_blocks, "effective_score": candidate.effective_score,
                    "request_blocks": request.request_blocks, "block_size": request.block_size,
                    "selection_policy": self.selection.name(),
                }));
            }
        }
        let selected = match self.selection.select(request, &inputs) {
            Pick::None => {
                self.select_final_from_affinity(workers, &[], healthy_indices, spill, info)
            }
            Pick::Group(rows) => {
                let group: Vec<(usize, f64)> = rows
                    .iter()
                    .map(|&row| {
                        let candidate = &inputs[row];
                        let held_units =
                            candidate.device_blocks.max(0.0) * request.block_size as f64;
                        (candidate.idx, unit.tokens(held_units))
                    })
                    .collect();
                self.select_final_from_affinity(workers, &group, healthy_indices, spill, info)
            }
            Pick::Final(row) => {
                let idx = inputs[row].idx;
                self.select_expected_wait(workers, &[idx], info)
                    .or_else(|| self.select_expected_wait(workers, healthy_indices, info))
            }
        }?;

        if let Some(dispatched) = inputs.iter().find(|candidate| candidate.idx == selected) {
            self.selection.on_dispatch(request, dispatched);
            if let Some(accounting) = accounting {
                let uncached = dispatched.uncached_prompt_tokens(request) as u64;
                accounting.record_dispatch(
                    dispatched.url,
                    uncached,
                    request.prefix_hashes.unwrap_or(&[]),
                );
            }
        }
        Some(selected)
    }

    #[cfg(test)]
    fn affinity_score_group(
        candidates: &[OverlapCandidate],
        selection_temperature: f32,
    ) -> Vec<usize> {
        let selected_idx = if selection_temperature > 0.0 {
            Self::sample_by_temperature(candidates, selection_temperature)
        } else {
            candidates
                .iter()
                .max_by(|a, b| a.effective_score.total_cmp(&b.effective_score))
                .map(|candidate| candidate.idx)
        };
        let Some(selected_score) = selected_idx.and_then(|idx| {
            candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .map(|candidate| candidate.effective_score)
        }) else {
            return Vec::new();
        };
        candidates
            .iter()
            .filter(|candidate| candidate.effective_score == selected_score)
            .map(|candidate| candidate.idx)
            .collect()
    }

    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn select_matched_candidate(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
        matched_tenants: &[TenantId],
        matched_units: usize,
        request: &RequestInputs<'_>,
        unit: PrefixUnit,
        spill: SpillPoolContext<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let request_units = request.prompt_tokens;
        let matched_blocks = (matched_units / self.config.block_size.max(1)) as f64;
        let mut candidates: Vec<OverlapCandidate> = Vec::new();
        for &idx in healthy_indices {
            let url = workers[idx].url();
            if matched_tenants.iter().any(|tenant| tenant.as_ref() == url) {
                candidates.push(OverlapCandidate {
                    idx,
                    raw_score: matched_blocks,
                    effective_score: 1.0,
                    group_cap: None,
                });
            }
        }
        let waiting = self.waiting_prefill_snapshot(spill);
        let tuning = OverlapTuning {
            overlap_decay: self.config.overlap_decay,
            selection_temperature: self.config.selection_temperature,
            waiting_prefill_tokens: waiting,
        };
        let request_blocks = (request_units / self.config.block_size).max(1);
        if cache_trace::enabled() {
            if healthy_indices.len() > 32 {
                cache_trace::mark_truncated();
            }
            for &idx in healthy_indices.iter().take(32) {
                let holder = matched_tenants
                    .iter()
                    .any(|tenant| tenant.as_ref() == workers[idx].url());
                cache_trace::score(serde_json::json!({
                    "source": "approximate_tree", "worker": workers[idx].redacted_url(),
                    "matched_units": holder.then_some(matched_units),
                    "match_status": if holder { "deepest_holder" } else { "shallower_match_unknown" },
                    "input_units": request.prompt_tokens, "block_size": self.config.block_size,
                }));
            }
        }
        Self::apply_overlap_decay(
            workers,
            &mut candidates,
            request_blocks,
            self.config.block_size,
            &tuning,
        );
        self.resolve_selection(
            workers,
            healthy_indices,
            &candidates,
            request,
            unit,
            spill,
            info,
        )
    }

    fn select_worker_event_driven(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        index: &EventIndex<'_>,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let EventIndex {
            indexer,
            block_size,
            model_id,
        } = index;
        let block_size = *block_size;

        let waiting_prefill_tokens = self.waiting_prefill_snapshot(spill);
        let tuning = OverlapTuning {
            overlap_decay: self.config.overlap_decay,
            selection_temperature: self.config.selection_temperature,
            waiting_prefill_tokens,
        };

        let table = self.pool_table(workers, info.named.as_ref(), indexer, liveness::now_ms());
        let cap = (workers.len() > 2 * FLEET_SAMPLE).then_some(FLEET_SAMPLE);
        let gather = if self.exact_maximum_decision(&tuning) {
            Gather::TopGroup { cap }
        } else {
            let wants_all = self.selection.needs().all_workers || self.accounting.is_some();
            Gather::All {
                cap: cap.filter(|_| wants_all),
            }
        };
        let every_holder_read = matches!(gather, Gather::All { cap: None });
        let raw_dialects = if table.rows().dialects.count_ones() > 1 && info.named.is_some() {
            workers.iter().fold(0u8, |mask, worker| {
                mask | KvMediaDialect::of(worker.metadata().spec.runtime_type).bit()
            })
        } else {
            table.rows().dialects
        };
        let dialect_mask = KvMediaDialect::effective_mask(raw_dialects, info);
        let needs_prefix_hashes = self.selection.needs().prefix_hashes || self.accounting.is_some();
        let (candidates, block_count, prefix_hashes) = if dialect_mask.count_ones() <= 1 {
            let dialect = match dialect_mask {
                KvMediaDialect::VLLM_BIT => KvMediaDialect::VllmExtraKeys,
                KvMediaDialect::TOKENSPEED_BIT => KvMediaDialect::TokenSpeedPadded,
                _ => KvMediaDialect::Plain,
            };
            let content_hashes = Self::event_content_hashes(info, tokens, block_size, dialect);
            let candidates = Self::overlap_candidates_for_hashes(
                workers,
                &content_hashes,
                &table,
                indexer,
                block_size,
                &tuning,
                gather,
                info,
            );
            let prefix_hashes = if needs_prefix_hashes {
                request_prefix_hashes(&content_hashes)
                    .into_iter()
                    .map(|hash| hash.0)
                    .collect()
            } else {
                Vec::new()
            };
            (candidates, content_hashes.len(), prefix_hashes)
        } else {
            let (candidates, block_count) = Self::overlap_candidates_mixed(
                workers,
                tokens,
                dialect_mask,
                &table,
                indexer,
                block_size,
                &tuning,
                gather,
                info,
            );
            let prefix_hashes = if needs_prefix_hashes {
                let plain =
                    Self::event_content_hashes(info, tokens, block_size, KvMediaDialect::Plain);
                request_prefix_hashes(&plain)
                    .into_iter()
                    .map(|hash| hash.0)
                    .collect()
            } else {
                Vec::new()
            };
            (candidates, block_count, prefix_hashes)
        };
        let request = RequestInputs {
            prompt_tokens: tokens.len(),
            block_size,
            request_blocks: block_count.max(1),
            avg_load: spill.summary_avg_load(),
            prefix_hashes: (!prefix_hashes.is_empty()).then_some(prefix_hashes.as_slice()),
        };
        let best_overlap = candidates
            .iter()
            .map(|candidate| candidate.raw_score)
            .fold(0.0_f64, f64::max);
        let request_blocks = request.request_blocks as f64;
        let overlap_of = |idx: usize| {
            candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .map_or(0.0, |candidate| candidate.raw_score)
        };
        let selection = self.selection.name();
        let observe = |overlap: f64| {
            Metrics::record_cache_aware_match_ratio(selection, overlap / request_blocks);
        };
        let note = |idx: usize, held: f64| {
            let outcome = selection_tag::outcome(held, best_overlap, every_holder_read);
            self.note_pick(info, &workers[idx], outcome);
        };
        let thin_overlap = best_overlap / request_blocks <= f64::from(self.config.cache_threshold)
            || (best_overlap <= WARMUP_MISS_BLOCKS && best_overlap * 2.0 < request_blocks);
        if thin_overlap {
            if let Some(idx) = self.warmup_slice(workers, &table, indexer, info, spill) {
                Metrics::record_worker_cache_aware_policy_branch(selection, "warmup_slice");
                let held = overlap_of(idx);
                observe(held);
                note(idx, held);
                debug!(
                    worker = workers[idx].redacted_url(),
                    branch = "warmup_slice",
                    request_blocks = block_count,
                    "Cache miss routed to a warming worker"
                );
                return Some(idx);
            }
        } else if let Some(idx) = self.warmup_divert(
            workers,
            &table,
            indexer,
            info,
            &candidates,
            best_overlap / request_blocks,
        ) {
            Metrics::record_worker_cache_aware_policy_branch(selection, "warmup_divert");
            let held = overlap_of(idx);
            observe(held);
            note(idx, held);
            debug!(
                worker = workers[idx].redacted_url(),
                branch = "warmup_divert",
                overlap_blocks = best_overlap as u64,
                request_blocks = block_count,
                "Cache hit diverted to a thin worker"
            );
            return Some(idx);
        }
        let had_overlap = !candidates.is_empty();
        let idx = self.resolve_selection(
            workers,
            healthy_indices,
            &candidates,
            &request,
            PrefixUnit::Tokens,
            spill,
            info,
        )?;
        let overlap = overlap_of(idx);
        let overlap_blocks = overlap as u64;
        let branch = if !had_overlap {
            "event_miss"
        } else if overlap_blocks > 0 {
            "event_hit"
        } else {
            "event_spill"
        };
        Metrics::record_worker_cache_aware_policy_branch(selection, branch);
        observe(overlap);
        note(idx, overlap);
        debug!(
            worker = workers[idx].redacted_url(),
            branch,
            overlap_blocks,
            request_blocks = block_count,
            policy = self.selection.name(),
            model_id,
            "Event-driven routing"
        );
        if cache_trace::enabled() {
            let mut prediction = serde_json::json!({
                "source": "event_index_overlap", "branch": branch,
                "overlap_blocks": overlap_blocks, "request_blocks": block_count, "block_size": block_size,
            });
            let group_cap = candidates
                .iter()
                .find(|candidate| candidate.idx == idx)
                .and_then(|candidate| candidate.group_cap);
            if let Some((uncapped, group)) = group_cap {
                prediction["uncapped_blocks"] = uncapped.into();
                prediction["capped_by_group"] = group.into();
            }
            cache_trace::prediction(prediction);
        }
        Some(idx)
    }

    #[cfg(test)]
    fn overlap_candidates(
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        indexer: &Arc<KvIndex>,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
    ) -> Vec<OverlapCandidate> {
        let content_hashes = compute_request_content_hashes(tokens, block_size);
        let table = PoolTable::Workers(Arc::new(WorkersTable::build(
            workers,
            indexer,
            liveness::now_ms(),
        )));
        let mut candidates = Self::overlap_holders(
            workers,
            &content_hashes,
            &table,
            indexer,
            block_size,
            Gather::All { cap: None },
            &SelectWorkerInfo::default(),
        );
        candidates.retain(|candidate| healthy_indices.contains(&candidate.idx));
        if !candidates.is_empty() {
            Self::apply_overlap_decay(
                workers,
                &mut candidates,
                content_hashes.len(),
                block_size,
                tuning,
            );
        }
        candidates
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "mixed-runtime multimodal lookup merges per-dialect index scans"
    )]
    fn overlap_candidates_mixed(
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        dialect_mask: u8,
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
        gather: Gather,
        info: &SelectWorkerInfo,
    ) -> (Vec<OverlapCandidate>, usize) {
        let block_count = tokens.len().checked_div(block_size).unwrap_or(0);
        if block_count == 0 {
            return (Vec::new(), 0);
        }
        let mut merged = Vec::new();
        for dialect in [
            KvMediaDialect::Plain,
            KvMediaDialect::VllmExtraKeys,
            KvMediaDialect::TokenSpeedPadded,
        ] {
            if dialect_mask & dialect.bit() == 0 {
                continue;
            }
            let hashes = Self::event_content_hashes(info, tokens, block_size, dialect);
            let mut part = Self::overlap_holders_for_dialect(
                workers,
                &hashes,
                table,
                indexer,
                block_size,
                gather,
                info,
                Some(dialect),
            );
            merged.append(&mut part);
        }
        if merged.is_empty() {
            return (merged, block_count);
        }
        if let Gather::TopGroup { cap } = gather {
            let best = merged
                .iter()
                .map(|candidate| candidate.raw_score)
                .fold(0.0_f64, f64::max);
            merged.retain(|candidate| candidate.raw_score == best);
            Self::draw(&mut merged, cap);
        }
        merged.sort_unstable_by_key(|candidate| candidate.idx);
        Self::apply_overlap_decay(workers, &mut merged, block_count, block_size, tuning);
        (merged, block_count)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the holder gather threads the selection's inputs through"
    )]
    fn overlap_candidates_for_hashes(
        workers: &[Arc<dyn Worker>],
        content_hashes: &[ContentHash],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
        gather: Gather,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut candidates = Self::overlap_holders_for_dialect(
            workers,
            content_hashes,
            table,
            indexer,
            block_size,
            gather,
            info,
            None,
        );
        if candidates.is_empty() {
            return candidates;
        }

        Self::apply_overlap_decay(
            workers,
            &mut candidates,
            content_hashes.len(),
            block_size,
            tuning,
        );

        candidates
    }

    #[cfg(test)]
    fn overlap_holders(
        workers: &[Arc<dyn Worker>],
        content_hashes: &[ContentHash],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        gather: Gather,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        Self::overlap_holders_for_dialect(
            workers,
            content_hashes,
            table,
            indexer,
            block_size,
            gather,
            info,
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the holder gather threads the selection's inputs through"
    )]
    fn overlap_holders_for_dialect(
        workers: &[Arc<dyn Worker>],
        content_hashes: &[ContentHash],
        table: &PoolTable<'_>,
        indexer: &KvIndex,
        block_size: usize,
        gather: Gather,
        info: &SelectWorkerInfo,
        dialect: Option<KvMediaDialect>,
    ) -> Vec<OverlapCandidate> {
        if content_hashes.is_empty() {
            return Vec::new();
        }

        let started = Instant::now();
        let mut overlap = indexer.find_matches(content_hashes, false);
        Metrics::record_kv_index_lookup(indexer.name(), started.elapsed().as_secs_f64());
        if overlap.scores.is_empty() {
            return Vec::new();
        }
        let caps = indexer.cap_by_groups(content_hashes, block_size, &mut overlap);
        // The reuse count is read after both reads of the index by id: an id handed on since the
        // rows were read holds its new worker's blocks.
        if overlap.scores.is_empty() || !table.rows().numbered(indexer) {
            return Vec::new();
        }
        if let Some(target) = dialect {
            overlap.scores.retain(|&id, _| {
                table.candidate(id, workers).is_some_and(|idx| {
                    KvMediaDialect::effective(workers[idx].metadata().spec.runtime_type, info)
                        == target
                })
            });
            if overlap.scores.is_empty() {
                return Vec::new();
            }
        }

        let mut candidates = match gather {
            Gather::TopGroup { cap } => Self::top_group(workers, table, &overlap, cap, info),
            Gather::All { cap } => Self::all_holders(workers, table, &overlap, cap, info),
        };
        for cap in &caps {
            let Some(idx) = table.candidate(cap.worker, workers) else {
                continue;
            };
            if let Some(candidate) = candidates.iter_mut().find(|candidate| candidate.idx == idx) {
                candidate.group_cap = Some((cap.uncapped, cap.group));
            }
        }
        // Downstream reads candidates in slice order: the all-workers merge
        // in `resolve_selection` and the tie-breaks.
        candidates.sort_unstable_by_key(|candidate| candidate.idx);
        candidates
    }

    /// When no deepest holder is in this pool and routable (a PD role's pool sharing the model's
    /// index, a holder down), the full gather decides.
    fn top_group(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let deepest = overlap.scores.values().copied().max().unwrap_or(0);
        if deepest == 0 {
            return Vec::new();
        }
        let group = Self::holders_at(workers, table, overlap, deepest, cap, info);
        if !group.is_empty() {
            return group;
        }
        let mut all = Self::all_holders(workers, table, overlap, None, info);
        let best = all
            .iter()
            .map(|candidate| candidate.raw_score)
            .fold(0.0_f64, f64::max);
        all.retain(|candidate| candidate.raw_score == best);
        Self::draw(&mut all, cap);
        all
    }

    fn holders_at(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        depth: u32,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut tied: Vec<u32> = overlap
            .scores
            .iter()
            .filter(|(_, &score)| score == depth)
            .map(|(&id, _)| id)
            .collect();
        Self::draw(&mut tied, cap);
        let mut group = Vec::with_capacity(tied.len());
        for id in tied {
            let Some(idx) = table.candidate(id, workers) else {
                continue;
            };
            if !super::is_pre_admitted() && !info.admits(workers[idx].routing_state()) {
                continue;
            }
            group.push(OverlapCandidate {
                idx,
                raw_score: f64::from(depth),
                effective_score: f64::from(depth),
                group_cap: None,
            });
        }
        group
    }

    fn draw<T>(items: &mut Vec<T>, cap: Option<usize>) {
        let Some(cap) = cap else {
            return;
        };
        if items.len() <= cap {
            return;
        }
        let mut rng = rand::rng();
        for i in 0..cap {
            let j = rng.random_range(i..items.len());
            items.swap(i, j);
        }
        items.truncate(cap);
    }

    fn all_holders(
        workers: &[Arc<dyn Worker>],
        table: &PoolTable<'_>,
        overlap: &OverlapScores,
        cap: Option<usize>,
        info: &SelectWorkerInfo,
    ) -> Vec<OverlapCandidate> {
        let mut candidates: Vec<OverlapCandidate> = Vec::with_capacity(overlap.scores.len());
        for (&id, &score) in &overlap.scores {
            if score == 0 {
                continue;
            }
            let Some(idx) = table.candidate(id, workers) else {
                continue;
            };
            if !super::is_pre_admitted() && !info.admits(workers[idx].routing_state()) {
                continue;
            }
            candidates.push(OverlapCandidate {
                idx,
                raw_score: f64::from(score),
                effective_score: f64::from(score),
                group_cap: None,
            });
        }
        if let Some(cap) = cap {
            if candidates.len() > cap {
                candidates
                    .select_nth_unstable_by(cap - 1, |a, b| b.raw_score.total_cmp(&a.raw_score));
                candidates.truncate(cap);
            }
        }
        candidates
    }

    fn apply_overlap_decay(
        workers: &[Arc<dyn Worker>],
        candidates: &mut [OverlapCandidate],
        request_blocks: usize,
        block_size: usize,
        tuning: &OverlapTuning<'_>,
    ) {
        let (Some(waiting), true) = (tuning.waiting_prefill_tokens, tuning.overlap_decay > 0.0)
        else {
            return;
        };
        let backlog_of = |c: &OverlapCandidate| {
            waiting
                .get(workers[c.idx].url())
                .map(|load| load.total_waiting_uncached_tokens().max(0))
        };
        let Some(min_backlog) = candidates.iter().filter_map(&backlog_of).min() else {
            return;
        };
        // request_blocks >= 1 (empty-hash requests returned earlier);
        // block_size > 0 is config-validated.
        for candidate in candidates.iter_mut() {
            let Some(backlog) = backlog_of(candidate) else {
                continue;
            };
            let excess_blocks = (backlog - min_backlog) as f64 / block_size as f64;
            let x = excess_blocks / request_blocks as f64;
            candidate.effective_score /= 1.0 + f64::from(tuning.overlap_decay) * x;
        }
    }

    #[cfg(test)]
    fn sample_by_temperature(candidates: &[OverlapCandidate], temperature: f32) -> Option<usize> {
        let first = candidates.first()?;
        let (min, max) = candidates.iter().fold(
            (first.effective_score, first.effective_score),
            |(min, max), c| (min.min(c.effective_score), max.max(c.effective_score)),
        );
        let range = max - min;
        if range <= 0.0 {
            return Some(candidates[rand::rng().random_range(0..candidates.len())].idx);
        }
        let weights: Vec<f64> = candidates
            .iter()
            .map(|c| (((c.effective_score - min) / range - 1.0) / f64::from(temperature)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let draw = rand::rng().random::<f64>() * total;
        let mut cumulative = 0.0;
        for (candidate, weight) in candidates.iter().zip(&weights) {
            cumulative += weight;
            if cumulative >= draw {
                return Some(candidate.idx);
            }
        }
        candidates.last().map(|c| c.idx)
    }

    fn note_pick(&self, info: &SelectWorkerInfo, worker: &Arc<dyn Worker>, outcome: &'static str) {
        if info.role == WorkerRole::Decode {
            return;
        }
        let class = PickClass {
            selection: self.selection.name(),
            outcome,
        };
        Metrics::record_selection_decision(class);
        selection_tag::note(worker, class);
    }

    fn note_tree_pick(
        &self,
        workers: &[Arc<dyn Worker>],
        selected: Option<usize>,
        matched_units: usize,
        matched_tenants: &[TenantId],
        holds: bool,
        info: &SelectWorkerInfo,
    ) {
        let Some(idx) = selected else {
            return;
        };
        let deepest = if matched_tenants.is_empty() {
            0.0
        } else {
            matched_units as f64
        };
        let held = if holds { deepest } else { 0.0 };
        self.note_pick(
            info,
            &workers[idx],
            selection_tag::outcome(held, deepest, false),
        );
    }

    fn log_tree_decision(
        &self,
        selected_url: Option<&str>,
        fallback_url: Option<&str>,
        matched_units: usize,
        input_units: usize,
        matched_tenants: &[TenantId],
        model_id: &str,
    ) -> bool {
        // The branch mirrors the selection's f32 arithmetic; the histogram divides in f64 so exact
        // deciles stay in their bucket.
        let (matched_ratio, histogram_ratio) = if input_units == 0 {
            (0.0, 0.0)
        } else {
            (
                matched_units as f32 / input_units as f32,
                matched_units as f64 / input_units as f64,
            )
        };
        let holds = selected_url
            .is_some_and(|url| matched_tenants.iter().any(|tenant| tenant.as_ref() == url));
        let branch = match selected_url {
            None => "first_healthy_fallback",
            Some(_) if matched_ratio <= self.config.cache_threshold => "expected_wait_fallback",
            Some(_) if holds => "tree_match",
            Some(_) => "spill",
        };
        let selection = self.selection.name();
        Metrics::record_worker_cache_aware_policy_branch(selection, branch);
        Metrics::record_cache_aware_match_ratio(selection, histogram_ratio);
        let credited_units = if branch == "tree_match" {
            matched_units
        } else {
            0
        };
        if cache_trace::enabled() {
            cache_trace::prediction(serde_json::json!({
                "source": "approximate_tree", "branch": branch,
                "matched_units": matched_units, "input_units": input_units, "credited_units": credited_units,
            }));
        }
        debug!(
            index = "tree",
            branch,
            worker = selected_url
                .or(fallback_url)
                .map(Endpoint::redacted_url)
                .as_deref()
                .unwrap_or("none"),
            model_id,
            matched_ratio = f64::from(matched_ratio),
            threshold = f64::from(self.config.cache_threshold),
            matched_units,
            input_units,
            credited_units,
            "Cache-aware selection"
        );
        holds
    }

    fn log_hash_decision(branch: &'static str, level: usize, worker: &str, model_id: &str) {
        if cache_trace::enabled() {
            cache_trace::prediction(serde_json::json!({
                "source": "approximate_hash_index", "branch": branch, "level": level,
            }));
        }
        debug!(
            index = "hash",
            branch, level, worker, model_id, "Cache-aware selection"
        );
    }

    fn select_worker_hash(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
    ) -> Option<usize> {
        let now = Instant::now();

        let tokens: &[u32] = Self::placement_tokens(info).unwrap_or(&[]);
        let applicable_end = self
            .config
            .cache_boundaries
            .partition_point(|&p| p <= tokens.len());
        let applicable = &self.config.cache_boundaries[..applicable_end];

        if self.is_kv_imbalanced(workers, healthy_indices, spill.snapshot()) {
            return self.hash_expected_wait(
                workers,
                info,
                healthy_indices,
                model_id,
                "kv_pressure_expected_wait",
                tokens,
                applicable,
                now,
            );
        }

        if applicable.is_empty() {
            let candidates = self.ungated_candidates(workers, healthy_indices, spill);
            let branch = if tokens.is_empty() {
                "expected_wait_fallback"
            } else {
                "short_request"
            };
            return self.hash_expected_wait(
                workers,
                info,
                &candidates,
                model_id,
                branch,
                tokens,
                applicable,
                now,
            );
        }

        let url_to_idx = Self::healthy_url_index(workers, healthy_indices);
        for &boundary in applicable.iter().rev() {
            let key = (
                boundary,
                hash_token_head(info.cache_namespace, &tokens[..boundary]),
            );
            let holder_candidates = self.live_holder_candidates(&url_to_idx, model_id, key, now);
            if holder_candidates.is_empty() {
                continue;
            }
            let holders: Vec<(usize, f64)> = holder_candidates
                .iter()
                .map(|&idx| (idx, boundary as f64))
                .collect();
            let selected =
                self.select_final_from_affinity(workers, &holders, healthy_indices, spill, info)?;
            let branch = if holder_candidates.contains(&selected) {
                "hash_hit"
            } else {
                "hash_spill"
            };
            self.record_placement(
                model_id,
                info.cache_namespace,
                tokens,
                applicable,
                workers[selected].url(),
                now,
            );
            Self::log_hash_decision(branch, boundary, workers[selected].redacted_url(), model_id);
            return Some(selected);
        }

        let candidates = self.ungated_candidates(workers, healthy_indices, spill);
        self.hash_expected_wait(
            workers,
            info,
            &candidates,
            model_id,
            "expected_wait_fallback",
            tokens,
            applicable,
            now,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn hash_expected_wait(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        candidates: &[usize],
        model_id: &str,
        branch: &'static str,
        tokens: &[u32],
        applicable: &[usize],
        now: Instant,
    ) -> Option<usize> {
        let idx = self.select_expected_wait(workers, candidates, info)?;
        if !applicable.is_empty() {
            self.record_placement(
                model_id,
                info.cache_namespace,
                tokens,
                applicable,
                workers[idx].url(),
                now,
            );
        }
        Self::log_hash_decision(branch, 0, workers[idx].redacted_url(), model_id);
        Some(idx)
    }

    fn healthy_url_index<'a>(
        workers: &'a [Arc<dyn Worker>],
        healthy_indices: &[usize],
    ) -> HashMap<&'a str, Vec<usize>> {
        let mut url_to_idx: HashMap<&str, Vec<usize>> =
            HashMap::with_capacity(healthy_indices.len());
        for &idx in healthy_indices {
            url_to_idx.entry(workers[idx].url()).or_default().push(idx);
        }
        url_to_idx
    }

    fn live_holder_candidates(
        &self,
        url_to_idx: &HashMap<&str, Vec<usize>>,
        model_id: &str,
        key: (usize, u64),
        now: Instant,
    ) -> Vec<usize> {
        let ttl = Duration::from_secs(self.config.cache_ttl_secs);
        self.placement_index
            .live_holders(model_id, key, now, ttl, |holders| {
                holders
                    .iter()
                    .filter_map(|h| url_to_idx.get(h.worker_url.as_str()))
                    .flatten()
                    .copied()
                    .collect()
            })
            .unwrap_or_default()
    }

    fn record_placement(
        &self,
        model_id: &str,
        namespace: Option<CacheNamespace>,
        tokens: &[u32],
        boundaries: &[usize],
        worker_url: &str,
        now: Instant,
    ) {
        let ttl = Duration::from_secs(self.config.cache_ttl_secs);
        self.placement_index.record(
            model_id, namespace, tokens, boundaries, worker_url, now, ttl,
        );
    }

    pub(super) fn sweep_placement_index(
        index: &ModelPlacements,
        ttl: Duration,
        now: Instant,
    ) -> usize {
        index.sweep(ttl, now, Metrics::set_cache_placement_entries)
    }

    fn select_worker_with_tokens(
        &self,
        workers: &[Arc<dyn Worker>],
        tokens: &[u32],
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let tree = self.trees.token_tree_or_new(model_id);

        let (keyed, marker_len) = self.keyed_tokens(info, tokens);
        let keyed: &[u32] = &keyed;

        // The hash is of the page-aligned prefix, the path the tree stores, so it matches the hash
        // a repair page's entry names it by.
        let aligned = tree.aligned_len(keyed.len());
        let path_hash = (self.mesh_attached() && aligned > 0)
            .then(|| kv_index::hash_token_path(&keyed[..aligned]));

        let mut selected_idx: Option<usize> = None;
        let result = tree.match_and_insert_with_hash(keyed, path_hash, |result| {
            let matched = result.matched_token_count.saturating_sub(marker_len);
            let input = result.input_token_count.saturating_sub(marker_len);
            let match_rate = if input == 0 {
                0.0
            } else {
                matched as f32 / input as f32
            };
            let request = self.tree_request(tokens.len(), spill.summary_avg_load());
            selected_idx = if match_rate > self.config.cache_threshold {
                self.select_matched_candidate(
                    workers,
                    healthy_indices,
                    &result.matched_tenants,
                    matched,
                    &request,
                    PrefixUnit::Tokens,
                    spill,
                    info,
                )
            } else {
                self.resolve_selection(
                    workers,
                    healthy_indices,
                    &[],
                    &request,
                    PrefixUnit::Tokens,
                    spill,
                    info,
                )
            };
            selected_idx.map(|idx| workers[idx].url())
        });

        let matched_tokens = result.matched_token_count.saturating_sub(marker_len);
        let holds = self.log_tree_decision(
            selected_idx.map(|idx| workers[idx].url()),
            healthy_indices.first().map(|&idx| workers[idx].url()),
            matched_tokens,
            result.input_token_count.saturating_sub(marker_len),
            &result.matched_tenants,
            model_id,
        );
        self.note_tree_pick(
            workers,
            selected_idx,
            matched_tokens,
            &result.matched_tenants,
            holds,
            info,
        );

        let idx = selected_idx?;
        if let Some(node_hash) = path_hash {
            self.sync_local_insert(
                model_id,
                TreeDelta {
                    tree_kind: TreeKind::Token,
                    node_hash,
                    worker_url: workers[idx].url().to_string(),
                    epoch: 0,
                },
            );
        }
        Some(idx)
    }

    fn select_worker_with_text(
        &self,
        workers: &[Arc<dyn Worker>],
        text: &str,
        healthy_indices: &[usize],
        spill: SpillPoolContext<'_>,
        model_id: &str,
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let tree = self.trees.string_tree_or_new(model_id);

        let (keyed, marker_len) = Self::keyed_text(info, text);
        let keyed: &str = &keyed;

        let path_hash =
            (self.mesh_attached() && !keyed.is_empty()).then(|| kv_index::hash_node_path(keyed));

        // Unpartitioned keys strip leading marker delimiters; size the exact
        // text slice the tree matched against.
        let body = if marker_len == 0 { keyed } else { text };
        let input_bytes = body.len();
        let mut matched_bytes_out = 0usize;
        let mut selected_idx: Option<usize> = None;
        let result = tree.match_and_insert_with_hash(keyed, path_hash, |result| {
            let matched_chars = result.matched_char_count.saturating_sub(marker_len);
            let matched = if matched_chars == 0 {
                0
            } else if result.matched_char_count == result.input_char_count {
                input_bytes
            } else if result.input_char_count.saturating_sub(marker_len) == input_bytes {
                matched_chars
            } else {
                body.chars().take(matched_chars).map(char::len_utf8).sum()
            };
            matched_bytes_out = matched;
            let input = input_bytes;
            let match_rate = if input == 0 {
                0.0
            } else {
                matched as f32 / input as f32
            };
            let request = self.tree_request(input, spill.summary_avg_load());
            selected_idx = if match_rate > self.config.cache_threshold {
                self.select_matched_candidate(
                    workers,
                    healthy_indices,
                    &result.matched_tenants,
                    matched,
                    &request,
                    PrefixUnit::Bytes,
                    spill,
                    info,
                )
            } else {
                self.resolve_selection(
                    workers,
                    healthy_indices,
                    &[],
                    &request,
                    PrefixUnit::Bytes,
                    spill,
                    info,
                )
            };
            selected_idx.map(|idx| workers[idx].url())
        });

        let holds = self.log_tree_decision(
            selected_idx.map(|idx| workers[idx].url()),
            healthy_indices.first().map(|&idx| workers[idx].url()),
            matched_bytes_out,
            input_bytes,
            &result.matched_tenants,
            model_id,
        );
        self.note_tree_pick(
            workers,
            selected_idx,
            matched_bytes_out,
            &result.matched_tenants,
            holds,
            info,
        );

        let idx = selected_idx?;
        if let Some(node_hash) = path_hash {
            self.sync_local_insert(
                model_id,
                TreeDelta {
                    tree_kind: TreeKind::String,
                    node_hash,
                    worker_url: workers[idx].url().to_string(),
                    epoch: 0,
                },
            );
        }
        Some(idx)
    }
}

impl Default for CacheAwarePolicy {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
