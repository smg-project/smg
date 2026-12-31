//! Manual routing policy based on routing key header
//!
//! This policy provides sticky session routing where each unique routing key
//! is consistently mapped to the same worker. Unlike consistent hashing,
//! this policy:
//! - Does NOT redistribute any sessions when workers are added
//! - Only remaps sessions when their assigned worker becomes unhealthy
//! - Maintains up to 2 candidate workers per routing key for fast failover
//!
//! Use this when you need stronger stickiness guarantees than consistent hashing,
//! for example with stateful chat sessions where context is stored on the worker.
//!
//! ## Key sources
//! - `X-SMG-Routing-Key`: The preferred routing key for sticky session routing
//! - `SelectWorkerInfo::rid_key`: the fallback session key derived from the
//!   request body's `rid` (populated under `--routing-key-override`)

use std::{
    borrow::Borrow,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use dashmap::{mapref::entry::Entry, DashMap};
use rand::RngExt;
use smg_worker::identity::basic::Worker;
use tracing::info;

use super::{
    get_healthy_worker_indices, is_pre_admitted, utils::PeriodicTask, LoadBalancingPolicy,
    SelectWorkerInfo, WorkerRole,
};
use crate::{
    config::ManualAssignmentMode, observability::metrics::Metrics,
    routers::common::header_utils::extract_routing_key_hint,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExecutionBranch {
    NoHealthyWorkers,
    OccupiedHit,
    OccupiedMiss,
    Vacant,
    NoRoutingId,
    CapRespill,
}

impl ExecutionBranch {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::NoHealthyWorkers => "no_healthy_workers",
            Self::OccupiedHit => "occupied_hit",
            Self::OccupiedMiss => "occupied_miss",
            Self::Vacant => "vacant",
            Self::NoRoutingId => "no_routing_id",
            Self::CapRespill => "cap_respill",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PinState {
    Pinned(usize),
    Stale,
    Vacant,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RoutingId(String);

impl RoutingId {
    fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl Borrow<str> for RoutingId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

const MAX_CANDIDATE_WORKERS: usize = 2;

const MAX_ROUTING_KEYS: usize = 4_194_304;

#[derive(Debug, Clone)]
pub struct ManualConfig {
    pub eviction_interval_secs: u64,
    pub max_idle_secs: u64,
    pub assignment_mode: ManualAssignmentMode,
}

impl Default for ManualConfig {
    fn default() -> Self {
        Self {
            eviction_interval_secs: 60,
            max_idle_secs: 4 * 3600,
            assignment_mode: ManualAssignmentMode::Random,
        }
    }
}

/// Coalesce shared-read timestamp updates within 1 ms so concurrent hits on one hot key keep
/// the entry's cache line shared instead of write-bouncing on every nanosecond.
const TOUCH_COALESCE_NS: u64 = 1_000_000;

const STACK_KEY_CAP: usize = 128;

fn elapsed_ns(origin: Instant, now: Instant) -> u64 {
    u64::try_from(now.saturating_duration_since(origin).as_nanos()).unwrap_or(u64::MAX)
}

fn with_namespaced_key<R>(role: WorkerRole, routing_id: &str, f: impl FnOnce(&str) -> R) -> R {
    let prefix = role.routing_id_prefix();
    if prefix.is_empty() {
        return f(routing_id);
    }
    let total = prefix.len().saturating_add(routing_id.len());
    if total <= STACK_KEY_CAP {
        let mut buf = [0u8; STACK_KEY_CAP];
        buf[..prefix.len()].copy_from_slice(prefix.as_bytes());
        buf[prefix.len()..total].copy_from_slice(routing_id.as_bytes());
        if let Ok(key) = std::str::from_utf8(&buf[..total]) {
            return f(key);
        }
    }
    let namespaced = format!("{prefix}{routing_id}");
    f(&namespaced)
}

#[derive(Debug)]
struct Node {
    candi_worker_urls: Vec<String>,
    last_access_ns: AtomicU64,
}

impl Node {
    fn new(url: String, now_ns: u64) -> Self {
        Self {
            candi_worker_urls: vec![url],
            last_access_ns: AtomicU64::new(now_ns),
        }
    }

    fn touch(&self, now_ns: u64) {
        let prev = self.last_access_ns.load(Ordering::Relaxed);
        if now_ns.saturating_sub(prev) >= TOUCH_COALESCE_NS {
            self.last_access_ns.fetch_max(now_ns, Ordering::Relaxed);
        }
    }

    fn touch_mut(&mut self, now_ns: u64) {
        let slot = self.last_access_ns.get_mut();
        *slot = (*slot).max(now_ns);
    }

    #[cfg(test)]
    fn last_access(&self, origin: Instant) -> Instant {
        origin + Duration::from_nanos(self.last_access_ns.load(Ordering::Relaxed))
    }

    fn push_bounded(&mut self, url: String) {
        while self.candi_worker_urls.len() >= MAX_CANDIDATE_WORKERS {
            self.candi_worker_urls.remove(0);
        }
        self.candi_worker_urls.push(url);
    }
}

#[derive(Debug)]
pub struct ManualPolicy {
    routing_map: Arc<DashMap<RoutingId, Node>>,
    /// Entry count, kept where the map changes (new key, idle eviction) and published to the size
    /// gauge from there: `DashMap::len` locks and walks every shard, so selection does not call it.
    entries: Arc<AtomicUsize>,
    origin: Instant,
    assignment_mode: ManualAssignmentMode,
    _eviction_task: Option<PeriodicTask>,
}

impl Default for ManualPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ManualPolicy {
    /// Remaining entries leave the size gauge. The eviction task is stopped and joined first, so no
    /// pass sits between its `retain` and its decrement when the count is read.
    fn drop(&mut self) {
        self._eviction_task.take();
        let remaining = self.entries.swap(0, Ordering::Relaxed);
        if remaining > 0 {
            Metrics::manual_policy_cache_entries_evicted(remaining);
        }
    }
}

impl ManualPolicy {
    pub fn new() -> Self {
        Self::with_config(ManualConfig::default())
    }

    pub fn with_config(config: ManualConfig) -> Self {
        let routing_map = Arc::new(DashMap::<RoutingId, Node>::new());
        let entries = Arc::new(AtomicUsize::new(0));
        let origin = Instant::now();

        let eviction_task = if config.eviction_interval_secs > 0 && config.max_idle_secs > 0 {
            let routing_map_clone = Arc::clone(&routing_map);
            let entries_clone = Arc::clone(&entries);
            let max_idle = Duration::from_secs(config.max_idle_secs);

            Some(PeriodicTask::spawn(
                config.eviction_interval_secs,
                "ManualPolicyEviction",
                move || {
                    evict_idle(
                        &routing_map_clone,
                        &entries_clone,
                        origin,
                        max_idle,
                        Instant::now(),
                    );
                },
            ))
        } else {
            None
        };

        Self {
            routing_map,
            entries,
            origin,
            assignment_mode: config.assignment_mode,
            _eviction_task: eviction_task,
        }
    }

    fn now_ns(&self) -> u64 {
        elapsed_ns(self.origin, Instant::now())
    }

    fn is_full(&self) -> bool {
        self.entries.load(Ordering::Relaxed) >= MAX_ROUTING_KEYS
    }

    /// The gauge moves by one, not to the count read back. Racing inserts into different shards may
    /// each take the last room, exceeding the maximum by one key per shard.
    fn admits_new_entry(&self) -> bool {
        if self.is_full() {
            return false;
        }
        self.entries.fetch_add(1, Ordering::Relaxed);
        Metrics::manual_policy_cache_entry_added();
        true
    }

    #[cfg(test)]
    pub(crate) fn entry_count(&self) -> usize {
        self.entries.load(Ordering::Relaxed)
    }

    fn select_new_worker(&self, workers: &[Arc<dyn Worker>], healthy_indices: &[usize]) -> usize {
        match self.assignment_mode {
            ManualAssignmentMode::Random => random_select(healthy_indices),
            ManualAssignmentMode::MinLoad | ManualAssignmentMode::Delegate => {
                min_load_select(workers, healthy_indices)
            }
            ManualAssignmentMode::MinGroup => min_group_select(workers, healthy_indices),
        }
    }

    pub(crate) fn assignment_mode(&self) -> ManualAssignmentMode {
        self.assignment_mode
    }

    /// Refreshes `last_access` when an entry exists, so probing counts as use.
    pub(crate) fn peek_pin(
        &self,
        workers: &[Arc<dyn Worker>],
        key: &str,
        eligible: impl Fn(usize) -> bool,
    ) -> PinState {
        match self.routing_map.get(key) {
            Some(entry) => {
                entry.touch(self.now_ns());
                match find_healthy_worker(&entry.candi_worker_urls, workers, eligible) {
                    Some(idx) => PinState::Pinned(idx),
                    None => PinState::Stale,
                }
            }
            None => PinState::Vacant,
        }
    }

    pub(crate) fn pin_front(&self, key: &str, url: &str) {
        let now_ns = self.now_ns();
        if let Some(entry) = self.routing_map.get(key) {
            if entry.candi_worker_urls.first().is_some_and(|u| u == url)
                && !entry.candi_worker_urls[1..].iter().any(|u| u == url)
            {
                entry.touch(now_ns);
                return;
            }
        }
        let front = |node: &mut Node| {
            node.candi_worker_urls.retain(|u| u != url);
            node.candi_worker_urls.insert(0, url.to_string());
            node.candi_worker_urls.truncate(MAX_CANDIDATE_WORKERS);
            node.touch_mut(now_ns);
        };
        if let Some(mut entry) = self.routing_map.get_mut(key) {
            front(&mut entry);
            return;
        }
        // A full map records no new key; look up once more first: an entry made since the miss
        // above takes the pin.
        if self.is_full() {
            if let Some(mut entry) = self.routing_map.get_mut(key) {
                front(&mut entry);
            }
            return;
        }
        match self.routing_map.entry(RoutingId::new(key)) {
            Entry::Occupied(mut entry) => front(entry.get_mut()),
            Entry::Vacant(entry) => {
                if self.admits_new_entry() {
                    entry.insert(Node::new(url.to_string(), now_ns));
                }
            }
        }
    }

    pub(crate) fn assign_pin(
        &self,
        workers: &[Arc<dyn Worker>],
        key: &str,
        healthy_indices: &[usize],
    ) -> (usize, ExecutionBranch) {
        self.select_by_routing_id(workers, key, healthy_indices)
    }

    pub(crate) fn assign_index(
        &self,
        workers: &[Arc<dyn Worker>],
        healthy_indices: &[usize],
    ) -> usize {
        self.select_new_worker(workers, healthy_indices)
    }

    fn try_occupied_hit(
        &self,
        workers: &[Arc<dyn Worker>],
        routing_id: &str,
        eligible: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        let entry = self.routing_map.get(routing_id)?;
        let idx = find_healthy_worker(&entry.candi_worker_urls, workers, eligible)?;
        entry.touch(self.now_ns());
        Some(idx)
    }

    fn select_by_routing_id(
        &self,
        workers: &[Arc<dyn Worker>],
        routing_id: &str,
        healthy_indices: &[usize],
    ) -> (usize, ExecutionBranch) {
        let eligible = |idx: usize| healthy_indices.contains(&idx);
        if let Some(idx) = self.try_occupied_hit(workers, routing_id, eligible) {
            return (idx, ExecutionBranch::OccupiedHit);
        }
        let now_ns = self.now_ns();
        let occupied = |node: &mut Node| {
            node.touch_mut(now_ns);
            if let Some(idx) = find_healthy_worker(&node.candi_worker_urls, workers, eligible) {
                (idx, ExecutionBranch::OccupiedHit)
            } else {
                let selected_idx = self.select_new_worker(workers, healthy_indices);
                node.push_bounded(workers[selected_idx].url().to_string());
                (selected_idx, ExecutionBranch::OccupiedMiss)
            }
        };
        if let Some(mut entry) = self.routing_map.get_mut(routing_id) {
            return occupied(&mut entry);
        }
        // A full map looks up once more first, so a pin written since the miss above is followed.
        if self.is_full() {
            if let Some(mut entry) = self.routing_map.get_mut(routing_id) {
                return occupied(&mut entry);
            }
            let selected_idx = self.select_new_worker(workers, healthy_indices);
            return (selected_idx, ExecutionBranch::Vacant);
        }
        match self.routing_map.entry(RoutingId::new(routing_id)) {
            Entry::Occupied(mut entry) => occupied(entry.get_mut()),
            Entry::Vacant(entry) => {
                let selected_idx = self.select_new_worker(workers, healthy_indices);
                if self.admits_new_entry() {
                    entry.insert(Node::new(workers[selected_idx].url().to_string(), now_ns));
                }
                (selected_idx, ExecutionBranch::Vacant)
            }
        }
    }

    fn select_worker_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> (Option<usize>, ExecutionBranch) {
        if workers.is_empty() {
            return (None, ExecutionBranch::NoHealthyWorkers);
        }

        // Explicit conversation affinity must survive a fresh request ID on
        // each call. The rid-derived session key only fills in a missing key.
        let routing_id = info
            .routing_key
            .or_else(|| extract_routing_key_hint(info.headers))
            .or(info.rid_key);
        if let Some(routing_id) = routing_id {
            let pre_admitted = is_pre_admitted();
            let eligible = |idx: usize| pre_admitted || info.admits(workers[idx].routing_state());
            // PD roles namespace the key so prefill and decode stick independently.
            return with_namespaced_key(info.role, routing_id, |key| {
                if let Some(idx) = self.try_occupied_hit(workers, key, eligible) {
                    return (Some(idx), ExecutionBranch::OccupiedHit);
                }
                let healthy_indices = get_healthy_worker_indices(workers, info);
                if healthy_indices.is_empty() {
                    return (None, ExecutionBranch::NoHealthyWorkers);
                }
                let (idx, branch) = self.select_by_routing_id(workers, key, &healthy_indices);
                (Some(idx), branch)
            });
        }

        let healthy_indices = get_healthy_worker_indices(workers, info);
        if healthy_indices.is_empty() {
            return (None, ExecutionBranch::NoHealthyWorkers);
        }
        (
            Some(self.select_new_worker(workers, &healthy_indices)),
            ExecutionBranch::NoRoutingId,
        )
    }
}

impl LoadBalancingPolicy for ManualPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        let (result, branch) = self.select_worker_impl(workers, info);
        Metrics::record_worker_manual_policy_branch(branch.as_str());
        result
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "manual"
    }

    fn honors_routing_key(&self) -> bool {
        true
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn evict_idle(
    routing_map: &DashMap<RoutingId, Node>,
    entries: &AtomicUsize,
    origin: Instant,
    max_idle: Duration,
    now: Instant,
) -> usize {
    let now_ns = elapsed_ns(origin, now);
    let max_idle_ns = max_idle.as_nanos();
    let mut evicted = 0;
    routing_map.retain(|_, node| {
        let last_ns = *node.last_access_ns.get_mut();
        let kept = u128::from(now_ns.saturating_sub(last_ns)) < max_idle_ns;
        if !kept {
            evicted += 1;
        }
        kept
    });
    if evicted > 0 {
        let remaining = entries
            .fetch_sub(evicted, Ordering::Relaxed)
            .saturating_sub(evicted);
        Metrics::manual_policy_cache_entries_evicted(evicted);
        info!(
            "ManualPolicy TTL eviction: evicted {} entries, remaining {} (max_idle: {}s)",
            evicted,
            remaining,
            max_idle.as_secs()
        );
    }
    evicted
}

fn find_healthy_worker(
    urls: &[String],
    workers: &[Arc<dyn Worker>],
    eligible: impl Fn(usize) -> bool,
) -> Option<usize> {
    urls.iter()
        .filter_map(|url| find_worker_index_by_url(workers, url))
        .find(|&idx| eligible(idx))
}

fn find_worker_index_by_url(workers: &[Arc<dyn Worker>], url: &str) -> Option<usize> {
    workers.iter().position(|w| w.url() == url)
}

fn random_select(healthy_indices: &[usize]) -> usize {
    let mut rng = rand::rng();
    let random_idx = rng.random_range(0..healthy_indices.len());
    healthy_indices[random_idx]
}

fn select_min_by<K, V, F>(indices: &[K], get_value: F) -> K
where
    K: Copy,
    V: Ord,
    F: Fn(K) -> V,
{
    // One pass, no list of ties: the n-th candidate tied for the minimum replaces the pick with
    // probability 1/n, so every tied candidate is equally likely.
    let mut rng = rand::rng();
    let mut pick: Option<(K, V)> = None;
    let mut ties: u32 = 0;
    for &idx in indices {
        let val = get_value(idx);
        match pick.as_ref().map(|(_, min)| val.cmp(min)) {
            None | Some(std::cmp::Ordering::Less) => {
                pick = Some((idx, val));
                ties = 1;
            }
            Some(std::cmp::Ordering::Equal) => {
                ties += 1;
                if rng.random_range(0..ties) == 0 {
                    pick = Some((idx, val));
                }
            }
            Some(std::cmp::Ordering::Greater) => {}
        }
    }
    match pick {
        Some((idx, _)) => idx,
        // Every caller returns early on an empty pool, so a pick always exists.
        None => indices[0],
    }
}

fn min_load_select(workers: &[Arc<dyn Worker>], healthy_indices: &[usize]) -> usize {
    select_min_by(healthy_indices, |idx| workers[idx].load())
}

fn min_group_select(workers: &[Arc<dyn Worker>], healthy_indices: &[usize]) -> usize {
    select_min_by(healthy_indices, |idx| workers[idx].routing_key_load())
}

#[cfg(test)]
#[path = "../../tests/unit/policies/manual/tests.rs"]
mod tests;
