//! Prefix hashing groups requests for KV cache reuse without tracking exact radix-tree matches.

use std::{cell::Cell, iter, sync::Arc};

use smg_worker::identity::basic::Worker;
use tracing::debug;

use super::{LoadBalancingPolicy, SelectWorkerInfo};
use crate::{engine_host::hash_ring::ring_key, observability::metrics::Metrics};

#[derive(Debug, Clone)]
pub struct PrefixHashConfig {
    pub prefix_token_count: usize,

    /// Relative threshold as a multiple of average load (default 1.25). As in `cache_aware`,
    /// overload requires exceeding both this threshold and the absolute margin above average.
    pub load_factor: f64,

    /// Absolute margin above average, in requests (default 10). It limits false positives
    /// when each router replica sees only a small share of a worker's load.
    pub balance_abs_threshold: usize,

    /// Resolved shared token positions where engines retain prefix state, in ascending order.
    pub cache_boundaries: Vec<usize>,
}

impl Default for PrefixHashConfig {
    fn default() -> Self {
        Self {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Branch {
    NoHealthyWorkers,
    NoRoutingKey,
    RingHit,
    LoadBalanceWalk,
    FallbackLeastLoad,
}

impl Branch {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::NoHealthyWorkers => "no_healthy_workers",
            Self::NoRoutingKey => "no_routing_key",
            Self::RingHit => "ring_hit",
            Self::LoadBalanceWalk => "load_balance_walk",
            Self::FallbackLeastLoad => "fallback_least_load",
        }
    }
}

const CHARS_PER_TOKEN: usize = 4;

/// Consistent hashing of prefixes for KV cache locality, with load-based fallback.
#[derive(Debug)]
pub struct PrefixHashPolicy {
    config: PrefixHashConfig,
    /// Prefix-max character budget for each `config.cache_boundaries` entry, avoiding a per-step
    /// rescan when `text_boundary_prefixes` walks backward.
    text_boundary_budgets: Vec<usize>,
}

impl PrefixHashPolicy {
    pub fn new(config: PrefixHashConfig) -> Self {
        let mut max_budget = 0usize;
        let text_boundary_budgets = config
            .cache_boundaries
            .iter()
            .map(|&boundary| {
                max_budget = max_budget.max(boundary.saturating_mul(CHARS_PER_TOKEN));
                max_budget
            })
            .collect();
        Self {
            config,
            text_boundary_budgets,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(PrefixHashConfig::default())
    }

    #[inline]
    fn fixed_depth_token_prefix<'a>(&self, tokens: &'a [u32]) -> &'a [u8] {
        let prefix_len = tokens.len().min(self.config.prefix_token_count);
        bytemuck::cast_slice(&tokens[..prefix_len])
    }

    #[inline]
    fn fixed_depth_text_prefix<'a>(&self, text: &'a str) -> &'a [u8] {
        let budget = self
            .config
            .prefix_token_count
            .saturating_mul(CHARS_PER_TOKEN);
        let end = text
            .char_indices()
            .nth(budget)
            .map_or(text.len(), |(offset, _)| offset);

        &text.as_bytes()[..end]
    }

    fn token_boundary_prefixes<'a>(
        &'a self,
        tokens: &'a [u32],
    ) -> impl Iterator<Item = (usize, &'a [u8])> + 'a {
        self.config
            .cache_boundaries
            .iter()
            .rev()
            .filter(|&&boundary| boundary <= tokens.len())
            .map(|&boundary| (boundary, bytemuck::cast_slice(&tokens[..boundary])))
    }

    fn text_boundary_prefixes<'a>(
        &'a self,
        text: &'a str,
    ) -> impl Iterator<Item = (usize, &'a [u8])> + 'a {
        let mut chars = text.char_indices();
        let (mut consumed, mut valid, mut cur_end, mut cur_consumed) = (0, 0, 0, 0);
        for &budget in &self.text_boundary_budgets {
            while consumed < budget && chars.next().is_some() {
                consumed += 1;
            }
            if consumed < budget {
                break;
            }
            cur_end = chars
                .clone()
                .next()
                .map_or(text.len(), |(offset, _)| offset);
            cur_consumed = consumed;
            valid += 1;
        }
        let mut remaining: usize = valid;
        iter::from_fn(move || {
            remaining = remaining.checked_sub(1)?;
            let boundary = self.config.cache_boundaries[remaining];
            let target = self.text_boundary_budgets[remaining];
            let drop_chars = cur_consumed - target;
            if drop_chars > 0 {
                if let Some((offset, _)) = text[..cur_end].char_indices().rev().nth(drop_chars - 1)
                {
                    cur_end = offset;
                }
                cur_consumed = target;
            }
            Some((boundary, &text.as_bytes()[..cur_end]))
        })
    }

    fn least_loaded_healthy(workers: &[Arc<dyn Worker>]) -> Option<usize> {
        let pre_admitted = super::is_pre_admitted();
        workers
            .iter()
            .enumerate()
            .filter(|(_, w)| pre_admitted || w.is_healthy_and_eligible())
            .min_by_key(|(_, w)| w.load())
            .map(|(idx, _)| idx)
    }

    /// The extra request in the average represents the incoming request.
    #[inline]
    fn load_ok(&self, worker_load: usize, total_load: usize, num_workers: usize) -> bool {
        if total_load == 0 || num_workers == 0 {
            return true;
        }

        let avg_load = (total_load + 1) as f64 / num_workers as f64;
        let threshold = (avg_load * self.config.load_factor)
            .max(avg_load + self.config.balance_abs_threshold as f64);

        (worker_load as f64) <= threshold
    }

    /// Supply `(level, key bytes)` deepest first; level 0 means fixed depth or a routing key.
    /// If all targets found are overloaded, take the least loaded acceptable worker, else the
    /// deepest target found.
    fn find_worker_with_load_balance<'a>(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        candidates: impl IntoIterator<Item = (usize, &'a [u8])>,
    ) -> (Option<usize>, Branch, usize) {
        let pre_admitted = super::is_pre_admitted();
        let is_eligible = |w: &Arc<dyn Worker>| pre_admitted || w.is_healthy_and_eligible();
        let mut pool_load: Option<(usize, usize)> = None;

        if let Some(ref ring) = info.hash_ring {
            let ring_ineligible = Cell::new(0usize);
            // For a ring URL with multiple matches, use the last healthy, eligible worker.
            let healthy_at = |url: &str| {
                for (idx, worker) in workers.iter().enumerate().rev() {
                    if worker.url() == url {
                        if is_eligible(worker) {
                            return Some(idx);
                        }
                        ring_ineligible.set(ring_ineligible.get() + 1);
                    }
                }
                None
            };

            let mut initial: Option<(usize, usize)> = None;
            let mut key_buf = [0u8; 16];
            for (level, key_bytes) in candidates {
                let prefix_hash = xxhash_rust::xxh3::xxh3_64(key_bytes);
                let key = ring_key(prefix_hash, &mut key_buf);

                ring_ineligible.set(0);
                let found = Cell::new(None);
                ring.find_healthy_url(key, |url| {
                    found.set(healthy_at(url));
                    found.get().is_some()
                });
                let Some(idx) = found.get() else {
                    if ring_ineligible.get() == workers.len() {
                        return (None, Branch::NoHealthyWorkers, 0);
                    }
                    // HashRing::walk_from visits every member, so a miss is a miss for all keys.
                    break;
                };

                let worker_load = workers[idx].load();
                // load_ok's threshold is at least avg + balance_abs_threshold (avg > 0), so this passes.
                if worker_load <= self.config.balance_abs_threshold {
                    return (Some(idx), Branch::RingHit, level);
                }
                let (total_load, num_workers) = match pool_load {
                    Some(cached) => cached,
                    None => {
                        let mut owner_eligible = false;
                        let computed = workers
                            .iter()
                            .enumerate()
                            .filter(|(_, w)| is_eligible(w))
                            .fold((0, 0), |(total, count), (i, w)| {
                                let load = if i == idx {
                                    owner_eligible = true;
                                    worker_load
                                } else {
                                    w.load()
                                };
                                (total + load, count + 1)
                            });
                        pool_load = Some(computed);
                        if !owner_eligible {
                            continue;
                        }
                        computed
                    }
                };
                if self.load_ok(worker_load, total_load, num_workers) {
                    return (Some(idx), Branch::RingHit, level);
                }
                if initial.is_none() {
                    initial = Some((idx, level));
                }
            }

            if let (Some((initial_idx, initial_level)), Some((total_load, num_workers))) =
                (initial, pool_load)
            {
                let least_loaded = workers
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| is_eligible(w))
                    .map(|(idx, w)| (idx, w.load()))
                    .filter(|&(_, load)| self.load_ok(load, total_load, num_workers))
                    .min_by_key(|&(_, load)| load);

                if let Some((idx, _)) = least_loaded {
                    return (Some(idx), Branch::LoadBalanceWalk, 0);
                }

                if is_eligible(&workers[initial_idx]) {
                    return (Some(initial_idx), Branch::LoadBalanceWalk, initial_level);
                }
            }
        }

        match Self::least_loaded_healthy(workers) {
            Some(idx) => (Some(idx), Branch::FallbackLeastLoad, 0),
            None => (None, Branch::NoHealthyWorkers, 0),
        }
    }

    fn select_worker_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> (Option<usize>, Branch, usize) {
        if workers.is_empty() {
            return (None, Branch::NoHealthyWorkers, 0);
        }

        if let Some(key) = info.routing_key {
            return self.find_worker_with_load_balance(workers, info, [(0, key.as_bytes())]);
        }
        match (info.tokens, info.request_text) {
            (Some(tokens), _) if !tokens.is_empty() => {
                let mut candidates = self.token_boundary_prefixes(tokens).peekable();
                if candidates.peek().is_none() {
                    return self.find_worker_with_load_balance(
                        workers,
                        info,
                        [(0, self.fixed_depth_token_prefix(tokens))],
                    );
                }
                self.find_worker_with_load_balance(workers, info, candidates)
            }
            (_, Some(text)) if !text.is_empty() => {
                let mut candidates = self.text_boundary_prefixes(text).peekable();
                if candidates.peek().is_none() {
                    return self.find_worker_with_load_balance(
                        workers,
                        info,
                        [(0, self.fixed_depth_text_prefix(text))],
                    );
                }
                self.find_worker_with_load_balance(workers, info, candidates)
            }
            _ => (Self::least_loaded_healthy(workers), Branch::NoRoutingKey, 0),
        }
    }
}

impl LoadBalancingPolicy for PrefixHashPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        let (result, branch, level) = self.select_worker_impl(workers, info);
        Metrics::record_worker_prefix_hash_policy_branch(branch.as_str());
        debug!(
            branch = branch.as_str(),
            level,
            worker = result.map_or("none", |idx| workers[idx].redacted_url()),
            model_id = result.map_or("none", |idx| workers[idx].model_id()),
            "Prefix-hash selection"
        );
        result
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "prefix_hash"
    }

    fn needs_request_text(&self) -> bool {
        true
    }

    fn needs_request_text_with_tokens(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/prefix_hash/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/policies/prefix_hash/zero_alloc_and_consistency.rs"]
mod zero_alloc_and_consistency;
