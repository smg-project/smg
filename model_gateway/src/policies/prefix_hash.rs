//! Prefix hashing groups requests for KV cache reuse without tracking exact radix-tree matches.

use std::{cell::Cell, sync::Arc};

use smg_grand_central::policies::consistent_hashing::Head;
use smg_worker::identity::basic::Worker;
use tracing::debug;

use super::{hash_ring::HashRing, LoadBalancingPolicy, SelectWorkerInfo};
use crate::observability::metrics::Metrics;

#[derive(Debug, Clone)]
pub struct PrefixHashConfig {
    pub prefix_token_count: usize,

    /// Relative threshold as a multiple of average load (default 1.25). As in `cache_aware`,
    /// overload requires exceeding both this threshold and the absolute margin above average.
    pub load_factor: f64,

    /// Upper cap on the absolute margin above average, in requests (default 10).
    /// Effective margin is `min(cap, max(4, ceil(2 * sqrt(avg))))`.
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
const MIN_ABSOLUTE_MARGIN: f64 = 4.0;

/// Consistent hashing of prefixes for KV cache locality, with load-based fallback.
#[derive(Debug)]
pub struct PrefixHashPolicy {
    config: PrefixHashConfig,
}

impl PrefixHashPolicy {
    pub fn new(config: PrefixHashConfig) -> Self {
        Self { config }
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

    fn token_boundary_prefixes<'a>(&self, tokens: &'a [u32]) -> Vec<(usize, &'a [u8])> {
        self.config
            .cache_boundaries
            .iter()
            .rev()
            .filter(|&&boundary| boundary <= tokens.len())
            .map(|&boundary| (boundary, bytemuck::cast_slice(&tokens[..boundary])))
            .collect()
    }

    fn text_boundary_prefixes<'a>(&self, text: &'a str) -> Vec<(usize, &'a [u8])> {
        let mut prefixes = Vec::new();
        let mut chars = text.char_indices();
        let mut consumed = 0usize;
        for &boundary in &self.config.cache_boundaries {
            let budget = boundary.saturating_mul(CHARS_PER_TOKEN);
            while consumed < budget && chars.next().is_some() {
                consumed += 1;
            }
            if consumed < budget {
                break;
            }
            let end = chars
                .clone()
                .next()
                .map_or(text.len(), |(offset, _)| offset);
            prefixes.push((boundary, &text.as_bytes()[..end]));
        }
        prefixes.reverse();
        prefixes
    }

    fn least_loaded_healthy(workers: &[Arc<dyn Worker>]) -> Option<usize> {
        workers
            .iter()
            .enumerate()
            .filter(|(_, w)| super::is_pre_admitted() || w.is_healthy_and_eligible())
            .min_by_key(|(_, w)| w.load())
            .map(|(idx, _)| idx)
    }

    /// The ring hashes all 16 lowercase hex digits, including leading zeros.
    #[expect(
        clippy::expect_used,
        reason = "sixteen hex digits are ASCII, so the buffer is always a str"
    )]
    #[inline(always)]
    fn ring_key(prefix_hash: u64, buf: &mut [u8; 16]) -> &str {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        for (i, byte) in buf.iter_mut().enumerate() {
            *byte = DIGITS[((prefix_hash >> (60 - 4 * i)) & 0xf) as usize];
        }
        std::str::from_utf8(buf).expect("hex digits are ASCII")
    }

    /// Grand Central's `LentRing::head_position` must agree with this policy's ring lookup.
    pub(crate) fn head_position(head: Head<'_>) -> u64 {
        let bytes: &[u8] = match head {
            Head::Tokens(ids) => bytemuck::cast_slice(ids),
            Head::Text(text) => text.as_bytes(),
        };
        let mut buf = [0u8; 16];
        let key = Self::ring_key(xxhash_rust::xxh3::xxh3_64(bytes), &mut buf);
        HashRing::hash_position(key)
    }

    /// The extra request in the average represents the incoming request.
    #[inline]
    fn load_ok(&self, worker_load: usize, total_load: usize, num_workers: usize) -> bool {
        if total_load == 0 || num_workers == 0 {
            return true;
        }

        let avg_load = (total_load + 1) as f64 / num_workers as f64;
        let swing = (2.0 * avg_load.sqrt()).ceil().max(MIN_ABSOLUTE_MARGIN);
        let effective = (self.config.balance_abs_threshold as f64).min(swing);
        let threshold = (avg_load * self.config.load_factor).max(avg_load + effective);

        (worker_load as f64) <= threshold
    }

    /// Supply `(level, key bytes)` deepest first; level 0 means fixed depth or a routing key.
    /// If all targets found are overloaded, take the least loaded acceptable worker, else the
    /// deepest target found.
    fn find_worker_with_load_balance(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        candidates: &[(usize, &[u8])],
    ) -> (Option<usize>, Branch, usize) {
        let healthy_workers: Vec<(usize, &Arc<dyn Worker>)> = workers
            .iter()
            .enumerate()
            .filter(|(_, w)| super::is_pre_admitted() || w.is_healthy_and_eligible())
            .collect();

        if healthy_workers.is_empty() {
            return (None, Branch::NoHealthyWorkers, 0);
        }

        let total_load: usize = healthy_workers.iter().map(|(_, w)| w.load()).sum();
        let num_workers = healthy_workers.len();

        if let Some(ref ring) = info.hash_ring {
            // For a ring URL with multiple matches, use the last healthy, eligible worker.
            let healthy_at = |url: &str| {
                healthy_workers
                    .iter()
                    .rfind(|(_, worker)| worker.url() == url)
            };

            let mut initial: Option<(usize, usize)> = None;
            let mut key_buf = [0u8; 16];
            for &(level, key_bytes) in candidates {
                let prefix_hash = xxhash_rust::xxh3::xxh3_64(key_bytes);
                let key = Self::ring_key(prefix_hash, &mut key_buf);

                let found = Cell::new(None);
                if ring
                    .find_healthy_url(key, |url| {
                        found.set(healthy_at(url));
                        found.get().is_some()
                    })
                    .is_none()
                {
                    continue;
                }
                let Some(&(idx, worker)) = found.get() else {
                    continue;
                };

                if self.load_ok(worker.load(), total_load, num_workers) {
                    return (Some(idx), Branch::RingHit, level);
                }
                if initial.is_none() {
                    initial = Some((idx, level));
                }
            }

            if let Some((initial_idx, initial_level)) = initial {
                let least_loaded = healthy_workers
                    .iter()
                    .filter(|(_, w)| self.load_ok(w.load(), total_load, num_workers))
                    .min_by_key(|(_, w)| w.load());

                if let Some(&(idx, _)) = least_loaded {
                    return (Some(idx), Branch::LoadBalanceWalk, 0);
                }

                return (Some(initial_idx), Branch::LoadBalanceWalk, initial_level);
            }
        }

        (
            Self::least_loaded_healthy(workers),
            Branch::FallbackLeastLoad,
            0,
        )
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
            return self.find_worker_with_load_balance(workers, info, &[(0, key.as_bytes())]);
        }
        match (info.tokens, info.request_text) {
            (Some(tokens), _) if !tokens.is_empty() => {
                let candidates = self.token_boundary_prefixes(tokens);
                if candidates.is_empty() {
                    return self.find_worker_with_load_balance(
                        workers,
                        info,
                        &[(0, self.fixed_depth_token_prefix(tokens))],
                    );
                }
                self.find_worker_with_load_balance(workers, info, &candidates)
            }
            (_, Some(text)) if !text.is_empty() => {
                let candidates = self.text_boundary_prefixes(text);
                if candidates.is_empty() {
                    return self.find_worker_with_load_balance(
                        workers,
                        info,
                        &[(0, self.fixed_depth_text_prefix(text))],
                    );
                }
                self.find_worker_with_load_balance(workers, info, &candidates)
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
