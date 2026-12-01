//! Consistent hashing routing policy with header-based routing support
//!
//! Supports two routing mechanisms via HTTP headers:
//! - `X-SMG-Target-Worker`: Direct routing by worker index (0-based) into the
//!   workers the caller hands the policy. Placement hands it the workers
//!   available when the request arrives, so the index counts those and an
//!   index past them is a miss, not another worker. The one exception is a
//!   pool with every worker vetoed, which placement's all-vetoed fallback
//!   serves without reading the header.
//! - `X-SMG-Routing-Key`: Consistent hash routing for session affinity
//!
//! ## Consistent Hashing
//!
//! Uses the hash ring of the membership generation, which placement hands
//! with the request, where:
//! 1. Each worker is placed at a fixed position based on hash(worker_url)
//! 2. Keys are hashed to the ring, then walk clockwise to find first healthy worker
//! 3. When workers scale up/down, only keys in the affected range redistribute (~1/N keys move)
//!
//! The ring is filled once for a generation, off the request path: until
//! the gateway's warm task has filled it, a request walks the ring kept
//! from another generation, and a model's first requests walk none.
//! This ensures O(log n) lookup performance.
//!
//! Complexity per request: O(log n) binary search + O(k) walk where k =
//! consecutive unhealthy workers, each probed node read for eligibility and
//! found in the pool by one scan of its URLs; nothing is allocated for the
//! translation.

use std::{cell::Cell, sync::Arc};

use rand::RngExt as _;
use smg_worker::identity::basic::Worker;

use super::{LoadBalancingPolicy, SelectWorkerInfo};
use crate::{
    observability::metrics::Metrics,
    policies::hash_ring::HashRing,
    routers::common::header_utils::{extract_routing_key_hint, extract_target_worker},
};

/// Execution branch for metrics
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Branch {
    NoHealthyWorkers,
    TargetWorkerHit,
    TargetWorkerMiss,
    RoutingKeyHit,
    ImplicitKeyHit,
    RandomFallback,
}

impl Branch {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::NoHealthyWorkers => "no_healthy_workers",
            Self::TargetWorkerHit => "target_worker_hit",
            Self::TargetWorkerMiss => "target_worker_miss",
            Self::RoutingKeyHit => "routing_key_hit",
            Self::ImplicitKeyHit => "implicit_key_hit",
            Self::RandomFallback => "random_fallback",
        }
    }
}

#[derive(Debug, Default)]
pub struct ConsistentHashingPolicy;

impl ConsistentHashingPolicy {
    pub fn new() -> Self {
        Self
    }

    /// Check whether `worker` is eligible under the current overload-lift setting.
    #[inline]
    fn is_worker_eligible(worker: &Arc<dyn Worker>, overload_lifted: bool) -> bool {
        if overload_lifted {
            worker.routing_state().eligible_ignoring_overload()
        } else {
            worker.is_healthy_and_eligible()
        }
    }

    /// Effective bounded-load cap for one worker: never exceed its advertised
    /// in-flight capacity (`max_running_requests` / `max_num_seqs`) when present.
    #[inline]
    fn worker_bounded_cap(worker: &Arc<dyn Worker>, global_cap: usize) -> usize {
        worker
            .max_running_requests()
            .map_or(global_cap, |limit| global_cap.min(usize::from(limit)))
    }

    /// Use consistent hashing to find a worker for the given key.
    /// Uses pre-computed ring from SelectWorkerInfo if available.
    ///
    /// The ring returns a worker URL, which we then map to an index in the workers array.
    /// This correctly handles filtered worker arrays since we match by URL, not by index.
    ///
    /// Complexity: O(log n) ring lookup + O(k) walk, each probed node read for
    /// eligibility and found in the pool by a scan of its URLs (the last
    /// eligible worker at that URL, as the map this replaced answered).
    fn find_by_consistent_hash(
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
    ) -> Option<usize> {
        // A lifted overload veto keeps an owner over the thresholds.
        let eligible = |worker: &Arc<dyn Worker>| {
            if info.overload_lifted {
                worker.routing_state().eligible_ignoring_overload()
            } else {
                worker.is_healthy_and_eligible()
            }
        };

        // Use pre-computed ring if available
        if let Some(ref ring) = info.hash_ring {
            let eligible_at = |url: &str| {
                workers
                    .iter()
                    .rposition(|worker| worker.url() == url && eligible(worker))
            };
            // The probe that accepts the ring's answer keeps the position it
            // found: one scan and one eligibility read per probed node, and
            // the answer cannot disagree with the probe that admitted it.
            let found = Cell::new(None);
            let on_ring = ring.find_healthy_url(key, |url| {
                found.set(eligible_at(url));
                found.get().is_some()
            });
            if on_ring.is_some() {
                return found.get();
            }
            // No eligible worker is on the ring. The ring can be of another
            // membership than `workers`, kept while the next ring is
            // filled: the key is then placed below over the workers that
            // joined since, as with no ring. On the ring of these very
            // workers none is eligible, and the answer below is the same
            // `None`.
        }

        // No ring, as for a model's first requests, or none of its workers
        // here: the key's position over the eligible workers (less optimal
        // but functional).
        let healthy_indices: Vec<usize> = workers
            .iter()
            .enumerate()
            .filter(|(_, worker)| eligible(worker))
            .map(|(idx, _)| idx)
            .collect();
        if healthy_indices.is_empty() {
            return None;
        }

        // The ring's position hash, so the fallback spells a key's position
        // as the ring does.
        let idx = (HashRing::hash_position(key) as usize) % healthy_indices.len();
        Some(healthy_indices[idx])
    }

    /// Find a worker for the given key under a load bound: the ring lookup of
    /// [`Self::find_by_consistent_hash`] over the workers below both `cap` and
    /// their own advertised `max_running_requests`, spilling clockwise on the
    /// ring (or over the rotated eligible workers) where the owner of the key
    /// is hot or full.
    fn find_by_bounded_hash(
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
        key: &str,
        cap: usize,
    ) -> Option<usize> {
        let admits = |worker: &Arc<dyn Worker>| {
            Self::is_worker_eligible(worker, info.overload_lifted)
                && worker.load() < Self::worker_bounded_cap(worker, cap)
        };

        // Use pre-computed ring if available
        if let Some(ref ring) = info.hash_ring {
            let found = Cell::new(None);
            let on_ring = ring.find_healthy_url(key, |url| {
                found.set(
                    workers
                        .iter()
                        .rposition(|worker| worker.url() == url && admits(worker)),
                );
                found.get().is_some()
            });
            if on_ring.is_some() {
                return found.get();
            }
        }

        // No ring, as for a model's first requests, or none of its workers
        // here: the key's position over the eligible workers (less optimal
        // but functional).
        let healthy_indices: Vec<usize> = workers
            .iter()
            .enumerate()
            .filter(|(_, worker)| Self::is_worker_eligible(worker, info.overload_lifted))
            .map(|(idx, _)| idx)
            .collect();
        if healthy_indices.is_empty() {
            return None;
        }

        // The ring's position hash, so the fallback spells a key's position
        // as the ring does.
        let start = (HashRing::hash_position(key) as usize) % healthy_indices.len();
        let rotated = (0..healthy_indices.len())
            .map(|off| healthy_indices[(start + off) % healthy_indices.len()]);
        rotated
            .clone()
            .find(|&idx| workers[idx].load() < Self::worker_bounded_cap(&workers[idx], cap))
            .or_else(|| {
                rotated.min_by_key(|&idx| {
                    let worker = &workers[idx];
                    let at_capacity = worker
                        .max_running_requests()
                        .is_some_and(|limit| worker.load() >= usize::from(limit));
                    (at_capacity, worker.load())
                })
            })
    }

    /// Compute the bounded-load ceiling across eligible workers (`1` while idle workers exist,
    /// `ceil(1.25 * (total_load + 1) / n)` once saturated), or `None` if no worker is eligible.
    fn bounded_load_cap(workers: &[Arc<dyn Worker>], overload_lifted: bool) -> Option<usize> {
        let (n, total_load) = workers
            .iter()
            .filter(|worker| Self::is_worker_eligible(worker, overload_lifted))
            .fold((0usize, 0usize), |(count, load), worker| {
                (count + 1, load.saturating_add(worker.load()))
            });
        if n == 0 {
            return None;
        }
        Some(if total_load < n {
            1
        } else {
            (total_load + 1)
                .saturating_mul(5)
                .div_ceil(n.saturating_mul(4))
        })
    }

    /// The place among `workers` that the explicit target of `headers`
    /// names. `None` where the request names no worker. `Some(None)` is a
    /// miss: the number is no place of a worker that is healthy and
    /// eligible, and the request moves to no other worker.
    ///
    /// O(1) parse + O(1) bounds check + O(1) health check. The one reading
    /// of the header, for this policy's pick.
    #[inline(always)]
    pub(crate) fn target_among(
        workers: &[Arc<dyn Worker>],
        headers: Option<&http::HeaderMap>,
    ) -> Option<Option<usize>> {
        let named = extract_target_worker(headers)?;
        let place = named.parse::<usize>().ok();
        let holds = |&idx: &usize| {
            workers
                .get(idx)
                .is_some_and(|worker| worker.is_healthy_and_eligible())
        };
        Some(place.filter(holds))
    }

    /// The explicit session key the request hashes on. Explicit routing-key
    /// headers outrank the rid-derived session key (populated only under the
    /// routing-key override). Both header sides apply the hint caps: an
    /// over-cap or non-UTF-8 key must not influence placement on any path.
    fn session_key<'a>(info: &SelectWorkerInfo<'a>) -> Option<&'a str> {
        info.routing_key
            .or_else(|| extract_routing_key_hint(info.headers))
            .or(info.rid_key)
    }

    #[expect(
        clippy::unused_self,
        reason = "consistent with LoadBalancingPolicy trait pattern; may use self in future"
    )]
    fn select_worker_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> (Option<usize>, Branch) {
        if workers.is_empty() {
            return (None, Branch::NoHealthyWorkers);
        }

        // Priority 1: X-SMG-Target-Worker - direct routing by worker index
        if let Some(target) = Self::target_among(workers, info.headers) {
            return match target {
                Some(idx) => (Some(idx), Branch::TargetWorkerHit),
                None => (None, Branch::TargetWorkerMiss),
            };
        }
        let routing_key = Self::session_key(info);

        // Priority 2: X-SMG-Routing-Key - consistent hash routing (O(log n))
        if let Some(key) = routing_key {
            return match Self::find_by_consistent_hash(workers, info, key) {
                Some(idx) => (Some(idx), Branch::RoutingKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Priority 3: Implicit routing key from stable headers (session affinity).
        // Only headers that identify a client or a session qualify. A credential
        // (`authorization`) identifies a tenant or a service account, not a
        // session: every client sharing an API key would hash to one worker.
        let implicit_key = info.headers.and_then(|h| {
            h.get("x-forwarded-for")
                .or_else(|| h.get("cookie"))
                .and_then(|v| v.to_str().ok())
                .filter(|s| !s.is_empty())
        });

        if let Some(key) = implicit_key {
            return match Self::find_by_consistent_hash(workers, info, key) {
                Some(idx) => (Some(idx), Branch::ImplicitKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Fallback: random selection (truly anonymous client)
        let healthy_count = workers
            .iter()
            .filter(|w| w.is_healthy_and_eligible())
            .count();
        if healthy_count == 0 {
            return (None, Branch::NoHealthyWorkers);
        }

        let random_healthy_idx = rand::rng().random_range(0..healthy_count);
        let idx = workers
            .iter()
            .enumerate()
            .filter(|(_, w)| w.is_healthy_and_eligible())
            .nth(random_healthy_idx)
            .map(|(i, _)| i);

        (idx, Branch::RandomFallback)
    }

    /// Select a worker by the priorities of [`Self::select_worker_impl`], with a
    /// key placed under the load bound: a key whose owner is full spills to the
    /// next worker with room. With no key at all its random draw reads a lifted
    /// overload veto (it then draws among overloaded workers too), which the
    /// draw of the plain pick does not.
    #[expect(
        clippy::unused_self,
        reason = "consistent with LoadBalancingPolicy trait pattern; may use self in future"
    )]
    fn select_bounded_impl(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> (Option<usize>, Branch) {
        if workers.is_empty() {
            return (None, Branch::NoHealthyWorkers);
        }

        // Priority 1: X-SMG-Target-Worker - direct routing by worker index
        if let Some(target) = Self::target_among(workers, info.headers) {
            return match target {
                Some(idx) => (Some(idx), Branch::TargetWorkerHit),
                None => (None, Branch::TargetWorkerMiss),
            };
        }
        let routing_key = Self::session_key(info);

        // Priority 2: X-SMG-Routing-Key - consistent hash routing (O(log n))
        if let Some(key) = routing_key {
            let Some(cap) = Self::bounded_load_cap(workers, info.overload_lifted) else {
                return (None, Branch::NoHealthyWorkers);
            };
            return match Self::find_by_bounded_hash(workers, info, key, cap) {
                Some(idx) => (Some(idx), Branch::RoutingKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Priority 3: Implicit routing key from stable headers (session affinity).
        // Only headers that identify a client or a session qualify. A credential
        // (`authorization`) identifies a tenant or a service account, not a
        // session: every client sharing an API key would hash to one worker.
        let implicit_key = info.headers.and_then(|h| {
            h.get("x-forwarded-for")
                .or_else(|| h.get("cookie"))
                .and_then(|v| v.to_str().ok())
                .filter(|s| !s.is_empty())
        });

        if let Some(key) = implicit_key {
            let Some(cap) = Self::bounded_load_cap(workers, info.overload_lifted) else {
                return (None, Branch::NoHealthyWorkers);
            };
            return match Self::find_by_bounded_hash(workers, info, key, cap) {
                Some(idx) => (Some(idx), Branch::ImplicitKeyHit),
                None => (None, Branch::NoHealthyWorkers),
            };
        }

        // Fallback: random selection (truly anonymous client)
        let healthy_count = workers
            .iter()
            .filter(|w| Self::is_worker_eligible(w, info.overload_lifted))
            .count();
        if healthy_count == 0 {
            return (None, Branch::NoHealthyWorkers);
        }

        let random_healthy_idx = rand::rng().random_range(0..healthy_count);
        let idx = workers
            .iter()
            .enumerate()
            .filter(|(_, w)| Self::is_worker_eligible(w, info.overload_lifted))
            .nth(random_healthy_idx)
            .map(|(i, _)| i);

        (idx, Branch::RandomFallback)
    }
}

impl LoadBalancingPolicy for ConsistentHashingPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        let (result, branch) = self.select_worker_impl(workers, info);
        Metrics::record_worker_consistent_hashing_policy_branch(branch.as_str());
        result
    }

    fn select_worker_bounded(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        let (result, branch) = self.select_bounded_impl(workers, info);
        Metrics::record_worker_consistent_hashing_policy_branch(branch.as_str());
        result
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "consistent_hashing"
    }

    fn honors_routing_key(&self) -> bool {
        true
    }

    /// A session key places the request on its ring owner. An explicit
    /// target worker outranks it, and the implicit client key
    /// (`x-forwarded-for`, `cookie`) identifies a client rather than a
    /// session, so neither counts.
    fn routes_by_session_key(&self, info: &SelectWorkerInfo) -> bool {
        extract_target_worker(info.headers).is_none() && Self::session_key(info).is_some()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use openai_protocol::worker::WorkerStatus;

    use super::*;
    use crate::policies::test_support::{headers_with_routing_key, make_workers, with_headers};

    fn headers_with_target_worker(idx: usize) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-target-worker", idx.to_string().parse().unwrap());
        headers
    }

    /// The selection info of a request carrying `headers`, routed over `ring`.
    fn with_headers_and_ring<'a>(
        headers: &'a http::HeaderMap,
        ring: &Arc<HashRing>,
    ) -> SelectWorkerInfo<'a> {
        SelectWorkerInfo {
            hash_ring: Some(Arc::clone(ring)),
            ..with_headers(headers)
        }
    }

    /// The policy over four workers and their hash ring, the bed of the routing-key-hint tests.
    fn ring_of_four() -> (ConsistentHashingPolicy, Vec<Arc<dyn Worker>>, Arc<HashRing>) {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&[
            "http://w1:8000",
            "http://w2:8000",
            "http://w3:8000",
            "http://w4:8000",
        ]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
        (policy, workers, ring)
    }

    /// The worker `key` lands on as the request's routing-key hint, with no other key present.
    fn placed_by_hint(
        policy: &ConsistentHashingPolicy,
        workers: &[Arc<dyn Worker>],
        ring: &Arc<HashRing>,
        key: &str,
    ) -> usize {
        let info = SelectWorkerInfo {
            routing_key: Some(key),
            hash_ring: Some(Arc::clone(ring)),
            ..Default::default()
        };
        policy.select_worker_impl(workers, &info).0.unwrap()
    }

    /// Every consistent-hashing entry point gathers on
    /// `is_healthy_and_eligible()`, so a vetoed worker must drop out of the
    /// ring, out of an explicit target-worker probe, and out of the random
    /// fallback alike (only the ring lookup honours a lifted overload veto).
    #[test]
    fn overloaded_worker_is_skipped_by_every_selection_path() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let headers = headers_with_routing_key("user-veto");
        let info = with_headers(&headers);
        let owner = policy.select_worker_impl(&workers, &info).0.unwrap();

        workers[owner].set_overloaded(true);
        let respilled = policy.select_worker_impl(&workers, &info).0.unwrap();
        assert_ne!(respilled, owner, "the ring must skip a vetoed worker");

        // Explicit target-worker probe: an operator pin does not beat the veto.
        let target = headers_with_target_worker(owner);
        let targeted_info = with_headers(&target);
        assert_ne!(
            policy.select_worker_impl(&workers, &targeted_info).0,
            Some(owner)
        );

        // Random fallback: no routing key at all.
        let fallback_info = SelectWorkerInfo::default();
        for _ in 0..32 {
            assert_ne!(
                policy.select_worker_impl(&workers, &fallback_info).0,
                Some(owner)
            );
        }

        workers[owner].set_overloaded(false);
        assert_eq!(
            policy.select_worker_impl(&workers, &info).0,
            Some(owner),
            "recovery re-admits the ring owner"
        );
    }

    /// Only an explicit session key places a request by its owner: a target
    /// worker outranks it, and the implicit client key does not count.
    #[test]
    fn only_an_explicit_session_key_routes_by_session_key() {
        let policy = ConsistentHashingPolicy::new();
        let keyed = headers_with_routing_key("user-1");
        let mut targeted = headers_with_target_worker(0);
        targeted.insert("x-smg-routing-key", "user-1".parse().unwrap());
        let mut client = http::HeaderMap::new();
        client.insert("x-forwarded-for", "10.0.0.1".parse().unwrap());

        let routes = |info: SelectWorkerInfo| policy.routes_by_session_key(&info);
        assert!(routes(with_headers(&keyed)));
        assert!(routes(SelectWorkerInfo {
            rid_key: Some("conv-1"),
            ..Default::default()
        }));
        assert!(!routes(with_headers(&targeted)));
        assert!(!routes(with_headers(&client)));
    }

    #[test]
    fn test_consistent_routing() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let headers = headers_with_routing_key("user-123");
        let info = with_headers(&headers);

        let (first_result, _) = policy.select_worker_impl(&workers, &info);
        let first_idx = first_result.unwrap();

        // Same key should always route to same worker
        for _ in 0..10 {
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, Some(first_idx));
            assert_eq!(branch, Branch::RoutingKeyHit);
        }
    }

    #[test]
    fn test_different_keys_distribute() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let mut distribution = HashMap::new();
        for i in 0..100 {
            let headers = headers_with_routing_key(&format!("user-{i}"));
            let info = with_headers(&headers);
            let (result, _) = policy.select_worker_impl(&workers, &info);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }

        assert!(distribution.len() > 1, "Should distribute across workers");
    }

    #[test]
    fn test_over_cap_routing_key_is_ignored() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let headers = headers_with_routing_key(&"k".repeat(129));
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert!(result.is_some());
        assert_eq!(branch, Branch::RandomFallback);
    }

    #[test]
    fn test_target_worker_hit() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_target_worker(1);
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, Some(1));
        assert_eq!(branch, Branch::TargetWorkerHit);
    }

    #[test]
    fn test_target_worker_miss_out_of_bounds() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_target_worker(5); // Out of bounds
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::TargetWorkerMiss);
    }

    #[test]
    fn test_target_worker_miss_unhealthy() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        workers[1].set_status(WorkerStatus::NotReady);

        let headers = headers_with_target_worker(1);
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::TargetWorkerMiss);
    }

    #[test]
    fn test_target_worker_priority_over_routing_key() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-target-worker", "1".parse().unwrap());
        headers.insert("x-smg-routing-key", "some-key".parse().unwrap());

        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, Some(1));
        assert_eq!(branch, Branch::TargetWorkerHit);
    }

    #[test]
    fn test_fallback_random_distribution() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        // Without routing headers, should distribute randomly across workers
        let mut distribution = HashMap::new();
        for _ in 0..100 {
            let info = SelectWorkerInfo::default();
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert!(result.is_some());
            assert_eq!(branch, Branch::RandomFallback);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }

        // Should distribute across multiple workers (not always same one)
        assert!(
            distribution.len() > 1,
            "Random fallback should distribute across workers"
        );
    }

    #[test]
    fn clients_sharing_a_bearer_token_spread_across_workers() {
        // A service's clients all present the same API key and no routing
        // key. The credential is not a session signal: the requests must
        // spread as anonymous ones do instead of landing on one worker.
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&[
            "http://w0:8000",
            "http://w1:8000",
            "http://w2:8000",
            "http://w3:8000",
            "http://w4:8000",
            "http://w5:8000",
            "http://w6:8000",
            "http://w7:8000",
        ]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));

        let mut headers = http::HeaderMap::new();
        headers.insert(
            "authorization",
            "Bearer shared-service-key".parse().unwrap(),
        );
        let mut distribution = HashMap::new();
        for _ in 0..64 {
            let info = with_headers_and_ring(&headers, &ring);
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert_eq!(branch, Branch::RandomFallback);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }
        assert!(
            distribution.len() > 1,
            "64 requests sharing one bearer token landed on one worker: {distribution:?}"
        );
    }

    #[test]
    fn a_cookie_is_an_implicit_session_key() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let mut headers = http::HeaderMap::new();
        headers.insert("cookie", "session=abc123".parse().unwrap());
        let info = with_headers(&headers);
        let (first, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(branch, Branch::ImplicitKeyHit);
        for _ in 0..10 {
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, first);
            assert_eq!(branch, Branch::ImplicitKeyHit);
        }
    }

    #[test]
    fn test_no_healthy_workers() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000"]);
        workers[0].set_status(WorkerStatus::NotReady);

        let headers = headers_with_routing_key("test");
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::NoHealthyWorkers);
    }

    #[test]
    fn test_empty_workers() {
        let policy = ConsistentHashingPolicy::new();
        let workers: Vec<Arc<dyn Worker>> = vec![];

        let info = SelectWorkerInfo::default();
        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, None);
        assert_eq!(branch, Branch::NoHealthyWorkers);
    }

    #[test]
    fn test_consistent_hash_minimal_redistribution() {
        // Test that consistent hashing moves fewer keys than random redistribution
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&[
            "http://w0:8000",
            "http://w1:8000",
            "http://w2:8000",
            "http://w3:8000",
        ]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));

        // Record which worker each key routes to with all workers healthy
        let mut key_to_worker_before: HashMap<String, usize> = HashMap::new();
        for i in 0..100 {
            let key = format!("user-{i}");
            let headers = headers_with_routing_key(&key);
            let info = with_headers_and_ring(&headers, &ring);
            let (result, _) = policy.select_worker_impl(&workers, &info);
            key_to_worker_before.insert(key, result.unwrap());
        }

        // Mark worker 1 as unhealthy
        workers[1].set_status(WorkerStatus::NotReady);

        // Record new routing and count how many keys moved
        let mut moved_count = 0;
        for i in 0..100 {
            let key = format!("user-{i}");
            let headers = headers_with_routing_key(&key);
            let info = with_headers_and_ring(&headers, &ring);
            let (result, _) = policy.select_worker_impl(&workers, &info);
            let new_worker = result.unwrap();
            let old_worker = key_to_worker_before[&key];

            if new_worker != old_worker {
                moved_count += 1;
            }
        }

        // With consistent hashing, approximately 1/N keys should move (N = worker count)
        // Random redistribution would move approximately (N-1)/N = 75% of keys
        // Verify we're significantly better than random (< 50% moved)
        let keys_on_failed_worker = key_to_worker_before.values().filter(|&&w| w == 1).count();
        assert!(
            moved_count <= keys_on_failed_worker + 5,
            "Consistent hashing should only move keys from failed worker (+small variance). \
             Expected ~{keys_on_failed_worker}, got {moved_count}",
        );
        assert!(
            moved_count < 50,
            "Consistent hashing should move fewer than 50% of keys (random would move ~75%), got {moved_count}%",
        );
    }

    #[test]
    fn test_routing_key_failover_and_recovery() {
        // Test that when a worker fails, keys move to another worker,
        // and when it recovers, keys return to the original worker
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w0:8000", "http://w1:8000", "http://w2:8000"]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));

        // Find which worker a key routes to when all are healthy
        let test_key = "session-abc-123";
        let headers = headers_with_routing_key(test_key);
        let info = with_headers_and_ring(&headers, &ring);
        let (result, _) = policy.select_worker_impl(&workers, &info);
        let original_idx = result.unwrap();

        // Mark that worker unhealthy
        workers[original_idx].set_status(WorkerStatus::NotReady);

        // Key should now route to a different healthy worker
        let (failover_result, _) = policy.select_worker_impl(&workers, &info);
        let failover_idx = failover_result.unwrap();
        assert_ne!(
            failover_idx, original_idx,
            "Should failover to different worker"
        );
        assert!(
            workers[failover_idx].is_healthy(),
            "Failover target should be healthy"
        );

        // Failover should be consistent
        for _ in 0..5 {
            let (result, _) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, Some(failover_idx), "Failover should be consistent");
        }

        // Recover the original worker
        workers[original_idx].set_status(WorkerStatus::Ready);

        // Key should route back to original worker
        let (recovered_result, _) = policy.select_worker_impl(&workers, &info);
        assert_eq!(
            recovered_result,
            Some(original_idx),
            "Should return to original worker after recovery"
        );
    }

    #[test]
    fn test_routing_key_hint_field_routes_consistently() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let info = SelectWorkerInfo {
            routing_key: Some("user-123"),
            ..Default::default()
        };

        let (first_result, branch) = policy.select_worker_impl(&workers, &info);
        let first_idx = first_result.unwrap();
        assert_eq!(branch, Branch::RoutingKeyHit);

        for _ in 0..10 {
            let (result, branch) = policy.select_worker_impl(&workers, &info);
            assert_eq!(result, Some(first_idx));
            assert_eq!(branch, Branch::RoutingKeyHit);
        }
    }

    #[test]
    fn test_routing_key_hint_field_distributes() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);

        let mut distribution = HashMap::new();
        for i in 0..100 {
            let key = format!("user-{i}");
            let info = SelectWorkerInfo {
                routing_key: Some(&key),
                ..Default::default()
            };
            let (result, _) = policy.select_worker_impl(&workers, &info);
            *distribution.entry(result.unwrap()).or_insert(0) += 1;
        }

        assert!(distribution.len() > 1, "Should distribute across workers");
    }

    #[test]
    fn test_routing_key_hint_wins_over_raw_header() {
        let (policy, workers, ring) = ring_of_four();
        let select_by_key = |key: &str| placed_by_hint(&policy, &workers, &ring, key);

        // Find two keys that land on different workers.
        let base_idx = select_by_key("key-0");
        let other_key = (1..64)
            .map(|i| format!("key-{i}"))
            .find(|key| select_by_key(key) != base_idx)
            .expect("some key must land on a different worker");

        let headers = headers_with_routing_key(&other_key);
        let info = SelectWorkerInfo {
            routing_key: Some("key-0"),
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert_eq!(result, Some(base_idx), "the validated hint must win");
        assert_eq!(branch, Branch::RoutingKeyHit);
    }

    #[test]
    fn test_routing_key_hint_outranks_rid_key() {
        let (policy, workers, ring) = ring_of_four();
        let select_by_key = |key: &str| placed_by_hint(&policy, &workers, &ring, key);

        // Find a header key that lands on a different worker than the rid.
        let rid_idx = select_by_key("conv");
        let other_key = (0..64)
            .map(|i| format!("key-{i}"))
            .find(|key| select_by_key(key) != rid_idx)
            .expect("some key must land on a different worker");

        let headers = headers_with_routing_key(&other_key);
        let info = SelectWorkerInfo {
            rid_key: Some("conv"),
            routing_key: Some(&other_key),
            headers: Some(&headers),
            hash_ring: Some(ring.clone()),
            ..Default::default()
        };
        let (result, branch) = policy.select_worker_impl(&workers, &info);
        let header_idx = select_by_key(&other_key);
        assert_eq!(result, Some(header_idx), "the explicit header key must win");
        assert_eq!(branch, Branch::RoutingKeyHit);

        // Policies also support callers that supply headers without a resolved hint.
        let raw_headers = SelectWorkerInfo {
            routing_key: None,
            ..info
        };
        assert_eq!(policy.select_worker_impl(&workers, &raw_headers).0, result);

        let fallback = SelectWorkerInfo {
            headers: None,
            ..raw_headers
        };
        assert_eq!(
            policy.select_worker_impl(&workers, &fallback).0,
            Some(rid_idx)
        );
    }

    #[test]
    fn test_empty_routing_key_uses_fallback() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);

        let headers = headers_with_routing_key("");
        let info = with_headers(&headers);

        let (result, branch) = policy.select_worker_impl(&workers, &info);
        assert!(result.is_some());
        assert_eq!(branch, Branch::RandomFallback);
    }

    /// The ring can be of another membership than the workers a request
    /// is placed over. Where no worker of the ring is eligible among them,
    /// as after a fleet was replaced whole, the key is placed as with no
    /// ring: the request is not refused while a worker is eligible.
    #[test]
    fn a_key_no_worker_of_the_ring_takes_is_placed_as_with_no_ring() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://new1:8000", "http://new2:8000", "http://new3:8000"]);
        let earlier = Arc::new(HashRing::new(["http://left1:8000", "http://left2:8000"]));

        for key in ["session-a", "session-b", "session-c", "session-d"] {
            let headers = headers_with_routing_key(key);
            let (with_ring, branch) =
                policy.select_worker_impl(&workers, &with_headers_and_ring(&headers, &earlier));
            let (without, _) = policy.select_worker_impl(&workers, &with_headers(&headers));
            assert_eq!(branch, Branch::RoutingKeyHit, "{key}");
            assert!(with_ring.is_some(), "{key}: a worker is eligible");
            assert_eq!(with_ring, without, "{key}");
        }

        // With no eligible worker at all the answer stays none.
        for worker in &workers {
            worker.set_status(WorkerStatus::NotReady);
        }
        let headers = headers_with_routing_key("session-a");
        let (picked, branch) =
            policy.select_worker_impl(&workers, &with_headers_and_ring(&headers, &earlier));
        assert_eq!((picked, branch), (None, Branch::NoHealthyWorkers));
    }

    #[test]
    fn test_policy_name() {
        let policy = ConsistentHashingPolicy::new();
        assert_eq!(policy.name(), "consistent_hashing");
    }

    /// Sixteen workers on a ring and forty-eight session keys: every key lands
    /// where it did when a per-request URL map translated the ring's answer,
    /// with every worker eligible and with three of them not ready (their keys
    /// move to the next eligible owner clockwise, the rest stay). The
    /// placement is the ring's; the translation must not move it.
    #[test]
    fn the_recorded_key_set_lands_where_the_ring_placed_it() {
        const RECORDED_ALL_ELIGIBLE: [usize; 48] = [
            7, 4, 2, 15, 13, 12, 9, 12, 5, 12, 11, 0, 3, 0, 2, 8, 4, 6, 6, 4, 2, 13, 12, 6, 14, 8,
            5, 4, 14, 6, 6, 5, 2, 3, 1, 7, 15, 11, 11, 13, 8, 6, 2, 3, 0, 10, 10, 13,
        ];
        const RECORDED_THREE_NOT_READY: [usize; 48] = [
            4, 4, 2, 15, 13, 12, 9, 12, 5, 12, 5, 0, 10, 0, 2, 8, 4, 6, 6, 4, 2, 13, 12, 6, 14, 8,
            5, 4, 14, 6, 6, 5, 2, 6, 1, 5, 15, 6, 4, 13, 8, 6, 2, 6, 0, 10, 10, 13,
        ];
        let policy = ConsistentHashingPolicy::new();
        let urls: Vec<String> = (0..16).map(|i| format!("http://w{i:02}:8000")).collect();
        let workers = make_workers(&urls.iter().map(String::as_str).collect::<Vec<_>>());
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
        let keys: Vec<String> = (0..48).map(|i| format!("session-{i}")).collect();
        let placements = |workers: &[Arc<dyn Worker>]| -> Vec<usize> {
            keys.iter()
                .map(|key| {
                    let info = SelectWorkerInfo {
                        routing_key: Some(key),
                        hash_ring: Some(ring.clone()),
                        ..Default::default()
                    };
                    let (result, branch) = policy.select_worker_impl(workers, &info);
                    assert_eq!(branch, Branch::RoutingKeyHit, "key {key}");
                    result.expect("an eligible owner exists")
                })
                .collect()
        };
        assert_eq!(
            placements(&workers),
            RECORDED_ALL_ELIGIBLE,
            "with every worker eligible the keys placed {:?}",
            placements(&workers)
        );
        for not_ready in [3, 7, 11] {
            workers[not_ready].set_status(WorkerStatus::NotReady);
        }
        let moved = placements(&workers);
        assert!(
            !moved.contains(&3) && !moved.contains(&7) && !moved.contains(&11),
            "a not-ready worker owns a key: {moved:?}"
        );
        assert_eq!(
            moved, RECORDED_THREE_NOT_READY,
            "with three workers not ready the keys placed {moved:?}"
        );
    }

    fn make_capped_workers(specs: &[(&str, usize)]) -> Vec<Arc<dyn Worker>> {
        use smg_worker::{
            identity::basic::{ConnectionMode, WorkerType},
            test_support::no_health_check,
        };

        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        specs
            .iter()
            .map(|(url, cap)| {
                Arc::new(
                    BasicWorkerBuilder::new((*url).to_string())
                        .worker_type(WorkerType::Encode)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(no_health_check())
                        .label("max_running_requests", cap.to_string())
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect()
    }

    #[test]
    fn select_worker_bounded_spills_at_advertised_worker_capacity_below_1_25x_cap() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_capped_workers(&[("grpc://e0:30010", 64), ("grpc://e1:30010", 64)]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
        let info = SelectWorkerInfo {
            routing_key: Some("hot-image-digest"),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };

        let primary = policy.select_worker_bounded(&workers, &info).unwrap();
        let other = 1 - primary;

        // Legacy unbounded select_worker stays pinned on primary even when loaded.
        for _ in 0..64 {
            workers[primary].increment_load();
        }
        for _ in 0..50 {
            workers[other].increment_load();
        }
        assert_eq!(policy.select_worker(&workers, &info), Some(primary));
        assert_eq!(
            policy.select_worker_bounded(&workers, &info),
            Some(other),
            "must spill off encoder at advertised max_running_requests=64 even when global cap=72"
        );
    }

    #[test]
    fn select_worker_bounded_heterogeneous_capacity_prefers_worker_with_headroom() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_capped_workers(&[("grpc://e0:30010", 64), ("grpc://e1:30010", 256)]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
        let info = SelectWorkerInfo {
            routing_key: Some("hot-image-digest"),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };

        for _ in 0..64 {
            workers[0].increment_load();
        }
        for _ in 0..200 {
            workers[1].increment_load();
        }
        assert_eq!(
            policy.select_worker_bounded(&workers, &info),
            Some(1),
            "must route to worker with remaining advertised capacity instead of full worker"
        );
    }

    #[test]
    fn select_worker_bounded_c128_burst_never_exceeds_advertised_cap_and_keeps_idle_affinity() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_capped_workers(&[("grpc://e0:30010", 64), ("grpc://e1:30010", 64)]);
        let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
        let info = SelectWorkerInfo {
            routing_key: Some("warm-image-key"),
            hash_ring: Some(Arc::clone(&ring)),
            ..Default::default()
        };

        let primary = policy.select_worker_bounded(&workers, &info).unwrap();
        for _ in 0..8 {
            assert_eq!(policy.select_worker_bounded(&workers, &info), Some(primary));
        }

        for i in 0..128 {
            let key = format!("img-{}", i % 8);
            let req_info = SelectWorkerInfo {
                routing_key: Some(&key),
                hash_ring: Some(Arc::clone(&ring)),
                ..Default::default()
            };
            let idx = policy.select_worker_bounded(&workers, &req_info).unwrap();
            workers[idx].increment_load();
        }
        assert_eq!(workers[0].load(), 64);
        assert_eq!(workers[1].load(), 64);
    }

    /// The plain pick reads no load and no advertised capacity: over a ring it
    /// answers the owner of the key for every key of a table, idle or full,
    /// where the bounded pick leaves a full owner for a worker with room.
    #[test]
    fn the_plain_pick_keeps_the_owner_where_the_bounded_pick_spills() {
        let policy = ConsistentHashingPolicy::new();
        for at in 0..64 {
            let workers = make_capped_workers(&[
                ("grpc://e1:9000", 1),
                ("grpc://e2:9000", 1),
                ("grpc://e3:9000", 1),
                ("grpc://e4:9000", 1),
            ]);
            let ring = Arc::new(HashRing::new(workers.iter().map(|w| w.url())));
            let key = format!("item-{at}");
            let headers = headers_with_routing_key(&key);
            let info = with_headers_and_ring(&headers, &ring);
            let owner_url = ring.find_healthy_url(&key, |_| true).expect("an owner");
            let owner = workers
                .iter()
                .position(|worker| worker.url() == owner_url)
                .expect("the place of the owner");

            assert_eq!(
                policy.select_worker(&workers, &info),
                Some(owner),
                "idle: {key}"
            );
            assert_eq!(
                policy.select_worker_bounded(&workers, &info),
                Some(owner),
                "idle, bounded: {key}"
            );

            // The owner at its advertised capacity.
            workers[owner].increment_load();
            assert_eq!(
                policy.select_worker(&workers, &info),
                Some(owner),
                "full: {key}"
            );
            let bounded = policy
                .select_worker_bounded(&workers, &info)
                .expect("a worker with room");
            assert_ne!(
                bounded, owner,
                "the bounded pick leaves a full owner: {key}"
            );
        }
    }

    /// A request with no key at all has no owner to keep: under a lifted
    /// overload veto the plain pick still draws among the workers that are
    /// healthy and eligible, and answers none where every worker is vetoed.
    #[test]
    fn the_plain_pick_with_no_key_draws_among_eligible_workers_under_a_lifted_veto() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000", "http://w3:8000"]);
        workers[0].set_overloaded(true);
        let info = SelectWorkerInfo {
            overload_lifted: true,
            ..Default::default()
        };
        let mut seen = std::collections::HashSet::new();
        for _ in 0..64 {
            let pick = policy.select_worker(&workers, &info);
            assert!(
                matches!(pick, Some(1) | Some(2)),
                "the draw left the eligible workers: {pick:?}"
            );
            seen.insert(pick);
        }
        assert_eq!(seen.len(), 2, "the draws reach both eligible workers");
        workers[1].set_overloaded(true);
        workers[2].set_overloaded(true);
        assert_eq!(policy.select_worker(&workers, &info), None);
    }

    /// The bounded pick keeps its own draw for a request with no key: under a
    /// lifted overload veto it draws among overloaded workers too, where the
    /// plain pick answers none.
    #[test]
    fn the_bounded_pick_with_no_key_draws_among_overloaded_workers_under_a_lifted_veto() {
        let policy = ConsistentHashingPolicy::new();
        let workers = make_workers(&["http://w1:8000", "http://w2:8000"]);
        workers[0].set_overloaded(true);
        workers[1].set_overloaded(true);
        let info = SelectWorkerInfo {
            overload_lifted: true,
            ..Default::default()
        };
        assert!(policy.select_worker_bounded(&workers, &info).is_some());
        assert_eq!(policy.select_worker(&workers, &info), None);
    }
}
