use std::{any::TypeId, cell::Cell, fmt::Debug, sync::Arc, time::Duration};

use openai_protocol::UNKNOWN_MODEL_ID;
use rand::RngExt as _;
use smg_worker::{identity::basic::Worker, load::state::LoadReceiver, runtime::RoutingState};

use crate::{config::CacheIndexKind, policies::hash_ring::HashRing};

mod bucket;
mod cache_aware;
mod cache_namespace;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_all_vetoed_rows;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_cache_aware_rows;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_manual_rows;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_prefix_hash_rows;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_rows;
#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_sticky_override_rows;
mod consistent_hashing;
pub mod cost;
mod dp_min_token;
pub mod expected_wait;
mod factory;
pub mod hash_ring;
mod kept_rings;
pub mod kv_index;
mod labels;
mod least_load;
mod lent_trees;
mod manual;
mod passthrough;
mod power_of_two;
mod prefix_hash;
mod random;
mod registry;
mod round_robin;
pub mod selection_tag;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod worker_load_tests;

pub use ::kv_index::PrefixMatchResult;
pub use bucket::BucketPolicy;
pub(crate) use cache_aware::{keyed_prefill_tokens, with_prefill_image_prefix, PrefillImagePrefix};
pub use cache_aware::{CacheAwarePolicy, TreeHandle, TreeKind};
pub use cache_namespace::{CacheNamespace, TEXT_MARKER_LEN, TOKEN_MARKER_LEN};
pub use consistent_hashing::ConsistentHashingPolicy;
pub use dp_min_token::MinimumTokensPolicy;
pub use factory::PolicyFactory;
pub(crate) use labels::{cut_mark, Respec};
pub use least_load::LeastLoadPolicy;
pub(crate) use lent_trees::{EngineCaches, LentTrees};
pub use manual::{ManualConfig, ManualPolicy};
pub use passthrough::PassthroughPolicy;
pub use power_of_two::PowerOfTwoPolicy;
pub use prefix_hash::{PrefixHashConfig, PrefixHashPolicy};
pub use random::RandomPolicy;
pub(crate) use registry::UnderController;
pub use registry::{PolicyRegistry, Side};
pub use round_robin::RoundRobinPolicy;
pub(crate) use smg_worker::periodic_task as utils;

/// A load balancing policy, for regular single-worker selection and for PD dual-worker selection.
pub trait LoadBalancingPolicy: Send + Sync + Debug {
    /// The index in `workers` of the one worker to send the request to, or `None` when no worker
    /// fits.
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize>;

    /// For a caller that spreads one request's parts over several workers; a policy that wraps
    /// another must forward it too.
    fn select_worker_bounded(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        self.select_worker(workers, info)
    }

    /// Updates the policy's state when a request on `worker_url` ends.
    fn on_request_complete(&self, _worker_url: &str) {
        // No-op for stateless policies.
    }

    /// A constant for the policy's lifetime: the registry reads it once, so a policy that says no
    /// and acts on an end later may never be told of one.
    fn hears_request_complete(&self) -> bool {
        true
    }

    /// Policy name for metrics and debugging.
    fn name(&self) -> &'static str;

    /// Whether this policy needs request text for routing decisions. A constant for the
    /// policy's lifetime: the registry reads it where the policy is registered, not per request.
    fn needs_request_text(&self) -> bool {
        false
    }

    /// Whether this policy reads the request text when the request's token ids are available as
    /// well.
    fn needs_request_text_with_tokens(&self) -> bool {
        self.needs_request_text()
    }

    /// Hand the policy the worker monitor's load feed: the shared snapshot of every worker's latest
    /// load report, published per poll tick and per window of pushed records.
    fn set_load_receiver(&self, _rx: Option<LoadReceiver>) {}

    /// With load monitoring disabled, the `WorkerMonitor` polls a group only while something needs
    /// the data; a policy's answer is a constant for its lifetime.
    fn needs_backend_loads(&self) -> bool {
        false
    }

    /// Whether this policy reads the model's KV-event index, so the gRPC workers it places stream
    /// their KV events and not only their load records.
    fn needs_kv_events(&self) -> bool {
        false
    }

    /// Whether this policy weighs a worker's load against the cache it holds for the request and
    /// itself moves a request off a saturated holder.
    fn balances_load_against_affinity(&self) -> bool {
        false
    }

    /// Whether this policy places `info`'s request on the owner of its session key (a routing key,
    /// or the key derived from the body's `rid`) rather than by load.
    fn routes_by_session_key(&self, _info: &SelectWorkerInfo) -> bool {
        false
    }

    /// Whether this policy places a request that carries a routing key by
    /// that key itself, reading the header ahead of the key derived from
    /// the request id as the sticky routing-key override does (`manual`,
    /// `consistent_hashing`). The override leaves such a policy its own
    /// handling and places a keyed request of every other policy. The
    /// registry asks the policy, and never reads its name for it: a name is
    /// a label. A constant for the policy's lifetime.
    fn honors_routing_key(&self) -> bool {
        false
    }

    /// Drop the state this policy keeps on a removed worker (a load-aware policy's dispatch tally),
    /// so it does not accumulate under worker churn (autoscaling, rolling updates).
    fn remove_worker(&self, _url: &str) {
        // No-op for policies that keep no per-worker state.
    }

    /// Reconcile the state this policy booked on `worker_url` against the router's live count of
    /// requests in flight there.
    fn reconcile_in_flight(&self, _worker_url: &str, _in_flight: usize) {}

    /// Reset any internal state (e.g. round-robin counters).
    fn reset(&self) {
        // No-op for stateless policies.
    }

    fn as_any(&self) -> &dyn std::any::Any;
}

pub(crate) fn as_consistent_hashing(
    policy: &dyn LoadBalancingPolicy,
) -> Option<&ConsistentHashingPolicy> {
    policy.as_any().downcast_ref::<ConsistentHashingPolicy>()
}

pub(crate) fn as_cache_aware(policy: &dyn LoadBalancingPolicy) -> Option<&CacheAwarePolicy> {
    policy.as_any().downcast_ref::<CacheAwarePolicy>()
}

pub(crate) fn as_bucket(policy: &dyn LoadBalancingPolicy) -> Option<&BucketPolicy> {
    policy.as_any().downcast_ref::<BucketPolicy>()
}

/// Whether a built-in policy applies the complete [`Worker::is_available`] predicate before
/// selecting; other policies keep the caller-side filter.
pub(crate) fn policy_filters_unavailable_workers(policy: &dyn LoadBalancingPolicy) -> bool {
    let policy = policy.as_any().type_id();
    policy == TypeId::of::<RandomPolicy>()
        || policy == TypeId::of::<RoundRobinPolicy>()
        || policy == TypeId::of::<LeastLoadPolicy>()
        || policy == TypeId::of::<PowerOfTwoPolicy>()
        || policy == TypeId::of::<CacheAwarePolicy>()
        || policy == TypeId::of::<ManualPolicy>()
        || policy == TypeId::of::<PassthroughPolicy>()
        || policy == TypeId::of::<BucketPolicy>()
}

/// Whether a built-in policy returns `None` on a non-empty pool only from worker ineligibility,
/// once strict-target misses are handled separately.
pub(crate) fn policy_misses_only_on_availability(policy: &dyn LoadBalancingPolicy) -> bool {
    let any = policy.as_any();
    policy_filters_unavailable_workers(policy)
        || any.is::<ConsistentHashingPolicy>()
        || any.is::<PrefixHashPolicy>()
}

/// A policy that starts to read the ring must join this list; left out, it is handed none and
/// places by its ring-less fallback.
pub(crate) fn policy_reads_hash_ring(policy: &dyn LoadBalancingPolicy) -> bool {
    let policy = policy.as_any();
    policy.is::<ConsistentHashingPolicy>() || policy.is::<PrefixHashPolicy>()
}

pub trait DPRankLoadPolicy: Send + Sync + Debug {
    fn select_dp_rank(&self, worker: &dyn Worker, estimated_cost: isize) -> Option<isize>;
}

#[derive(Debug, Clone)]
pub struct CacheAwareConfig {
    pub cache_threshold: f32,
    pub balance_abs_threshold: usize,
    pub balance_rel_threshold: f32,
    pub balance_prefix_margin_tokens: u32,
    pub balance_uncached_credit: bool,
    pub eviction_interval_secs: u64,
    pub max_tree_size: usize,
    /// Tokens per block; must match the backend's block size.
    pub block_size: usize,
    /// KV-usage spread (hottest minus coldest, 0.0–1.0) above which cache affinity is abandoned
    /// fleet-wide. Needs backend `token_usage`; `>= 1.0` disables it.
    pub balance_token_usage_threshold: f32,
    /// KV-cache utilization ceiling (0.0–1.0) above which the pool counts as imbalanced. Needs
    /// backend `token_usage`; `>= 1.0` disables it.
    pub overload_token_usage_threshold: f32,
    pub overlap_decay: f32,
    /// `0.0` is exact argmax; above zero, candidates are sampled by softmax over min-max-normalized
    /// scores divided by this temperature.
    pub selection_temperature: f32,
    pub cache_index: CacheIndexKind,
    /// Seconds an unused placement, or a prompt prefix in the trees, stays routable.
    /// `None` takes [`CacheIndexKind::default_ttl_secs`].
    pub cache_ttl_secs: Option<u64>,
    pub cache_boundaries: Vec<usize>,
    pub selection_policy: Option<String>,
    /// `0` disables; set a little above the engine's event lag.
    pub selection_accounting_ttl_ms: u64,
}

impl CacheAwareConfig {
    fn cache_ttl(&self) -> Duration {
        let default = || self.cache_index.default_ttl_secs();
        Duration::from_secs(self.cache_ttl_secs.unwrap_or_else(default))
    }
}

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
            eviction_interval_secs: 30,
            max_tree_size: 10000,
            block_size: 16,
            balance_token_usage_threshold: 1.0,
            overload_token_usage_threshold: 1.0,
            overlap_decay: 0.0,
            selection_temperature: 0.0,
            cache_index: CacheIndexKind::Tree,
            cache_ttl_secs: None,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BucketConfig {
    pub balance_abs_threshold: usize,
    pub balance_rel_threshold: f32,
    pub bucket_adjust_interval_secs: usize,
}

impl Default for BucketConfig {
    fn default() -> Self {
        Self {
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.0001,
            bucket_adjust_interval_secs: 5,
        }
    }
}

thread_local! {
    static PRE_ADMITTED: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn is_pre_admitted() -> bool {
    PRE_ADMITTED.with(Cell::get)
}

pub(crate) fn with_pre_admitted<T>(select: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            PRE_ADMITTED.with(|flag| flag.set(self.0));
        }
    }
    let _reset = Reset(PRE_ADMITTED.with(|flag| flag.replace(true)));
    select()
}

pub(crate) fn get_healthy_worker_indices(
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo,
) -> Vec<usize> {
    if is_pre_admitted() {
        return (0..workers.len()).collect();
    }
    workers
        .iter()
        .enumerate()
        .filter(|(_, w)| info.admits(w.routing_state()))
        .map(|(idx, _)| idx)
        .collect()
}

const ELIGIBLE_DRAWS: u32 = 16;

/// `None` after `ELIGIBLE_DRAWS` rejections: the caller walks the pool then.
pub(crate) fn draw_eligible(
    workers: &[Arc<dyn Worker>],
    info: &SelectWorkerInfo,
    taken: Option<usize>,
) -> Option<usize> {
    if workers.len() <= usize::from(taken.is_some()) {
        return None;
    }
    let mut rng = rand::rng();
    if is_pre_admitted() {
        let idx = rng.random_range(0..workers.len() - usize::from(taken.is_some()));
        return Some(idx + usize::from(taken.is_some_and(|t| idx >= t)));
    }
    (0..ELIGIBLE_DRAWS).find_map(|_| {
        let idx = rng.random_range(0..workers.len());
        (taken != Some(idx) && info.admits(workers[idx].routing_state())).then_some(idx)
    })
}

#[inline]
pub(crate) fn normalize_model_key(model_id: &str) -> &str {
    if model_id.is_empty() {
        UNKNOWN_MODEL_ID
    } else {
        model_id
    }
}

/// Which PD role a selection is for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WorkerRole {
    #[default]
    Single,
    Prefill,
    Decode,
}

impl WorkerRole {
    /// Prefix that namespaces sticky routing IDs per role; empty for `Single`.
    pub fn routing_id_prefix(self) -> &'static str {
        match self {
            WorkerRole::Single => "",
            WorkerRole::Prefill => "prefill:",
            WorkerRole::Decode => "decode:",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SelectWorkerInfo<'a> {
    pub request_text: Option<&'a str>,
    pub tokens: Option<&'a [u32]>,
    pub headers: Option<&'a http::HeaderMap>,
    pub routing_key: Option<&'a str>,
    pub cache_namespace: Option<CacheNamespace>,
    /// Session key derived from the request body's `rid` (routers with typed
    /// body access populate it); used when no valid routing-key header is
    /// present under the routing-key override.
    pub rid_key: Option<&'a str>,
    /// The ring can name workers that left and lack ones that joined: take a URL only where your
    /// own workers hold an eligible worker there.
    pub hash_ring: Option<Arc<HashRing>>,
    pub role: WorkerRole,
    pub overload_lifted: bool,
    pub named: Option<NamedList<'a>>,
}

/// The list never changes while it lives (a membership change makes a new one), so its address
/// names it.
#[derive(Clone, Copy)]
pub struct NamedList<'a> {
    pub list: &'a Arc<[Arc<dyn Worker>]>,
    /// Candidate `k` is `list[positions[k]]`, ascending; `None` when the
    /// candidates are the whole list in its order.
    pub positions: Option<&'a [usize]>,
}

impl NamedList<'_> {
    pub(crate) fn candidate(&self, row: usize) -> Option<usize> {
        match self.positions {
            None => Some(row),
            Some(positions) => positions.binary_search(&row).ok(),
        }
    }
}

impl Debug for NamedList<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamedList")
            .field("list", &self.list.len())
            .field("positions", &self.positions.map(<[usize]>::len))
            .finish()
    }
}

impl SelectWorkerInfo<'_> {
    pub(crate) fn admits(&self, state: RoutingState) -> bool {
        if self.overload_lifted {
            state.eligible_ignoring_overload()
        } else {
            state.eligible()
        }
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        identity::basic::{WorkerLoadGuard, WorkerType},
        runtime::StallReason,
        test_support::no_health_check,
    };

    use super::*;
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    #[test]
    fn test_get_healthy_worker_indices() {
        let workers: Vec<Arc<dyn Worker>> = vec![
            Arc::new(
                BasicWorkerBuilder::new("http://w1:8000")
                    .worker_type(WorkerType::Regular)
                    .api_key("test_api_key")
                    .health_config(no_health_check())
                    .build(),
            ),
            Arc::new(
                BasicWorkerBuilder::new("http://w2:8000")
                    .worker_type(WorkerType::Regular)
                    .api_key("test_api_key2")
                    .health_config(no_health_check())
                    .build(),
            ),
            Arc::new(
                BasicWorkerBuilder::new("http://w3:8000")
                    .worker_type(WorkerType::Regular)
                    .api_key("test_api_key")
                    .health_config(no_health_check())
                    .build(),
            ),
        ];

        let indices = get_healthy_worker_indices(&workers, &SelectWorkerInfo::default());
        assert_eq!(indices, vec![0, 1, 2]);

        workers[1].set_status(WorkerStatus::NotReady);
        let indices = get_healthy_worker_indices(&workers, &SelectWorkerInfo::default());
        assert_eq!(indices, vec![0, 2]);
    }

    #[test]
    fn test_get_healthy_worker_indices_excludes_each_non_ready_status() {
        let cases = [
            (WorkerStatus::Pending, false),
            (WorkerStatus::Ready, true),
            (WorkerStatus::NotReady, false),
            (WorkerStatus::Failed, false),
            (WorkerStatus::Draining, false),
        ];

        for (status, expected_included) in cases {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://w:8000")
                    .worker_type(WorkerType::Regular)
                    .api_key("k")
                    .health_config(no_health_check())
                    .build(),
            );
            worker.set_status(status);
            let workers = vec![worker];
            let indices = get_healthy_worker_indices(&workers, &SelectWorkerInfo::default());
            assert_eq!(
                indices == vec![0],
                expected_included,
                "status {status:?} should be {}",
                if expected_included {
                    "included"
                } else {
                    "excluded"
                }
            );
        }
    }

    #[test]
    fn get_healthy_worker_indices_honors_the_overload_veto() {
        let workers: Vec<Arc<dyn Worker>> = (0..3)
            .map(|i| {
                Arc::new(
                    BasicWorkerBuilder::new(format!("http://w{i}:8000"))
                        .worker_type(WorkerType::Regular)
                        .health_config(no_health_check())
                        .build(),
                ) as Arc<dyn Worker>
            })
            .collect();

        assert_eq!(
            get_healthy_worker_indices(&workers, &SelectWorkerInfo::default()),
            vec![0, 1, 2]
        );

        let _guard = WorkerLoadGuard::with_key(Arc::clone(&workers[1]), None);
        assert_eq!(
            get_healthy_worker_indices(&workers, &SelectWorkerInfo::default()),
            vec![0, 1, 2]
        );

        workers[1].set_overloaded(true);
        assert_eq!(
            get_healthy_worker_indices(&workers, &SelectWorkerInfo::default()),
            vec![0, 2]
        );

        let lifted = SelectWorkerInfo {
            overload_lifted: true,
            ..Default::default()
        };
        assert_eq!(get_healthy_worker_indices(&workers, &lifted), vec![0, 1, 2]);
        workers[1].set_stall(Some(StallReason::Wedged));
        assert_eq!(get_healthy_worker_indices(&workers, &lifted), vec![0, 2]);
        workers[1].set_stall(None);

        workers[1].set_overloaded(false);
        assert_eq!(
            get_healthy_worker_indices(&workers, &SelectWorkerInfo::default()),
            vec![0, 1, 2]
        );
    }

    #[test]
    fn test_select_worker_info_role_defaults_to_single() {
        let info = SelectWorkerInfo::default();
        assert_eq!(info.role, WorkerRole::Single);
        assert_eq!(WorkerRole::Single.routing_id_prefix(), "");
        assert_eq!(WorkerRole::Prefill.routing_id_prefix(), "prefill:");
        assert_eq!(WorkerRole::Decode.routing_id_prefix(), "decode:");
    }

    #[test]
    fn only_policies_with_complete_availability_checks_skip_prefiltering() {
        for name in [
            "random",
            "round_robin",
            "least_load",
            "power_of_two",
            "cache_aware",
            "manual",
            "passthrough",
            "bucket",
        ] {
            let policy = PolicyFactory::create_by_name(name).unwrap();
            assert!(
                policy_filters_unavailable_workers(policy.as_ref()),
                "{name}"
            );
        }

        for name in ["consistent_hashing", "prefix_hash"] {
            let policy = PolicyFactory::create_by_name(name).unwrap();
            assert!(
                !policy_filters_unavailable_workers(policy.as_ref()),
                "{name}"
            );
        }
    }

    #[test]
    fn only_built_in_policies_report_availability_only_misses() {
        #[derive(Debug)]
        struct CustomDecliner;

        impl LoadBalancingPolicy for CustomDecliner {
            fn select_worker(&self, _: &[Arc<dyn Worker>], _: &SelectWorkerInfo) -> Option<usize> {
                None
            }

            fn name(&self) -> &'static str {
                "custom_decliner"
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        for name in [
            "random",
            "round_robin",
            "least_load",
            "power_of_two",
            "cache_aware",
            "manual",
            "passthrough",
            "bucket",
            "consistent_hashing",
            "prefix_hash",
        ] {
            let policy = PolicyFactory::create_by_name(name).unwrap();
            assert!(
                policy_misses_only_on_availability(policy.as_ref()),
                "{name}"
            );
        }
        assert!(!policy_misses_only_on_availability(&CustomDecliner));
    }

    #[test]
    fn allowlisted_policies_reject_unavailable_workers() {
        use std::{sync::Arc, time::Duration};

        use openai_protocol::worker::WorkerStatus;
        use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, identity::basic::Worker};

        use crate::routers::grpc::backend_client::BasicWorkerBuilder;

        fn worker(url: &str) -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        success_threshold: 1,
                        timeout_duration: Duration::from_secs(600),
                        window_duration: Duration::from_secs(600),
                    })
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            worker
        }

        fn overloaded(url: &str) -> Arc<dyn Worker> {
            let worker = worker(url);
            worker.set_overloaded(true);
            worker
        }

        fn breaker_open(url: &str) -> Arc<dyn Worker> {
            let worker = worker(url);
            worker.record_outcome(500);
            assert!(!worker.is_available(), "breaker must be open");
            assert!(
                worker.is_healthy_and_eligible(),
                "the weak predicate must still accept it — that contrast is \
                 what this scenario tests"
            );
            worker
        }

        for name in [
            "random",
            "round_robin",
            "least_load",
            "power_of_two",
            "cache_aware",
            "manual",
            "passthrough",
            "bucket",
        ] {
            let policy = PolicyFactory::create_by_name(name).unwrap();

            for unavailable in [
                [overloaded("http://a:1"), overloaded("http://b:1")],
                [breaker_open("http://a:1"), breaker_open("http://b:1")],
            ] {
                assert_eq!(
                    policy.select_worker(&unavailable, &SelectWorkerInfo::default()),
                    None,
                    "{name} selected an unavailable worker"
                );
            }

            for mixed in [
                [worker("http://a:1"), overloaded("http://b:1")],
                [worker("http://a:1"), breaker_open("http://b:1")],
            ] {
                for _ in 0..16 {
                    let idx = policy
                        .select_worker(&mixed, &SelectWorkerInfo::default())
                        .unwrap_or_else(|| {
                            panic!("{name} found no worker despite an available one")
                        });
                    assert_eq!(idx, 0, "{name} selected the unavailable worker");
                }
            }
        }

        let bucket = BucketPolicy::new();
        let initial = [worker("http://a:1"), worker("http://b:1")];
        bucket.init_prefill_worker_urls(&initial);
        for unavailable in [
            [overloaded("http://a:1"), overloaded("http://b:1")],
            [breaker_open("http://a:1"), breaker_open("http://b:1")],
        ] {
            assert_eq!(
                bucket.select_worker(&unavailable, &SelectWorkerInfo::default()),
                None,
                "initialized bucket selected an unavailable worker"
            );
        }
        for (mixed, expected) in [
            ([worker("http://a:1"), overloaded("http://b:1")], 0),
            ([worker("http://a:1"), breaker_open("http://b:1")], 0),
            ([overloaded("http://a:1"), worker("http://b:1")], 1),
            ([breaker_open("http://a:1"), worker("http://b:1")], 1),
        ] {
            for _ in 0..16 {
                assert_eq!(
                    bucket.select_worker(&mixed, &SelectWorkerInfo::default()),
                    Some(expected),
                    "initialized bucket selected the unavailable worker"
                );
            }
        }
    }

    /// A draw may give up (sixteen rejections at one chance in two); that is the contract, not a
    /// failure.
    #[test]
    fn the_draw_skips_the_vetoed_workers_and_the_taken_index() {
        let workers = test_support::make_workers(&[
            "http://w1:8000",
            "http://w2:8000",
            "http://w3:8000",
            "http://w4:8000",
        ]);
        workers[1].set_status(WorkerStatus::NotReady);
        let info = SelectWorkerInfo::default();
        let mut seen = [0usize; 4];
        for _ in 0..2_000 {
            let Some(idx) = draw_eligible(&workers, &info, Some(3)) else {
                continue;
            };
            seen[idx] += 1;
        }
        assert_eq!(seen[1], 0, "a not-ready worker was drawn: {seen:?}");
        assert_eq!(seen[3], 0, "the taken index was drawn: {seen:?}");
        assert!(
            seen[0] > 700 && seen[2] > 700,
            "the two eligible workers share the draws evenly: {seen:?}"
        );
    }

    #[test]
    fn the_draw_gives_up_on_a_pool_without_an_eligible_worker_to_draw() {
        let workers = test_support::make_workers(&["http://w1:8000"]);
        let info = SelectWorkerInfo::default();
        assert_eq!(draw_eligible(&workers, &info, None), Some(0));
        assert_eq!(draw_eligible(&workers, &info, Some(0)), None);
        workers[0].set_status(WorkerStatus::NotReady);
        assert_eq!(draw_eligible(&workers, &info, None), None);
        assert_eq!(draw_eligible(&[], &info, None), None);
    }
}
