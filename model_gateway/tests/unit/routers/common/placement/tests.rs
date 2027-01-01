use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    pin::pin,
    rc::Rc,
    sync::Mutex,
    time::Duration,
};

use axum::http::StatusCode;
use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg_grand_central::{
    document::{
        AppliedSpec, DecodePick, KeySourceSpec, OverloadSpec, PolicySpec, ProfileNames,
        RoutingKeySpec,
    },
    engine::{
        Candidate, Constraints, Decision, DecisionRefused, Filter, RequestFacts, Scorer, Target,
        TieBand,
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason, Side},
};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        resilience::ResolvedResilience,
    },
    identity::{
        basic::{BasicWorker, WorkerMetadata, WorkerType},
        error::WorkerResult,
    },
    load::state::{one_rank_load, TestFeed},
    runtime::{ReadinessObserverGuard, RoutingState, StallReason, WorkerReadinessObserver},
    test_support::no_health_check,
};
use tracing_subscriber::Layer;

mod overload_fallback;

use super::*;
use crate::{
    config::{
        types::{ManualAssignmentMode, PdPairingMode, PolicyConfig, RoutingKeyOverrideConfig},
        RouterConfig, RoutingMode,
    },
    middleware::{request_id::OWN_REQUEST_ID, test_support::json_of},
    observability::logging::test_support::test_subscriber,
    policies::{
        CacheAwarePolicy, ConsistentHashingPolicy, LeastLoadPolicy, PowerOfTwoPolicy,
        RoundRobinPolicy,
    },
    routers::{
        common::{
            pair_index::PdWire,
            prefill_admission::{
                PrefillAdmission, PrefillAdmissionAttempt, PrefillAdmissionRejection,
            },
            retry::is_retryable_response,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

pub(crate) const MODEL: &str = "m";

/// Whether Grand Central places, in a case that asks the same of the classic policies.
pub(crate) const UNDER_BOTH: [bool; 2] = [false, true];

fn pd_worker(url: &str, worker_type: WorkerType, connector: Option<&str>) -> BasicWorker {
    let mut builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some(connector) = connector {
        builder = builder.kv_connector(connector);
    }
    builder.build()
}

pub(super) fn pd_registry(workers: &[(&str, WorkerType, Option<&str>)]) -> WorkerRegistry {
    let registry = WorkerRegistry::new();
    for (url, worker_type, connector) in workers {
        registry
            .register(Arc::new(pd_worker(url, *worker_type, *connector)))
            .expect("worker registers");
    }
    registry
}

pub(crate) fn pairs_of(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Arc<PdPairIndex> {
    registry
        .get_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode())
}

fn pair_from(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) -> Result<PlacedPair, Box<PairFailure>> {
    select_pair(
        registry,
        policies,
        MODEL,
        &pairs_of(registry, policies),
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
}

/// A registry whose engine places in turns, its pairs formed under `mode`.
fn placing_under(mode: PdPairingMode) -> PolicyRegistry {
    let policies = engine_registry().with_pd_pairing_mode(mode);
    stock_engine_on(&policies, "round_robin");
    policies
}

fn sided(prefill: PolicyConfig, decode: PolicyConfig) -> RouterConfig {
    RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: Some(prefill.clone()),
            decode_policy: Some(decode),
        },
        policy: prefill,
        ..Default::default()
    }
}

fn keyed_by(policy: PolicyConfig, routing_key_override: RoutingKeyOverrideConfig) -> RouterConfig {
    RouterConfig {
        policy,
        routing_key_override,
        ..Default::default()
    }
}

/// A registry whose engine places by the document the gateway writes for `settings`. It writes no
/// load limits: under them the engine reads load reports, not the mark a test sets on a worker.
fn settled(settings: &RouterConfig, registry: &WorkerRegistry) -> PolicyRegistry {
    let settings = RouterConfig {
        worker_overload_protection: false,
        ..settings.clone()
    };
    let policies = PolicyRegistry::for_engine(
        settings.policy.clone(),
        settings.routing_key_override.clone(),
    );
    let document = settings.policy_document().expect("the settings' document");
    lending_engine_on(&policies, &document, registry);
    policies
}

fn hits(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    requests: usize,
) -> BTreeMap<String, usize> {
    let pairs = pairs_of(registry, policies);
    let mut hits = BTreeMap::new();
    for _ in 0..requests {
        let pair = select_pair(
            registry,
            policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("a pair is open");
        *hits.entry(pair.prefill.url().to_string()).or_insert(0) += 1;
        *hits.entry(pair.decode.url().to_string()).or_insert(0) += 1;
    }
    hits
}

fn gated_pd_registry(window: u16) -> WorkerRegistry {
    let registry = WorkerRegistry::new();
    for (url, worker_type) in [
        ("grpc://p:1", WorkerType::Prefill),
        ("grpc://d:1", WorkerType::Decode),
        ("grpc://d:2", WorkerType::Decode),
    ] {
        let mut labels = HashMap::new();
        if matches!(worker_type, WorkerType::Decode) {
            labels.insert("max_running_requests".to_string(), window.to_string());
        }
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(worker_type)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .kv_connector("NixlConnector")
                    .labels(labels)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ))
            .expect("worker registers");
    }
    registry
}

#[test]
fn a_full_decode_window_sends_the_pick_to_the_partner_with_a_room() {
    let registry = gated_pd_registry(2);
    let policies = placing("round_robin");
    let full = registry.get_by_url("grpc://d:1").expect("registered");
    assert!(full.try_admit_pd(2, 2), "both rooms claimed");
    let picks = hits(&registry, &policies, 10);
    assert_eq!(
        picks.get("grpc://d:1").copied().unwrap_or(0),
        0,
        "{picks:?}"
    );
    assert_eq!(picks["grpc://d:2"], 10, "{picks:?}");

    full.release_pd(1);
    let place = full.pd_enqueue(1);
    let picks = hits(&registry, &policies, 10);
    assert_eq!(
        picks.get("grpc://d:1").copied().unwrap_or(0),
        0,
        "{picks:?}"
    );
    full.pd_dequeue(place);
    let picks = hits(&registry, &policies, 10);
    assert_eq!(picks["grpc://d:1"], 5, "{picks:?}");
    assert_eq!(picks["grpc://d:2"], 5, "{picks:?}");

    let other = registry.get_by_url("grpc://d:2").expect("registered");
    assert!(full.try_admit_pd(1, 2) && other.try_admit_pd(2, 2));
    let picks = hits(&registry, &policies, 10);
    assert_eq!(picks["grpc://d:1"], 5, "{picks:?}");
    assert_eq!(picks["grpc://d:2"], 5, "{picks:?}");
}

#[test]
fn the_narrowing_keeps_the_candidates_with_a_room_in_their_order() {
    let decode = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .labels(HashMap::from([(
                    "max_running_requests".to_string(),
                    "1".to_string(),
                )]))
                .build(),
        )
    };
    let policy = RoundRobinPolicy::new();
    let list: Arc<[Arc<dyn Worker>]> = ["grpc://d:1", "grpc://d:2", "grpc://d:3", "grpc://d:4"]
        .map(decode)
        .into();
    let urls = |candidates: &Narrowed<'_>| -> Vec<String> {
        candidates
            .workers()
            .iter()
            .map(|d| d.url().to_string())
            .collect()
    };
    let mut candidates = Narrowed::of(&list, |_| true);
    assert!(list[0].try_admit_pd(1, 1) && list[2].try_admit_pd(1, 1));
    retain_decodes_with_a_room(&policy, None, &mut candidates);
    assert_eq!(urls(&candidates), ["grpc://d:2", "grpc://d:4"]);
    assert_eq!(candidates.named().positions, Some(&[1, 3][..]));

    assert!(list[1].try_admit_pd(1, 1) && list[3].try_admit_pd(1, 1));
    retain_decodes_with_a_room(&policy, None, &mut candidates);
    assert_eq!(
        candidates.workers().len(),
        2,
        "nothing to keep: the policy's list"
    );
    list[1].release_pd(1);
    list[3].release_pd(1);
    retain_decodes_with_a_room(&policy, None, &mut candidates);
    assert_eq!(
        urls(&candidates),
        ["grpc://d:2", "grpc://d:4"],
        "nothing to cut"
    );
    assert_eq!(candidates.named().positions, Some(&[1, 3][..]));
}

type Told = (WorkerRole, Option<Vec<usize>>, bool);

#[derive(Debug, Default)]
struct NameRecorder {
    seen: Mutex<Vec<Told>>,
}

impl LoadBalancingPolicy for NameRecorder {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        let told = info.named.map(|named| {
            let positions: Vec<usize> = match named.positions {
                Some(positions) => positions.to_vec(),
                None => (0..named.list.len()).collect(),
            };
            let agrees = positions.len() == workers.len()
                && positions
                    .iter()
                    .zip(workers)
                    .all(|(&at, worker)| Arc::ptr_eq(&named.list[at], worker));
            (positions, agrees)
        });
        let (positions, agrees) = match told {
            Some((positions, agrees)) => (Some(positions), agrees),
            None => (None, false),
        };
        self.seen
            .lock()
            .unwrap()
            .push((info.role, positions, agrees));
        (!workers.is_empty()).then_some(0)
    }

    fn name(&self) -> &'static str {
        "name_recorder"
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn classic_a_pair_placement_names_both_sides_with_their_positions() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:3", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let prefill = Arc::new(NameRecorder::default());
    let decode = Arc::new(NameRecorder::default());
    policies.set_prefill_policy(prefill.clone());
    policies.set_decode_policy(decode.clone());
    let pairs = pairs_of(&registry, &policies);
    let place = || {
        select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .map(|_| ())
    };
    place().expect("a pair");
    pairs.prefill[0].set_status(WorkerStatus::NotReady);
    pairs.partners[1][0].set_status(WorkerStatus::NotReady);
    place().expect("a pair");
    assert_eq!(
        *prefill.seen.lock().unwrap(),
        [
            (WorkerRole::Prefill, Some(vec![0, 1, 2]), true),
            (WorkerRole::Prefill, Some(vec![1, 2]), true),
        ]
    );
    assert_eq!(
        *decode.seen.lock().unwrap(),
        [
            (WorkerRole::Decode, Some(vec![0, 1]), true),
            (WorkerRole::Decode, Some(vec![1]), true),
        ]
    );
}

#[test]
fn classic_the_regular_entry_names_its_pool_until_something_narrows_it() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::policies::{as_cache_aware, test_support::hold_prompt};

    let registry = registry_with(&[
        ("http://w1:8000", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://w2:8000", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://w3:8000", ConnectionMode::Http, RuntimeType::Vllm),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
    let pool = registry.get_routing_pool(MODEL, RoutingPool::HttpRegular);
    assert_eq!(pool.len(), 3);
    let tokens = hold_prompt(&policies, pool[0].as_ref());
    let default_policy = policies.get_default_policy();
    let cache_aware = as_cache_aware(default_policy.as_ref()).expect("cache-aware by default");
    let place = |inputs: PlacementInputs<'_>| {
        select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .expect("a worker")
    };
    let inputs = PlacementInputs {
        tokens: Some(&tokens),
        ..Default::default()
    };
    assert_eq!(place(inputs).url(), pool[0].url(), "the holder");
    place(inputs);
    assert_eq!(
        cache_aware.kept_tables(),
        (1, 0),
        "the pool's one table, by the list's name"
    );
    let asked = AtomicUsize::new(0);
    let everyone = |_: &dyn Worker| {
        asked.fetch_add(1, Ordering::Relaxed);
        true
    };
    let picked = place(PlacementInputs {
        candidate_filter: Some(&everyone),
        ..inputs
    });
    assert_eq!(picked.url(), pool[0].url(), "the holder, under the filter");
    assert_eq!(
        cache_aware.kept_tables(),
        (1, 0),
        "a filter that refuses nobody leaves the pool its name"
    );
    assert_eq!(asked.load(Ordering::Relaxed), 3, "each candidate once");
    let (second_url, holder_url) = (pool[1].url().to_string(), pool[0].url().to_string());
    let not_the_second = |worker: &dyn Worker| {
        asked.fetch_add(1, Ordering::Relaxed);
        worker.url() != second_url
    };
    let picked = place(PlacementInputs {
        candidate_filter: Some(&not_the_second),
        ..inputs
    });
    assert_eq!(
        picked.url(),
        pool[0].url(),
        "the holder stands before the refused worker and stays a candidate"
    );
    assert_eq!(
        cache_aware.kept_tables(),
        (1, 1),
        "a list a filter narrowed is nobody's"
    );
    assert_eq!(asked.load(Ordering::Relaxed), 6, "each candidate once");
    let not_the_holder = |worker: &dyn Worker| {
        asked.fetch_add(1, Ordering::Relaxed);
        worker.url() != holder_url
    };
    let picked = place(PlacementInputs {
        candidate_filter: Some(&not_the_holder),
        ..inputs
    });
    assert_ne!(picked.url(), pool[0].url(), "never the refused worker");
    assert_eq!(cache_aware.kept_tables(), (1, 2), "nor is the next one");
    assert_eq!(asked.load(Ordering::Relaxed), 9, "each candidate once");
    let tried = [pool[2].base_url().to_string()];
    place(PlacementInputs {
        tried: &tried,
        ..inputs
    });
    assert_eq!(cache_aware.kept_tables(), (1, 3), "nor is a retry's");
}

#[test]
fn an_explicit_target_under_consistent_hashing_keeps_its_full_decode_partner() {
    let registry = gated_pd_registry(2);
    let settings = sided(PolicyConfig::RoundRobin, PolicyConfig::ConsistentHashing);
    let policies = settled(&settings, &registry);
    let full = registry.get_by_url("grpc://d:1").expect("registered");
    assert!(full.try_admit_pd(2, 2), "both rooms claimed");
    let pairs = pairs_of(&registry, &policies);
    for (index, expected) in [(0, "grpc://d:1"), (1, "grpc://d:2")] {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("the targeted pair is open");
        assert_eq!(pair.decode.url(), expected, "target {index}");
    }
}

fn keyed_pair(registry: &WorkerRegistry, tried: &[String]) -> (String, String) {
    let policies = placing("consistent_hashing");
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "session-42".parse().unwrap());
    let pair = select_pair(
        registry,
        &policies,
        MODEL,
        &pairs_of(registry, &policies),
        None,
        None,
        PlacementInputs {
            headers: Some(&headers),
            tried,
            ..Default::default()
        },
        Stated::nothing,
        None,
    )
    .expect("a pair is open");
    (
        pair.prefill.url().to_string(),
        pair.decode.url().to_string(),
    )
}

fn engine_of(registry: &WorkerRegistry, url: &str) -> String {
    let worker = registry.get_by_url(url).expect("registered");
    worker.base_url().to_string()
}

#[test]
fn an_engine_noted_twice_stands_once_among_the_tried() {
    let mut tried = Vec::new();
    note_tried(&mut tried, "http://a:8000");
    note_tried(&mut tried, "http://b:8000");
    note_tried(&mut tried, "http://a:8000");
    assert_eq!(tried, ["http://a:8000", "http://b:8000"]);
}

#[test]
fn a_pairs_retry_steps_aside_from_the_tried_engines_a_side_at_a_time() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
        ("grpc://d:2", WorkerType::Decode, None),
    ]);
    let engine = |url: &str| engine_of(&registry, url);

    let (prefill, decode) = keyed_pair(&registry, &[]);
    assert_eq!(
        keyed_pair(&registry, &[]),
        (prefill.clone(), decode.clone()),
        "with nobody tried the key names one pair"
    );

    let (moved, kept) = keyed_pair(&registry, &[engine(&prefill)]);
    assert_ne!(moved, prefill, "the retry leaves the tried prefill engine");
    assert_eq!(kept, decode, "and keeps the decode nobody tried");

    let (kept, moved) = keyed_pair(&registry, &[engine(&decode)]);
    assert_eq!(kept, prefill, "the prefill nobody tried stays");
    assert_ne!(moved, decode, "the retry leaves the tried decode engine");

    let (other_prefill, other_decode) = keyed_pair(&registry, &[engine(&prefill), engine(&decode)]);
    assert!(
        other_prefill != prefill && other_decode != decode,
        "a tried pair moves on both sides"
    );

    let every_prefill = [engine("grpc://p:1"), engine("grpc://p:2")];
    assert_eq!(
        keyed_pair(&registry, &every_prefill),
        (prefill.clone(), decode.clone()),
        "with every prefill tried the prefill side is placed over all of them"
    );
    let everyone = [
        engine("grpc://p:1"),
        engine("grpc://p:2"),
        engine("grpc://d:1"),
        engine("grpc://d:2"),
    ];
    assert_eq!(
        keyed_pair(&registry, &everyone),
        (prefill, decode),
        "with every engine tried the key names its pair again"
    );
}

#[test]
fn a_pairs_retry_goes_back_to_a_tried_worker_that_is_the_only_one_open() {
    let alone = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);
    let tried = [
        engine_of(&alone, "grpc://p:1"),
        engine_of(&alone, "grpc://d:1"),
    ];
    assert_eq!(
        keyed_pair(&alone, &tried),
        ("grpc://p:1".to_string(), "grpc://d:1".to_string())
    );

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
        ("grpc://d:2", WorkerType::Decode, None),
    ]);
    for untried in ["grpc://p:2", "grpc://d:2"] {
        let worker = registry.get_by_url(untried).expect("registered");
        worker.set_status(WorkerStatus::NotReady);
    }
    let tried = [
        engine_of(&registry, "grpc://p:1"),
        engine_of(&registry, "grpc://d:1"),
    ];
    assert_eq!(
        keyed_pair(&registry, &tried),
        ("grpc://p:1".to_string(), "grpc://d:1".to_string())
    );
}

#[test]
fn a_pairs_retry_keeps_a_tried_decode_with_a_room_while_the_untried_one_is_full() {
    let registry = gated_pd_registry(2);
    let policies = placing("round_robin");
    let pairs = pairs_of(&registry, &policies);
    let tried = [engine_of(&registry, "grpc://d:1")];
    let retried_decode = || {
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                tried: &tried,
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("a pair is open");
        pair.decode.url().to_string()
    };
    let tried_decode = registry.get_by_url("grpc://d:1").expect("registered");
    let untried_decode = registry.get_by_url("grpc://d:2").expect("registered");

    for _ in 0..4 {
        assert_eq!(retried_decode(), "grpc://d:2", "a room on each");
    }

    assert!(untried_decode.try_admit_pd(2, 2), "both rooms claimed");
    for _ in 0..4 {
        assert_eq!(
            retried_decode(),
            "grpc://d:1",
            "the tried decode has the only room"
        );
    }

    assert!(tried_decode.try_admit_pd(2, 2), "both rooms claimed");
    for _ in 0..4 {
        assert_eq!(
            retried_decode(),
            "grpc://d:2",
            "a room on neither: the retry waits at the untried decode's gate"
        );
    }
}

#[test]
fn an_explicit_target_under_consistent_hashing_keeps_its_side_of_a_pair_on_retry() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
        ("grpc://d:2", WorkerType::Decode, None),
    ]);
    let place = |policies: &PolicyRegistry, index: usize, tried: &[String]| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
        let pair = select_pair(
            &registry,
            policies,
            MODEL,
            &pairs_of(&registry, policies),
            None,
            None,
            PlacementInputs {
                headers: Some(&headers),
                tried,
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .expect("the targeted pair is open");
        (pair.prefill.into_worker(), pair.decode.into_worker())
    };

    let both = placing("consistent_hashing");
    for index in 0..2 {
        let (prefill, decode) = place(&both, index, &[]);
        let tried = [
            prefill.base_url().to_string(),
            decode.base_url().to_string(),
        ];
        let (again_prefill, again_decode) = place(&both, index, &tried);
        assert_eq!(
            (again_prefill.url(), again_decode.url()),
            (prefill.url(), decode.url()),
            "target {index}: the retry stays on the targeted pair"
        );
    }

    let settings = sided(PolicyConfig::ConsistentHashing, PolicyConfig::RoundRobin);
    let prefill_only = settled(&settings, &registry);
    let (prefill, decode) = place(&prefill_only, 0, &[]);
    let tried = [
        prefill.base_url().to_string(),
        decode.base_url().to_string(),
    ];
    for _ in 0..4 {
        let (again_prefill, again_decode) = place(&prefill_only, 0, &tried);
        assert_eq!(again_prefill.url(), prefill.url());
        assert_ne!(again_decode.url(), decode.url());
    }
}

#[test]
fn classic_a_pair_reads_the_hash_ring_for_a_policy_that_walks_it_alone() {
    type Policy = Arc<dyn LoadBalancingPolicy>;
    let fills_the_ring = |prefill: Policy, decode: Policy| {
        let registry = gated_pd_registry(2);
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_prefill_policy(prefill);
        policies.set_decode_policy(decode);
        let pairs = pairs_of(&registry, &policies);
        select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        )
        .expect("a pair is open");
        registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
    };

    let walks_none = || -> Policy { Arc::new(RoundRobinPolicy::new()) };
    let walks_the_ring = || -> Policy { Arc::new(ConsistentHashingPolicy::new()) };
    assert!(
        !fills_the_ring(walks_none(), walks_none()),
        "no policy of the pair walks the ring"
    );
    assert!(
        fills_the_ring(walks_none(), walks_the_ring()),
        "the decode policy walks the ring"
    );
    assert!(
        fills_the_ring(walks_the_ring(), walks_none()),
        "the prefill policy walks the ring"
    );
}

/// One run of the engine's task, which takes the reports published so far.
fn takes_the_reports(engine: &InProcess) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build();
    runtime.expect("a runtime").block_on(async {
        let mut task = pin!(engine.run());
        assert!(futures::poll!(task.as_mut()).is_pending());
    });
}

fn a_full_decode_window_is_not_offered(
    name: &str,
    policies_over: impl FnOnce(&WorkerRegistry) -> (PolicyRegistry, TestFeed),
) {
    let registry = gated_pd_registry(8);
    let (policies, feed) = policies_over(&registry);
    feed.publish(&HashMap::from([
        ("grpc://d:1".to_string(), one_rank_load(0, 0.0, 100.0)),
        ("grpc://d:2".to_string(), one_rank_load(500_000, 0.5, 100.0)),
    ]));
    if let Some(engine) = policies.engine() {
        takes_the_reports(engine);
    }
    let tokens: Vec<u32> = (0..512).collect();
    let pairs = pairs_of(&registry, &policies);
    let decode = || {
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
            Stated::nothing,
            None,
        );
        pair.expect("a pair is open").decode.url().to_owned()
    };
    for _ in 0..8 {
        assert_eq!(decode(), "grpc://d:1", "{name} reads the reports");
    }
    let lighter = registry.get_by_url("grpc://d:1").expect("registered");
    assert!(lighter.try_admit_pd(8, 8));
    for _ in 0..20 {
        assert_eq!(decode(), "grpc://d:2", "{name} picked the full side");
    }
}

#[test]
fn the_load_scoring_policies_are_not_offered_a_full_decode_window() {
    for scorer in ["least_load", "power_of_two"] {
        a_full_decode_window_is_not_offered(scorer, |registry| {
            let decode = serde_json::from_value(serde_json::json!({ "type": scorer }));
            let decode = decode.expect("the decode side's policy");
            let policies = settled(&sided(PolicyConfig::RoundRobin, decode), registry);
            let engine = policies.engine().expect("the engine is on");
            let feed = TestFeed::attached_to(|loads| {
                engine.set_loads(loads.expect("the feed's channel"));
            });
            (policies, feed)
        });
    }
}

#[test]
fn classic_the_load_scoring_policies_are_not_offered_a_full_decode_window() {
    let scorers: [Arc<dyn LoadBalancingPolicy>; 2] = [
        Arc::new(LeastLoadPolicy::new()),
        Arc::new(PowerOfTwoPolicy::new()),
    ];
    for decode_policy in scorers {
        a_full_decode_window_is_not_offered(decode_policy.name(), |_| {
            let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
            policies.set_prefill_policy(Arc::new(RoundRobinPolicy::new()));
            policies.set_decode_policy(Arc::clone(&decode_policy));
            let feed = TestFeed::attached_to(|loads| policies.set_load_receiver(loads));
            (policies, feed)
        });
    }
}

#[test]
fn two_cohorts_of_one_prefill_and_two_decodes_use_every_decode() {
    // 1P2D beside 1P2D. Round robin over the two prefills alternates the cohorts; the decode
    // rotation must be each cohort's own, or the alternation pins every cohort to one of its two
    // decodes.
    let registry = pd_registry(&[
        ("grpc://p:a", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:b", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:a1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:a2", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:b1", WorkerType::Decode, Some("MooncakeConnector")),
        ("grpc://d:b2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let hits = hits(&registry, &placing("round_robin"), 120);
    assert_eq!(hits["grpc://p:a"], 60, "{hits:?}");
    assert_eq!(hits["grpc://p:b"], 60, "{hits:?}");
    for decode in ["grpc://d:a1", "grpc://d:a2", "grpc://d:b1", "grpc://d:b2"] {
        assert_eq!(
            hits.get(decode).copied().unwrap_or(0),
            30,
            "{decode}: {hits:?}"
        );
    }
}

#[test]
fn a_two_prefill_cohort_beside_a_one_prefill_cohort_keeps_each_decode_pool_even() {
    let registry = pd_registry(&[
        ("grpc://p:a1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:a2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:b", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:a", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:b1", WorkerType::Decode, Some("MooncakeConnector")),
        ("grpc://d:b2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let hits = hits(&registry, &placing("round_robin"), 180);
    let cohort_a = hits["grpc://p:a1"] + hits["grpc://p:a2"];
    let cohort_b = hits["grpc://p:b"];
    assert_eq!(cohort_a + cohort_b, 180, "{hits:?}");
    assert_eq!(hits["grpc://p:a1"], hits["grpc://p:a2"], "{hits:?}");
    assert_eq!(hits["grpc://d:a"], cohort_a, "{hits:?}");
    assert_eq!(hits["grpc://d:b1"], cohort_b / 2, "{hits:?}");
    assert_eq!(hits["grpc://d:b2"], cohort_b / 2, "{hits:?}");
}

#[test]
fn a_pair_shares_its_kv_transport() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let policies = placing("round_robin");

    let pairs = pairs_of(&registry, &policies);
    assert_eq!(pairs.prefill.len(), 2);
    for (prefill, partners) in pairs.prefill.iter().zip(&pairs.partners) {
        assert_eq!(partners.len(), 1, "{}", prefill.url());
        assert_eq!(
            prefill.pd_pairing().transport(),
            partners[0].pd_pairing().transport()
        );
    }
    assert!(Arc::ptr_eq(&pairs, &pairs_of(&registry, &policies)));

    let pair = pair_from(&registry, &policies).expect("the fleet has matching pairs");
    assert_eq!(
        pair.prefill.pd_pairing().transport(),
        pair.decode.pd_pairing().transport()
    );
}

#[test]
fn a_pair_on_one_known_runtime_goes_before_a_pair_with_an_unknown_one() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://d:1")
                .model(ModelCard::new(MODEL))
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Unspecified)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .expect("worker registers");
    let policies = placing("round_robin");

    for _ in 0..4 {
        let pair = pair_from(&registry, &policies).expect("P2 and D2 pair on one runtime");
        assert_eq!(pair.prefill.url(), "grpc://p:2");
        assert_eq!(pair.decode.url(), "grpc://d:2");
        assert_eq!(pair.runtime, RuntimeType::Vllm);
    }

    registry
        .get_by_url("grpc://d:2")
        .expect("registered")
        .set_status(WorkerStatus::NotReady);
    let mut prefills: Vec<String> = (0..4)
        .map(|_| {
            let pair = pair_from(&registry, &policies).expect("D1 pairs with either prefill");
            assert_eq!(pair.decode.url(), "grpc://d:1");
            pair.prefill.url().to_string()
        })
        .collect();
    prefills.sort();
    prefills.dedup();
    assert_eq!(
        prefills,
        ["grpc://p:1", "grpc://p:2"],
        "P1 and P2 both pair with D1"
    );
}

#[test]
fn pairs_on_two_runtimes_both_take_requests() {
    let registry = registry_of(&[
        (
            "grpc://p:vllm",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://p:sglang",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "grpc://d:vllm",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:sglang",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
    ]);
    for mode in [PdPairingMode::Lenient, PdPairingMode::Off] {
        let policies = placing_under(mode);
        let pairs = pairs_of(&registry, &policies);
        let mut served = BTreeMap::new();
        for _ in 0..8 {
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .expect("a pair is open");
            assert_eq!(
                pair.decode.metadata().spec.runtime_type,
                pair.runtime,
                "{mode:?}: a pair is on one runtime"
            );
            *served.entry(pair.runtime.as_str()).or_insert(0) += 1;
        }
        assert_eq!(
            served,
            BTreeMap::from([("sglang", 4), ("vllm", 4)]),
            "{mode:?}: both pairs serve"
        );
    }
}

#[test]
fn a_pair_of_unknown_runtimes_waits_behind_a_pair_on_a_known_one() {
    let unknown = [
        (
            "grpc://p:unknown",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Unspecified,
        ),
        (
            "grpc://d:unknown",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Unspecified,
        ),
    ];
    let known = [
        (
            "grpc://p:vllm",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:vllm",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
    ];
    for listed in [[unknown, known].concat(), [known, unknown].concat()] {
        let registry = registry_of(&listed);
        let policies = placing("round_robin");
        for _ in 0..4 {
            let pair = pair_from(&registry, &policies).expect("the vLLM pair is open");
            assert_eq!(pair.prefill.url(), "grpc://p:vllm");
            assert_eq!(pair.decode.url(), "grpc://d:vllm");
        }
    }
}

#[test]
fn a_pair_whose_partners_are_down_does_not_shut_out_a_healthy_pair_on_another_runtime() {
    let registry = registry_of(&[
        (
            "grpc://p:vllm",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://p:sglang",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "grpc://d:vllm",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:sglang",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
    ]);
    let policies = placing("round_robin");
    let vllm_decode = registry
        .get_all()
        .into_iter()
        .find(|w| w.url() == "grpc://d:vllm")
        .expect("registered");
    vllm_decode.set_status(WorkerStatus::NotReady);

    for _ in 0..3 {
        let pair = pair_from(&registry, &policies).expect("the SGLang pair is healthy");
        assert_eq!(pair.prefill.url(), "grpc://p:sglang");
        assert_eq!(pair.decode.url(), "grpc://d:sglang");
        assert_eq!(pair.runtime, RuntimeType::Sglang);
    }
}

#[test]
fn a_fleet_without_a_shared_transport_names_both_roles() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let policies = placing("round_robin");

    let failure = pair_from(&registry, &policies)
        .err()
        .expect("no pair shares a transport");
    assert_eq!(failure.role, WorkerRole::Decode);
    match failure.verdict {
        PlacementFailure::NoCompatiblePair {
            prefill,
            decode,
            mismatches,
        } => {
            assert_eq!(prefill, ["vllm/nixl/?"]);
            assert_eq!(decode, ["vllm/mooncake/?"]);
            assert_eq!(mismatches, ["transport"]);
        }
        _ => panic!("expected NoCompatiblePair"),
    }

    let off = placing_under(PdPairingMode::Off);
    assert!(pair_from(&registry, &off).is_ok());
}

#[test]
fn pairing_off_refuses_a_fleet_with_no_shared_runtime_by_name() {
    let registry = registry_of(&[
        (
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:1",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
    ]);
    let off = placing_under(PdPairingMode::Off);
    let lenient = placing("round_robin");
    let refused = |policies: &PolicyRegistry, path: &str| {
        let failure = pair_from(&registry, policies)
            .err()
            .unwrap_or_else(|| panic!("{path}: no pair shares a runtime"));
        assert_eq!(failure.role, WorkerRole::Decode, "{path}");
        match failure.verdict {
            PlacementFailure::NoCompatiblePair {
                prefill,
                decode,
                mismatches,
            } => {
                assert_eq!(prefill, ["vllm/?/?"], "{path}");
                assert_eq!(decode, ["sglang/?/?"], "{path}");
                assert_eq!(mismatches, ["runtime"], "{path}");
            }
            _ => panic!("{path}: expected NoCompatiblePair"),
        }
    };
    refused(&lenient, "lenient");
    refused(&off, "off, the open path");

    let prefill = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&prefill, true);
    refused(&off, "off, the prefill over the thresholds");
}

#[test]
fn the_http_wire_does_not_narrow_its_pairs_to_one_runtime() {
    let registry = registry_of(&[
        (
            "http://p:vllm",
            WorkerType::Prefill,
            ConnectionMode::Http,
            RuntimeType::Vllm,
        ),
        (
            "http://p:sglang",
            WorkerType::Prefill,
            ConnectionMode::Http,
            RuntimeType::Sglang,
        ),
        (
            "http://d:vllm",
            WorkerType::Decode,
            ConnectionMode::Http,
            RuntimeType::Vllm,
        ),
    ]);
    let policies = placing_under(PdPairingMode::Off);
    let pairs = registry
        .get_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Http, policies.pd_pairing_mode());
    let mut prefills: Vec<String> = (0..4)
        .map(|_| {
            select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            )
            .map(|pair| pair.prefill.url().to_string())
            .unwrap_or_default()
        })
        .collect();
    prefills.sort();
    prefills.dedup();
    assert_eq!(
        prefills,
        ["http://p:sglang", "http://p:vllm"],
        "both prefills take a turn"
    );
}

#[test]
fn pairing_off_never_pairs_two_known_runtimes_on_either_path() {
    let runtimes = [
        RuntimeType::Vllm,
        RuntimeType::Sglang,
        RuntimeType::TokenSpeed,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
    ];
    for own in runtimes {
        for other in runtimes.into_iter().filter(|other| *other != own) {
            let registry = registry_of(&[
                (
                    "grpc://p:own",
                    WorkerType::Prefill,
                    ConnectionMode::Grpc,
                    own,
                ),
                (
                    "grpc://d:own",
                    WorkerType::Decode,
                    ConnectionMode::Grpc,
                    own,
                ),
                (
                    "grpc://d:other",
                    WorkerType::Decode,
                    ConnectionMode::Grpc,
                    other,
                ),
            ]);
            let off = placing_under(PdPairingMode::Off);
            let decode_of = |path: &str| {
                let pair = pair_from(&registry, &off)
                    .unwrap_or_else(|_| panic!("{path} pairs ({own:?}, {other:?})"));
                assert_eq!(pair.runtime, own, "{path} ({own:?}, {other:?})");
                pair.decode.url().to_string()
            };
            for _ in 0..4 {
                assert_eq!(decode_of("the open path"), "grpc://d:own");
            }

            let prefill = registry.get_by_url("grpc://p:own").expect("registered");
            registry.set_worker_overloaded(&prefill, true);
            let partner = registry.get_by_url("grpc://d:own").expect("registered");
            for _ in 0..10 {
                partner.increment_load();
            }
            for _ in 0..4 {
                assert_eq!(decode_of("the default"), "grpc://d:own");
            }

            partner.set_status(WorkerStatus::NotReady);
            assert!(
                pair_from(&registry, &off).is_err(),
                "the default has no pair ({own:?}, {other:?})"
            );
            registry.set_worker_overloaded(&prefill, false);
            assert!(
                pair_from(&registry, &off).is_err(),
                "the open path has no pair ({own:?}, {other:?})"
            );
        }
    }
}

fn with_its_only_decode_not_ready(policies: &PolicyRegistry) -> (WorkerRole, Option<&str>) {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    decode.set_status(WorkerStatus::NotReady);
    let failure = pair_from(&registry, policies)
        .err()
        .expect("no partner is open");
    let stage = match failure.verdict {
        PlacementFailure::Unavailable => None,
        PlacementFailure::ShedUnder(stage) => Some(stage),
        ref other => panic!("{other:?}"),
    };
    (failure.role, stage)
}

#[test]
fn a_pair_whose_only_decode_is_not_ready_is_refused_for_the_decodes_role() {
    assert_eq!(
        with_its_only_decode_not_ready(&placing("round_robin")),
        (WorkerRole::Decode, Some("healthy"))
    );
}

#[test]
fn classic_a_pair_whose_only_decode_is_not_ready_is_the_decode_roles_unavailability() {
    assert_eq!(
        with_its_only_decode_not_ready(&PolicyRegistry::new(PolicyConfig::RoundRobin)),
        (WorkerRole::Decode, None)
    );
}

#[test]
fn an_unknown_transport_pairs_leniently_and_fails_strictly() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);

    let lenient = placing("round_robin");
    assert!(pair_from(&registry, &lenient).is_ok());

    let strict = placing_under(PdPairingMode::Strict);
    let failure = pair_from(&registry, &strict)
        .err()
        .expect("strict mode refuses an unknown transport");
    assert!(matches!(
        failure.verdict,
        PlacementFailure::NoCompatiblePair { .. }
    ));
}

#[test]
fn a_supplied_documents_strict_pairing_forms_no_pair_of_an_unknown_transport() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);
    let can_pair = |pairing: smg_grand_central::document::Pairing| {
        let mut document =
            PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
        document.plans.pd_pair.pairing = pairing;
        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            grand_central: true,
            policy_spec: Some(document),
            ..Default::default()
        };
        pairs_of(&registry, &PolicyRegistry::of_config(&settings)).can_pair()
    };
    assert!(can_pair(smg_grand_central::document::Pairing::Lenient));
    assert!(!can_pair(smg_grand_central::document::Pairing::Strict));
}

pub(super) fn registry_with(workers: &[(&str, ConnectionMode, RuntimeType)]) -> WorkerRegistry {
    let typed: Vec<_> = workers
        .iter()
        .map(|(url, connection, runtime)| (*url, WorkerType::Regular, *connection, *runtime))
        .collect();
    registry_of(&typed)
}

fn registry_of(workers: &[(&str, WorkerType, ConnectionMode, RuntimeType)]) -> WorkerRegistry {
    let registry = WorkerRegistry::new();
    for (url, worker_type, connection, runtime) in workers {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(*url)
                    .model(ModelCard::new(MODEL))
                    .worker_type(*worker_type)
                    .connection_mode(*connection)
                    .runtime_type(*runtime)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ))
            .expect("worker registers");
    }
    registry
}

fn urls(candidates: &Candidates) -> Vec<String> {
    let mut urls: Vec<String> = candidates
        .as_slice()
        .iter()
        .map(|w| w.url().to_string())
        .collect();
    urls.sort();
    urls
}

#[test]
fn each_pool_sees_only_its_own_transport() {
    let registry = registry_with(&[
        ("http://h:1", ConnectionMode::Http, RuntimeType::Sglang),
        ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
    ]);

    assert_eq!(
        urls(&candidates(
            &registry,
            MODEL,
            RoutingPool::HttpRegular,
            None
        )),
        ["http://h:1"]
    );
    assert_eq!(
        urls(&candidates(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None
        )),
        ["grpc://g:1", "zmq://z:1"]
    );
}

#[test]
fn a_pinned_wire_narrows_to_its_runtime_and_transport() {
    let registry = registry_with(&[
        ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
    ]);
    let wire = Some(WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    });

    assert_eq!(
        urls(&candidates(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            wire
        )),
        ["grpc://g:2"]
    );
}

#[test]
fn a_pair_shares_the_first_prefill_runtime_and_names_a_missing_role() {
    let registry = registry_of(&[
        (
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "grpc://p:2",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:1",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Vllm,
        ),
        (
            "grpc://d:2",
            WorkerType::Decode,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
    ]);
    let policies = placing("round_robin");

    let pair = pair_from(&registry, &policies).expect("a pair exists under either runtime");
    assert_eq!(pair.prefill.metadata().spec.runtime_type, pair.runtime);
    assert_eq!(pair.decode.metadata().spec.runtime_type, pair.runtime);

    let only_prefill = registry_of(&[(
        "grpc://p:1",
        WorkerType::Prefill,
        ConnectionMode::Grpc,
        RuntimeType::Sglang,
    )]);
    let failure = pair_from(&only_prefill, &policies)
        .err()
        .expect("no decode worker exists");
    assert_eq!(failure.role, WorkerRole::Decode);
    assert!(matches!(failure.verdict, PlacementFailure::NoCandidates));
}

#[test]
fn classic_a_pinned_pair_keeps_the_retained_runtime_and_transport() {
    let registry = registry_of(&[
        (
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "zmq://d:1",
            WorkerType::Decode,
            ConnectionMode::Zmq,
            RuntimeType::Sglang,
        ),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
        registry
            .get_all()
            .into_iter()
            .filter(|w| *w.worker_type() == worker_type)
            .collect()
    };
    let pairs = PdPairIndex::build(
        by_type(WorkerType::Prefill).into(),
        by_type(WorkerType::Decode).into(),
        PdWire::Http,
        policies.pd_pairing_mode(),
    );

    assert!(select_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
    .is_ok());

    let failure = select_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        Some(WireConstraint {
            runtime: RuntimeType::Sglang,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        }),
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
    .err()
    .expect("the retained transport has no decode worker");
    assert_eq!(failure.role, WorkerRole::Decode);
    assert!(matches!(failure.verdict, PlacementFailure::Unavailable));
}

#[test]
fn a_filtered_decode_pool_is_judged_over_the_workers_the_request_may_use() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = placing("round_robin");
    let shedding = engine_registry();
    shedding_pair_engine_on(&shedding);
    let d1 = registry.get_by_url("grpc://d:1").expect("registered");
    let not_d2 = |w: &dyn Worker| w.url() != "grpc://d:2";
    let inputs = PlacementInputs {
        candidate_filter: Some(&not_d2),
        ..Default::default()
    };
    let place = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
        select_pair(
            &registry,
            policies,
            MODEL,
            &pairs_of(&registry, policies),
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        )
    };

    let pair = place(&policies, inputs).expect("the admitted decode worker is open");
    assert_eq!(pair.decode.url(), "grpc://d:1");

    registry.set_worker_overloaded(&d1, true);
    let pair =
        place(&policies, inputs).expect("the only admitted decode worker is vetoed: steered");
    assert_eq!(pair.decode.url(), "grpc://d:1");
    let pair = place(&policies, PlacementInputs::default())
        .expect("the idle worker takes a request without the filter");
    assert_eq!(pair.decode.url(), "grpc://d:2");

    registry.set_overload_shed(true);
    let failure = place(&shedding, inputs)
        .err()
        .expect("under shedding the admitted pool is all-overloaded");
    assert_eq!(failure.role, WorkerRole::Decode);
    assert!(
        matches!(failure.verdict, PlacementFailure::AllOverloaded(_)),
        "{:?}",
        failure.verdict
    );
    let pair = place(&shedding, PlacementInputs::default())
        .expect("the idle worker still takes a request without the filter");
    assert_eq!(pair.decode.url(), "grpc://d:2");
}

#[test]
fn a_filtered_prefill_pool_is_judged_over_the_workers_the_request_may_use() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = placing("round_robin");
    let shedding = engine_registry();
    shedding_pair_engine_on(&shedding);
    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    let not_p2 = |w: &dyn Worker| w.url() != "grpc://p:2";
    let inputs = PlacementInputs {
        candidate_filter: Some(&not_p2),
        ..Default::default()
    };
    let place = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
        select_pair(
            &registry,
            policies,
            MODEL,
            &pairs_of(&registry, policies),
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        )
    };

    registry.set_worker_overloaded(&p1, true);
    let pair =
        place(&policies, inputs).expect("the only admitted prefill worker is vetoed: steered");
    assert_eq!(pair.prefill.url(), "grpc://p:1");
    let pair = place(&policies, PlacementInputs::default())
        .expect("the idle prefill worker takes a request without the filter");
    assert_eq!(pair.prefill.url(), "grpc://p:2");

    registry.set_overload_shed(true);
    let failure = place(&shedding, inputs)
        .err()
        .expect("under shedding the admitted pool is all-overloaded");
    assert_eq!(failure.role, WorkerRole::Prefill);
    assert!(
        matches!(failure.verdict, PlacementFailure::AllOverloaded(_)),
        "{:?}",
        failure.verdict
    );
}

fn a_filter_over_nobody_on_the_wire(policies: &PolicyRegistry) -> Option<&str> {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&p1, true);
    registry.set_overload_shed(true);
    let other_wire = Some(WireConstraint {
        runtime: RuntimeType::Sglang,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    });
    let only_p1 = |w: &dyn Worker| w.url() == "grpc://p:1";
    let failure = select_pair(
        &registry,
        policies,
        MODEL,
        &pairs_of(&registry, policies),
        other_wire,
        None,
        PlacementInputs {
            candidate_filter: Some(&only_p1),
            ..Default::default()
        },
        Stated::nothing,
        None,
    )
    .err()
    .expect("no worker on the wire: the pair fails");
    assert_eq!(failure.role, WorkerRole::Prefill);
    match failure.verdict {
        PlacementFailure::Unavailable => None,
        PlacementFailure::ShedUnder(stage) => Some(stage),
        ref other => panic!("not a shed over the other wire's overloaded worker: {other:?}"),
    }
}

#[test]
fn a_pool_with_no_worker_on_the_pinned_wire_keeps_its_verdict_under_a_filter() {
    let policies = engine_registry();
    shedding_pair_engine_on(&policies);
    let stage = a_filter_over_nobody_on_the_wire(&policies);
    assert_eq!(stage, Some("wires"));
}

#[test]
fn classic_a_pool_with_no_worker_on_the_pinned_wire_keeps_its_verdict_under_a_filter() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert_eq!(a_filter_over_nobody_on_the_wire(&policies), None);
}

#[test]
fn a_filtered_single_placement_steers_to_its_only_admitted_worker() {
    let registry = registry_with(&[
        ("http://h:1", ConnectionMode::Http, RuntimeType::Sglang),
        ("http://h:2", ConnectionMode::Http, RuntimeType::Sglang),
    ]);
    let policies = placing("round_robin");
    let h1 = registry.get_by_url("http://h:1").expect("registered");
    registry.set_worker_overloaded(&h1, true);
    let only_h1 = |w: &dyn Worker| w.url() == "http://h:1";
    let selected = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs {
            candidate_filter: Some(&only_h1),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("steered to the admitted worker");
    assert_eq!(selected.url(), "http://h:1");
}

#[derive(Debug)]
struct VetoLiftsAfterARead {
    worker: BasicWorker,
    reads_left: Mutex<usize>,
    /// The status it answers with in place of its worker's.
    own_status: Option<WorkerStatus>,
}

impl VetoLiftsAfterARead {
    fn vetoed(url: &str) -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .build();
        Self::under_veto(worker, 1)
    }

    fn under_veto(worker: BasicWorker, reads: usize) -> Arc<dyn Worker> {
        worker.set_status(WorkerStatus::Ready);
        worker.set_overloaded(true);
        Arc::new(Self {
            worker,
            reads_left: Mutex::new(reads),
            own_status: None,
        })
    }

    fn read<T>(&self, read: impl FnOnce(&BasicWorker) -> T) -> T {
        let seen = read(&self.worker);
        let mut left = self
            .reads_left
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *left == 1 {
            self.worker.set_overloaded(false);
        }
        *left = left.saturating_sub(1);
        seen
    }
}

#[async_trait::async_trait]
impl Worker for VetoLiftsAfterARead {
    fn as_any(&self) -> &dyn std::any::Any {
        &self.worker
    }
    fn url(&self) -> &str {
        self.worker.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.worker.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        self.worker.worker_type()
    }
    fn connection_mode(&self) -> &ConnectionMode {
        self.worker.connection_mode()
    }
    fn status(&self) -> WorkerStatus {
        self.own_status.unwrap_or_else(|| self.worker.status())
    }
    fn set_status(&self, status: WorkerStatus) {
        self.worker.set_status(status);
    }
    fn load(&self) -> usize {
        self.worker.load()
    }
    fn increment_load(&self) {
        self.worker.increment_load();
    }
    fn decrement_load(&self) {
        self.worker.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.worker.routing_key_load()
    }
    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.worker.routing_key_inflight(routing_key)
    }
    fn increment_routing_key_load(&self, routing_key: &str) {
        self.worker.increment_routing_key_load(routing_key);
    }
    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.worker.decrement_routing_key_load(routing_key);
    }
    fn processed_requests(&self) -> usize {
        self.worker.processed_requests()
    }
    fn increment_processed(&self) {
        self.worker.increment_processed();
    }
    fn metadata(&self) -> &WorkerMetadata {
        self.worker.metadata()
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.worker.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.worker.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.worker.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.worker.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.worker.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.worker.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.worker.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.worker.engine_connection().await
    }
    fn is_available(&self) -> bool {
        self.read(|worker| worker.is_available())
    }
    fn routing_state(&self) -> RoutingState {
        self.read(|worker| worker.routing_state())
    }
    fn is_overloaded(&self) -> bool {
        self.read(|worker| worker.is_overloaded())
    }
    fn stall_reason(&self) -> Option<StallReason> {
        self.worker.stall_reason()
    }
}

/// Drains the worker, and then lifts the overload that kept it out, once it is told that the
/// breaker went on trial: in the middle of the read that asked the breaker (#14808).
#[derive(Debug)]
struct DrainsAsTheBreakerIsAsked(Arc<BasicWorker>);

impl WorkerReadinessObserver for DrainsAsTheBreakerIsAsked {
    fn on_readiness_changed(&self) {
        if self.0.status() == WorkerStatus::Ready {
            self.0.set_status(WorkerStatus::Draining);
            self.0.set_overloaded(false);
        }
    }
}

fn drains_as_its_breaker_is_asked(url: &str) -> (Arc<dyn Worker>, ReadinessObserverGuard) {
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            timeout_duration: Duration::ZERO,
            ..CircuitBreakerConfig::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    worker.set_overloaded(true);
    worker.record_circuit_breaker_outcome(false);
    let worker = Arc::new(worker);
    let runtime = worker.runtime_state().expect("a basic worker has one");
    let observer = Arc::new(DrainsAsTheBreakerIsAsked(Arc::clone(&worker)));
    (worker, runtime.register_readiness_observer(observer))
}

fn pairs_among(prefill: [Arc<dyn Worker>; 2], policies: &PolicyRegistry) -> PdPairIndex {
    let decode = pd_worker("grpc://d:1", WorkerType::Decode, None);
    decode.set_status(WorkerStatus::Ready);
    let decode: [Arc<dyn Worker>; 1] = [Arc::new(decode)];
    let mode = policies.pd_pairing_mode();
    PdPairIndex::build(prefill.into(), decode.into(), PdWire::Grpc, mode)
}

fn prefill_over_vetoes(pairs: &PdPairIndex) -> Option<String> {
    let inputs = PlacementInputs::default();
    let registry = WorkerRegistry::new();
    let pool = &pairs.prefill;
    let pair = relaxed_pair(&registry, MODEL, pairs, None, None, &inputs, pool)?;
    Some(pair.ok()?.prefill.url().to_owned())
}

#[test]
fn a_veto_miss_takes_no_worker_that_is_out_at_every_moment() {
    for read in [overload::VetoRead::Published, overload::VetoRead::Live] {
        let (worker, _told) = drains_as_its_breaker_is_asked("grpc://p:1");
        let pool = [worker];
        let outcome =
            overload::evaluate_veto_miss(&pool, MODEL, STAGE_SELECTION, false, false, false, read);
        assert!(
            matches!(outcome, overload::VetoOutcome::Unavailable),
            "{outcome:?}"
        );
        assert_eq!(pool[0].status(), WorkerStatus::Draining, "it was raced");
    }
}

/// Read by its parts, the first prefill is ready and has no veto, so the second would not serve.
#[test]
fn a_worker_that_is_out_at_every_moment_does_not_keep_a_pair_from_going_over_vetoes() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let (drains, _told) = drains_as_its_breaker_is_asked("grpc://p:1");
    let wedged = pd_worker("grpc://p:2", WorkerType::Prefill, None);
    wedged.set_status(WorkerStatus::Ready);
    wedged.set_stall(Some(StallReason::Wedged));
    let pairs = pairs_among([Arc::clone(&drains), Arc::new(wedged)], &policies);
    let taken = prefill_over_vetoes(&pairs);
    assert_eq!(drains.status(), WorkerStatus::Draining, "it was raced");
    assert_eq!(taken.as_deref(), Some("grpc://p:2"));
}

#[test]
fn a_wrapper_that_drains_is_not_taken_for_the_ready_worker_in_it() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let overloaded = |url: &str, own_status| {
        let worker = pd_worker(url, WorkerType::Prefill, None);
        worker.set_status(WorkerStatus::Ready);
        worker.set_overloaded(true);
        VetoLiftsAfterARead {
            worker,
            reads_left: Mutex::new(0),
            own_status,
        }
    };
    let drains: Arc<dyn Worker> = Arc::new(overloaded("grpc://p:1", Some(WorkerStatus::Draining)));
    let busier: Arc<dyn Worker> = Arc::new(overloaded("grpc://p:2", None));
    busier.increment_load();
    let live = overload::VetoRead::Live;
    let alone = [Arc::clone(&drains)];
    let outcome =
        overload::evaluate_veto_miss(&alone, MODEL, STAGE_SELECTION, false, false, false, live);
    assert!(
        matches!(outcome, overload::VetoOutcome::Unavailable),
        "{outcome:?}"
    );
    let pairs = pairs_among([drains, busier], &policies);
    assert_eq!(prefill_over_vetoes(&pairs).as_deref(), Some("grpc://p:2"));
}

#[test]
fn classic_a_veto_that_lifts_between_the_two_reads_is_no_refusal() {
    let registry = WorkerRegistry::new();
    let mut refused = Vec::new();
    for config in [PolicyConfig::RoundRobin, PolicyConfig::ConsistentHashing] {
        let policies = PolicyRegistry::new(config);
        // One pass alone must find nobody available: were the veto to lift before the pass's own
        // read, the test would pass without the gap between that read and the fallback's.
        let alone = [VetoLiftsAfterARead::vetoed("http://w:1")];
        assert_eq!(
            select_pass(
                &registry,
                &policies,
                MODEL,
                &alone,
                None,
                PlacementInputs::default(),
                false,
            )
            .err(),
            Some(Miss::AvailableNow),
            "one pass alone, under {}",
            policies.get_policy_or_default(MODEL).name()
        );
        let candidates = [VetoLiftsAfterARead::vetoed("http://w:1")];
        let selected = select_among(
            &registry,
            &policies,
            MODEL,
            &candidates,
            None,
            PlacementInputs::default(),
        );
        if selected.is_err() {
            refused.push(policies.get_policy_or_default(MODEL).name());
        }
    }
    assert!(
        refused.is_empty(),
        "refused while its only worker was available, under: {refused:?}"
    );
}

/// The filter is asked in the middle of the look at a worker. There the prefill starts to drain,
/// and then the wedge that kept it out ends (#14808).
#[test]
fn a_pair_over_vetoes_takes_no_prefill_that_is_out_at_every_moment() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let pairs = pairs_of(&registry, &PolicyRegistry::new(PolicyConfig::RoundRobin));
    let prefill = &pairs.prefill[0];
    prefill.set_stall(Some(StallReason::Wedged));
    let over_vetoes = |filter: CandidateFilter<'_>| {
        let inputs = PlacementInputs {
            candidate_filter: Some(filter),
            ..Default::default()
        };
        let pool = &pairs.prefill;
        relaxed_pair(&registry, MODEL, &pairs, None, None, &inputs, pool).is_some()
    };
    assert!(
        over_vetoes(&|_| true),
        "a wedged prefill alone still serves"
    );
    let drains = |worker: &dyn Worker| {
        if worker.url() == prefill.url() && worker.stall_reason().is_some() {
            prefill.set_status(WorkerStatus::Draining);
            prefill.set_stall(None);
        }
        true
    };
    assert!(
        !over_vetoes(&drains),
        "the draining prefill got the request"
    );
    assert_eq!(prefill.status(), WorkerStatus::Draining);
}

#[test]
fn classic_a_pair_veto_that_lifts_between_the_two_reads_is_no_refusal() {
    let registry = WorkerRegistry::new();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut refused = Vec::new();
    for vetoed in [WorkerType::Prefill, WorkerType::Decode] {
        // A fresh pair for each selection: a `VetoLiftsAfterARead` lifts its veto once.
        let pair = || {
            let side = |role: WorkerType, url: &str| -> Arc<[Arc<dyn Worker>]> {
                let worker = pd_worker(url, role, Some("NixlConnector"));
                if role == vetoed {
                    Arc::from([VetoLiftsAfterARead::under_veto(worker, 3)])
                } else {
                    worker.set_status(WorkerStatus::Ready);
                    Arc::from([Arc::new(worker) as Arc<dyn Worker>])
                }
            };
            PdPairIndex::build(
                side(WorkerType::Prefill, "grpc://p:1"),
                side(WorkerType::Decode, "grpc://d:1"),
                PdWire::Http,
                policies.pd_pairing_mode(),
            )
        };
        // One pass alone must find nobody open on that side: were the veto to lift before the
        // pass's last read of the worker, the test would pass without the gap between that read and
        // the default's.
        assert!(
            matches!(
                pair_pass(
                    &registry,
                    &policies,
                    MODEL,
                    &pair(),
                    None,
                    None,
                    &PlacementInputs::default(),
                ),
                Err(PairMiss::NobodyOpen(_))
            ),
            "one pass alone, the {vetoed:?} side"
        );
        let placed = select_pair(
            &registry,
            &policies,
            MODEL,
            &pair(),
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            None,
        );
        if placed.is_err() {
            refused.push(vetoed);
        }
    }
    assert!(
        refused.is_empty(),
        "refused while the side's only worker was available: {refused:?}"
    );
}

#[test]
fn classic_an_overload_shed_is_final_for_pair_placement() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut served = Vec::new();
    metrics::with_local_recorder(&recorder, || {
        for vetoed in [WorkerType::Prefill, WorkerType::Decode] {
            let side = |role: WorkerType, url: &str| -> Arc<[Arc<dyn Worker>]> {
                let worker = pd_worker(url, role, Some("NixlConnector"));
                if role == vetoed {
                    Arc::from([VetoLiftsAfterARead::under_veto(worker, 4)])
                } else {
                    worker.set_status(WorkerStatus::Ready);
                    Arc::from([Arc::new(worker) as Arc<dyn Worker>])
                }
            };
            let pairs = PdPairIndex::build(
                side(WorkerType::Prefill, "grpc://p:1"),
                side(WorkerType::Decode, "grpc://d:1"),
                PdWire::Http,
                policies.pd_pairing_mode(),
            );
            match select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                PlacementInputs::default(),
                Stated::nothing,
                None,
            ) {
                Err(failure) if matches!(failure.verdict, PlacementFailure::AllOverloaded(_)) => {}
                Err(failure) => panic!("unexpected failure: {failure:?}"),
                Ok(_) => served.push(vetoed),
            }
            let vetoed_worker = if vetoed == WorkerType::Prefill {
                &pairs.prefill[0]
            } else {
                &pairs.decode_pool[0]
            };
            assert!(
                !vetoed_worker.is_overloaded(),
                "the veto lifted inside the placement, the {vetoed:?} side"
            );
        }
    });
    assert!(
        served.is_empty(),
        "served after recording a shed: {served:?}"
    );
    assert!(
        handle.render().lines().any(|line| {
            line.starts_with("smg_worker_overload_shed_total{")
                && line.contains("stage=\"selection\"")
                && line.ends_with(" 2")
        }),
        "each refused request is counted once:\n{}",
        handle.render()
    );
}

#[test]
fn selection_and_failure_read_the_same_pool() {
    let registry = registry_with(&[("http://h:1", ConnectionMode::Http, RuntimeType::Sglang)]);
    let policies = placing("round_robin");

    let selected = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .expect("the HTTP worker is selectable from its own pool");
    assert_eq!(selected.url(), "http://h:1");

    assert!(select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .is_err());
    assert!(matches!(
        single_failure(
            &registry,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            None,
            SingleMiss::UNSAID
        ),
        PlacementFailure::NoCandidates
    ));
}

fn cache_aware_policy() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
}

pub(crate) fn http_registry(urls: &[&str]) -> WorkerRegistry {
    let typed: Vec<_> = urls
        .iter()
        .map(|url| (*url, ConnectionMode::Http, RuntimeType::Sglang))
        .collect();
    registry_with(&typed)
}

fn pick(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    inputs: PlacementInputs<'_>,
) -> Arc<dyn Worker> {
    answered(registry, policies, inputs).into_worker()
}

fn answered(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    inputs: PlacementInputs<'_>,
) -> Placed {
    select_single(
        registry,
        policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect("a worker is selectable")
}

#[test]
fn a_retry_under_consistent_hashing_falls_through_to_the_next_ring_node() {
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let policies = placing("consistent_hashing");
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "session-7".parse().unwrap());
    let inputs = PlacementInputs {
        headers: Some(&headers),
        ..Default::default()
    };

    let owner = pick(&registry, &policies, inputs);
    assert_eq!(
        pick(&registry, &policies, inputs).url(),
        owner.url(),
        "the key re-selects its owner deterministically"
    );

    let tried = vec![owner.base_url().to_string()];
    let moved = pick(
        &registry,
        &policies,
        PlacementInputs {
            tried: &tried,
            ..inputs
        },
    );
    assert_ne!(
        moved.url(),
        owner.url(),
        "the retry leaves the tried worker"
    );
    assert_eq!(
        pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..inputs
            },
        )
        .url(),
        moved.url(),
        "the fall-through is deterministic too"
    );

    let all: Vec<String> = ["http://h:1", "http://h:2", "http://h:3"]
        .iter()
        .map(|url| (*url).to_string())
        .collect();
    assert_eq!(
        pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &all,
                ..inputs
            },
        )
        .url(),
        owner.url(),
        "with every worker tried the pool is used whole again"
    );
}

#[test]
fn classic_a_policy_that_reads_the_hash_ring_is_handed_it() {
    let urls: Vec<String> = (1..=8).map(|n| format!("http://h:{n}")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = http_registry(&urls);
    let ring = PolicyRegistry::new(PolicyConfig::ConsistentHashing)
        .hash_ring(&registry, MODEL)
        .expect("the model's ring");
    let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
    let pool = pool.as_slice();
    let prefix_hash = PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: Vec::new(),
    };
    for config in [PolicyConfig::ConsistentHashing, prefix_hash] {
        let policies = PolicyRegistry::new(config);
        let policy = policies.get_policy_or_default(MODEL);
        let mut moved_without_the_ring = 0;
        for session in 0..32 {
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-smg-routing-key",
                format!("session-{session}").parse().unwrap(),
            );
            let own_pick = |hash_ring: Option<Arc<HashRing>>| {
                let info = SelectWorkerInfo {
                    headers: Some(&headers),
                    routing_key: policies.sticky_header_key(Some(&headers)),
                    hash_ring,
                    ..Default::default()
                };
                policy
                    .select_worker(pool, &info)
                    .map(|idx| pool[idx].url().to_string())
            };
            let with_the_ring = own_pick(Some(Arc::clone(&ring)));
            let placed = pick(
                &registry,
                &policies,
                PlacementInputs {
                    headers: Some(&headers),
                    ..Default::default()
                },
            );
            assert_eq!(
                Some(placed.url().to_string()),
                with_the_ring,
                "{} places session {session} by the ring",
                policy.name()
            );
            moved_without_the_ring += usize::from(own_pick(None) != with_the_ring);
        }
        assert!(
            moved_without_the_ring > 0,
            "{}: no key of the 32 tells a withheld ring",
            policy.name()
        );
    }
}

#[test]
fn a_retry_under_cache_aware_routing_moves_to_the_next_best_worker() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let settings = keyed_by(cache_aware_policy(), RoutingKeyOverrideConfig::default());
    let policies = settled(&settings, &registry);
    let text = "the one prompt whose prefix lives on a single worker after the first request";
    let inputs = PlacementInputs {
        text: Some(text),
        ..Default::default()
    };

    let holder = pick(&registry, &policies, inputs);
    assert_eq!(
        pick(&registry, &policies, inputs).url(),
        holder.url(),
        "the prefix pins the prompt to its holder"
    );

    let tried = vec![holder.base_url().to_string()];
    let moved = pick(
        &registry,
        &policies,
        PlacementInputs {
            tried: &tried,
            ..inputs
        },
    );
    assert_ne!(moved.url(), holder.url(), "the retry leaves the holder");

    let both = vec![holder.base_url().to_string(), moved.base_url().to_string()];
    assert!(select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs {
            tried: &both,
            ..inputs
        },
        Stated::nothing,
    )
    .is_ok());
}

#[test]
fn a_cache_aware_prefix_keeps_its_holder() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let settings = keyed_by(cache_aware_policy(), RoutingKeyOverrideConfig::default());
    let policies = settled(&settings, &registry);
    let text = "a prompt long enough to fill a few blocks of the tree on its first request";
    let inputs = PlacementInputs {
        text: Some(text),
        ..Default::default()
    };
    let holder = pick(&registry, &policies, inputs);
    for _ in 0..8 {
        assert_eq!(
            pick(&registry, &policies, inputs).url(),
            holder.url(),
            "the prefix pins the prompt to its holder"
        );
    }
    let tried = vec![holder.base_url().to_string()];
    let moved = pick(
        &registry,
        &policies,
        PlacementInputs {
            tried: &tried,
            ..inputs
        },
    );
    assert_ne!(moved.url(), holder.url(), "the retry leaves the holder");
}

#[test]
fn a_pinned_wire_under_round_robin_rotates_the_workers_on_it() {
    let registry = registry_with(&[
        ("grpc://r:1", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://r:2", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://r:3", ConnectionMode::Grpc, RuntimeType::Vllm),
    ]);
    let policies = placing("round_robin");
    let wire = Some(pinned_to(RuntimeType::Vllm, ConnectionMode::Grpc));
    let mut picks = BTreeMap::new();
    for _ in 0..9 {
        let worker = select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::GrpcPipelineRegular,
            wire,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect("a worker is picked");
        *picks.entry(worker.url().to_string()).or_insert(0) += 1;
    }
    assert_eq!(picks.into_values().collect::<Vec<usize>>(), [3, 3, 3]);
}

#[test]
fn an_explicit_target_under_consistent_hashing_keeps_its_worker_on_retry() {
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let policies = placing("consistent_hashing");
    for index in 0..3 {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };

        let target = pick(&registry, &policies, inputs);
        let tried = vec![target.base_url().to_string()];
        let retried = pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..inputs
            },
        );
        assert_eq!(
            retried.url(),
            target.url(),
            "target {index}: the retry stays on the targeted worker"
        );
    }
}

fn a_target_indexes_the_available_workers(
    policies: &PolicyRegistry,
    beside: impl Fn(&WorkerRegistry, &str),
) {
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let target = |index: usize| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", index.to_string().parse().unwrap());
        select_single(
            &registry,
            policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            },
            Stated::nothing,
        )
    };
    let by_index: Vec<Arc<dyn Worker>> = (0..3)
        .map(|index| target(index).expect("a healthy pool answers every index"))
        .map(Placed::into_worker)
        .collect();
    assert_ne!(by_index[0].url(), by_index[1].url());
    assert_ne!(by_index[1].url(), by_index[2].url());
    assert_ne!(by_index[0].url(), by_index[2].url());

    let out = &by_index[1];
    let shifted = |veto: &str| {
        assert_eq!(
            target(1).map(|worker| worker.url().to_string()),
            Ok(by_index[2].url().to_string()),
            "{veto}: index 1 names the next available worker"
        );
        assert!(
            target(2).is_err(),
            "{veto}: index 2 is past the available workers"
        );
        beside(&registry, veto);
        assert_eq!(target(0).unwrap().url(), by_index[0].url(), "{veto}");
    };
    out.set_status(WorkerStatus::NotReady);
    shifted("not ready");
    out.set_status(WorkerStatus::Ready);
    assert!(registry.set_worker_overloaded(out, true));
    shifted("overloaded");
    assert!(registry.set_worker_overloaded(out, false));
    for _ in 0..16 {
        out.record_circuit_breaker_outcome(false);
    }
    assert!(!out.circuit_breaker_can_execute());
    shifted("breaker open");
    out.reset_circuit_breaker();
    assert!(out.circuit_breaker_can_execute());
    assert_eq!(target(1).unwrap().url(), by_index[1].url());
    assert_eq!(target(2).unwrap().url(), by_index[2].url());

    // The documented exception: a pool with every worker vetoed is served
    // by the all-vetoed fallback, which does not read the header.
    for worker in &by_index {
        assert!(registry.set_worker_overloaded(worker, true));
    }
    assert!(
        target(5).is_ok(),
        "an all-vetoed pool serves an index past the pool through the fallback"
    );
    for worker in &by_index {
        assert!(registry.set_worker_overloaded(worker, false));
    }
    assert_eq!(target(1).unwrap().url(), by_index[1].url());
}

#[test]
fn an_explicit_target_indexes_the_available_workers() {
    a_target_indexes_the_available_workers(&placing("consistent_hashing"), |_, _| ());
}

#[test]
fn classic_an_explicit_target_past_the_available_workers_is_asked_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    a_target_indexes_the_available_workers(&policies, |registry, veto| {
        let asked = AtomicUsize::new(0);
        let counted = |_: &dyn Worker| {
            asked.fetch_add(1, Ordering::Relaxed);
            true
        };
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", "2".parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            candidate_filter: Some(&counted),
            ..Default::default()
        };
        let pool = candidates(registry, MODEL, RoutingPool::HttpRegular, None);
        let drawn = pool.as_slice();
        let whole = pool.shared().map(|list| NamedList {
            list,
            positions: None,
        });
        assert_eq!(
            select_pass(registry, &policies, MODEL, drawn, whole, inputs, false).err(),
            Some(Miss::TargetDeclined),
            "{veto}: one pass declines a target past the available workers"
        );
        let one_pass = asked.swap(0, Ordering::Relaxed);
        let selected = select_among(registry, &policies, MODEL, drawn, whole, inputs);
        assert!(selected.is_err(), "{veto}: index 2 names nobody");
        assert_eq!(
            asked.load(Ordering::Relaxed),
            one_pass,
            "{veto}: a decline is not asked again"
        );
    });
}

#[test]
fn a_retry_under_round_robin_skips_the_tried_worker_and_a_lone_worker_is_kept() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let policies = placing("round_robin");
    let tried = vec!["http://h:1".to_string()];
    for _ in 0..4 {
        let selected = pick(
            &registry,
            &policies,
            PlacementInputs {
                tried: &tried,
                ..Default::default()
            },
        );
        assert_eq!(selected.url(), "http://h:2");
    }

    let lone = http_registry(&["http://h:9"]);
    let tried = vec!["http://h:9".to_string()];
    let selected = pick(
        &lone,
        &policies,
        PlacementInputs {
            tried: &tried,
            ..Default::default()
        },
    );
    assert_eq!(
        selected.url(),
        "http://h:9",
        "nothing else is left: the one worker takes the retry"
    );
}

fn fleet(workers: usize) -> (Arc<WorkerRegistry>, Vec<Arc<dyn Worker>>) {
    let registry = Arc::new(WorkerRegistry::new());
    let fleet: Vec<Arc<dyn Worker>> = (0..workers)
        .map(|at| {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://asked-{at:03}:8000"))
                    .model(ModelCard::new(MODEL))
                    .health_config(no_health_check())
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            assert!(registry.register(Arc::clone(&worker)).is_some());
            worker
        })
        .collect();
    (registry, fleet)
}

fn placed(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    among: &[Arc<dyn Worker>],
    inputs: PlacementInputs<'_>,
) -> Option<usize> {
    let pool = RoutingPool::HttpRegular;
    let worker = select_single(
        registry,
        policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing,
    )
    .ok()?;
    among
        .iter()
        .position(|member| Arc::ptr_eq(member, worker.worker()))
}

#[test]
fn callers_that_pick_at_once_take_each_idle_worker_once() {
    use std::{sync::Barrier, thread};

    const CALLERS: usize = 4;
    const ROUNDS: usize = 64;
    let (registry, fleet) = fleet(CALLERS * ROUNDS);
    let policies = placing("round_robin");
    let round = Barrier::new(CALLERS);
    let taken: Vec<usize> = thread::scope(|scope| {
        let callers: Vec<_> = (0..CALLERS)
            .map(|_| {
                scope.spawn(|| {
                    let pick = |_| {
                        round.wait();
                        placed(&registry, &policies, &fleet, PlacementInputs::default())
                            .expect("an idle fleet takes every request")
                    };
                    (0..ROUNDS).map(pick).collect::<Vec<_>>()
                })
            })
            .collect();
        callers
            .into_iter()
            .flat_map(|caller| caller.join().expect("a caller ends"))
            .collect()
    });
    let mut times = vec![0usize; fleet.len()];
    for at in taken {
        times[at] += 1;
    }
    let piled = times.iter().filter(|&&times| times != 1).count();
    assert_eq!(piled, 0, "workers that took no request or more than one");
}

#[test]
fn no_available_workers_answers_503_with_retry_after() {
    let response = no_available_workers("every worker is down");

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_available_workers"
    );
    assert_eq!(
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );
}

struct EventLines(tracing::Level, Arc<Mutex<Vec<String>>>);

impl<S: tracing::Subscriber> Layer<S> for EventLines {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if *event.metadata().level() != self.0 {
            return;
        }
        struct Render(String);
        impl tracing::field::Visit for Render {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                use fmt::Write;
                let _ = write!(self.0, "{}={:?} ", field.name(), value);
            }
        }
        let mut rendered = Render(String::new());
        event.record(&mut rendered);
        self.1.lock().unwrap().push(rendered.0);
    }
}

pub(super) struct RefusalLogState {
    now: std::cell::Cell<Instant>,
    pub(super) throttles: RefusalThrottles,
}

thread_local! {
    static TEST_REFUSAL_LOG: RefCell<Option<Rc<RefusalLogState>>> = const { RefCell::new(None) };
}

pub(super) fn refusal_log_scope() -> Option<Rc<RefusalLogState>> {
    TEST_REFUSAL_LOG.with(|slot| slot.borrow().clone())
}

pub(super) fn refusal_log_now() -> Option<Instant> {
    TEST_REFUSAL_LOG.with(|slot| slot.borrow().as_ref().map(|state| state.now.get()))
}

#[must_use = "dropping the value restores the real refusal log clock"]
pub(crate) struct RefusalLogClock {
    state: Rc<RefusalLogState>,
}

impl RefusalLogClock {
    pub(crate) fn advance(&self, by: Duration) {
        self.state.now.set(self.state.now.get() + by);
    }
}

impl Drop for RefusalLogClock {
    fn drop(&mut self) {
        let _ = TEST_REFUSAL_LOG.try_with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot
                .as_ref()
                .is_some_and(|current| Rc::ptr_eq(current, &self.state))
            {
                *slot = None;
            }
        });
    }
}

/// Scopes fresh per-kind refusal throttles and a controllable clock to the current thread.
pub(crate) fn refusal_log_clock() -> RefusalLogClock {
    let state = Rc::new(RefusalLogState {
        now: std::cell::Cell::new(Instant::now()),
        throttles: RefusalThrottles::new(),
    });
    TEST_REFUSAL_LOG.with(|slot| {
        let mut slot = slot.borrow_mut();
        assert!(
            slot.is_none(),
            "a refusal log scope is already installed on this thread"
        );
        *slot = Some(Rc::clone(&state));
    });
    RefusalLogClock { state }
}

#[test]
fn overlapping_refusal_log_clock_guards_are_rejected() {
    let first = refusal_log_clock();
    let start = refusal_log_now().expect("first guard installed");
    let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(refusal_log_clock));
    assert!(
        second.is_err(),
        "a second active guard on one thread panics"
    );
    assert!(
        refusal_log_scope().is_some(),
        "rejected second guard leaves the active guard installed"
    );
    first.advance(Duration::from_millis(5));
    assert_eq!(
        refusal_log_now(),
        Some(start + Duration::from_millis(5)),
        "active guard clock still controls refusal_log_now"
    );
    drop(first);
    assert!(refusal_log_scope().is_none());
    let _next = refusal_log_clock();
    assert!(refusal_log_scope().is_some());
}

#[test]
fn every_refusal_kind_has_an_independent_allowance_on_the_same_key() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let clock = refusal_log_clock();
    let registry = WorkerRegistry::new();
    let site = RefusalSite {
        function: "Router::route_typed_request",
        mode: "Regular",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let model = "unregistered-model";
    let allowance = usize::try_from(REFUSAL_LINES_PER_SECOND).unwrap();
    let count = || lines.lock().unwrap().len();
    let kinds = [
        Refusal::NoAvailableWorkers,
        Refusal::ModelNotFound,
        Refusal::NoMediaRefCapableWorker,
        Refusal::NoPlanBound,
        Refusal::OverloadShed,
    ];
    let report_each = |kind: Refusal| match kind {
        Refusal::NoAvailableWorkers => {
            report_refusal(&registry, site, None, model, no_available_workers("down"))
        }
        Refusal::ModelNotFound => {
            report_refusal(&registry, site, None, model, error::model_not_found(model))
        }
        Refusal::NoMediaRefCapableWorker => report_refusal(
            &registry,
            site,
            None,
            model,
            no_media_ref_capable_worker("no vision worker"),
        ),
        Refusal::NoPlanBound => {
            report_refusal(&registry, site, None, model, no_plan_bound(model, "single"))
        }
        Refusal::OverloadShed => report_candidate_overload_shed(
            &registry,
            site,
            model,
            2,
            overload::selection_shed(model),
        ),
    };

    for (i, &kind) in kinds.iter().enumerate() {
        for _ in 0..(2 * allowance) {
            let reported = report_each(kind);
            assert!(reported.extensions().get::<ReportedRefusal>().is_some());
        }
        assert_eq!(
            count(),
            (i + 1) * allowance,
            "kind {i} gets its own allowance even when sharing the empty key"
        );
    }

    clock.advance(REFUSAL_LOG_WINDOW - Duration::from_millis(1));
    for kind in kinds {
        report_each(kind);
    }
    assert_eq!(count(), kinds.len() * allowance);

    clock.advance(Duration::from_millis(1));
    for kind in kinds {
        report_each(kind);
    }
    assert_eq!(count(), kinds.len() * allowance + kinds.len());
}

#[test]
fn the_refusal_line_writes_the_callers_model_name_quoted() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = WorkerRegistry::new();
    let site = RefusalSite {
        function: "Router::route_typed_request",
        mode: "Regular",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let throttle = KeyedLogThrottle::new(2, Duration::from_millis(100), REFUSAL_LOG_MODELS);
    let model = "nope\n2026-01-01 00:00:00  WARN forged";

    let refused = report_refusal_under(
        &throttle,
        &registry,
        site,
        None,
        model,
        error::model_not_found(model),
    );

    assert_eq!(refused.status(), StatusCode::NOT_FOUND);
    let lines = lines.lock().unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(!lines[0].contains('\n'), "{:?}", lines[0]);
    assert!(
        lines[0].contains(r#"model_id="nope\n2026-01-01 00:00:00  WARN forged""#),
        "{:?}",
        lines[0]
    );
}

#[test]
fn early_role_logs_use_snapshot_lengths_and_the_shared_throttle() {
    let _clock = refusal_log_clock();
    for (wire, prefill, decode) in [
        (
            ConnectionMode::Http,
            RoutingPool::HttpPrefill,
            RoutingPool::HttpDecode,
        ),
        (
            ConnectionMode::Grpc,
            RoutingPool::GrpcPrefill,
            RoutingPool::GrpcDecode,
        ),
    ] {
        let registry = WorkerRegistry::new();
        let model = format!("one-side-{wire:?}");
        let mut workers = Vec::new();
        for port in 9200..9232 {
            let worker = BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .model(ModelCard::new(&model))
                .worker_type(WorkerType::Prefill)
                .connection_mode(wire)
                .health_config(no_health_check())
                .build();
            let tracked = Arc::new(VetoLiftsAfterARead {
                worker,
                reads_left: Mutex::new(0),
                own_status: None,
            });
            registry.register(tracked.clone()).expect("prefill");
            workers.push(tracked);
        }
        for worker in &workers {
            *worker.reads_left.lock().unwrap() = 1;
        }
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let site = RefusalSite {
            function: "early_chat_refusal",
            mode: "PrefillDecode",
            pools: &[("prefill", prefill), ("decode", decode)],
            canonical: true,
        };
        for _ in 0..=REFUSAL_LINES_PER_SECOND {
            let response = report_role_refusal(
                &registry,
                site,
                None,
                &model,
                no_available_workers("missing decode"),
            );
            assert!(response.extensions().get::<ReportedRefusal>().is_some());
        }
        // The early replies have used up the ordinary placement log allowance too.
        report_refusal(
            &registry,
            site,
            None,
            &model,
            no_available_workers("missing decode"),
        );
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), REFUSAL_LINES_PER_SECOND as usize);
        assert!(
            lines
                .iter()
                .all(|line| line.contains("pool=prefill 32, decode 0")
                    && !line.contains("available=")),
            "{lines:?}"
        );
        assert!(workers
            .iter()
            .all(|worker| *worker.reads_left.lock().unwrap() == 1));
    }
}

#[test]
fn a_refusal_line_writes_the_kept_counts_and_reads_no_worker() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    let line_of = |registry: &WorkerRegistry| {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
        let site = RefusalSite {
            function: "Router::route_typed_request",
            mode: "Regular",
            pools: &[("regular", RoutingPool::HttpRegular)],
            canonical: false,
        };
        let throttle = KeyedLogThrottle::new(1, Duration::from_secs(1), REFUSAL_LOG_MODELS);
        let refusal = no_available_workers("none takes the request");
        report_refusal_under(&throttle, registry, site, None, "m1", refusal);
        let line = lines.lock().unwrap().pop();
        line.expect("a line")
    };
    let worker = |at: usize| {
        BasicWorkerBuilder::new(format!("http://worker-{at}:8080"))
            .model(ModelCard::new("m1"))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build()
    };
    for size in [8, 512] {
        let not_known = |line: String| {
            let pool = format!("pool=regular ?/{size} available (? healthy)");
            assert!(line.contains(&pool), "{pool} missing from {line:?}");
            assert!(line.contains(&format!("workers={size}")), "{line:?}");
            assert!(!line.contains("available="), "{line:?}");
        };
        let registry = WorkerRegistry::new();
        let workers: Vec<Arc<dyn Worker>> = (0..size)
            .map(|at| Arc::new(worker(at)) as Arc<dyn Worker>)
            .collect();
        for worker in &workers {
            registry.register(Arc::clone(worker)).unwrap();
        }
        workers[0].set_status(WorkerStatus::NotReady);
        registry.set_worker_overloaded(&workers[1], true);
        let (available, healthy) = (size - 2, size - 1);
        let line = line_of(&registry);
        for expected in [
            format!("pool=regular {available}/{size} available ({healthy} healthy)"),
            format!("available={available}"),
        ] {
            assert!(line.contains(&expected), "{expected} missing from {line:?}");
        }
        // An open breaker may let requests through again by now: only a read of the worker tells.
        workers[2].record_circuit_breaker_outcome(false);
        not_known(line_of(&registry));

        // No counts are kept over workers of another type, and these count who asks if they are overloaded.
        let registry = WorkerRegistry::new();
        let tracked: Vec<_> = (0..size)
            .map(|at| {
                Arc::new(VetoLiftsAfterARead {
                    worker: worker(at),
                    reads_left: Mutex::new(0),
                    own_status: None,
                })
            })
            .collect();
        for worker in &tracked {
            registry.register(worker.clone()).unwrap();
            worker.set_status(WorkerStatus::Ready);
        }
        for worker in &tracked {
            *worker.reads_left.lock().unwrap() = 2;
        }
        not_known(line_of(&registry));
        let unread = |worker: &Arc<VetoLiftsAfterARead>| *worker.reads_left.lock().unwrap() == 2;
        assert!(tracked.iter().all(unread), "{size} workers");
    }
}

#[test]
fn a_refusal_is_marked_and_written_once_at_warn_with_the_pools_state() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let clock = refusal_log_clock();
    let registry = WorkerRegistry::new();
    let down = BasicWorkerBuilder::new("http://worker-down:8080")
        .model(ModelCard::new("m1"))
        .worker_type(WorkerType::Regular)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    down.set_status(WorkerStatus::NotReady);
    registry.register(Arc::new(down)).unwrap();
    let site = RefusalSite {
        function: "Router::route_typed_request",
        mode: "Regular",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let window = Duration::from_millis(100);
    let throttle = KeyedLogThrottle::new(2, window, REFUSAL_LOG_MODELS);
    let refuse = |model: &str, refusal: Response| {
        report_refusal_under(&throttle, &registry, site, Some("req-1"), model, refusal)
    };
    let count = || lines.lock().unwrap().len();
    let line = |i: usize| lines.lock().unwrap()[i].clone();

    for _ in 0..5 {
        let refused = refuse("m1", no_available_workers("every worker is down"));
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            refused.extensions().get::<ReportedRefusal>().is_some(),
            "the refusal is marked as reported"
        );
    }
    assert_eq!(count(), 2, "two lines per window, not five: {:?}", line(1));
    for expected in [
        "message=No available workers for model",
        "function=\"Router::route_typed_request\"",
        "request_id=\"req-1\"",
        "mode=Regular",
        "model_id=\"m1\"",
        "reason=\"every worker is down\"",
        "workers=1",
        "available=0",
        "pool=regular 0/1 available (0 healthy)",
        "suppressed=0",
    ] {
        assert!(
            line(0).contains(expected),
            "{expected} missing from {:?}",
            line(0)
        );
    }

    let gone = report_refusal_under(
        &throttle,
        &registry,
        site,
        None,
        "m2",
        error::model_not_found("m2"),
    );
    assert_eq!(gone.status(), StatusCode::NOT_FOUND);
    assert!(gone.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(count(), 3, "{:?}", line(2));
    assert!(
        line(2).contains("message=No worker serves model"),
        "{:?}",
        line(2)
    );
    assert!(line(2).contains("model_id=\"m2\""), "{:?}", line(2));
    assert!(
        !line(2).contains("request_id="),
        "no id of its own, no field: {:?}",
        line(2)
    );
    assert!(
        !line(2).contains("reason="),
        "a 404 names no reason: {:?}",
        line(2)
    );
    assert!(
        line(2).contains("pool=regular 0/0 available (0 healthy)"),
        "{:?}",
        line(2)
    );
    refuse("m3", error::model_not_found("m3"));
    assert_eq!(count(), 4);
    refuse("m4", error::model_not_found("m4"));
    assert_eq!(count(), 4, "a new unknown name opens no fresh allowance");

    clock.advance(window);
    refuse("m1", no_available_workers("every worker is down"));
    assert!(line(4).contains("suppressed=3"), "{:?}", line(4));
    refuse("m5", error::model_not_found("m5"));
    assert!(line(5).contains("model_id=\"m5\""), "{:?}", line(5));
    assert!(line(5).contains("suppressed=1"), "{:?}", line(5));

    let again = report_refusal(&registry, site, None, "m2", gone);
    assert!(again.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(count(), 6, "a reported refusal is not reported again");

    let unrelated = report_refusal(
        &registry,
        site,
        None,
        "m1",
        error::service_unavailable("no_compatible_pd_pair", "no pair"),
    );
    assert!(unrelated.extensions().get::<ReportedRefusal>().is_none());
    assert_eq!(count(), 6);
}

#[test]
fn an_unbound_plans_refusal_is_written_under_its_own_sentence_and_allowance() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = WorkerRegistry::new();
    for model in ["unbound-1", "unbound-2"] {
        let worker = BasicWorkerBuilder::new(format!("http://{model}:8080"))
            .model(ModelCard::new(model))
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let site = RefusalSite {
        function: "PDRouter::execute_dual_dispatch_attempt",
        mode: "PrefillDecode",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let throttle = KeyedLogThrottle::new(1, Duration::from_secs(60), REFUSAL_LOG_MODELS);
    let refuse = |model: &str| {
        let refusal = no_plan_bound(model, "pair");
        report_refusal_under(&throttle, &registry, site, None, model, refusal)
    };
    let count = || lines.lock().unwrap().len();

    let refused = refuse("unbound-1");
    assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
    assert!(refused.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(count(), 1);
    let line = lines.lock().unwrap()[0].clone();
    for expected in [
        "message=No plan of the policy spec in force for model",
        "model_id=\"unbound-1\"",
        "reason=\"the policy spec in force binds no pair plan for model 'unbound-1'. Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first\"",
        "suppressed=0",
    ] {
        assert!(line.contains(expected), "{expected} missing from {line:?}");
    }
    refuse("unbound-1");
    assert_eq!(count(), 1, "the model's second refusal is counted");
    refuse("unbound-2");
    assert_eq!(count(), 2, "another model's first line is its own");

    let model = "unbound-1";
    for _ in 0..=REFUSAL_LINES_PER_SECOND {
        report_refusal(&registry, site, None, model, no_available_workers("down"));
    }
    let before = count();
    let unbound = no_plan_bound(model, "pair");
    report_refusal(&registry, site, None, model, unbound);
    assert_eq!(count(), before + 1, "an allowance of its own");
}

#[test]
fn an_overload_shed_is_marked_and_throttled_under_its_own_allowance() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = WorkerRegistry::new();
    for model in ["shed-1", "shed-2"] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{model}:8080"))
                .model(ModelCard::new(model))
                .worker_type(WorkerType::Regular)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        registry.register(Arc::clone(&worker)).unwrap();
        registry.set_worker_overloaded(&worker, true);
    }
    let site = RefusalSite {
        function: "Router::route_typed_request",
        mode: "Regular",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let throttle = KeyedLogThrottle::new(1, Duration::from_secs(60), REFUSAL_LOG_MODELS);
    let refuse = |model: &str| {
        let shed = overload::selection_shed(model);
        report_refusal_under(&throttle, &registry, site, Some("req-shed"), model, shed)
    };
    let count = || lines.lock().unwrap().len();

    let refused = refuse("shed-1");
    assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&refused),
        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
    );
    assert!(refused.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(count(), 1);
    let line = lines.lock().unwrap()[0].clone();
    for expected in [
        "message=Overload protection shed request for model",
        "function=\"Router::route_typed_request\"",
        "request_id=\"req-shed\"",
        "model_id=\"shed-1\"",
        "reason=\"All workers for model 'shed-1' are overloaded\"",
        "workers=1",
        "pool=regular 1",
        "suppressed=0",
    ] {
        assert!(line.contains(expected), "{expected} missing from {line:?}");
    }
    assert!(
        !line.contains("available=") && !line.contains("overloaded="),
        "overload shed must log only pool-scoped O(1) counts: {line:?}"
    );
    refuse("shed-1");
    assert_eq!(count(), 1, "the model's second shed is counted");
    refuse("shed-2");
    assert_eq!(count(), 2, "another model's first shed line is its own");

    let model = "shed-1";
    for _ in 0..=REFUSAL_LINES_PER_SECOND {
        report_refusal(&registry, site, None, model, no_available_workers("down"));
    }
    let before = count();
    report_refusal(
        &registry,
        site,
        None,
        model,
        overload::selection_shed(model),
    );
    assert_eq!(count(), before + 1, "an allowance of its own");
}

#[test]
fn overload_shed_omits_mismatched_overloaded_field_for_wildcard_and_mixed_transports() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = WorkerRegistry::new();
    let http_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://mixed-http:8080")
            .model(ModelCard::new("mixed-m"))
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let grpc_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://mixed-grpc:50051")
            .model(ModelCard::new("mixed-m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    for w in [&http_worker, &grpc_worker] {
        registry.register(Arc::clone(w)).unwrap();
        registry.set_worker_overloaded(w, true);
    }
    let site = RefusalSite {
        function: "Router::route_typed_request",
        mode: "Regular",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let throttle = KeyedLogThrottle::new(10, Duration::from_secs(60), REFUSAL_LOG_MODELS);

    report_refusal_under(
        &throttle,
        &registry,
        site,
        None,
        "mixed-m",
        overload::selection_shed("mixed-m"),
    );
    report_refusal_under(
        &throttle,
        &registry,
        site,
        None,
        openai_protocol::UNKNOWN_MODEL_ID,
        overload::selection_shed(openai_protocol::UNKNOWN_MODEL_ID),
    );

    let captured = lines.lock().unwrap();
    assert_eq!(captured.len(), 2);
    for line in captured.iter() {
        assert!(
            line.contains("workers=1") && line.contains("pool=regular 1"),
            "expected HTTP-pool worker count in {line:?}"
        );
        assert!(
            !line.contains("overloaded="),
            "must not emit cross-transport or zero wildcard overloaded count: {line:?}"
        );
    }
}

#[test]
fn a_503_for_a_name_without_workers_shares_one_allowance_with_the_other_unknown_names() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let clock = refusal_log_clock();
    let registry = WorkerRegistry::new();
    let down = BasicWorkerBuilder::new("http://worker-down:8080")
        .model(ModelCard::new("m1"))
        .worker_type(WorkerType::Regular)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    down.set_status(WorkerStatus::NotReady);
    registry.register(Arc::new(down)).unwrap();
    let site = RefusalSite {
        function: "PDRouter::execute_dual_dispatch_attempt",
        mode: "PrefillDecode",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let window = Duration::from_millis(100);
    let throttle = KeyedLogThrottle::new(2, window, REFUSAL_LOG_MODELS);
    let refuse = |model: &str| {
        report_refusal_under(
            &throttle,
            &registry,
            site,
            None,
            model,
            no_available_workers("No available servers: No prefill workers available"),
        )
    };
    let count = || lines.lock().unwrap().len();
    let line = |i: usize| lines.lock().unwrap()[i].clone();

    for name in ["x1", "x2", "x3"] {
        let refused = refuse(name);
        assert_eq!(refused.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(refused.extensions().get::<ReportedRefusal>().is_some());
    }
    assert_eq!(
        count(),
        2,
        "a new name opens no fresh allowance: {:?}",
        line(1)
    );
    assert!(line(0).contains("model_id=\"x1\""), "{:?}", line(0));
    assert!(line(1).contains("model_id=\"x2\""), "{:?}", line(1));
    assert!(
        line(0).contains("pool=regular 0/0 available (0 healthy)"),
        "{:?}",
        line(0)
    );

    refuse("m1");
    assert_eq!(count(), 3, "{:?}", line(2));
    assert!(line(2).contains("model_id=\"m1\""), "{:?}", line(2));
    assert!(
        line(2).contains("pool=regular 0/1 available (0 healthy)"),
        "{:?}",
        line(2)
    );

    clock.advance(window);
    refuse("x4");
    assert!(line(3).contains("model_id=\"x4\""), "{:?}", line(3));
    assert!(line(3).contains("suppressed=1"), "{:?}", line(3));
}

#[test]
fn the_refusal_line_names_the_reason_the_router_gives_not_the_clients_message() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = WorkerRegistry::new();
    let idle = BasicWorkerBuilder::new("http://worker-idle:8080")
        .model(ModelCard::new("m1"))
        .worker_type(WorkerType::Regular)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    registry.register(Arc::new(idle)).unwrap();
    let site = RefusalSite {
        function: "WorkerSelectionStage::execute",
        mode: "PrefillDecode",
        pools: &[("regular", RoutingPool::HttpRegular)],
        canonical: false,
    };
    let throttle = KeyedLogThrottle::new(2, Duration::from_secs(60), REFUSAL_LOG_MODELS);
    let refused = no_available_workers_because(
        "All workers for model 'm1' are unavailable (unhealthy or circuit breaker open)",
        "Policy cache_aware failed to select a prefill worker",
    );
    assert_eq!(
        refusal_reason(&refused),
        Some("Policy cache_aware failed to select a prefill worker")
    );
    assert_eq!(
        refusal_reason(&no_available_workers("every worker is down")),
        Some("every worker is down"),
        "without a reason of its own the line names the message"
    );
    assert_eq!(refusal_reason(&error::model_not_found("m2")), None);

    report_refusal_under(&throttle, &registry, site, Some("req-2"), "m1", refused);
    let line = lines.lock().unwrap()[0].clone();
    assert!(
        line.contains("reason=\"Policy cache_aware failed to select a prefill worker\""),
        "{line:?}"
    );
    assert!(line.contains("workers=1"), "{line:?}");
}

fn prefix_aware() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.1, 30, 10_000)
}

fn cache_aware_pd() -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = settled(&sided(prefix_aware(), prefix_aware()), &registry);
    (registry, policies)
}

fn place_prompt(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    tokens: &[u32],
) -> PlacedPair {
    select_pair(
        registry,
        policies,
        MODEL,
        &pairs_of(registry, policies),
        None,
        None,
        PlacementInputs {
            tokens: Some(tokens),
            ..Default::default()
        },
        Stated::nothing,
        None,
    )
    .expect("a pair")
}

fn a_session_on_the_busier_prefill(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) -> (Vec<u32>, Arc<dyn Worker>) {
    let first_turn: Vec<u32> = (0..8_192).collect();
    let next_turn: Vec<u32> = (0..9_216).collect();
    let home = place_prompt(registry, policies, &first_turn)
        .prefill
        .into_worker();
    for _ in 0..3 {
        home.increment_load();
    }
    assert_eq!(
        place_prompt(registry, policies, &next_turn).prefill.url(),
        home.url(),
        "the prefix keeps the session on its prefill worker"
    );
    (next_turn, home)
}

#[test]
fn an_overloaded_decode_pool_leaves_the_prefill_pick_to_the_prefill_policy() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&decode, true);
    for _ in 0..4 {
        let pair = place_prompt(&registry, &policies, &next_turn);
        assert_eq!(
            pair.prefill.url(),
            home.url(),
            "a decode-side veto re-picked the prefill"
        );
        assert_eq!(pair.decode.url(), "grpc://d:1");
    }
}

#[test]
fn an_all_overloaded_prefill_pool_is_placed_by_the_prefill_policy() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    for url in ["grpc://p:1", "grpc://p:2"] {
        let worker = registry.get_by_url(url).expect("registered");
        registry.set_worker_overloaded(&worker, true);
    }
    for _ in 0..4 {
        assert_eq!(
            place_prompt(&registry, &policies, &next_turn).prefill.url(),
            home.url(),
            "an all-overloaded prefill pool was re-picked by load"
        );
    }
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&decode, true);
    assert_eq!(
        place_prompt(&registry, &policies, &next_turn).prefill.url(),
        home.url()
    );
}

#[test]
fn an_overloaded_prefill_holding_the_prefix_keeps_the_session_under_cache_aware() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    registry.set_worker_overloaded(&home, true);
    for _ in 0..4 {
        assert_eq!(
            place_prompt(&registry, &policies, &next_turn).prefill.url(),
            home.url(),
            "the veto moved the session off the prefill holding its prefix"
        );
    }
}

#[test]
fn an_overloaded_prefill_holding_the_prefix_keeps_the_session_beside_an_overloaded_decode() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    registry.set_worker_overloaded(&home, true);
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&decode, true);
    for _ in 0..4 {
        let pair = place_prompt(&registry, &policies, &next_turn);
        assert_eq!(
            pair.prefill.url(),
            home.url(),
            "the veto moved the session off the prefill holding its prefix"
        );
        assert_eq!(pair.decode.url(), "grpc://d:1");
    }
}

#[test]
fn a_saturated_overloaded_holder_still_spills_under_cache_aware() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    registry.set_worker_overloaded(&home, true);
    for _ in 0..27 {
        home.increment_load();
    }
    assert_ne!(
        place_prompt(&registry, &policies, &next_turn).prefill.url(),
        home.url(),
        "the count-pressure gate spills off the saturated holder"
    );
}

#[test]
fn an_overloaded_prefill_beside_one_under_the_thresholds_is_still_steered_around() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = placing("round_robin");
    let over = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&over, true);
    let prompt: Vec<u32> = (0..8_192).collect();
    for _ in 0..4 {
        assert_eq!(
            place_prompt(&registry, &policies, &prompt).prefill.url(),
            "grpc://p:2",
            "the veto steers to the prefill under the thresholds"
        );
    }
}

#[test]
fn a_prefill_pool_vetoed_by_liveness_keeps_the_least_loaded_fallback() {
    let (registry, policies) = cache_aware_pd();
    let (next_turn, home) = a_session_on_the_busier_prefill(&registry, &policies);
    for url in ["grpc://p:1", "grpc://p:2"] {
        let worker = registry.get_by_url(url).expect("registered");
        worker.set_stall(Some(StallReason::Wedged));
    }
    assert_ne!(
        place_prompt(&registry, &policies, &next_turn).prefill.url(),
        home.url(),
        "the least-loaded stalled prefill serves"
    );
}

#[test]
fn classic_an_all_overloaded_prefill_pool_under_a_load_blind_policy_goes_to_the_least_loaded() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let busier = registry.get_by_url("grpc://p:1").expect("registered");
    for _ in 0..10 {
        busier.increment_load();
    }
    for url in ["grpc://p:1", "grpc://p:2"] {
        let worker = registry.get_by_url(url).expect("registered");
        registry.set_worker_overloaded(&worker, true);
    }
    let prompt: Vec<u32> = (0..8_192).collect();
    for _ in 0..4 {
        assert_eq!(
            place_prompt(&registry, &policies, &prompt).prefill.url(),
            "grpc://p:2",
            "the least-loaded prefill"
        );
    }
}

#[test]
fn classic_an_all_overloaded_prefill_pool_under_a_hash_policy_goes_to_the_least_loaded() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_prefill_policy(Arc::new(ConsistentHashingPolicy::new()));
    registry
        .get_by_url("grpc://p:1")
        .expect("registered")
        .increment_load();
    for url in ["grpc://p:1", "grpc://p:2"] {
        let worker = registry.get_by_url(url).expect("registered");
        registry.set_worker_overloaded(&worker, true);
    }
    let pair = metrics::with_local_recorder(&recorder, || pair_from(&registry, &policies))
        .expect("steered by load");
    assert_eq!(pair.prefill.url(), "grpc://p:2", "the less loaded prefill");
    assert_eq!(pair.decode.url(), "grpc://d:1");
    let rendered = handle.render();
    assert!(
        !rendered.contains("no_healthy_workers"),
        "the hash policy was asked to place a pool all over the thresholds:\n{rendered}"
    );
}

#[test]
fn classic_an_all_overloaded_decode_pool_pairs_the_prefill_pick_with_its_least_loaded_partner() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_prefill_policy(Arc::new(CacheAwarePolicy::new()));
    policies.set_decode_policy(Arc::new(CacheAwarePolicy::new()));
    let first_turn: Vec<u32> = (0..8_192).collect();
    let next_turn: Vec<u32> = (0..9_216).collect();
    let home = place_prompt(&registry, &policies, &first_turn).decode;
    for _ in 0..3 {
        home.increment_load();
    }
    for url in ["grpc://d:1", "grpc://d:2"] {
        let worker = registry.get_by_url(url).expect("registered");
        registry.set_worker_overloaded(&worker, true);
    }
    for _ in 0..4 {
        let pair = place_prompt(&registry, &policies, &next_turn);
        assert_eq!(pair.prefill.url(), "grpc://p:1");
        assert_ne!(
            pair.decode.url(),
            home.url(),
            "the busier decode kept its session over the thresholds"
        );
    }
}

#[test]
fn a_lifted_prefill_pool_without_an_open_pair_keeps_the_least_loaded_fallback() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let settings = sided(prefix_aware(), PolicyConfig::RoundRobin);
    let policies = settled(&settings, &registry);
    for url in ["grpc://p:1", "grpc://d:1"] {
        let worker = registry.get_by_url(url).expect("registered");
        registry.set_worker_overloaded(&worker, true);
    }
    let pair = pair_from(&registry, &policies).expect("steered to the overloaded pair");
    assert_eq!(pair.prefill.url(), "grpc://p:1");
    assert_eq!(pair.decode.url(), "grpc://d:1");
}

#[test]
fn a_cache_aware_prefill_pool_keeps_a_long_session_at_a_small_skew() {
    for (price, stays) in [(1_024, true), (0, false)] {
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let mut priced = PolicyConfig::cache_aware(0.5, 64, 1.5, 0, 10_000);
        if let PolicyConfig::CacheAware {
            balance_prefix_margin_tokens,
            ..
        } = &mut priced
        {
            *balance_prefix_margin_tokens = price;
        }
        let policies = settled(&sided(priced.clone(), priced), &registry);
        let first_turn: Vec<u32> = (0..99_000).collect();
        let next_turn: Vec<u32> = (0..100_000).collect();
        let home = place_prompt(&registry, &policies, &first_turn).prefill;
        let other_url = if home.url() == "grpc://p:1" {
            "grpc://p:2"
        } else {
            "grpc://p:1"
        };
        let other = registry.get_by_url(other_url).expect("registered");
        for _ in 0..25 {
            home.increment_load();
        }
        for _ in 0..7 {
            other.increment_load();
        }
        let pair = place_prompt(&registry, &policies, &next_turn);
        assert_eq!(
            pair.prefill.url() == home.url(),
            stays,
            "price {price}: the turn went to {}",
            pair.prefill.url()
        );
    }
}

fn keyed_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", "session-7".parse().unwrap());
    headers
}

fn with_headers(headers: &HeaderMap) -> PlacementInputs<'_> {
    PlacementInputs {
        headers: Some(headers),
        ..Default::default()
    }
}

fn a_keyed_owner(
    policies: &PolicyRegistry,
    inputs: PlacementInputs<'_>,
) -> (WorkerRegistry, Arc<dyn Worker>) {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let owner = pick(&registry, policies, inputs);
    (registry, owner)
}

#[test]
fn a_session_key_keeps_its_overloaded_owner_under_consistent_hashing() {
    let routing_key = keyed_headers();
    let mut configured = HeaderMap::new();
    configured.insert("x-session-id", "session-7".parse().unwrap());
    let ring = |keys| keyed_by(PolicyConfig::ConsistentHashing, keys);
    let named = RoutingKeyOverrideConfig {
        headers: vec!["x-session-id".to_string()],
        ..Default::default()
    };
    let by_request_id = RoutingKeyOverrideConfig {
        enabled: true,
        ..Default::default()
    };
    let cases = [
        (ring(Default::default()), with_headers(&routing_key)),
        (ring(named), with_headers(&configured)),
        // The request id is a session's key under the override alone.
        (
            ring(by_request_id),
            PlacementInputs {
                rid_key: Some("session-7"),
                rid: Some("session-7"),
                ..Default::default()
            },
        ),
    ];
    for (settings, inputs) in cases {
        let policies = settled(&settings, &WorkerRegistry::new());
        let (registry, owner) = a_keyed_owner(&policies, inputs);
        registry.set_worker_overloaded(&owner, true);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let selected =
            metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
        assert_eq!(selected.url(), owner.url(), "the veto moved the session");
        assert!(!handle
            .render()
            .contains("smg_worker_overload_fallback_total"));
        let unkeyed = pick(&registry, &policies, PlacementInputs::default());
        assert_ne!(
            unkeyed.url(),
            owner.url(),
            "an unkeyed request reached the owner"
        );
        let settings = RouterConfig {
            worker_overload_shed: true,
            ..settings
        };
        let shedding = settled(&settings, &registry);
        assert_ne!(pick(&registry, &shedding, inputs).url(), owner.url());
    }
}

#[test]
fn a_header_keys_turns_share_one_owner_under_the_override() {
    let keyed = |key: &str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        headers
    };
    let manual = || PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::MinLoad,
    };
    let turns = ["conv_t1", "conv_t2", "conv_t3_r1", "conv_r2"];
    for config in [PolicyConfig::ConsistentHashing, manual()] {
        let settings = keyed_by(
            config,
            RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
        );
        let policies = settled(&settings, &WorkerRegistry::new());
        let name = policies.policy_name();
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let base = keyed("conv");
        let owner = pick(&registry, &policies, with_headers(&base));
        // A vacant sticky key would go to a lighter worker.
        owner.increment_load();
        for turn in turns {
            let headers = keyed(turn);
            assert_eq!(
                pick(&registry, &policies, with_headers(&headers)).url(),
                owner.url(),
                "{name}: {turn} left the owner of conv"
            );
        }
    }

    let settings = keyed_by(manual(), RoutingKeyOverrideConfig::default());
    let policies = settled(&settings, &WorkerRegistry::new());
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let first = keyed("conv_t1");
    let owner = pick(&registry, &policies, with_headers(&first));
    owner.increment_load();
    let second = keyed("conv_t2");
    assert_ne!(
        pick(&registry, &policies, with_headers(&second)).url(),
        owner.url(),
        "without the override a new turn is a new key"
    );
}

#[test]
fn a_round_robin_defaults_turns_share_one_owner_under_the_override() {
    let keyed = |key: &str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        headers
    };
    let turns = ["conv_t1", "conv_t2", "conv_t3_r1", "conv_r2"];
    let settings = keyed_by(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
    );
    let policies = settled(&settings, &WorkerRegistry::new());
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let base = keyed("conv");
    let owner = pick(&registry, &policies, with_headers(&base));
    owner.increment_load();
    for turn in turns {
        let headers = keyed(turn);
        assert_eq!(
            pick(&registry, &policies, with_headers(&headers)).url(),
            owner.url(),
            "{turn} left the owner of conv"
        );
    }
}

#[test]
fn classic_the_manual_policy_reads_the_hint_under_a_configured_list() {
    let manual = PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::MinLoad,
    };
    let hinted = keyed_headers();
    let policies = PolicyRegistry::with_override(
        manual,
        RoutingKeyOverrideConfig {
            enabled: true,
            headers: vec!["x-session-id".into()],
            ..Default::default()
        },
    );
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let turn = |rid_key: Option<&'static str>| PlacementInputs {
        headers: Some(&hinted),
        rid_key,
        ..Default::default()
    };
    let owner = pick(&registry, &policies, turn(Some("request-1")));
    owner.increment_load();
    for rid_key in [Some("request-2"), Some("request-3"), None] {
        assert_eq!(
            pick(&registry, &policies, turn(rid_key)).url(),
            owner.url(),
            "the turn keyed {rid_key:?} left the owner of the hint"
        );
    }
}

#[test]
fn the_hint_keys_nothing_under_the_override() {
    let hinted = keyed_headers();
    let settings = keyed_by(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig {
            enabled: true,
            headers: vec!["x-session-id".into()],
            ..Default::default()
        },
    );
    let policies = settled(&settings, &WorkerRegistry::new());
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..3 {
        seen.insert(
            pick(&registry, &policies, with_headers(&hinted))
                .url()
                .to_string(),
        );
    }
    assert_eq!(seen.len(), 3, "the hint alone rotates: {seen:?}");
}

#[test]
fn a_key_recovers_under_manual_and_stays_on_the_failover_under_the_override() {
    let headers = keyed_headers();
    let manual = PolicyConfig::Manual {
        eviction_interval_secs: 0,
        max_idle_secs: 0,
        assignment_mode: ManualAssignmentMode::Random,
    };
    let cases = [
        (manual, false, true),
        (PolicyConfig::RoundRobin, true, false),
    ];
    for (config, override_on, returns) in cases {
        let settings = keyed_by(
            config.clone(),
            RoutingKeyOverrideConfig {
                enabled: override_on,
                ..Default::default()
            },
        );
        let policies = settled(&settings, &WorkerRegistry::new());
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let owner = pick(&registry, &policies, with_headers(&headers));
        owner.set_status(WorkerStatus::NotReady);
        let failover = pick(&registry, &policies, with_headers(&headers));
        assert_ne!(failover.url(), owner.url(), "{}", config.name());
        for _ in 0..3 {
            assert_eq!(
                pick(&registry, &policies, with_headers(&headers)).url(),
                failover.url(),
                "{}: the failover holds the key",
                config.name()
            );
        }
        owner.set_status(WorkerStatus::Ready);
        let back = pick(&registry, &policies, with_headers(&headers));
        assert_eq!(
            back.url() == owner.url(),
            returns,
            "{}: the key went to {}",
            config.name(),
            back.url()
        );
    }
}

#[test]
fn a_pool_all_over_the_thresholds_keeps_a_routing_key_on_its_owner() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let headers = keyed_headers();
    let inputs = with_headers(&headers);
    let policies = placing("consistent_hashing");
    let (registry, owner) = a_keyed_owner(&policies, inputs);
    owner.increment_load();
    for worker in registry.get_all() {
        registry.set_worker_overloaded(&worker, true);
    }
    let selected = metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
    assert_eq!(selected.url(), owner.url(), "the session went by load");
    assert_eq!(overload_fallbacks(&handle.render()), 1);
}

pub(crate) fn overload_fallbacks(rendered: &str) -> u64 {
    let series = r#"smg_worker_overload_fallback_total{stage="selection"} "#;
    let count = rendered.lines().find_map(|line| line.strip_prefix(series));
    count.map_or(0, |value| value.parse().expect("a counter"))
}

pub(crate) fn liveness_fallbacks(rendered: &str) -> u64 {
    let series = r#"smg_worker_liveness_fallback_total{stage="selection"} "#;
    let count = rendered.lines().find_map(|line| line.strip_prefix(series));
    count.map_or(0, |value| value.parse().expect("a counter"))
}

#[test]
fn a_keyed_request_takes_a_worker_only_over_the_thresholds() {
    let headers = keyed_headers();
    let inputs = with_headers(&headers);
    let policies = placing("consistent_hashing");
    for owner_over_the_thresholds in [true, false] {
        let (registry, owner) = a_keyed_owner(&policies, inputs);
        let other = registry
            .get_all()
            .into_iter()
            .find(|worker| worker.url() != owner.url())
            .expect("a second worker");
        let (over, not_ready) = if owner_over_the_thresholds {
            (&owner, &other)
        } else {
            (&other, &owner)
        };
        registry.set_worker_overloaded(over, true);
        not_ready.set_status(WorkerStatus::NotReady);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let selected =
            metrics::with_local_recorder(&recorder, || pick(&registry, &policies, inputs));
        assert_eq!(selected.url(), over.url());
        assert_eq!(overload_fallbacks(&handle.render()), 1);
    }
}

#[test]
fn a_session_key_still_leaves_an_owner_vetoed_for_another_reason() {
    let headers = keyed_headers();
    let inputs = with_headers(&headers);
    let policies = placing("consistent_hashing");
    for veto in ["not ready", "circuit open", "stalled"] {
        let (registry, owner) = a_keyed_owner(&policies, inputs);
        registry.set_worker_overloaded(&owner, true);
        match veto {
            "not ready" => owner.set_status(WorkerStatus::NotReady),
            "circuit open" => {
                for _ in 0..CircuitBreakerConfig::DEFAULT.failure_threshold {
                    owner.record_circuit_breaker_outcome(false);
                }
                assert!(!owner.circuit_breaker_can_execute());
            }
            _ => {
                owner.set_stall(Some(StallReason::Wedged));
            }
        }
        assert_ne!(
            pick(&registry, &policies, inputs).url(),
            owner.url(),
            "{veto}"
        );
    }
}

#[test]
fn a_keyed_retry_moves_to_a_worker_over_the_thresholds() {
    let headers = keyed_headers();
    let inputs = with_headers(&headers);
    let policies = placing("consistent_hashing");
    let (registry, owner) = a_keyed_owner(&policies, inputs);
    for worker in registry.get_all() {
        if worker.url() != owner.url() {
            registry.set_worker_overloaded(&worker, true);
        }
    }
    let tried = vec![owner.base_url().to_string()];
    let retry = PlacementInputs {
        tried: &tried,
        ..inputs
    };
    assert_ne!(pick(&registry, &policies, retry).url(), owner.url());
}

#[test]
fn a_session_key_over_a_prefill_pool_keeps_the_overload_veto() {
    let registry = registry_of(&[
        (
            "http://p:1",
            WorkerType::Prefill,
            ConnectionMode::Http,
            RuntimeType::Sglang,
        ),
        (
            "http://p:2",
            WorkerType::Prefill,
            ConnectionMode::Http,
            RuntimeType::Sglang,
        ),
    ]);
    let policies = placing("consistent_hashing");
    let headers = keyed_headers();
    let inputs = with_headers(&headers);
    let place = || {
        select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpPrefill,
            None,
            inputs,
            Stated::nothing,
        )
        .expect("a prefill worker")
    };
    let owner = place();
    registry.set_worker_overloaded(owner.worker(), true);
    assert_ne!(place().url(), owner.url());
}

pub(crate) type Heard = Arc<Mutex<Vec<String>>>;

tokio::task_local! {
    static ON_ISSUE: RefCell<Box<dyn FnMut() + Send>>;
}

/// Mutate the registry after each engine pick, before the router gets it.
pub(crate) async fn on_issue<T>(
    action: impl FnMut() + Send + 'static,
    work: impl Future<Output = T>,
) -> T {
    ON_ISSUE.scope(RefCell::new(Box::new(action)), work).await
}

#[derive(Debug)]
struct Hears {
    heard: Heard,
    sides: bool,
}

impl Hears {
    fn note(&self, word: String) {
        self.heard.lock().expect("the stage heard").push(word);
    }

    fn side(&self, lease: &Lease) -> String {
        if self.sides {
            format!(" {:?}", lease.side)
        } else {
            String::new()
        }
    }
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        self.note("issued".to_owned());
        let _ = ON_ISSUE.try_with(|action| action.borrow_mut()());
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, _: u32) {
        self.note(format!("dispatched {side:?}"));
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let status = match outcome.status {
            0 => String::new(),
            status => format!(" {status}"),
        };
        let tokens = match (outcome.tokens_in, outcome.tokens_out) {
            (0, 0) => String::new(),
            (tokens_in, tokens_out) => format!(" in {tokens_in} out {tokens_out}"),
        };
        let cached = match outcome.tokens_cached {
            0 => String::new(),
            cached => format!(" cached {cached}"),
        };
        let side = self.side(lease);
        self.note(format!(
            "completed{side} {:?}{status}{tokens}{cached}",
            outcome.class
        ));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        self.note(format!("released{} {reason:?}", self.side(lease)));
    }
}

impl Scorer for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        if facts.max_output_tokens != 0 {
            self.note(format!("limit {}", facts.max_output_tokens));
        }
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

pub(crate) fn engine_on(policies: &PolicyRegistry, spec: AppliedSpec) {
    policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
}

/// A registry made for the engine, as a gateway under Grand Central holds one. No engine is set yet.
pub(crate) fn engine_registry() -> PolicyRegistry {
    PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    )
}

/// Sets an engine that places single requests and pairs by the stock `preset`, checked over the
/// gateway's own stages and under the registry's own pairing.
pub(crate) fn stock_engine_on(policies: &PolicyRegistry, preset: &str) {
    use smg_grand_central::document::Pairing;

    let single = PolicySpec::preset(preset).expect("a stock preset");
    let mut document = PolicySpec::pair_presets(preset, preset).expect("the pair presets");
    document.view = single.view;
    document.profiles.extend(single.profiles);
    document.sessions.extend(single.sessions);
    document.bindings.extend(single.bindings);
    document.plans.pd_pair.pairing = match policies.pd_pairing_mode() {
        PdPairingMode::Off => Pairing::Off,
        PdPairingMode::Lenient => Pairing::Lenient,
        PdPairingMode::Strict => Pairing::Strict,
    };
    engine_on(policies, hold::hosted(&document));
}

/// A registry whose engine places by the stock `preset`.
pub(crate) fn placing(preset: &str) -> PolicyRegistry {
    let policies = engine_registry();
    stock_engine_on(&policies, preset);
    policies
}

pub(crate) fn lending_engine_on(
    policies: &PolicyRegistry,
    document: &PolicySpec,
    registry: &WorkerRegistry,
) {
    use crate::policies::EngineCaches;

    let spec = AppliedSpec::validate(document).expect("a valid document");
    if spec.needs().sent_prefixes {
        policies.lend_trees(document, spec.block_size(), registry);
    }
    let engine = InProcess::new(spec);
    // No later spec: this registry holds no maker of one.
    if let Some(caches) = EngineCaches::of(None, policies.lent_cell(), false) {
        engine.affinity().set_indexes(Arc::new(caches));
    }
    policies.set_engine(Box::leak(Box::new(engine)));
}

fn preset_on(policies: &PolicyRegistry, preset: &str) {
    let document = PolicySpec::preset(preset).expect("a stock preset");
    engine_on(
        policies,
        AppliedSpec::validate(&document).expect("a valid document"),
    );
}

pub(crate) fn hearing_engine_on(policies: &PolicyRegistry) -> Heard {
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["hears"],"pick":"best"}}}"#,
    )
    .expect("a policy document");
    let (heard, stages) = hearing_stages();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    engine_on(policies, spec.expect("the stages hold the scorer"));
    heard
}

pub(crate) fn hearing_session_engine() -> (PolicyRegistry, Heard) {
    let mut document = under_a_rule(PolicySpec::preset("round_robin").expect("a preset"), true);
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.score = vec!["hears".into()];
        profile.pick = "best".into();
    }
    let policies = supplied_with(&document, false);
    let (heard, stages) = hearing_stages();
    let settings = crate::config::RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(Some(stages)));
    engine_on(
        &policies,
        spec.expect("the gateway issues the session header"),
    );
    (policies, heard)
}

fn hearing_stages() -> (Heard, StageRegistry) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let hears = move || Hears {
        heard: Arc::clone(&kept),
        sides: false,
    };
    stages
        .scorer("hears", move || Box::new(hears()))
        .expect("a free name");
    (heard, stages)
}

#[derive(Debug)]
struct Nobody;

impl Filter for Nobody {
    fn name(&self) -> &'static str {
        "nobody"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Refusing {
    Unbound,
    Faulted,
    Nobody,
}

impl Refusing {
    pub(crate) fn single_on(self, policies: &PolicyRegistry) {
        let document = match self {
            Self::Unbound => Self::pair_presets(),
            Self::Faulted => serde_json::from_str(
                r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{"score":["faults"],"pick":"best"}}}"#,
            )
            .expect("a policy document"),
            Self::Nobody => {
                let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
                for profile in document.profiles.values_mut() {
                    profile.filter.push("nobody".into());
                }
                document
            }
        };
        Self::apply(policies, &document);
    }

    pub(crate) fn pair_on(self, policies: &PolicyRegistry) {
        let document = match self {
            Self::Unbound => PolicySpec::preset("round_robin").expect("a stock preset"),
            Self::Faulted => {
                let mut document = Self::pair_presets();
                document.generation = 1;
                let decode = document.profiles.get_mut("decode");
                let decode = decode.expect("the decode side's profile");
                decode.score = vec!["faults".into()];
                decode.pick = "best".into();
                document
            }
            Self::Nobody => {
                let mut document = Self::pair_presets();
                let prefill = document.profiles.get_mut("prefill");
                let prefill = prefill.expect("the prefill's profile");
                prefill.filter.push("nobody".into());
                document
            }
        };
        Self::apply(policies, &document);
    }

    fn pair_presets() -> PolicySpec {
        PolicySpec::pair_presets("round_robin", "round_robin").expect("the pair presets")
    }

    fn apply(policies: &PolicyRegistry, document: &PolicySpec) {
        let mut stages = StageRegistry::builtin();
        stages
            .scorer("faults", || Box::new(Faults))
            .expect("a free name");
        stages
            .filter("nobody", || Box::new(Nobody))
            .expect("a free name");
        let spec = AppliedSpec::validate_in(document, &stages, &[]);
        engine_on(policies, spec.expect("the stages hold the two that refuse"));
    }
}

pub(crate) fn heard_request() -> (Heard, WorkerLoadGuard, RequestEnd) {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let guard = answered(&registry, &policies, PlacementInputs::default()).guard(None);
    let end = RequestEnd::of(&guard);
    (heard, guard, end)
}

#[test]
fn the_engine_hears_a_placed_request_by_its_load_guard() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let said = || heard.lock().expect("the stage heard").clone();

    let placed = answered(&registry, &policies, PlacementInputs::default());
    assert_eq!(said(), ["issued"]);
    let guard = placed.guard(Some("the route's own key"));
    let counted = placed.routing_key_inflight("the route's own key");
    assert_eq!((placed.load(), counted), (1, 1));
    assert_eq!(said(), ["issued", "dispatched Single"]);

    let second = placed.guard(None);
    let worker = Arc::clone(placed.worker());
    drop(placed);
    drop(second);
    assert_eq!(worker.load(), 1);
    assert_eq!(said(), ["issued", "dispatched Single"]);

    drop(guard);
    assert_eq!(worker.load(), 0);
    assert_eq!(
        said(),
        ["issued", "dispatched Single", "completed Cancelled"],
        "the end is told at the guard's drop, with no outcome"
    );
}

#[test]
fn a_requests_end_is_asked_of_the_guard_that_keeps_its_side() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let placed = answered(&registry, &policies, PlacementInputs::default());
    let ahead = placed.ahead(None);
    assert!(
        RequestEnd::of(&ahead).is_empty(),
        "a guard made ahead keeps no side yet"
    );
    let sent = placed.sent(ahead);
    let end = RequestEnd::of(&sent);
    assert!(!end.is_empty(), "the sent guard keeps the side");
    drop(placed);
    drop(sent);
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single"],
        "the end waits for the handle"
    );
    end.report(502, || false);
    drop(end);
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed ConnectFailed 502"]
    );
}

#[test]
fn classic_a_guard_keeps_no_end_to_ask() {
    let registry = http_registry(&["http://h:1"]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let placed = answered(&registry, &policies, PlacementInputs::default());
    let guard = placed.guard(None);
    let end = RequestEnd::of(&guard);
    assert!(end.is_empty(), "a classic guard keeps nothing");
    end.report(200, || panic!("nothing is asked for a classic guard"));
    placed.ended(200, || panic!("nothing is asked for a classic answer"));
    drop((guard, placed));
}

#[test]
fn an_answer_reports_its_requests_end_and_lets_its_handle_go() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let said = || heard.lock().expect("the stage heard").clone();

    let placed = answered(&registry, &policies, PlacementInputs::default());
    let guard = placed.guard_keeping_end(None);
    placed.ended(500, || true);
    assert_eq!(
        said(),
        ["issued", "dispatched Single"],
        "the guard still stands"
    );
    drop(guard);
    assert_eq!(
        said(),
        ["issued", "dispatched Single", "completed ServerError 500"],
        "the answer holds no end back behind its report"
    );
    placed.ended(200, || panic!("the answer's handle is gone"));
    drop(placed);
    assert_eq!(said().len(), 3, "one end a request");
}

#[test]
fn an_answer_keeps_no_handle_behind_a_plain_guard() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);

    let placed = answered(&registry, &policies, PlacementInputs::default());
    let guard = placed.guard(None);
    placed.ended(200, || panic!("the answer keeps no handle"));
    drop(guard);
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed Cancelled"],
        "the end is told at the guard's drop, while the answer stands"
    );
    drop(placed);
}

#[test]
fn an_answer_that_was_never_sent_reports_nothing() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);

    let placed = answered(&registry, &policies, PlacementInputs::default());
    placed.ended(502, || panic!("an unsent request has no end to report"));
    drop(placed);
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "released Abandoned"]
    );
}

#[test]
fn nothing_is_classed_where_no_stage_takes_an_end() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    preset_on(&policies, "round_robin");

    let placed = answered(&registry, &policies, PlacementInputs::default());
    let guard = placed.guard_keeping_end(None);
    RequestEnd::of(&guard).report(200, || panic!("no stage takes this end"));
    placed.ended(200, || panic!("no stage takes this end"));
}

#[test]
fn an_answer_of_the_engine_that_no_guard_took_is_released() {
    let registry = http_registry(&["http://h:1"]);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    drop(answered(&registry, &policies, PlacementInputs::default()));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "released Abandoned"]
    );
}

#[test]
fn the_engine_reads_the_output_limit_a_single_request_states() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs::default();
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let stated = std::cell::Cell::new(0);
    let limit = |tokens: u32| {
        let stated = &stated;
        move || {
            stated.set(stated.get() + 1);
            Stated::of_limit(Some(tokens))
        }
    };

    let snapshot = registry.get_routing_snapshot(MODEL);
    drop(select_single(&registry, &policies, MODEL, pool, None, inputs, limit(64)).unwrap());
    drop(
        OwnPlacer(policies.engine())
            .select_single_of(
                &registry,
                &policies,
                MODEL,
                &snapshot,
                pool,
                None,
                inputs,
                limit(65),
                None,
            )
            .unwrap(),
    );
    drop(
        select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing,
        )
        .unwrap(),
    );
    let released = "released Abandoned";
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["limit 64", "issued", released, "limit 65", "issued", released, "issued", released]
    );
    assert_eq!(stated.get(), 2, "one call a placement the engine decided");
}

#[test]
fn classic_a_placement_is_handed_no_output_limit() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let snapshot = registry.get_routing_snapshot(MODEL);
    let (pool, inputs) = (RoutingPool::HttpRegular, PlacementInputs::default());
    let classic = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let unread = || -> Stated { panic!("a classic placement is handed nothing of it") };
    assert!(select_single(&registry, &classic, MODEL, pool, None, inputs, unread).is_ok());
    assert!(OwnPlacer(classic.engine())
        .select_single_of(&registry, &classic, MODEL, &snapshot, pool, None, inputs, unread, None,)
        .is_ok());
    let pairs = one_pair();
    let index = pairs_of(&pairs, &classic);
    let unread = || -> Stated { panic!("a classic pair is handed nothing of it") };
    assert!(select_pair(&pairs, &classic, MODEL, &index, None, None, inputs, unread, None).is_ok());
}

#[test]
fn a_stated_output_limit_reserves_room_under_a_rule_that_names_it() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let pool = RoutingPool::HttpRegular;
    let policies = engine_registry();
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,"profiles":{"p":{
                "filter":[{"has-room":{"used":{"candidate.in_flight":100,"request.max_output_tokens":1},"capacity_per_worker":150}}],
                "pick":"round-robin"}}}"#,
    )
    .expect("a policy document");
    engine_on(
        &policies,
        AppliedSpec::validate(&document).expect("a valid document"),
    );
    let place = |tokens: u32| {
        let stated = move || Stated::of_limit(Some(tokens));
        let inputs = PlacementInputs::default();
        select_single(&registry, &policies, MODEL, pool, None, inputs, stated)
            .expect("a worker is selectable")
    };

    let busy = place(0);
    let _held = busy.guard(None);
    assert_eq!(busy.load(), 1);

    for _ in 0..4 {
        assert_ne!(place(100).url(), busy.url(), "the busy worker has no room");
    }
    let taken: std::collections::HashSet<String> =
        (0..4).map(|_| place(0).url().to_owned()).collect();
    assert_eq!(
        taken.len(),
        2,
        "a request that states no limit reserves none"
    );
}

#[derive(Debug)]
struct Faults;

impl Lifecycle for Faults {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }
}

impl Scorer for Faults {
    fn name(&self) -> &'static str {
        "faults"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], _: &mut [f32]) -> TieBand {
        panic!("the test's own stage fails")
    }
}

#[test]
fn a_decision_the_engine_refuses_is_written_at_warn() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let policies = engine_registry();
    Refusing::Faulted.single_on(&policies);

    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    );
    let miss = placed.expect_err("a refused decision places no worker");
    assert_eq!(miss, SingleMiss::unnamed(Unnamed::Refused));
    let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
    let refusal = match failure {
        PlacementFailure::DecisionFailed(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error::extract_error_code_from_response(&refusal),
        DECISION_FAILED_CODE
    );
    assert!(refusal.headers().get(RETRY_AFTER).is_none());
    assert!(!is_retryable_response(&refusal));
    let lines = lines.lock().unwrap();
    let refused: Vec<_> = lines
        .iter()
        .filter(|line| line.contains("message=Grand Central refused a decision"))
        .collect();
    assert_eq!(refused.len(), 1, "{lines:?}");
    for expected in ["model_id=\"m\"", "refused=Faulted", "suppressed=0"] {
        assert!(
            refused[0].contains(expected),
            "{expected} missing from {:?}",
            refused[0]
        );
    }
}

#[test]
fn the_fronts_answer_keeps_its_size_with_a_miss_in_it() {
    assert_eq!(size_of::<SingleMiss>(), 2 * size_of::<usize>());
    assert_eq!(
        size_of::<Result<Placed, SingleMiss>>(),
        size_of::<Option<Placed>>()
    );
}

#[test]
fn a_miss_holds_what_a_route_answers_by_of_the_engines_answer() {
    let shed = |reason, emptied_by| {
        SingleMiss::of(&Unplaced::Shed {
            reason,
            emptied_by,
            retry_after_secs: 1,
            side: None,
        })
    };
    let unbound = SingleMiss::unnamed(Unnamed::Unbound);
    assert_eq!(shed(ShedReason::PolicyDeclined, BINDING), unbound);
    let profile = SingleMiss::unnamed(Unnamed::Profile);
    assert_eq!(shed(ShedReason::PolicyDeclined, PROFILE_OVERRIDE), profile);
    let named = SingleMiss::Shed("a-picker");
    assert_eq!(shed(ShedReason::PolicyDeclined, "a-picker"), named);
    let target = SingleMiss::Shed(TARGET_WORKER);
    assert_eq!(shed(ShedReason::NoEndpoints, TARGET_WORKER), target);
    let health = SingleMiss::Shed("health");
    assert_eq!(shed(ShedReason::NoEndpoints, "health"), health);
    let other = SingleMiss::Shed(BINDING);
    assert_eq!(shed(ShedReason::NoEndpoints, BINDING), other);
    let saturated = SingleMiss::Shed("not-overloaded");
    assert_eq!(shed(ShedReason::Saturated, "has-capacity"), saturated);
    assert_eq!(SingleMiss::of(&Unplaced::NoWorkers), SingleMiss::UNSAID);
    assert_eq!(SingleMiss::of(&Unplaced::Queued), SingleMiss::UNSAID);
    let refused = Unplaced::Refused(DecisionRefused::PairSide);
    assert_eq!(
        SingleMiss::of(&refused),
        SingleMiss::unnamed(Unnamed::Refused)
    );
}

#[test]
fn a_single_miss_is_judged_behind_an_empty_pool_and_ahead_of_the_pools_state() {
    use PlacementFailure::{
        AllOverloaded, DecisionFailed, NoCandidates, NoPlanBound, ShedUnder, Unavailable,
    };

    let registry = registry_with(&[("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang)]);
    let pool = candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, None);
    let pool = pool.as_slice();
    let unbound = || SingleMiss::unnamed(Unnamed::Unbound);
    let refused = || SingleMiss::unnamed(Unnamed::Refused);
    let shed = SingleMiss::Shed("a-filter");
    let saturated = SingleMiss::of(&Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "controller",
        retry_after_secs: 1,
        side: None,
    });
    for miss in [
        SingleMiss::UNSAID,
        unbound(),
        refused(),
        shed.clone(),
        saturated.clone(),
    ] {
        let verdict = miss_failure(miss.clone(), &[], None, MODEL, true);
        assert!(matches!(verdict, NoCandidates), "{miss:?}: {verdict:?}");
    }
    for (status, flagged, shedding, classic_sheds, policy_sheds) in [
        (WorkerStatus::Ready, false, true, false, true),
        (WorkerStatus::Ready, true, true, true, true),
        (WorkerStatus::Ready, true, false, false, true),
        (WorkerStatus::Ready, false, false, false, true),
        (WorkerStatus::NotReady, false, true, false, false),
        (WorkerStatus::NotReady, true, true, false, false),
    ] {
        let worker = &pool[0];
        worker.set_status(status);
        registry.set_worker_overloaded(worker, flagged);
        let judge = |miss| miss_failure(miss, pool, None, MODEL, shedding);
        let refusal = match judge(unbound()) {
            NoPlanBound(refusal) => refusal,
            other => panic!("{other:?}"),
        };
        assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
        assert!(matches!(judge(refused()), DecisionFailed(_)));
        assert_eq!(
            refusal_reason(&refusal),
            Some("the policy spec in force binds no single-request plan for model 'm'")
        );
        assert!(matches!(judge(shed.clone()), ShedUnder("a-filter")));
        for (miss, expected) in [
            (SingleMiss::UNSAID, classic_sheds),
            (saturated.clone(), policy_sheds),
        ] {
            let verdict = judge(miss.clone());
            assert_eq!(
                matches!(verdict, AllOverloaded(_)),
                expected,
                "{miss:?} on {status:?}, flagged={flagged}, shedding={shedding}: {verdict:?}"
            );
            match (miss, verdict) {
                (_, AllOverloaded(response)) => {
                    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                    assert_eq!(
                        error::extract_error_code_from_response(&response),
                        overload::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE
                    );
                    assert!(response.headers().contains_key(RETRY_AFTER));
                    assert!(!is_retryable_response(&response));
                }
                (SingleMiss::Unnamed(None), Unavailable)
                | (SingleMiss::Shed(_), ShedUnder("not-overloaded")) => {}
                other => panic!("{other:?}"),
            }
        }
    }
    assert_eq!(
        shed_under("a-filter", None),
        "Grand Central shed the request under a-filter"
    );
    assert_eq!(
        shed_under("a-filter", Some("prefill")),
        "Grand Central shed the pair under a-filter, answered for its prefill side"
    );
}

#[tokio::test]
async fn a_refused_decisions_answer_says_whose_fault_it_is() {
    let body = json_of(decision_failed("m")).await;
    assert_eq!(
        body["error"]["message"],
        "Grand Central made no decision for model 'm'. The fault is the gateway's own."
    );
}

#[test]
fn a_single_request_the_spec_binds_no_plan_for_is_refused_as_that_on_an_open_pool() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let policies = engine_registry();
    Refusing::Unbound.single_on(&policies);
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    );
    let miss = placed.expect_err("no single-request plan binds the model");
    assert_eq!(miss, SingleMiss::unnamed(Unnamed::Unbound));
    let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
    let refusal = match failure {
        PlacementFailure::NoPlanBound(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        error::extract_error_code_from_response(&refusal),
        NO_PLAN_BOUND_CODE
    );
    assert!(refusal.headers().get(RETRY_AFTER).is_none());
    let nobody = select_single(
        &registry,
        &policies,
        "a-model-nobody-serves",
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    );
    let miss = nobody.expect_err("nobody serves the model");
    let pool = RoutingPool::HttpRegular;
    let failure = single_failure(&registry, "a-model-nobody-serves", pool, None, miss);
    assert!(
        matches!(failure, PlacementFailure::NoCandidates),
        "{failure:?}"
    );
}

#[test]
fn a_stage_that_keeps_nobody_is_named_on_a_single_routes_verdict() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let policies = engine_registry();
    Refusing::Nobody.single_on(&policies);
    let placed = select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    );
    let miss = placed.expect_err("no worker passes the filter");
    assert_eq!(miss, SingleMiss::Shed("nobody"));
    let failure = single_failure(&registry, MODEL, RoutingPool::HttpRegular, None, miss);
    assert!(
        matches!(failure, PlacementFailure::ShedUnder("nobody")),
        "{failure:?}"
    );
}

#[test]
fn the_engines_routing_value_counts_the_request_on_its_worker() {
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let policies = engine_registry();
    let mut document = PolicySpec::preset("consistent_hashing").expect("a stock preset");
    let mut source = KeySourceSpec::default();
    source.rid = true;
    document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
    let spec = AppliedSpec::validate(&document);
    engine_on(&policies, spec.expect("a valid document"));
    let keyed = PlacementInputs {
        rid: Some("conversation-1"),
        ..Default::default()
    };
    let placed = answered(&registry, &policies, keyed);
    let guard = placed.guard(Some("the route's own key"));
    let under = |key: &str| placed.routing_key_inflight(key);
    assert_eq!(placed.load(), 1);
    assert_eq!(
        (under("conversation-1"), under("the route's own key")),
        (1, 0)
    );
    for _ in 0..4 {
        assert_eq!(pick(&registry, &policies, keyed).url(), placed.url());
    }
    drop(guard);
    assert_eq!((placed.load(), placed.routing_key_load()), (0, 0));
}

#[test]
fn classic_an_answer_counts_under_its_routes_key() {
    let registry = http_registry(&["http://h:1"]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let placed = answered(&registry, &policies, PlacementInputs::default());
    let guard = placed.guard(Some("the route's own key"));
    assert_eq!((placed.load(), placed.routing_key_load()), (1, 1));
    let worker = Arc::clone(placed.worker());
    drop(guard);
    let moved = placed.into_guard(None);
    assert_eq!((worker.load(), worker.routing_key_load()), (1, 0));
    drop(moved);
    assert_eq!(worker.load(), 0);
}

#[test]
fn the_engine_places_a_retrys_wire_over_the_pools_own_list() {
    let registry = registry_with(&[
        ("http://s:1", ConnectionMode::Http, RuntimeType::Sglang),
        ("http://v:1", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://v:2", ConnectionMode::Http, RuntimeType::Vllm),
    ]);
    let policies = engine_registry();
    preset_on(&policies, "round_robin");
    let pool = RoutingPool::HttpRegular;

    let pinned = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Http,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let mut on_wire = BTreeMap::new();
    let inputs = PlacementInputs::default();
    for _ in 0..16 {
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            Some(pinned),
            inputs,
            Stated::nothing,
        );
        let placed = placed.expect("a ready worker on the wire");
        *on_wire.entry(placed.url().to_owned()).or_insert(0) += 1;
    }
    let on_wire: Vec<String> = on_wire.into_keys().collect();
    assert_eq!(on_wire, ["http://v:1", "http://v:2"]);

    let refuses_one = |worker: &dyn Worker| worker.url() != "http://v:2";
    let ruled = PlacementInputs {
        candidate_filter: Some(&refuses_one),
        ..Default::default()
    };
    for _ in 0..8 {
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            Some(pinned),
            ruled,
            Stated::nothing,
        );
        let placed = placed.expect("the wire's other worker");
        assert_eq!(placed.url(), "http://v:1");
    }

    let snapshot = registry.get_routing_snapshot(MODEL);
    let mut turns = BTreeMap::new();
    for _ in 0..9 {
        let placed = OwnPlacer(policies.engine()).select_single_of(
            &registry,
            &policies,
            MODEL,
            &snapshot,
            pool,
            None,
            inputs,
            Stated::nothing,
            None,
        );
        let placed = placed.expect("a ready candidate");
        *turns.entry(placed.url().to_owned()).or_insert(0) += 1;
    }
    assert_eq!(turns.into_values().collect::<Vec<_>>(), [3, 3, 3]);

    for worker in &registry.get_all() {
        worker.set_status(WorkerStatus::NotReady);
    }
    assert!(select_single(
        &registry,
        &policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing
    )
    .is_err());
}

fn pinned_to(runtime: RuntimeType, connection: ConnectionMode) -> WireConstraint {
    WireConstraint {
        runtime,
        connection,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    }
}

#[test]
fn the_engine_decides_a_pinned_request_once_among_the_workers_on_its_wire() {
    // Fifteen ahead of the wire's worker put it past one decision's `MAX_TARGETS` picks.
    let others: Vec<String> = (1..=15).map(|at| format!("http://s:{at}")).collect();
    let mut workers: Vec<_> = others
        .iter()
        .map(|url| (url.as_str(), ConnectionMode::Http, RuntimeType::Sglang))
        .collect();
    workers.push(("http://v:1", ConnectionMode::Http, RuntimeType::Vllm));
    let registry = registry_with(&workers);
    let policies = engine_registry();
    let heard = hearing_engine_on(&policies);
    let pool = RoutingPool::HttpRegular;
    let wire = Some(pinned_to(RuntimeType::Vllm, ConnectionMode::Http));
    let tried = ["http://v:1".to_owned()];
    let retry = PlacementInputs {
        tried: &tried,
        ..Default::default()
    };
    for inputs in [PlacementInputs::default(), retry].repeat(8) {
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            wire,
            inputs,
            Stated::nothing,
        );
        assert_eq!(placed.expect("the wire's worker").url(), "http://v:1");
    }
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "released Abandoned"].repeat(16),
        "one decision a request, and none given up"
    );
}

fn three_on_one_wire() -> (WorkerRegistry, Option<WireConstraint>) {
    let sglang = RuntimeType::Sglang;
    let registry = registry_with(&[
        ("grpc://g:1", ConnectionMode::Grpc, sglang),
        ("grpc://g:2", ConnectionMode::Grpc, sglang),
        ("grpc://g:3", ConnectionMode::Grpc, sglang),
    ]);
    (registry, Some(pinned_to(sglang, ConnectionMode::Grpc)))
}

fn first_attempt(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    wire: Option<WireConstraint>,
) -> String {
    let placed = select_single(
        registry,
        policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        wire,
        PlacementInputs::default(),
        Stated::nothing,
    );
    placed.expect("a ready worker").url().to_owned()
}

fn a_pinned_first_attempt_rotates(policies: &PolicyRegistry) {
    let (registry, wire) = three_on_one_wire();
    for wire in [None, wire] {
        let mut turns = BTreeMap::new();
        for _ in 0..9 {
            *turns
                .entry(first_attempt(&registry, policies, wire))
                .or_insert(0) += 1;
        }
        assert_eq!(turns.into_values().collect::<Vec<_>>(), [3, 3, 3]);
    }
}

#[test]
fn a_pinned_first_attempt_over_its_own_wire_is_answered_as_a_plain_one() {
    a_pinned_first_attempt_rotates(&placing("round_robin"));
}

#[test]
fn plain_and_pinned_first_attempts_share_one_rotation() {
    let policies = placing("round_robin");
    let (registry, wire) = three_on_one_wire();
    let seen: Vec<String> = (0..12)
        .map(|at| first_attempt(&registry, &policies, wire.filter(|_| at % 2 != 0)))
        .collect();
    for at in 3..seen.len() {
        assert_eq!(seen[at], seen[at - 3], "the turns go round: {seen:?}");
    }
    assert_ne!(seen[0], seen[1], "{seen:?}");
    assert_ne!(seen[1], seen[2], "{seen:?}");
}

#[test]
fn classic_a_pinned_first_attempt_over_its_own_wire_is_answered_as_a_plain_one() {
    a_pinned_first_attempt_rotates(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

fn a_pinned_retry_stays_on_its_wire(policies: &PolicyRegistry) {
    let registry = registry_with(&[
        ("grpc://g:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://g:2", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("zmq://z:1", ConnectionMode::Zmq, RuntimeType::Vllm),
    ]);
    let pool = RoutingPool::GrpcPipelineRegular;
    let placed_on = |wire: WireConstraint| {
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..6 {
            let inputs = PlacementInputs::default();
            let wire = Some(wire);
            let placed = select_single(
                &registry,
                policies,
                MODEL,
                pool,
                wire,
                inputs,
                Stated::nothing,
            );
            seen.insert(placed.ok().map(|placed| placed.url().to_owned()));
        }
        seen.into_iter().collect::<Vec<_>>()
    };
    let only = |url: &str| [Some(url.to_owned())];
    let (grpc, zmq) = (ConnectionMode::Grpc, ConnectionMode::Zmq);
    assert_eq!(
        placed_on(pinned_to(RuntimeType::Vllm, grpc)),
        only("grpc://g:2")
    );
    assert_eq!(
        placed_on(pinned_to(RuntimeType::Sglang, grpc)),
        only("grpc://g:1")
    );
    assert_eq!(placed_on(pinned_to(RuntimeType::Sglang, zmq)), [None]);
    assert_eq!(placed_on(pinned_to(RuntimeType::Trtllm, grpc)), [None]);
}

#[test]
fn the_engine_keeps_a_pinned_retry_on_its_runtime_and_transport() {
    a_pinned_retry_stays_on_its_wire(&placing("round_robin"));
}

#[test]
fn classic_keeps_a_pinned_retry_on_its_runtime_and_transport() {
    a_pinned_retry_stays_on_its_wire(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

fn numbers_on_a_wire(policies: &PolicyRegistry) -> Vec<Option<String>> {
    let registry = registry_with(&[
        ("grpc://v:1", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://v:2", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://s:2", ConnectionMode::Grpc, RuntimeType::Sglang),
    ]);
    let pool = RoutingPool::GrpcPipelineRegular;
    let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
    let named = |number: usize| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.to_string().parse().unwrap());
        let inputs = PlacementInputs {
            headers: Some(&headers),
            ..Default::default()
        };
        let placed = select_single(
            &registry,
            policies,
            MODEL,
            pool,
            wire,
            inputs,
            Stated::nothing,
        );
        placed.ok().map(|placed| placed.url().to_owned())
    };
    let named: Vec<_> = (0..3).map(named).collect();
    let mut on_wire = named[..2].to_vec();
    on_wire.sort();
    let sglang = ["grpc://s:1", "grpc://s:2"].map(|url| Some(url.to_owned()));
    assert_eq!(on_wire, sglang, "the wire's two workers, each by a number");
    assert_eq!(named[2], None, "the wire has two workers");
    named
}

#[test]
fn a_pinned_request_that_names_its_worker_counts_the_workers_on_its_wire() {
    numbers_on_a_wire(&placing("consistent_hashing"));
}

#[test]
fn classic_a_pinned_request_that_names_its_worker_counts_the_workers_on_its_wire() {
    let policies = PolicyRegistry::new(PolicyConfig::ConsistentHashing);
    let by_classic = numbers_on_a_wire(&policies);
    let by_engine = numbers_on_a_wire(&placing("consistent_hashing"));
    assert_eq!(by_engine, by_classic, "the engine counts as classic does");
}

#[test]
fn only_the_consistent_hashing_model_takes_its_worker_from_the_target_header() {
    use smg_worker::test_support::ready_worker;

    const RING_MODEL: &str = "ring-model";
    const TARGET: &str = "x-smg-target-worker";
    let settings = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        ..Default::default()
    };
    let labels = BTreeMap::from([(RING_MODEL.to_owned(), "consistent_hashing".to_owned())]);
    let document = settings
        .policy_document_with_labels(&labels)
        .expect("the settings' document");
    let written = serde_json::to_value(&document).expect("the written document");
    assert_eq!(
        written["view"]["routing_key"]["sources"],
        serde_json::json!([
            { "header": "x-smg-routing-key" },
            { "header": "x-forwarded-for", "client": true },
            { "header": "cookie", "client": true },
            { "header": TARGET, "target": true }
        ])
    );
    let bindings = written["bindings"].as_array().expect("the bindings");
    assert_eq!(
        bindings.len(),
        2,
        "the label's binding and the main policy's"
    );

    let policies = PolicyRegistry::for_engine(settings.policy, settings.routing_key_override);
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&policies, spec);
    let (registry, workers) = fleet(3);
    for port in 1..=2 {
        let worker = ready_worker(&format!("http://[::1]:{port}"), RING_MODEL);
        registry.register(worker).expect("worker registers");
    }
    let pool = RoutingPool::HttpRegular;
    let ring_workers = registry.get_routing_pool(RING_MODEL, pool);
    let mut headers = keyed_headers();
    for at in [1, 1, 0] {
        headers.insert(TARGET, at.to_string().parse().unwrap());
        let worker = select_single(
            &registry,
            &policies,
            RING_MODEL,
            pool,
            None,
            with_headers(&headers),
            Stated::nothing,
        )
        .expect("the number names a worker");
        assert_eq!(worker.url(), ring_workers[at].url(), "target {at}");
    }

    let mut named = HeaderMap::new();
    named.insert(TARGET, HeaderValue::from_static("1"));
    let mut past = HeaderMap::new();
    past.insert(TARGET, workers.len().to_string().parse().unwrap());
    let plain = PlacementInputs::default();
    let first = placed(&registry, &policies, &workers, plain).expect("a first turn");
    for inputs in [with_headers(&named), plain, with_headers(&past)] {
        for step in 1..=workers.len() {
            assert_eq!(
                placed(&registry, &policies, &workers, inputs),
                Some((first + step) % workers.len()),
                "turn {step} with {:?}",
                inputs.headers
            );
        }
    }
}

fn a_rule_off_the_wire_leaves_no_worker(policies: &PolicyRegistry) {
    let registry = registry_with(&[
        ("grpc://v:1", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://s:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://s:2", ConnectionMode::Grpc, RuntimeType::Sglang),
    ]);
    let pool = RoutingPool::GrpcPipelineRegular;
    let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
    let off_wire = |worker: &dyn Worker| worker.url() == "grpc://v:1";
    let placed = |wire: Option<WireConstraint>, ruled: bool| {
        let inputs = PlacementInputs {
            candidate_filter: ruled.then_some(&off_wire as CandidateFilter<'_>),
            ..Default::default()
        };
        let placed = select_single(
            &registry,
            policies,
            MODEL,
            pool,
            wire,
            inputs,
            Stated::nothing,
        );
        placed.ok().map(|placed| placed.url().to_owned())
    };
    for _ in 0..4 {
        assert_eq!(
            placed(wire, true),
            None,
            "the rule's worker is off the wire"
        );
    }
    assert_eq!(placed(None, true).as_deref(), Some("grpc://v:1"));
    let on_wire = placed(wire, false).expect("a worker of the wire");
    assert!(on_wire.starts_with("grpc://s:"), "{on_wire}");
}

#[test]
fn a_pinned_request_whose_rule_takes_only_workers_off_its_wire_has_no_worker() {
    a_rule_off_the_wire_leaves_no_worker(&placing("round_robin"));
}

#[test]
fn classic_a_pinned_request_whose_rule_takes_only_workers_off_its_wire_has_no_worker() {
    a_rule_off_the_wire_leaves_no_worker(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

fn a_pair_with_nobody_on_its_wire(policies: &PolicyRegistry, name: Option<&str>) {
    let registry = registry_of(&[
        (
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "zmq://d:1",
            WorkerType::Decode,
            ConnectionMode::Zmq,
            RuntimeType::Sglang,
        ),
    ]);
    let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
        registry
            .get_all()
            .into_iter()
            .filter(|w| *w.worker_type() == worker_type)
            .collect()
    };
    let word_of = |failure: &PairFailure| match failure.verdict {
        PlacementFailure::Unavailable => None,
        PlacementFailure::ShedUnder(name) => Some(name),
        ref other => panic!("{other:?}"),
    };
    let pairs = PdPairIndex::build(
        by_type(WorkerType::Prefill).into(),
        by_type(WorkerType::Decode).into(),
        PdWire::Http,
        policies.pd_pairing_mode(),
    );
    let place = |wire: Option<WireConstraint>| {
        let inputs = PlacementInputs::default();
        select_pair(
            &registry,
            policies,
            MODEL,
            &pairs,
            wire,
            None,
            inputs,
            Stated::nothing,
            None,
        )
    };
    assert!(place(None).is_ok(), "unpinned, the pair stands");
    let failure = place(Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc)))
        .err()
        .expect("the retained transport has no decode worker");
    assert_eq!(failure.role, WorkerRole::Decode);
    assert_eq!(word_of(&failure), name);

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&p1, true);
    registry.set_overload_shed(true);
    let only_p1 = |w: &dyn Worker| w.url() == "grpc://p:1";
    let failure = select_pair(
        &registry,
        policies,
        MODEL,
        &pairs_of(&registry, policies),
        Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc)),
        None,
        PlacementInputs {
            candidate_filter: Some(&only_p1),
            ..Default::default()
        },
        Stated::nothing,
        None,
    )
    .err()
    .expect("no worker on the wire: the pair fails");
    assert_eq!(failure.role, WorkerRole::Prefill);
    assert_eq!(word_of(&failure), name);
}

#[test]
fn a_pair_with_nobody_on_its_wire_names_the_wires() {
    a_pair_with_nobody_on_its_wire(&placing("round_robin"), Some("wires"));
}

#[test]
fn classic_a_pair_with_nobody_on_its_wire_names_no_stage() {
    a_pair_with_nobody_on_its_wire(&PolicyRegistry::new(PolicyConfig::RoundRobin), None);
}

#[test]
fn a_pair_the_spec_binds_no_plan_for_is_refused_as_that_on_an_open_fleet() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = engine_registry();
    preset_on(&policies, "round_robin");
    let failure = pair_from(&registry, &policies)
        .err()
        .expect("no pair plan binds the model");
    assert_eq!(failure.role, WorkerRole::Single);
    let refusal = match failure.verdict {
        PlacementFailure::NoPlanBound(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        error::extract_error_code_from_response(&refusal),
        "no_policy_plan_for_model"
    );
    assert!(refusal.headers().get(RETRY_AFTER).is_none());
    assert!(!is_retryable_response(&refusal));
    assert_eq!(
        refusal_reason(&refusal),
        Some("the policy spec in force binds no pair plan for model 'm'. Where a pair's binding of the model stands behind a single binding that matches it, write the pair's binding first")
    );
}

type Declined = (WorkerRole, Option<&'static str>, Option<&'static str>);

fn a_named_worker_is_nowhere(policies: &PolicyRegistry) -> [Declined; 3] {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, None),
        ("grpc://p:2", WorkerType::Prefill, None),
        ("grpc://d:1", WorkerType::Decode, None),
    ]);
    let named = |number: usize| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.to_string().parse().unwrap());
        let failure = select_pair(
            &registry,
            policies,
            MODEL,
            &pairs_of(&registry, policies),
            None,
            None,
            PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            },
            Stated::nothing,
            None,
        )
        .err()
        .expect("the number reaches nobody on a side");
        let (declined, word) = match failure.verdict {
            PlacementFailure::PolicyDeclined(name) => (Some(name), None),
            PlacementFailure::Unavailable => (None, None),
            PlacementFailure::ShedUnder(name) => (None, Some(name)),
            other => panic!("{other:?}"),
        };
        (failure.role, declined, word)
    };
    let (decodes, prefills) = (named(1), named(2));
    for worker in registry.get_all() {
        if *worker.worker_type() == WorkerType::Prefill {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    [decodes, prefills, named(0)]
}

#[test]
fn a_pair_whose_named_worker_is_nowhere_is_declined_for_the_side_it_missed_on() {
    let declined = Some("target-worker");
    assert_eq!(
        a_named_worker_is_nowhere(&placing("consistent_hashing")),
        [
            (WorkerRole::Decode, declined, None),
            (WorkerRole::Prefill, declined, None),
            (WorkerRole::Prefill, None, Some("healthy")),
        ]
    );
}

#[test]
fn classic_a_pair_whose_named_worker_is_nowhere_is_declined_for_the_side_it_missed_on() {
    let declined = Some("consistent_hashing");
    assert_eq!(
        a_named_worker_is_nowhere(&PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
        [
            (WorkerRole::Decode, declined, None),
            (WorkerRole::Prefill, declined, None),
            (WorkerRole::Prefill, None, None),
        ]
    );
}

#[test]
fn a_side_its_stages_empty_is_the_role_answered_though_its_pool_stands_open() {
    let policies = engine_registry();
    Refusing::Nobody.pair_on(&policies);
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let failure = pair_from(&registry, &policies)
        .err()
        .expect("no prefill passes its filter");
    assert_eq!(failure.role, WorkerRole::Prefill);
    assert!(
        matches!(failure.verdict, PlacementFailure::ShedUnder("nobody")),
        "{:?}",
        failure.verdict
    );
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    decode.set_status(WorkerStatus::NotReady);
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let read = refused(&registry, &policies, &pairs, None, inputs);
    assert_eq!(read, (WorkerRole::Decode, "unavailable"));
}

fn refused(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: &PdPairIndex,
    wire: Option<WireConstraint>,
    inputs: PlacementInputs<'_>,
) -> (WorkerRole, &'static str) {
    let stated = Stated::nothing;
    let placed = select_pair(
        registry, policies, MODEL, pairs, wire, None, inputs, stated, None,
    );
    let failure = placed.err().expect("the fleet takes no pair");
    let kind = match failure.verdict {
        PlacementFailure::NoCandidates => "no candidates",
        PlacementFailure::AllOverloaded(_) => "all overloaded",
        PlacementFailure::Unavailable | PlacementFailure::ShedUnder(_) => "unavailable",
        PlacementFailure::PolicyDeclined(_) => "declined",
        other => panic!("{other:?}"),
    };
    (failure.role, kind)
}

fn shedding_pair_engine_on(policies: &PolicyRegistry) {
    let mut sheds = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut overload = OverloadSpec::default();
    overload.shed_when_all_vetoed = true;
    sheds.bindings[0].overload = Some(overload);
    engine_on(
        policies,
        AppliedSpec::validate(&sheds).expect("a valid document"),
    );
}

fn a_prefill_pool_over_beside_a_decode_pool_down(
    policies_over: impl Fn(&WorkerRegistry, PolicyConfig, PolicyConfig) -> PolicyRegistry,
) {
    let prefill = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    let fewest = r#"{"type":"power_of_two","load_metric":"least_requests"}"#;
    let decode: PolicyConfig = serde_json::from_str(fewest).expect("the row's decode policy");
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
        ("grpc://d:3", WorkerType::Decode, None),
    ]);
    for (url, in_flight) in [("grpc://p:1", 4), ("grpc://p:2", 2)] {
        let worker = registry.get_by_url(url).expect("registered");
        for _ in 0..in_flight {
            worker.increment_load();
        }
        registry.set_worker_overloaded(&worker, true);
    }
    for worker in registry.get_all() {
        if *worker.worker_type() == WorkerType::Decode {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let policies = policies_over(&registry, prefill, decode);
    let pairs = pairs_of(&registry, &policies);
    let read = refused(
        &registry,
        &policies,
        &pairs,
        None,
        PlacementInputs::default(),
    );
    assert_eq!(read, (WorkerRole::Prefill, "unavailable"));
}

#[test]
fn every_prefill_over_and_every_decode_down_is_the_prefills_role() {
    a_prefill_pool_over_beside_a_decode_pool_down(|registry, prefill, decode| {
        settled(&sided(prefill, decode), registry)
    });
}

#[test]
fn classic_every_prefill_over_and_every_decode_down_is_the_prefills_role() {
    use crate::policies::PolicyFactory;

    a_prefill_pool_over_beside_a_decode_pool_down(|_, prefill, decode| {
        let policies = PolicyRegistry::new(prefill.clone());
        policies.set_prefill_policy(PolicyFactory::create_from_config(&prefill));
        policies.set_decode_policy(PolicyFactory::create_from_config(&decode));
        policies
    });
}

fn sheds_a_prefill_with_no_decode_on_its_wire(policies: &PolicyRegistry) {
    let registry = registry_of(&[
        (
            "grpc://p:1",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
            RuntimeType::Sglang,
        ),
        (
            "zmq://d:1",
            WorkerType::Decode,
            ConnectionMode::Zmq,
            RuntimeType::Sglang,
        ),
    ]);
    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&p1, true);
    registry.set_overload_shed(true);
    let by_type = |worker_type: WorkerType| -> Vec<Arc<dyn Worker>> {
        registry
            .get_all()
            .into_iter()
            .filter(|w| *w.worker_type() == worker_type)
            .collect()
    };
    let wire = Some(pinned_to(RuntimeType::Sglang, ConnectionMode::Grpc));
    let pairs = PdPairIndex::build(
        by_type(WorkerType::Prefill).into(),
        by_type(WorkerType::Decode).into(),
        PdWire::Http,
        policies.pd_pairing_mode(),
    );
    let read = refused(
        &registry,
        policies,
        &pairs,
        wire,
        PlacementInputs::default(),
    );
    assert_eq!(read, (WorkerRole::Prefill, "all overloaded"));
}

#[test]
fn an_overloaded_prefill_on_a_wire_with_no_decode_is_shed() {
    let policies = engine_registry();
    shedding_pair_engine_on(&policies);
    sheds_a_prefill_with_no_decode_on_its_wire(&policies);
}

#[test]
fn classic_an_overloaded_prefill_on_a_wire_with_no_decode_is_shed() {
    sheds_a_prefill_with_no_decode_on_its_wire(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

fn sheds_a_prefill_beside_an_unpaired_one(policies: &PolicyRegistry) {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("MooncakeConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    registry.set_worker_overloaded(&p1, true);
    registry.set_overload_shed(true);
    let pairs = pairs_of(&registry, policies);
    let read = refused(
        &registry,
        policies,
        &pairs,
        None,
        PlacementInputs::default(),
    );
    assert_eq!(read, (WorkerRole::Prefill, "all overloaded"));
}

#[test]
fn an_overloaded_prefill_beside_an_unpaired_one_is_shed() {
    let policies = engine_registry();
    shedding_pair_engine_on(&policies);
    sheds_a_prefill_beside_an_unpaired_one(&policies);
}

#[test]
fn classic_an_overloaded_prefill_beside_an_unpaired_one_is_shed() {
    sheds_a_prefill_beside_an_unpaired_one(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

fn a_rule_names_the_prefill_beside_a_down_decode(policies: &PolicyRegistry) {
    let registry = one_pair();
    let decode = registry.get_by_url("grpc://d:1").expect("registered");
    decode.set_status(WorkerStatus::NotReady);
    let not_the_prefill = |worker: &dyn Worker| worker.url() != "grpc://p:1";
    let pairs = pairs_of(&registry, policies);
    let inputs = PlacementInputs {
        candidate_filter: Some(&not_the_prefill),
        ..Default::default()
    };
    let read = refused(&registry, policies, &pairs, None, inputs);
    assert_eq!(read, (WorkerRole::Prefill, "unavailable"));
}

#[test]
fn a_prefill_its_rule_turns_away_beside_a_down_decode_is_the_prefills_role() {
    a_rule_names_the_prefill_beside_a_down_decode(&placing("round_robin"));
}

#[test]
fn classic_a_prefill_its_rule_turns_away_beside_a_down_decode_is_the_prefills_role() {
    a_rule_names_the_prefill_beside_a_down_decode(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

#[test]
fn a_decline_by_name_takes_the_engines_side_and_the_pairs_whole_where_it_names_none() {
    let registry = one_pair();
    let policies = engine_registry();
    let pairs = pairs_of(&registry, &policies);
    let answered = |side: Option<PairSide>| {
        let refusal = Unplaced::Shed {
            reason: ShedReason::PolicyDeclined,
            emptied_by: "a-picker",
            retry_after_secs: 1,
            side,
        };
        let inputs = PlacementInputs::default();
        let failure = pair_unplaced(
            &registry, &policies, MODEL, &pairs, None, &inputs, &refusal, None, None, None,
        );
        let by = matches!(
            failure.verdict,
            PlacementFailure::PolicyDeclined("a-picker")
        );
        (failure.role, by)
    };
    assert_eq!(answered(None), (WorkerRole::Single, true));
    let prefills = Some(PairSide::Prefill);
    assert_eq!(answered(prefills), (WorkerRole::Prefill, true));
    let decodes = Some(PairSide::Decode);
    assert_eq!(answered(decodes), (WorkerRole::Decode, true));
}

#[test]
fn the_engine_finds_the_one_worker_a_rule_admits_in_a_pool_of_sixteen() {
    let urls: Vec<String> = (1..=16).map(|at| format!("http://h:{at}")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = http_registry(&urls);
    let policies = engine_registry();
    preset_on(&policies, "round_robin");
    let pool = RoutingPool::HttpRegular;
    let admits_one = |worker: &dyn Worker| worker.url() == "http://h:11";
    for _ in 0..16 {
        let inputs = PlacementInputs {
            candidate_filter: Some(&admits_one),
            ..Default::default()
        };
        let placed = select_single(
            &registry,
            &policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing,
        );
        let placed = placed.expect("the rule's one worker");
        assert_eq!(placed.url(), "http://h:11");
    }
}

fn ring_keyed() -> Vec<HeaderMap> {
    (0..16)
        .flat_map(|at| {
            [
                ("x-smg-routing-key", format!("session-{at}")),
                ("x-forwarded-for", format!("10.0.0.{at}")),
                ("cookie", format!("sid={at}")),
            ]
        })
        .map(|(name, value)| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().expect("a header value"));
            headers
        })
        .collect()
}

fn ring_policies() -> (PolicyRegistry, PolicyRegistry) {
    let engine = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
    preset_on(&engine, "consistent_hashing");
    (PolicyRegistry::new(PolicyConfig::ConsistentHashing), engine)
}

#[test]
fn the_engine_places_a_keyed_request_where_the_classic_ring_does() {
    let urls: Vec<String> = (1..=7).map(|at| format!("http://h:{at}")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = http_registry(&urls);
    let (classic, engine) = ring_policies();

    let mut owners = BTreeMap::new();
    for headers in ring_keyed() {
        let inputs = with_headers(&headers);
        let owner = pick(&registry, &classic, inputs);
        let placed = pick(&registry, &engine, inputs);
        assert_eq!(placed.url(), owner.url(), "{headers:?}");
        *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

        let tried = vec![owner.base_url().to_string()];
        let retry = PlacementInputs {
            tried: &tried,
            ..inputs
        };
        let next = pick(&registry, &classic, retry);
        assert_ne!(next.url(), owner.url(), "{headers:?}");
        let placed = pick(&registry, &engine, retry);
        assert_eq!(placed.url(), next.url(), "{headers:?}, its retry");
    }
    assert!(owners.len() > 3, "the keys spread: {owners:?}");
    assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
    assert_eq!(engine.classic_made_or_asked(), 0);
}

#[test]
fn the_engine_walks_the_models_ring_over_a_part_of_a_pool() {
    let registry = registry_with(&[
        ("http://s:1", ConnectionMode::Http, RuntimeType::Sglang),
        ("http://v:1", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://s:2", ConnectionMode::Http, RuntimeType::Sglang),
        ("http://v:2", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://v:3", ConnectionMode::Http, RuntimeType::Vllm),
        ("http://s:3", ConnectionMode::Http, RuntimeType::Sglang),
    ]);
    let (classic, engine) = ring_policies();
    let admitted = ["http://v:3", "http://s:1", "http://v:1", "http://s:3"];
    let admits = |worker: &dyn Worker| admitted.contains(&worker.url());
    let pinned = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: ConnectionMode::Http,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };

    let (mut by_rule, mut on_wire) = (BTreeMap::new(), BTreeMap::new());
    for headers in ring_keyed() {
        let inputs = with_headers(&headers);
        let pool = RoutingPool::HttpRegular;
        let ruled = PlacementInputs {
            candidate_filter: Some(&admits),
            ..inputs
        };
        let of = |policies: &PolicyRegistry| {
            select_single(
                &registry,
                policies,
                MODEL,
                pool,
                None,
                ruled,
                Stated::nothing,
            )
            .expect("a ready candidate")
        };
        let owner = of(&classic);
        assert!(admitted.contains(&owner.url()), "{headers:?}, the rule");
        assert_eq!(of(&engine).url(), owner.url(), "{headers:?}, a rule");
        *by_rule.entry(owner.url().to_owned()).or_insert(0) += 1;

        let on = |policies: &PolicyRegistry| {
            select_single(
                &registry,
                policies,
                MODEL,
                pool,
                Some(pinned),
                inputs,
                Stated::nothing,
            )
            .expect("a ready worker on the wire")
        };
        let owner = on(&classic);
        assert_eq!(on(&engine).url(), owner.url(), "{headers:?}, a wire");
        *on_wire.entry(owner.url().to_owned()).or_insert(0) += 1;
    }
    assert!(by_rule.len() > 2, "the keys spread: {by_rule:?}");
    assert!(on_wire.len() > 2, "the keys spread: {on_wire:?}");
}

#[test]
fn the_engine_places_a_models_first_requests_as_with_no_ring() {
    let urls: Vec<String> = (1..=7).map(|at| format!("http://h:{at}")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = Arc::new(http_registry(&urls));
    let (classic, engine) = ring_policies();
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    classic.keep_rings_warm(&registry, runtime.handle());
    engine.keep_rings_warm(&registry, runtime.handle());

    let mut owners = BTreeMap::new();
    for headers in ring_keyed() {
        let inputs = with_headers(&headers);
        let owner = pick(&registry, &classic, inputs);
        let placed = pick(&registry, &engine, inputs);
        assert_eq!(placed.url(), owner.url(), "{headers:?}");
        *owners.entry(owner.url().to_owned()).or_insert(0) += 1;
    }
    assert!(owners.len() > 3, "the keys spread: {owners:?}");
    assert!(
        !registry.get_routing_snapshot(MODEL).hash_ring_is_filled(),
        "no request fills a ring while the task lives"
    );
}

fn prefix_policies(cache_boundaries: &[usize]) -> (PolicyRegistry, PolicyRegistry) {
    prefix_policies_of(256, cache_boundaries)
}

fn prefix_policies_of(
    prefix_token_count: usize,
    cache_boundaries: &[usize],
) -> (PolicyRegistry, PolicyRegistry) {
    let settings = RouterConfig {
        policy: PolicyConfig::PrefixHash {
            prefix_token_count,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: cache_boundaries.to_vec(),
        },
        ..Default::default()
    };
    hosted_ring_policies(&settings)
}

fn hosted_ring_policies(settings: &RouterConfig) -> (PolicyRegistry, PolicyRegistry) {
    let settings = &RouterConfig {
        worker_overload_protection: false,
        ..settings.clone()
    };
    let engine = PolicyRegistry::for_engine(
        settings.policy.clone(),
        settings.routing_key_override.clone(),
    );
    let document = settings.policy_document().expect("the settings' document");
    let stages = settings.stage_table(None);
    let spec = settings.hosted_policy(&document, &stages);
    engine_on(
        &engine,
        spec.expect("the gateway's check takes the document"),
    );
    (PolicyRegistry::new(settings.policy.clone()), engine)
}

type Prefixed = (String, Option<Vec<u32>>, Option<String>, HeaderMap);

fn prefix_placed() -> Vec<Prefixed> {
    let mut requests = Vec::new();
    for p in 0..32u32 {
        let len = 70 + (p * 37) % 331;
        let step = 1 + p % 3;
        let tokens: Vec<u32> = (0..len).map(|i| (p / 4) * 1_000 + i * step).collect();
        requests.push((
            format!("{len} tokens"),
            Some(tokens),
            None,
            HeaderMap::new(),
        ));
    }
    for len in [5u32, 40, 63, 64] {
        let tokens: Vec<u32> = (0..len).map(|i| 9_000 + i).collect();
        requests.push((
            format!("{len} tokens"),
            Some(tokens),
            None,
            HeaderMap::new(),
        ));
    }
    let lengths = [100usize, 255, 256, 300, 1_023, 1_024, 1_500];
    for (at, len) in lengths.into_iter().enumerate() {
        let letters = "abcdefghijklmnopqrstuvwxy\u{e9}".chars().cycle();
        let text: String = letters.skip(at).take(len).collect();
        requests.push((
            format!("a text of {len}"),
            None,
            Some(text),
            HeaderMap::new(),
        ));
    }
    for at in 0..6 {
        let mut headers = HeaderMap::new();
        let key = format!("session-{at}").parse().expect("a header value");
        headers.insert("x-smg-routing-key", key);
        let tokens: Vec<u32> = (0..300).collect();
        requests.push((format!("key {at}"), Some(tokens), None, headers));
    }
    requests
}

#[test]
fn the_engine_places_a_prompt_where_the_classic_prefix_ring_does() {
    let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let down = ["http://w03:8000", "http://w07:8000", "http://w11:8000"];
    for boundaries in [&[64usize, 256][..], &[][..]] {
        let registry = http_registry(&urls);
        let (classic, engine) = prefix_policies(boundaries);
        let compared = |round: &str| {
            let mut owners = BTreeMap::new();
            for (name, tokens, text, headers) in prefix_placed() {
                let inputs = PlacementInputs {
                    tokens: tokens.as_deref(),
                    text: text.as_deref(),
                    headers: Some(&headers),
                    ..Default::default()
                };
                let owner = pick(&registry, &classic, inputs);
                let placed = pick(&registry, &engine, inputs);
                assert_eq!(placed.url(), owner.url(), "{name}, {round}");
                *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

                let tried = vec![owner.base_url().to_string()];
                let retry = PlacementInputs {
                    tried: &tried,
                    ..inputs
                };
                let next = pick(&registry, &classic, retry);
                assert_ne!(next.url(), owner.url(), "{name}, {round}");
                let placed = pick(&registry, &engine, retry);
                assert_eq!(placed.url(), next.url(), "{name}, {round}, its retry");
            }
            owners
        };
        let owners = compared("every worker ready");
        assert!(owners.len() > 8, "the requests spread: {owners:?}");
        for url in down {
            let worker = registry.get_by_url(url).expect("registered");
            worker.set_status(WorkerStatus::NotReady);
        }
        let owners = compared("three workers not ready");
        assert!(owners.len() > 8, "the requests spread: {owners:?}");
        assert!(down.iter().all(|url| !owners.contains_key(*url)));
        assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
        assert_eq!(engine.classic_made_or_asked(), 0);
    }
}

#[test]
fn the_engine_places_a_prompt_by_a_ring_under_one_block_as_the_classic_ring_does() {
    let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    for depth in [8, 12, 4] {
        let registry = http_registry(&urls);
        let (classic, engine) = prefix_policies_of(depth, &[]);
        let mut owners = BTreeMap::new();
        for (name, tokens, text, headers) in prefix_placed() {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(&headers),
                ..Default::default()
            };
            let owner = pick(&registry, &classic, inputs);
            let placed = pick(&registry, &engine, inputs);
            assert_eq!(placed.url(), owner.url(), "{name}, a depth of {depth}");
            *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

            let tried = vec![owner.base_url().to_string()];
            let retry = PlacementInputs {
                tried: &tried,
                ..inputs
            };
            let next = pick(&registry, &classic, retry);
            let placed = pick(&registry, &engine, retry);
            assert_eq!(
                placed.url(),
                next.url(),
                "{name}, a depth of {depth}, its retry"
            );
        }
        assert!(owners.len() > 3, "the requests spread: {owners:?}");
    }
}

fn deep_prompts() -> Vec<Prefixed> {
    let mut requests = Vec::new();
    for (len, p) in [65_552u32, 66_000, 131_071, 131_072, 132_000]
        .into_iter()
        .zip(0u32..)
    {
        let tokens: Vec<u32> = (0..len).map(|i| p * 200_000 + i).collect();
        let mut twin = tokens.clone();
        for id in twin.iter_mut().skip(65_544) {
            *id += 1;
        }
        let plain = HeaderMap::new;
        requests.push((format!("{len} tokens"), Some(tokens), None, plain()));
        requests.push((format!("a twin of {len} tokens"), Some(twin), None, plain()));
    }
    requests
}

#[test]
fn the_engine_places_by_a_ring_of_any_depth_as_the_classic_ring_does() {
    let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let ring = |prefix_token_count: usize, cache_boundaries: &[usize]| PolicyConfig::PrefixHash {
        prefix_token_count,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: cache_boundaries.to_vec(),
    };
    let alone = |policy: PolicyConfig| RouterConfig {
        policy,
        ..Default::default()
    };
    let beside = |depth: usize, blocks: usize| {
        let mut sides = cache_aware_policy();
        if let PolicyConfig::CacheAware { block_size, .. } = &mut sides {
            *block_size = blocks;
        }
        RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: Some(sides.clone()),
                decode_policy: Some(sides),
            },
            ..alone(ring(depth, &[]))
        }
    };
    let rows = [
        ("a ring of 65,552 tokens", alone(ring(65_552, &[])), true),
        ("a boundary of 8 tokens", alone(ring(256, &[8])), true),
        (
            "a boundary of 131,072 tokens",
            alone(ring(256, &[131_072])),
            true,
        ),
        ("256 tokens beside blocks of 512", beside(256, 512), true),
        ("256 tokens beside blocks of 100", beside(256, 100), false),
        ("8 tokens beside blocks of 16", beside(8, 16), true),
    ];
    for (row, settings, stock_refuses) in rows {
        let document = settings.policy_document().expect("the settings' document");
        let stock = AppliedSpec::validate(&document);
        assert_eq!(stock.is_err(), stock_refuses, "{row}: the stock check");
        let registry = http_registry(&urls);
        let (classic, engine) = hosted_ring_policies(&settings);
        let mut owners = BTreeMap::new();
        for (name, tokens, text, headers) in prefix_placed().into_iter().chain(deep_prompts()) {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(&headers),
                ..Default::default()
            };
            let owner = pick(&registry, &classic, inputs);
            let placed = pick(&registry, &engine, inputs);
            assert_eq!(placed.url(), owner.url(), "{row}: {name}");
            *owners.entry(owner.url().to_owned()).or_insert(0) += 1;

            let tried = vec![owner.base_url().to_string()];
            let retry = PlacementInputs {
                tried: &tried,
                ..inputs
            };
            let next = pick(&registry, &classic, retry);
            let placed = pick(&registry, &engine, retry);
            assert_eq!(placed.url(), next.url(), "{row}: {name}, its retry");
        }
        assert!(owners.len() > 3, "{row}: the requests spread: {owners:?}");
        assert_eq!(engine.classic_made_or_asked(), 0, "{row}");
    }
}

#[test]
fn the_engine_follows_the_classic_prefix_ring_through_a_membership_change() {
    let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = http_registry(&urls);
    let (classic, engine) = prefix_policies(&[64, 256]);
    let register = |url: &str| {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry
            .register(Arc::new(worker))
            .expect("worker registers");
    };
    let placed = |round: &str| -> Vec<Arc<dyn Worker>> {
        let place = |(name, tokens, text, headers): Prefixed| {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(&headers),
                ..Default::default()
            };
            let owner = pick(&registry, &classic, inputs);
            let by_engine = pick(&registry, &engine, inputs);
            assert_eq!(by_engine.url(), owner.url(), "{name}, {round}");
            assert!(Arc::ptr_eq(&by_engine, &owner), "{name}, {round}");
            by_engine
        };
        prefix_placed().into_iter().map(place).collect()
    };
    let first = placed("sixteen workers");

    let left = first[0].url().to_owned();
    registry.remove_by_url(&left).expect("registered");
    let without = placed("one worker left");
    for (before, after) in first.iter().zip(&without) {
        assert_ne!(after.url(), left);
        let stays = before.url() == left || Arc::ptr_eq(after, before);
        assert!(stays, "{} to {}", before.url(), after.url());
    }

    let joined = "http://w16:8000";
    register(joined);
    let with = placed("one worker joined");
    let takes = with.iter().filter(|after| after.url() == joined).count();
    assert!(takes > 0, "the new worker takes a request");
    for (before, after) in without.iter().zip(&with) {
        let stays = after.url() == joined || Arc::ptr_eq(after, before);
        assert!(stays, "{} to {}", before.url(), after.url());
    }

    let old = registry.remove_by_url(with[1].url()).expect("registered");
    register(old.url());
    let again = placed("one worker replaced at its address");
    for (before, after) in with.iter().zip(&again) {
        assert_eq!(after.url(), before.url());
        let kept = Arc::ptr_eq(after, before);
        assert_eq!(kept, !Arc::ptr_eq(before, &old), "{}", before.url());
    }
    assert_eq!(engine.classic_made_or_asked(), 0);
}

#[test]
fn the_engine_steps_past_a_loaded_owner_as_the_classic_prefix_ring_does() {
    let urls: Vec<String> = (0..16).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let idle = "http://w09:8000";
    let mut stepped = 0;
    for (name, tokens, _, headers) in prefix_placed() {
        let Some(tokens) = tokens.filter(|tokens| tokens.len() >= 256 && headers.is_empty()) else {
            continue;
        };
        let registry = http_registry(&urls);
        let (classic, engine) = prefix_policies(&[64, 256]);
        let placed = |tokens: &[u32], round: &str| {
            let inputs = PlacementInputs {
                tokens: Some(tokens),
                ..Default::default()
            };
            let owner = pick(&registry, &classic, inputs);
            let by_engine = pick(&registry, &engine, inputs);
            assert!(Arc::ptr_eq(&by_engine, &owner), "{name}, {round}");
            owner
        };
        let load = |worker: &Arc<dyn Worker>, requests: usize| {
            for _ in worker.load()..requests {
                worker.increment_load();
            }
        };
        let owner = placed(&tokens, "no load");
        let next = placed(&tokens[..64], "the first boundary alone");
        if Arc::ptr_eq(&owner, &next) || owner.url() == idle || next.url() == idle {
            continue;
        }
        load(&owner, 11);
        let after = placed(&tokens, "the deepest head's owner past the bound");
        assert!(Arc::ptr_eq(&after, &next), "{name}: {}", after.url());
        for worker in &registry.get_all() {
            let own = Arc::ptr_eq(worker, &owner) || Arc::ptr_eq(worker, &next);
            load(
                worker,
                if own {
                    13
                } else {
                    usize::from(worker.url() != idle)
                },
            );
        }
        let after = placed(&tokens, "every head's owner past the bound");
        assert_eq!(after.url(), idle, "{name}");
        assert_eq!(engine.classic_made_or_asked(), 0);
        stepped += 1;
    }
    assert!(stepped >= 8, "{stepped} prompts stepped past their owner");
}

#[test]
fn the_engine_places_a_pair_where_the_classic_prefix_ring_does() {
    let prefix = PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: vec![64, 256],
    };
    pairs_go_where_the_classic_rings_send_them(prefix.clone(), &prefix);
}

#[test]
fn the_engine_places_a_pair_by_its_rings_beside_any_block_size() {
    let prefix = PolicyConfig::PrefixHash {
        prefix_token_count: 256,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: vec![],
    };
    for blocks in [512, 100] {
        let mut main = cache_aware_policy();
        if let PolicyConfig::CacheAware { block_size, .. } = &mut main {
            *block_size = blocks;
        }
        let document = pairs_go_where_the_classic_rings_send_them(main, &prefix);
        let bound = (document.bindings.len(), document.view.block_size);
        assert_eq!(bound, (2, u32::try_from(blocks).ok()), "blocks of {blocks}");
    }
}

fn pairs_go_where_the_classic_rings_send_them(
    main: PolicyConfig,
    prefix: &PolicyConfig,
) -> PolicySpec {
    use crate::policies::PolicyFactory;

    let settings = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: Some(prefix.clone()),
            decode_policy: Some(prefix.clone()),
        },
        policy: main,
        ..Default::default()
    };
    let fleet: Vec<(String, WorkerType)> = (0..8)
        .flat_map(|at| {
            [
                (format!("grpc://p{at}:1"), WorkerType::Prefill),
                (format!("grpc://d{at}:1"), WorkerType::Decode),
            ]
        })
        .collect();
    let listed: Vec<_> = fleet
        .iter()
        .map(|(url, role)| (url.as_str(), *role, Some("NixlConnector")))
        .collect();
    let registry = pd_registry(&listed);
    let (classic, engine) = hosted_ring_policies(&settings);
    classic.set_prefill_policy(PolicyFactory::create_from_config(prefix));
    classic.set_decode_policy(PolicyFactory::create_from_config(prefix));
    let placed = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
        let pairs = pairs_of(&registry, policies);
        let pair = select_pair(
            &registry,
            policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        );
        let pair = pair.expect("a pair is open");
        (pair.prefill.url().to_owned(), pair.decode.url().to_owned())
    };
    let mut sides = std::collections::BTreeSet::new();
    for (name, tokens, text, headers) in prefix_placed() {
        let inputs = PlacementInputs {
            tokens: tokens.as_deref(),
            text: text.as_deref(),
            headers: Some(&headers),
            ..Default::default()
        };
        let by_classic = placed(&classic, inputs);
        assert_eq!(placed(&engine, inputs), by_classic, "{name}");
        sides.insert(by_classic);
    }
    assert!(sides.len() > 8, "the pairs spread: {sides:?}");
    assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
    assert_eq!(engine.classic_made_or_asked(), 0);
    settings.policy_document().expect("the settings' document")
}

#[test]
fn an_encode_requests_ring_is_the_one_of_the_generation_it_holds() {
    let registry = one_pair();
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    let document = PolicySpec::epd_presets("consistent_hashing", "round_robin", "round_robin");
    let mut document = document.expect("the three sides' presets");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document);
    engine_on(&policies, spec.expect("a valid document"));
    let engine = policies.engine().expect("the engine is on");

    let held = registry.get_routing_snapshot(MODEL);
    let pairs = pairs_of(&registry, &policies);
    let second = pd_worker("grpc://p:2", WorkerType::Prefill, Some("NixlConnector"));
    let registered = registry.register(Arc::new(second));
    registered.expect("worker registers");
    let now = registry.get_routing_snapshot(MODEL);

    let encode = EncodeAsk {
        retained: None,
        generation: &held,
        columns: held.encode_columns(false, false, |_| Default::default()),
        items: EncodeItems::default(),
        media: MediaCounts::default(),
        references: References::None,
        kept: None,
    };
    let lent = with_pair_request(
        engine,
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing(),
        Some(encode),
        |request| {
            let ring = request.ring.expect("a ring is lent");
            std::ptr::from_ref(ring).cast::<()>()
        },
        no_id,
    );
    let own = |generation: &ModelWorkerSnapshot| {
        let ring = policies.hash_ring_of(MODEL, generation);
        Arc::as_ptr(&ring.expect("the generation's ring")).cast::<()>()
    };
    assert_eq!(lent, own(&held), "the ring of the generation held");
    assert_ne!(own(&held), own(&now), "two generations, two rings");
}

#[test]
fn the_engine_places_a_pair_of_two_ring_words_where_its_classic_policies_do() {
    use crate::policies::PolicyFactory;

    let prefix = |prefix_token_count: usize| PolicyConfig::PrefixHash {
        prefix_token_count,
        load_factor: 1.25,
        balance_abs_threshold: 10,
        cache_boundaries: vec![],
    };
    let fleet: Vec<(String, WorkerType)> = (0..8)
        .flat_map(|at| {
            [
                (format!("grpc://p{at}:1"), WorkerType::Prefill),
                (format!("grpc://d{at}:1"), WorkerType::Decode),
            ]
        })
        .collect();
    let listed: Vec<_> = fleet
        .iter()
        .map(|(url, role)| (url.as_str(), *role, Some("NixlConnector")))
        .collect();
    let requests: Vec<Prefixed> = prefix_placed()
        .into_iter()
        .enumerate()
        .map(|(at, (name, tokens, text, mut headers))| {
            if headers.is_empty() {
                let client = format!("10.0.1.{at}").parse().expect("a header value");
                headers.insert("x-forwarded-for", client);
            }
            (name, tokens, text, headers)
        })
        .collect();
    for (pair, prefill, decode) in [
        (
            "the ring ahead of the prefix",
            PolicyConfig::ConsistentHashing,
            prefix(256),
        ),
        (
            "the prefix ahead of the ring",
            prefix(256),
            PolicyConfig::ConsistentHashing,
        ),
        ("two depths", prefix(256), prefix(128)),
    ] {
        let settings = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: Some(prefill.clone()),
                decode_policy: Some(decode.clone()),
            },
            policy: prefill.clone(),
            ..Default::default()
        };
        let registry = pd_registry(&listed);
        let classic = PolicyRegistry::new(prefill.clone());
        classic.set_prefill_policy(PolicyFactory::create_from_config(&prefill));
        classic.set_decode_policy(PolicyFactory::create_from_config(&decode));
        let engine = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&engine, spec);
        let placed = |policies: &PolicyRegistry, inputs: PlacementInputs<'_>| {
            let pairs = pairs_of(&registry, policies);
            let placed = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs,
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let placed = placed.expect("a pair is open");
            (
                placed.prefill.url().to_owned(),
                placed.decode.url().to_owned(),
            )
        };
        let mut prefills = std::collections::BTreeSet::new();
        let mut decodes = std::collections::BTreeSet::new();
        for (name, tokens, text, headers) in &requests {
            let inputs = PlacementInputs {
                tokens: tokens.as_deref(),
                text: text.as_deref(),
                headers: Some(headers),
                ..Default::default()
            };
            let by_classic = placed(&classic, inputs);
            assert_eq!(placed(&engine, inputs), by_classic, "{pair}: {name}");
            prefills.insert(by_classic.0);
            decodes.insert(by_classic.1);
        }
        assert!(
            prefills.len() > 3,
            "{pair}: the prefills spread: {prefills:?}"
        );
        assert!(decodes.len() > 3, "{pair}: the decodes spread: {decodes:?}");
        assert!(registry.get_routing_snapshot(MODEL).hash_ring_is_filled());
        assert_eq!(engine.classic_made_or_asked(), 0, "{pair}");
    }
}

#[test]
fn the_engine_places_a_models_first_prompts_by_the_fewest_requests() {
    let urls: Vec<String> = (0..8).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let registry = Arc::new(http_registry(&urls));
    let (classic, engine) = prefix_policies(&[64, 256]);
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    classic.keep_rings_warm(&registry, runtime.handle());
    engine.keep_rings_warm(&registry, runtime.handle());
    let idle = "http://w05:8000";
    for worker in &registry.get_all() {
        if worker.url() != idle {
            worker.increment_load();
        }
    }

    for (name, tokens, text, headers) in prefix_placed() {
        let inputs = PlacementInputs {
            tokens: tokens.as_deref(),
            text: text.as_deref(),
            headers: Some(&headers),
            ..Default::default()
        };
        assert_eq!(pick(&registry, &classic, inputs).url(), idle, "{name}");
        assert_eq!(pick(&registry, &engine, inputs).url(), idle, "{name}");
    }
    assert!(
        !registry.get_routing_snapshot(MODEL).hash_ring_is_filled(),
        "no request fills a ring while the task lives"
    );
    assert_eq!(engine.classic_made_or_asked(), 0);
}

fn overridden_prefix_policies() -> (PolicyRegistry, PolicyRegistry) {
    let settings = RouterConfig {
        policy: PolicyConfig::PrefixHash {
            prefix_token_count: 256,
            load_factor: 1.25,
            balance_abs_threshold: 10,
            cache_boundaries: vec![64, 256],
        },
        routing_key_override: RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
        worker_overload_protection: false,
        ..Default::default()
    };
    let engine = PolicyRegistry::for_engine(
        settings.policy.clone(),
        settings.routing_key_override.clone(),
    );
    let document = settings.policy_document().expect("the settings' document");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&engine, spec);
    let classic = PolicyRegistry::with_override(settings.policy, settings.routing_key_override);
    (classic, engine)
}

#[test]
fn the_engine_pins_a_prefix_rings_key_where_the_sticky_map_does() {
    let urls: Vec<String> = (0..8).map(|at| format!("http://w{at:02}:8000")).collect();
    let urls: Vec<&str> = urls.iter().map(String::as_str).collect();
    let fleets = (http_registry(&urls), http_registry(&urls));
    let (classic, engine) = overridden_prefix_policies();
    let prompt = |seed: u32| -> Vec<u32> { (0..300).map(|i| seed * 1_000 + i).collect() };
    let step = |round: &str, header: Option<&str>, rid: Option<&str>, tokens: &[u32]| {
        let mut headers = HeaderMap::new();
        if let Some(key) = header {
            headers.insert("x-smg-routing-key", key.parse().expect("a header value"));
        }
        let inputs = PlacementInputs {
            tokens: Some(tokens),
            headers: Some(&headers),
            rid_key: rid,
            rid,
            ..Default::default()
        };
        let by_classic = answered(&fleets.0, &classic, inputs);
        let by_engine = answered(&fleets.1, &engine, inputs);
        let url = by_classic.worker().url().to_owned();
        let key = header.or(rid);
        assert_eq!(by_engine.worker().url(), url, "{key:?}, {round}");
        (url, (by_classic.into_guard(key), by_engine.into_guard(key)))
    };
    let (mut moved, mut stayed) = (0, 0);
    let mut owners = BTreeMap::new();
    for at in 0..12u32 {
        let by_header = at % 2 == 0;
        let name = if by_header {
            format!("conv-{at}")
        } else {
            format!("req-{at}")
        };
        let (header, rid) = if by_header {
            (Some(name.as_str()), None)
        } else {
            (None, Some(name.as_str()))
        };
        let mut held = Vec::new();
        let (first, guards) = step("its first request", header, rid, &prompt(at));
        held.push(guards);
        let (second, guards) = step("under its pin", header, rid, &prompt(at + 50));
        assert_eq!(second, first, "{name}: the pin");
        held.push(guards);
        let (third, guards) = step("at its pin's cap", header, rid, &prompt(at + 100));
        held.push(guards);
        let (fourth, guards) = step("behind the cap", header, rid, &prompt(at + 150));
        drop(guards);
        if third == first {
            stayed += 1;
        } else {
            moved += 1;
            assert_eq!(fourth, third, "{name}: the moved pin");
        }
        held.clear();
        let (last, _) = step("with no request left", header, rid, &prompt(at + 200));
        *owners.entry(last).or_insert(0) += 1;
    }
    assert!(
        moved >= 2 && stayed >= 2,
        "{moved} pins moved, {stayed} stayed"
    );
    assert!(owners.len() > 3, "the keys spread: {owners:?}");
    assert_eq!(engine.classic_made_or_asked(), 0);
}

#[test]
fn the_engine_reads_the_ring_under_a_document_that_places_by_one_alone() {
    let fills_the_ring = |preset: &str| {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = engine_registry();
        preset_on(&policies, preset);
        let headers = keyed_headers();
        pick(&registry, &policies, with_headers(&headers));
        registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
    };
    assert!(!fills_the_ring("round_robin"));
    assert!(fills_the_ring("consistent_hashing"));
}

#[test]
fn the_engine_reads_the_ring_for_a_requests_own_phases() {
    let ring = || Some(PolicyConfig::ConsistentHashing);
    let turns = || Some(PolicyConfig::RoundRobin);
    let engine_of = |main: PolicyConfig, prefill, decode, many_routers: bool| {
        let settings = RouterConfig {
            mode: RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: prefill,
                decode_policy: decode,
            },
            policy: main,
            enable_igw: many_routers,
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        assert!(spec.needs().ring, "the encode side walks the ring");
        engine_on(&policies, spec);
        policies
    };
    let pair_fills = |prefill, decode| {
        let registry = pd_registry(&[
            ("grpc://p1:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p2:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d1:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d2:1", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = engine_of(PolicyConfig::RoundRobin, prefill, decode, false);
        let pairs = pairs_of(&registry, &policies);
        let headers = keyed_headers();
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            with_headers(&headers),
            Stated::nothing,
            None,
        );
        assert!(pair.is_ok(), "a pair is open");
        assert_eq!(policies.classic_made_or_asked(), 0);
        registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
    };
    assert!(!pair_fills(None, None), "for the encode side's sake");
    assert!(pair_fills(ring(), None), "the prefill side walks it");
    assert!(pair_fills(None, ring()), "the decode side walks it");
    let single_fills = |main: PolicyConfig| {
        let registry = http_registry(&["http://h:1", "http://h:2"]);
        let policies = engine_of(main, turns(), turns(), true);
        let headers = keyed_headers();
        pick(&registry, &policies, with_headers(&headers));
        assert_eq!(policies.classic_made_or_asked(), 0);
        registry.get_routing_snapshot(MODEL).hash_ring_is_filled()
    };
    assert!(
        !single_fills(PolicyConfig::RoundRobin),
        "for the encode side's sake"
    );
    assert!(
        single_fills(PolicyConfig::ConsistentHashing),
        "the main policy walks it"
    );
}

fn selections_by_policy(rendered: &str) -> BTreeMap<String, u64> {
    let label = "policy=\"";
    let mut counted = BTreeMap::new();
    for line in rendered.lines() {
        if !line.starts_with("smg_worker_selection_total{") {
            continue;
        }
        let (labels, count) = line.rsplit_once(' ').expect("a sample's value");
        let from = labels.find(label).expect("the policy label") + label.len();
        let policy = labels[from..].split('"').next().expect("the label's value");
        let count: u64 = count.parse().expect("a count");
        *counted.entry(policy.to_owned()).or_insert(0) += count;
    }
    counted
}

#[test]
fn a_keyed_request_and_a_request_whose_text_is_read_ask_no_classic_policy() {
    let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
    for (policy, reads_text) in [
        (PolicyConfig::ConsistentHashing, false),
        (cache_aware, true),
    ] {
        let name = policy.name();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let settings = RouterConfig {
            policy,
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        lending_engine_on(&policies, &document, &registry);
        assert_eq!(
            policies.any_policy_needs_request_text(None),
            reads_text,
            "{name}"
        );
        assert_eq!(policies.pair_needs_request_text(), reads_text, "{name}");

        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", HeaderValue::from_static("session-A"));
        let inputs = PlacementInputs {
            text: Some("the words of a prompt its route read for the placement"),
            headers: Some(&headers),
            ..Default::default()
        };
        metrics::with_local_recorder(&recorder, || {
            let first = pick(&registry, &policies, inputs);
            let again = pick(&registry, &policies, inputs);
            assert_eq!(again.url(), first.url(), "{name}: the key's worker");
        });
        let counted = selections_by_policy(&handle.render());
        assert_eq!(counted, BTreeMap::from([(name.to_owned(), 2)]), "{name}");
        assert_eq!(policies.classic_made_or_asked(), 0, "{name}");
    }
}

#[test]
fn a_request_the_engine_places_observes_its_match_ratio() {
    use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

    use crate::observability::metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS;

    const SERIES: &str = "smg_cache_aware_match_ratio";
    let observed = |policy: PolicyConfig, inputs: PlacementInputs<'_>| {
        let recorder = PrometheusBuilder::new()
            .set_buckets_for_metric(
                Matcher::Full(String::from(SERIES)),
                CACHE_AWARE_MATCH_RATIO_BUCKETS,
            )
            .expect("the series' buckets")
            .build_recorder();
        let handle = recorder.handle();
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let settings = RouterConfig {
            policy,
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        lending_engine_on(&policies, &document, &registry);
        let went_back = metrics::with_local_recorder(&recorder, || {
            let first = pick(&registry, &policies, inputs);
            pick(&registry, &policies, inputs).url() == first.url()
        });
        assert_eq!(policies.classic_made_or_asked(), 0);
        let rendered = handle.render();
        let lines = rendered.lines().filter(|line| line.starts_with(SERIES));
        (went_back, lines.map(str::to_owned).collect::<Vec<_>>())
    };
    let text = "the words of one prompt, said twice. ".repeat(8);
    let tokens: Vec<u32> = (0..512).collect();
    let as_text = PlacementInputs {
        text: Some(&text),
        ..Default::default()
    };
    let as_tokens = PlacementInputs {
        tokens: Some(&tokens),
        ..Default::default()
    };
    for inputs in [as_text, as_tokens] {
        let cache_aware = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        let (went_back, cache_aware) = observed(cache_aware, inputs);
        assert!(went_back, "the prompt's next request goes to its worker");
        for series in [
            "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"0\"} 1",
            "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"0.9\"} 1",
            "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"1\"} 2",
            "smg_cache_aware_match_ratio_sum{selection=\"engine\"} 1",
            "smg_cache_aware_match_ratio_count{selection=\"engine\"} 2",
        ] {
            assert!(
                cache_aware.iter().any(|line| line == series),
                "missing {series} in {cache_aware:#?}"
            );
        }
    }
    let (went_back, round_robin) = observed(PolicyConfig::RoundRobin, as_text);
    assert!(!went_back, "the list's turn moves on");
    assert_eq!(round_robin, Vec::<String>::new());
}

#[test]
fn a_request_the_engine_places_records_selection_branch_and_outcome() {
    use kv_index::{compute_content_hash, SequenceHash, StoredBlock};
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::{
        config::PowerOfTwoLoadMetric,
        kv_events::{
            event_monitor::KvEventMonitor,
            index_backend::{KvIndex, WorkerBlocks},
        },
        policies::EngineCaches,
    };

    const BRANCH: &str = "smg_cache_aware_policy_branch_total";
    const DECISION: &str = "smg_selection_decisions_total";

    let lines_of = |rendered: &str, prefix: &str| -> Vec<String> {
        let mut lines: Vec<String> = rendered
            .lines()
            .filter(|line| line.starts_with(prefix))
            .map(str::to_owned)
            .collect();
        lines.sort_unstable();
        lines
    };

    let text = "the words of one prompt, said twice. ".repeat(8);
    let tokens: Vec<u32> = (0..512).collect();
    for inputs in [
        PlacementInputs {
            text: Some(&text),
            ..Default::default()
        },
        PlacementInputs {
            tokens: Some(&tokens),
            ..Default::default()
        },
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
        let settings = RouterConfig {
            policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
            ..Default::default()
        };
        let policies = PolicyRegistry::for_engine(
            settings.policy.clone(),
            settings.routing_key_override.clone(),
        );
        let document = settings.policy_document().expect("the settings' document");
        lending_engine_on(&policies, &document, &registry);
        let went_back = metrics::with_local_recorder(&recorder, || {
            let first = pick(&registry, &policies, inputs);
            pick(&registry, &policies, inputs).url() == first.url()
        });
        assert!(went_back);
        let rendered = handle.render();
        assert_eq!(
            lines_of(&rendered, BRANCH),
            [
                r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 1"#,
                r#"smg_cache_aware_policy_branch_total{selection="engine",branch="tree_match"} 1"#,
            ],
            "{rendered}"
        );
        assert_eq!(
            lines_of(&rendered, DECISION),
            [
                r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
                r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
            ],
            "{rendered}"
        );
    }

    let event_recorder = PrometheusBuilder::new().build_recorder();
    let event_handle = event_recorder.handle();
    let registry = http_registry(&["http://ev:1", "http://ev:2"]);
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        RoutingKeyOverrideConfig::default(),
    );
    let document = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    let spec = AppliedSpec::validate(&document).expect("valid spec");
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = Arc::new(KvIndex::chain());
    let cached: Vec<u32> = (1..=64).collect();
    let novel: Vec<u32> = (1001..=1064).collect();
    let worker_id = indexer.intern_worker("http://ev:1").expect("interned");
    let blocks: Vec<StoredBlock> = cached
        .chunks(16)
        .enumerate()
        .map(|(i, chunk)| StoredBlock {
            seq_hash: SequenceHash(i as u64 + 1),
            content_hash: compute_content_hash(chunk),
        })
        .collect();
    indexer
        .apply_stored(worker_id, &blocks, None, &mut WorkerBlocks::default())
        .expect("applied");
    monitor.indexers.insert(MODEL.to_owned(), indexer);
    monitor.set_block_size(MODEL, 16);
    let engine = InProcess::new(spec);
    let caches = EngineCaches::of(Some(monitor), policies.lent_cell(), false).expect("caches");
    engine.affinity().set_indexes(Arc::new(caches));
    policies.set_engine(Box::leak(Box::new(engine)));
    metrics::with_local_recorder(&event_recorder, || {
        let hit = pick(
            &registry,
            &policies,
            PlacementInputs {
                tokens: Some(&cached),
                ..Default::default()
            },
        );
        assert_eq!(hit.url(), "http://ev:1");
        let _ = pick(
            &registry,
            &policies,
            PlacementInputs {
                tokens: Some(&novel),
                ..Default::default()
            },
        );
    });
    let event_rendered = event_handle.render();
    assert_eq!(
        lines_of(&event_rendered, BRANCH),
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="event_hit"} 1"#,
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="event_miss"} 1"#,
        ],
        "{event_rendered}"
    );
    assert_eq!(
        lines_of(&event_rendered, DECISION),
        [
            r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
            r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
        ],
        "{event_rendered}"
    );

    let p2_recorder = PrometheusBuilder::new().build_recorder();
    let p2_handle = p2_recorder.handle();
    let p2_registry = http_registry(&["http://p2:1", "http://p2:2"]);
    let p2_settings = RouterConfig {
        policy: PolicyConfig::PowerOfTwo {
            load_metric: PowerOfTwoLoadMetric::default(),
        },
        ..Default::default()
    };
    let p2_policies = PolicyRegistry::for_engine(
        p2_settings.policy.clone(),
        RoutingKeyOverrideConfig::default(),
    );
    let p2_doc = p2_settings.policy_document().expect("p2 document");
    lending_engine_on(&p2_policies, &p2_doc, &p2_registry);
    metrics::with_local_recorder(&p2_recorder, || {
        let _ = pick(
            &p2_registry,
            &p2_policies,
            PlacementInputs {
                tokens: Some(&tokens),
                ..Default::default()
            },
        );
    });
    let p2_rendered = p2_handle.render();
    assert_eq!(lines_of(&p2_rendered, BRANCH), Vec::<String>::new());
    assert_eq!(lines_of(&p2_rendered, DECISION), Vec::<String>::new());

    let custom_recorder = PrometheusBuilder::new().build_recorder();
    let custom_handle = custom_recorder.handle();
    let custom_registry = http_registry(&["http://c:1", "http://c:2"]);
    for custom_name in ["custom_alpha", "custom_beta"] {
        let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware");
        let prof = doc.profiles.remove("cache_aware").expect("profile");
        doc.profiles.insert(custom_name.to_owned(), prof);
        doc.bindings[0].profile = Some(custom_name.into());
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        lending_engine_on(&policies, &doc, &custom_registry);
        metrics::with_local_recorder(&custom_recorder, || {
            let _ = pick(
                &custom_registry,
                &policies,
                PlacementInputs {
                    tokens: Some(&tokens),
                    ..Default::default()
                },
            );
        });
    }
    let custom_rendered = custom_handle.render();
    let custom_branches = lines_of(&custom_rendered, BRANCH);
    let custom_decisions = lines_of(&custom_rendered, DECISION);
    assert!(
        !custom_branches
            .iter()
            .chain(&custom_decisions)
            .any(|line| line.contains("custom_")),
        "{custom_rendered}"
    );
    assert_eq!(
        custom_branches,
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 2"#
        ]
    );
    assert_eq!(
        custom_decisions,
        [r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 2"#]
    );
}

#[test]
fn a_pair_the_engine_places_observes_its_prefills_match_ratio_once() {
    use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};

    use crate::observability::metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS;

    const SERIES: &str = "smg_cache_aware_match_ratio";
    let observed = |prefill: &str, decode: &str| {
        let recorder = PrometheusBuilder::new()
            .set_buckets_for_metric(
                Matcher::Full(String::from(SERIES)),
                CACHE_AWARE_MATCH_RATIO_BUCKETS,
            )
            .expect("the series' buckets")
            .build_recorder();
        let handle = recorder.handle();
        let registry = pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ]);
        let policies = engine_registry();
        let document = PolicySpec::pair_presets(prefill, decode);
        let spec = AppliedSpec::validate(&document.expect("the pair presets"));
        engine_on(&policies, spec.expect("a valid document"));
        let pairs = pairs_of(&registry, &policies);
        let tokens: Vec<u32> = (0..512).collect();
        let inputs = PlacementInputs {
            tokens: Some(&tokens),
            ..Default::default()
        };
        let prefill_of_a_pair = || {
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                None,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let pair = pair.expect("the engine places the pair");
            pair.prefill.url().to_owned()
        };
        let went_back = metrics::with_local_recorder(&recorder, || {
            let first = prefill_of_a_pair();
            prefill_of_a_pair() == first
        });
        let rendered = handle.render();
        let lines = rendered.lines().filter(|line| line.starts_with(SERIES));
        (went_back, lines.map(str::to_owned).collect::<Vec<_>>())
    };
    let (went_back, both) = observed("cache_aware", "cache_aware");
    assert!(went_back, "the prompt's next pair goes to its prefill");
    for series in [
        "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"0\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"0.9\"} 1",
        "smg_cache_aware_match_ratio_bucket{selection=\"engine\",le=\"1\"} 2",
        "smg_cache_aware_match_ratio_sum{selection=\"engine\"} 1",
        "smg_cache_aware_match_ratio_count{selection=\"engine\"} 2",
    ] {
        assert!(
            both.iter().any(|line| line == series),
            "missing {series} in {both:#?}"
        );
    }
    let (_, decode_alone) = observed("round_robin", "cache_aware");
    assert_eq!(decode_alone, Vec::<String>::new());
}

type TracedRow = (String, String, String, Vec<String>);

fn traced_rows() -> Vec<TracedRow> {
    let text = |value: &serde_json::Value| value.as_str().unwrap_or_default().to_owned();
    let rows = cache_trace::captured_selections();
    rows.iter()
        .map(|row| {
            let candidates = row["candidates"].as_array().into_iter().flatten();
            let candidates = candidates.map(|candidate| text(&candidate["worker"]));
            (
                text(&row["policy"]),
                text(&row["origin"]),
                text(&row["worker"]),
                candidates.collect(),
            )
        })
        .collect()
}

fn by_engine(policy: &str, worker: &str, candidates: &[&str]) -> TracedRow {
    let candidates = candidates.iter().map(|&url| url.to_owned()).collect();
    (
        policy.to_owned(),
        "engine".to_owned(),
        worker.to_owned(),
        candidates,
    )
}

pub(super) fn supplied_with(document: &PolicySpec, pair: bool) -> PolicyRegistry {
    let mut config = RouterConfig {
        grand_central: true,
        policy_spec: Some(document.clone()),
        ..Default::default()
    };
    if pair {
        config.mode = RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        };
    }
    let policies = PolicyRegistry::of_config(&config);
    assert!(policies.runs_supplied_document());
    policies
}

#[test]
fn a_gateway_takes_a_sessions_rule_beside_a_match_and_pins_a_keyed_request() {
    fn sent(
        registry: &WorkerRegistry,
        policies: &PolicyRegistry,
        tokens: &[u32],
        headers: &HeaderMap,
    ) -> String {
        let inputs = PlacementInputs {
            tokens: Some(tokens),
            headers: Some(headers),
            ..Default::default()
        };
        let placed = answered(registry, policies, inputs);
        let url = placed.worker().url().to_owned();
        drop(placed.into_guard(None));
        url
    }

    let text = "apiVersion: smg.policy/v1\n\
                    view:\n  headers: [x-talk]\n  routing_key:\n    sources:\n      - header: x-talk\n\
                    profiles:\n  turns:\n    filter: [healthy]\n    pick: round-robin\n\
                    sessions:\n  sticky: {}\n\
                    bindings:\n\
                    - match: {model: \"*\", prompt_tokens: {min: 8}}\n  profile: turns\n  sessions: sticky\n\
                    - match: {model: \"*\"}\n  profile: turns\n  sessions: sticky\n";
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("routing.yaml");
    let path = path.to_str().expect("a UTF-8 path");
    std::fs::write(path, text).expect("the document is written");
    let config = RouterConfig::builder()
        .regular_mode(vec!["http://h:1".to_string()])
        .grand_central(true)
        .maybe_policy_spec_path(Some(path))
        .build()
        .expect("the builder takes the supplied spec");
    let in_force = config
        .policy_document_in_force()
        .expect("a document in force");
    assert_eq!(in_force.bindings.len(), 2, "the supplied document");
    assert!(in_force
        .bindings
        .iter()
        .all(|binding| binding.sessions.is_some()));
    let spec = config
        .hosted_policy(&in_force, &config.stage_table(None))
        .expect("the gateway's check takes a rule beside a match");
    let policies = PolicyRegistry::of_config(&config);
    assert!(policies.runs_supplied_document());
    engine_on(&policies, spec);

    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3", "http://h:4"]);
    let mut session = HeaderMap::new();
    session.insert("x-talk", "s-1".parse().expect("a header value"));
    let plain = HeaderMap::new();
    let (long, short): (Vec<u32>, Vec<u32>) = ((0..300).collect(), (0..4).collect());

    let owner = sent(&registry, &policies, &long, &session);
    for turn in 0..8 {
        let again = sent(&registry, &policies, &long, &session);
        assert_eq!(again, owner, "turn {turn} of the session's long prompts");
    }
    for turn in 0..4 {
        let again = sent(&registry, &policies, &short, &session);
        assert_eq!(again, owner, "turn {turn} of the session's short prompts");
    }
    let turns = |tokens: &[u32]| -> std::collections::BTreeSet<String> {
        (0..8)
            .map(|_| sent(&registry, &policies, tokens, &plain))
            .collect()
    };
    let (of_long, of_short) = (turns(&long), turns(&short));
    assert!(of_long.len() > 1, "{of_long:?}");
    assert!(of_short.len() > 1, "{of_short:?}");
    assert_eq!(sent(&registry, &policies, &long, &session), owner);
}

#[test]
fn a_request_names_its_profile_by_its_header() {
    use std::collections::BTreeSet;

    let spec = |binding: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                    "profiles":{{
                      "first":{{"filter":["healthy"],"pick":"passthrough"}},
                      "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                    "bindings":[{{"match":{{"model":"*"}},{binding}}}]}}"#
        );
        serde_json::from_str(&text).expect("a policy spec")
    };
    let under = |document: &PolicySpec| {
        let policies = supplied_with(document, false);
        let settings = RouterConfig::default();
        let spec = settings.hosted_policy(document, &settings.stage_table(None));
        engine_on(&policies, spec.expect("the gateway's check takes the spec"));
        policies
    };
    let naming = |name: &str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-policy-profile", name.parse().expect("a value"));
        headers
    };
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3"]);
    let placed = |policies: &PolicyRegistry, headers: &HeaderMap| {
        let inputs = PlacementInputs {
            headers: Some(headers),
            ..Default::default()
        };
        let pool = RoutingPool::HttpRegular;
        let stated = Stated::nothing;
        select_single(&registry, policies, MODEL, pool, None, inputs, stated)
            .map(|placed| placed.worker().url().to_owned())
    };
    let turns = |policies: &PolicyRegistry, headers: &HeaderMap| -> BTreeSet<String> {
        let sent = |_| placed(policies, headers).expect("a worker");
        (0..6).map(sent).collect()
    };

    let allowed = under(&spec(r#""profile":"first","override":"allowed""#));
    let own = turns(&allowed, &HeaderMap::new());
    assert_eq!(own.len(), 1, "{own:?}: the binding's own profile");
    assert_eq!(turns(&allowed, &naming("first")), own, "its own by name");
    let turned = turns(&allowed, &naming("turns"));
    assert_eq!(turned.len(), 3, "{turned:?}: the named profile's turns");
    let long = "n".repeat(257);
    let pool = candidates(&registry, MODEL, RoutingPool::HttpRegular, None);
    for name in ["nobody", "Turns", "turns .", long.as_str()] {
        let miss = placed(&allowed, &naming(name)).expect_err(name);
        assert_eq!(miss, SingleMiss::unnamed(Unnamed::Profile), "{name}");
        let answer = match miss_failure(miss, pool.as_slice(), pool.summary(), MODEL, false) {
            PlacementFailure::Refused(answer) => answer,
            other => panic!("{name}: {other:?}"),
        };
        assert_eq!(answer.status(), StatusCode::BAD_REQUEST, "{name}");
    }

    let locked = under(&spec(r#""profile":"first""#));
    assert_eq!(turns(&locked, &naming("turns")).len(), 1, "not read");
    assert_eq!(turns(&locked, &naming("nobody")).len(), 1, "not read");
}

#[test]
fn classic_reads_no_profile_header() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-policy-profile", HeaderValue::from_static("nobody"));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert!(policies.engine().is_none(), "Grand Central is off");
    assert!(
        select_single(
            &registry,
            &policies,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            with_headers(&headers),
            Stated::nothing
        )
        .is_ok(),
        "no line reads it"
    );
}

#[test]
fn a_pair_names_its_profile_by_its_header() {
    use std::collections::BTreeSet;

    let text = r#"{"apiVersion":"smg.policy/v1",
            "profiles":{
              "first":{"filter":["healthy"],"pick":"passthrough"},
              "turns":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
              "profile":{"prefill":"first","decode":"first"},
              "override":"allowed"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(&policies, spec.expect("the gateway's check takes the spec"));
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let index = pairs_of(&registry, &policies);
    let placed = |headers: &HeaderMap| {
        let inputs = PlacementInputs {
            headers: Some(headers),
            ..Default::default()
        };
        let stated = Stated::nothing;
        select_pair(
            &registry, &policies, MODEL, &index, None, None, inputs, stated, None,
        )
        .ok()
        .map(|pair| (pair.prefill.url().to_owned(), pair.decode.url().to_owned()))
    };
    let naming = |name: &str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-policy-profile", name.parse().expect("a value"));
        headers
    };
    let turns = |headers: &HeaderMap| -> BTreeSet<(String, String)> {
        (0..6).map(|_| placed(headers).expect("a pair")).collect()
    };
    let own = turns(&HeaderMap::new());
    assert_eq!(own.len(), 1, "{own:?}: the binding's own profile");
    let turned = turns(&naming("turns"));
    assert!(turned.len() > 1, "{turned:?}: the named profile's turns");
    let nobody = naming("nobody");
    let inputs = PlacementInputs {
        headers: Some(&nobody),
        ..Default::default()
    };
    let stated = Stated::nothing;
    let failed = select_pair(
        &registry, &policies, MODEL, &index, None, None, inputs, stated, None,
    );
    let PairFailure { role, verdict } = *failed.err().expect("no profile's name");
    assert_eq!(role, WorkerRole::Single);
    let answer = match verdict {
        PlacementFailure::Refused(answer) => answer,
        other => panic!("{other:?}"),
    };
    assert_eq!(answer.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn a_traced_single_of_the_engine_records_its_pick_under_its_profiles_label() {
    let (one, two) = ("http://h:1", "http://h:2");
    let of_settings = engine_registry();
    assert!(!of_settings.runs_supplied_document());
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let supplied = supplied_with(&document, false);
    assert_ne!(
        supplied.policy_name(),
        "round_robin",
        "the default settings"
    );
    for (policies, preset, unnamed) in [
        (of_settings, "random", "round_robin"),
        (supplied, "round_robin", ""),
    ] {
        let registry = http_registry(&[one, two]);
        preset_on(&policies, preset);
        let nobody = |_: &dyn Worker| false;
        let refused = PlacementInputs {
            candidate_filter: Some(&nobody),
            ..Default::default()
        };
        let (picked, rows, whole) = cache_trace::scope(true, async {
            let picked = pick(&registry, &policies, PlacementInputs::default());
            let pool = RoutingPool::HttpRegular;
            let stated = Stated::nothing;
            let none = select_single(&registry, &policies, MODEL, pool, None, refused, stated);
            assert!(none.is_err(), "the request's rule takes no worker");
            (picked, traced_rows(), cache_trace::captured_selections())
        })
        .await;
        assert_eq!(
            rows,
            [
                by_engine(preset, picked.url(), &[one, two]),
                by_engine(unnamed, "", &[one, two]),
            ],
            "{preset}"
        );
        for row in &whole {
            let stated = (&row["prediction"], &row["scores"], &row["gates"]);
            let nothing = serde_json::json!([]);
            assert_eq!(stated, (&serde_json::Value::Null, &nothing, &nothing));
        }
    }
}

#[tokio::test]
async fn a_traced_single_pick_observes_worker_state_before_selection() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let url = "http://before-selection:8000";
    let policies = engine_registry();
    preset_on(&policies, "round_robin");
    let pool = RoutingPool::HttpRegular;

    for counted in [true, false] {
        let registry = http_registry(&[url]);
        let worker = registry.get_by_url(url).expect("registered");
        let mutated_during_pick = AtomicBool::new(false);
        let mutates = |candidate: &dyn Worker| {
            if !mutated_during_pick.swap(true, Ordering::Relaxed) {
                candidate.increment_load();
            }
            true
        };
        let inputs = PlacementInputs {
            candidate_filter: Some(&mutates),
            ..Default::default()
        };
        let rows = cache_trace::scope(true, async {
            let picked = if counted {
                select_single(
                    &registry,
                    &policies,
                    MODEL,
                    pool,
                    None,
                    inputs,
                    Stated::nothing,
                )
            } else {
                OwnPlacer(policies.engine())
                    .select_single_uncounted(
                        &registry,
                        &policies,
                        MODEL,
                        pool,
                        inputs,
                        Stated::nothing,
                        None,
                    )
                    .expect("engine places uncounted request")
            };
            assert!(picked.is_ok(), "worker passes candidate filter");
            cache_trace::captured_selections()
        })
        .await;
        assert!(mutated_during_pick.load(Ordering::Relaxed));
        assert_eq!(worker.load(), 1);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["load_observation_phase"], "before_selection");
        assert_eq!(rows[0]["candidates"][0]["load"], 0);
    }
}

fn with_sides_renamed(stock: &PolicySpec) -> PolicySpec {
    let mut renamed = stock.clone();
    for (side, name) in [("prefill", "first"), ("decode", "second")] {
        let profile = renamed.profiles.remove(side).expect("the side's profile");
        renamed.profiles.insert(name.to_owned(), profile);
        for binding in &mut renamed.bindings {
            let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
                continue;
            };
            if let Some(of_side) = sides.get_mut(side) {
                name.clone_into(of_side);
            }
        }
    }
    renamed
}

#[tokio::test]
async fn a_traced_pair_of_the_engine_records_both_picks_each_under_its_sides_policy() {
    use crate::policies::Side as PairSide;

    let settings = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: Some(PolicyConfig::Random),
            decode_policy: Some(PolicyConfig::RoundRobin),
        },
        ..Default::default()
    };
    let of_settings = || {
        let (main, mode) = (&settings.policy, &settings.mode);
        let policies =
            PolicyRegistry::for_engine(main.clone(), RoutingKeyOverrideConfig::default());
        policies.set_side_policy(PairSide::Prefill, mode.get_prefill_policy(main));
        policies.set_side_policy(PairSide::Decode, mode.get_decode_policy(main));
        assert!(!policies.runs_supplied_document());
        policies
    };
    let stock = settings.policy_document().expect("the settings' document");
    let renamed = with_sides_renamed(&stock);
    let mut later = stock.clone();
    later.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
    let both = |names: [&str; 2]| {
        vec![
            by_engine(names[0], prefill, &[prefill]),
            by_engine(names[1], decode, &[decode]),
        ]
    };
    for (document, policies, expected) in [
        (&stock, of_settings(), both(["random", "round_robin"])),
        (&renamed, of_settings(), both(["first", "second"])),
        (
            &stock,
            supplied_with(&stock, true),
            both(["prefill", "decode"]),
        ),
        (
            &later,
            supplied_with(&later, true),
            vec![by_engine("prefill", prefill, &[prefill])],
        ),
    ] {
        let registry = one_pair();
        let spec = AppliedSpec::validate(document);
        engine_on(&policies, spec.expect("a valid document"));
        registry
            .get_by_url(prefill)
            .expect("registered")
            .increment_load();
        let (rows, whole) = cache_trace::scope(true, async {
            let pair = pair_from(&registry, &policies).expect("the engine places the pair");
            assert_eq!((pair.prefill.url(), pair.decode.url()), (prefill, decode));
            (traced_rows(), cache_trace::captured_selections())
        })
        .await;
        assert_eq!(rows, expected);
        let loads = whole.iter().map(|row| row["candidates"][0]["load"].clone());
        let loads: Vec<_> = loads.collect();
        assert_eq!(loads, [1, 0][..expected.len()], "each pool as it stood");
    }
}

pub(crate) fn selections_by_side(rendered: &str) -> BTreeMap<(String, String), u64> {
    let mut counted = BTreeMap::new();
    for line in rendered.lines() {
        let Some(sample) = line.strip_prefix("smg_worker_selection_total{") else {
            continue;
        };
        let (labels, count) = sample.rsplit_once("} ").expect("a sample's value");
        let labelled = |name: &str| {
            let value = labels.split(',').find_map(|label| {
                let (key, value) = label.split_once('=')?;
                (key == name).then(|| value.trim_matches('"').to_owned())
            });
            value.expect("the label")
        };
        let under = (labelled("worker_type"), labelled("policy"));
        let count: u64 = count.parse().expect("a count");
        *counted.entry(under).or_insert(0) += count;
    }
    counted
}

#[tokio::test]
async fn a_placed_pair_is_counted_under_each_sides_row_name() {
    use crate::policies::Side as PairSide;

    let settings = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: Some(PolicyConfig::Random),
            decode_policy: Some(PolicyConfig::RoundRobin),
        },
        ..Default::default()
    };
    let gateway = |grand_central: bool, supplied: Option<&PolicySpec>| {
        let config = RouterConfig {
            grand_central,
            policy_spec: supplied.cloned(),
            ..settings.clone()
        };
        let (main, mode) = (&config.policy, &config.mode);
        let policies = PolicyRegistry::of_config(&config);
        policies.set_side_policy(PairSide::Prefill, mode.get_prefill_policy(main));
        policies.set_side_policy(PairSide::Decode, mode.get_decode_policy(main));
        assert_eq!(policies.keeps_classic_policies(), !grand_central);
        assert_eq!(policies.runs_supplied_document(), supplied.is_some());
        policies
    };
    let stock = settings.policy_document().expect("the settings' document");
    let renamed = with_sides_renamed(&stock);
    let mut later = stock.clone();
    later.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
    let as_classic = ["random", "round_robin"];
    let (classic, of_settings) = (gateway(false, None), || gateway(true, None));
    let supplied = gateway(true, Some(&stock));
    let cells = [
        (None, classic, as_classic, 2),
        (Some(&stock), of_settings(), as_classic, 2),
        (Some(&renamed), of_settings(), ["first", "second"], 2),
        (Some(&stock), supplied, ["prefill", "decode"], 2),
        (Some(&later), of_settings(), as_classic, 1),
    ];
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let mut counted = BTreeMap::new();
    let mut gained = || {
        let now = selections_by_side(&handle.render());
        let since = |(line, count): (&(String, String), &u64)| {
            let before = counted.get(line).copied().unwrap_or(0);
            (*count != before).then(|| (line.clone(), count - before))
        };
        let fresh: BTreeMap<_, _> = now.iter().filter_map(since).collect();
        counted = now;
        fresh
    };
    for (document, policies, names, written) in cells {
        let origin = document.map_or("policy", |_| "engine");
        let cell = format!("{origin}, {written} rows: {names:?}");
        let registry = one_pair();
        if let Some(document) = document {
            let spec = AppliedSpec::validate(document);
            engine_on(&policies, spec.expect("a valid document"));
        }
        let place = || {
            let placed = || pair_from(&registry, &policies);
            let pair = metrics::with_local_recorder(&recorder, placed);
            let pair = pair.expect("the pair is placed");
            assert_eq!((pair.prefill.url(), pair.decode.url()), (prefill, decode));
        };
        let line = |side: &str, name: &str| ((side.to_owned(), name.to_owned()), 1);
        let lines = [line("prefill", names[0]), line("decode", names[1])];
        let lines = BTreeMap::from(lines);
        place();
        assert_eq!(gained(), lines, "{cell}, untraced");
        let rows = cache_trace::scope(true, async {
            place();
            traced_rows()
        })
        .await;
        assert_eq!(gained(), lines, "{cell}, traced");
        let row = |name: &str, worker: &str| -> TracedRow {
            let (worker, origin) = (worker.to_owned(), origin.to_owned());
            (name.to_owned(), origin, worker.clone(), vec![worker])
        };
        let stated = [row(names[0], prefill), row(names[1], decode)];
        assert_eq!(rows, stated[..written], "{cell}");
    }
}

#[tokio::test]
async fn a_traced_pair_the_engine_did_not_place_records_the_side_that_had_nobody() {
    let (prefill, decode) = ("grpc://p:1", "grpc://d:1");
    let document = PolicySpec::pair_presets("random", "round_robin");
    let document = document.expect("the pair presets");
    let of_settings = engine_registry();
    of_settings.set_side_policy(crate::policies::Side::Prefill, &PolicyConfig::Random);
    for (policies, names) in [
        (of_settings, ["round_robin", "random"]),
        (supplied_with(&document, true), ["", ""]),
    ] {
        let registry = one_pair();
        let spec = AppliedSpec::validate(&document);
        engine_on(&policies, spec.expect("a valid document"));
        let no_decode = |worker: &dyn Worker| worker.url() != decode;
        let no_prefill = |worker: &dyn Worker| worker.url() != prefill;
        let refused = |rule: CandidateFilter<'_>| {
            let inputs = PlacementInputs {
                candidate_filter: Some(rule),
                ..Default::default()
            };
            let pairs = pairs_of(&registry, &policies);
            let stated = Stated::nothing;
            let placed = select_pair(
                &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
            );
            placed.err().expect("the engine places no pair").role
        };
        let (roles, rows) = cache_trace::scope(true, async {
            let roles = [refused(&no_decode), refused(&no_prefill)];
            (roles, traced_rows())
        })
        .await;
        assert_eq!(roles, [WorkerRole::Decode, WorkerRole::Prefill]);
        assert_eq!(
            rows,
            [
                by_engine(names[0], "", &[decode]),
                by_engine(names[1], "", &[prefill]),
            ],
            "{names:?}"
        );
    }
}

#[tokio::test]
async fn a_traced_pair_the_engine_declined_records_the_side_its_refusal_names() {
    let (prefills, decode) = (["grpc://p:1", "grpc://p:2"], "grpc://d:1");
    let registry = pd_registry(&[
        (prefills[0], WorkerType::Prefill, None),
        (prefills[1], WorkerType::Prefill, None),
        (decode, WorkerType::Decode, None),
    ]);
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::ConsistentHashing,
        RoutingKeyOverrideConfig::default(),
    );
    let document = PolicySpec::pair_presets("consistent_hashing", "consistent_hashing");
    let spec = AppliedSpec::validate(&document.expect("the pair presets"));
    engine_on(&policies, spec.expect("a valid document"));
    for (number, role, pool) in [
        ("1", WorkerRole::Decode, &[decode][..]),
        ("2", WorkerRole::Prefill, &prefills[..]),
    ] {
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-target-worker", number.parse().expect("a value"));
        let (failure, rows) = cache_trace::scope(true, async {
            let inputs = PlacementInputs {
                headers: Some(&headers),
                ..Default::default()
            };
            let pairs = pairs_of(&registry, &policies);
            let stated = Stated::nothing;
            let placed = select_pair(
                &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
            );
            let failure = placed.err().expect("the number reaches nobody on a side");
            (failure, traced_rows())
        })
        .await;
        assert_eq!(failure.role, role, "number {number}");
        assert!(
            matches!(
                failure.verdict,
                PlacementFailure::PolicyDeclined("target-worker")
            ),
            "{:?}",
            failure.verdict
        );
        assert_eq!(
            rows,
            [by_engine("consistent_hashing", "", pool)],
            "number {number}"
        );
    }
}

#[tokio::test]
async fn a_traced_pair_whose_decision_the_engine_refuses_keeps_its_row() {
    let registry = one_pair();
    let policies = engine_registry();
    Refusing::Faulted.pair_on(&policies);
    let (failure, rows) = cache_trace::scope(true, async {
        let placed = pair_from(&registry, &policies);
        let failure = placed.err().expect("a refused decision places no pair");
        (failure, traced_rows())
    })
    .await;
    assert_eq!(failure.role, WorkerRole::Single);
    assert!(
        matches!(failure.verdict, PlacementFailure::DecisionFailed(_)),
        "{:?}",
        failure.verdict
    );
    assert_eq!(rows, [by_engine("round_robin", "", &["grpc://d:1"])]);
}

pub(crate) fn one_pair() -> WorkerRegistry {
    pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
    ])
}

pub(crate) fn hearing_pairs_on(policies: &PolicyRegistry, later: bool) -> Heard {
    hearing_pairs(policies, later, false)
}

pub(crate) fn hearing_pair_sides_on(policies: &PolicyRegistry) -> Heard {
    hearing_pairs(policies, false, true)
}

pub(crate) fn hearing_later_pair_sides_on(policies: &PolicyRegistry) -> Heard {
    hearing_pairs(policies, true, true)
}

pub(crate) fn heard_pair() -> (Heard, PlacedPair) {
    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pair_sides_on(&policies);
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    (heard, pair)
}

fn hearing_pairs(policies: &PolicyRegistry, later: bool, sides: bool) -> Heard {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    if later {
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    }
    hearing_under(policies, document, sides)
}

pub(crate) fn hearing_encode_on(policies: &PolicyRegistry) -> Heard {
    let document = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    hearing_under(policies, document.expect("the three sides' presets"), false)
}

fn hearing_under(policies: &PolicyRegistry, mut document: PolicySpec, sides: bool) -> Heard {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let hears = move || Hears {
        heard: Arc::clone(&kept),
        sides,
    };
    stages
        .scorer("hears", move || Box::new(hears()))
        .expect("a free name");
    document.generation = 1;
    let decode = document.profiles.get_mut("decode");
    let decode = decode.expect("the decode side's profile");
    decode.score = vec!["hears".into()];
    decode.pick = "best".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    engine_on(policies, spec.expect("the stages hold the scorer"));
    heard
}

pub(crate) fn keyed_pairs_on(policies: &PolicyRegistry) {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let mut source = KeySourceSpec::default();
    source.rid = true;
    document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
    let spec = AppliedSpec::validate(&document);
    engine_on(policies, spec.expect("a valid document"));
}

#[test]
fn the_engine_hears_each_side_of_a_placed_pair_by_that_sides_guard() {
    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, false);
    let said = || heard.lock().expect("the stage heard").clone();

    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    assert_eq!(
        (pair.prefill.url(), pair.decode.url()),
        ("grpc://p:1", "grpc://d:1")
    );
    assert_eq!(said(), ["issued", "issued"]);

    let prefill = pair.prefill.guard(Some("the route's own key"));
    assert_eq!(said()[2..], ["dispatched Prefill"]);
    let ahead = pair.decode.ahead(Some("the route's own key"));
    let counted = pair.decode.routing_key_inflight("the route's own key");
    assert_eq!((pair.decode.load(), counted), (1, 1));
    assert_eq!(
        said().len(),
        3,
        "a guard made ahead of its send says nothing"
    );
    let decode = pair.decode.sent(ahead);
    assert_eq!(pair.decode.load(), 1, "the send counts nothing more");
    assert_eq!(said()[3..], ["dispatched Decode"]);

    let workers = [&pair.prefill, &pair.decode].map(|side| Arc::clone(side.worker()));
    drop(pair);
    assert_eq!(said().len(), 4, "each side is with its guard");
    drop(prefill);
    assert_eq!(said()[4..], ["completed Cancelled"]);
    drop(decode);
    assert_eq!(said()[4..], ["completed Cancelled", "completed Cancelled"]);
    assert_eq!(workers.map(|worker| worker.load()), [0, 0]);
}

fn stock_pairs_on(policies: &PolicyRegistry) {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document);
    engine_on(policies, spec.expect("a valid document"));
}

#[test]
fn a_pair_the_engine_is_owed_nothing_of_keeps_no_side() {
    let registry = one_pair();
    let policies = engine_registry();
    stock_pairs_on(&policies);
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    assert_eq!(
        (pair.prefill.url(), pair.decode.url()),
        ("grpc://p:1", "grpc://d:1")
    );
    assert!(!pair.prefill.owed_behind_prefill() && !pair.decode.owed_behind_prefill());
    let prefill = pair.prefill.guard(Some("the route's own key"));
    let ahead = pair.decode.ahead(Some("the route's own key"));
    let decode = pair.decode.sent(ahead);
    assert_eq!((pair.prefill.load(), pair.decode.load()), (1, 1));
    drop((prefill, decode));
    assert_eq!((pair.prefill.load(), pair.decode.load()), (0, 0));

    let limit = || Stated::of_limit(Some(64));
    let pairs = pairs_of(&registry, &policies);
    let inputs = PlacementInputs::default();
    let stated = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, limit, None,
    );
    let stated = stated.expect("the engine places the pair");
    assert!(!stated.prefill.owed_behind_prefill(), "asked nothing again");
    assert_eq!(stated.decode.stated(), limit());
    assert!(
        stated.decode.owed_behind_prefill(),
        "what the request stated"
    );
    assert!(!stated.decode.keeps_side(), "and no side of the pair");
}

#[test]
fn a_pair_of_the_engine_that_no_guard_took_is_released_a_side_at_a_time() {
    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, false);
    let said = || heard.lock().expect("the stage heard").clone();

    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    drop(pair.decode.ahead(None));
    assert_eq!(pair.decode.load(), 0);
    assert_eq!(said(), ["issued", "issued"]);
    let PlacedPair {
        prefill, decode, ..
    } = pair;
    drop(decode);
    assert_eq!(said()[2..], ["released Abandoned"]);
    drop(prefill);
    assert_eq!(said()[2..], ["released Abandoned", "released Abandoned"]);
}

#[test]
fn a_pairs_decision_the_engine_refuses_is_written_at_warn() {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = test_subscriber(EventLines(tracing::Level::WARN, Arc::clone(&lines)));
    let registry = one_pair();
    let policies = engine_registry();
    Refusing::Faulted.pair_on(&policies);

    let failure = pair_from(&registry, &policies)
        .err()
        .expect("a refused decision places no pair");
    assert_eq!(failure.role, WorkerRole::Single);
    let refusal = match failure.verdict {
        PlacementFailure::DecisionFailed(refusal) => refusal,
        other => panic!("{other:?}"),
    };
    assert_eq!(refusal.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error::extract_error_code_from_response(&refusal),
        DECISION_FAILED_CODE
    );
    let lines = lines.lock().unwrap();
    let refused: Vec<_> = lines
        .iter()
        .filter(|line| line.contains("message=Grand Central refused a decision"))
        .collect();
    assert_eq!(refused.len(), 1, "{lines:?}");
    for expected in ["model_id=\"m\"", "refused=Faulted"] {
        assert!(
            refused[0].contains(expected),
            "{expected} missing from {:?}",
            refused[0]
        );
    }
}

#[test]
fn a_pair_whose_decode_is_picked_later_books_it_at_the_decodes_send() {
    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, true);
    let said = || heard.lock().expect("the stage heard").clone();

    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    assert_eq!(pair.decode.url(), "grpc://d:1");
    assert_eq!(said(), ["issued"], "the prefill alone is booked");
    let prefill = pair.prefill.guard(None);
    let ahead = pair.decode.ahead(None);
    drop(prefill);
    assert_eq!(said()[1..], ["dispatched Prefill"], "its end waits");
    let decode = pair.decode.sent(ahead);
    assert_eq!(
        said()[2..],
        ["issued", "dispatched Decode", "completed Cancelled"],
        "the decode is booked at its send, and the prefill's end follows"
    );
    drop(decode);
    assert_eq!(said()[5..], ["completed Cancelled"]);
}

#[test]
fn the_engines_pair_keeps_to_a_retrys_wire_and_to_its_routes_rule() {
    let grpc = ConnectionMode::Grpc;
    let registry = registry_of(&[
        ("grpc://p:1", WorkerType::Prefill, grpc, RuntimeType::Sglang),
        ("grpc://d:1", WorkerType::Decode, grpc, RuntimeType::Sglang),
        ("grpc://p:2", WorkerType::Prefill, grpc, RuntimeType::Vllm),
        ("grpc://d:2", WorkerType::Decode, grpc, RuntimeType::Vllm),
        ("grpc://d:3", WorkerType::Decode, grpc, RuntimeType::Vllm),
    ]);
    let policies = engine_registry();
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let spec = AppliedSpec::validate(&document.expect("the pair presets"));
    engine_on(&policies, spec.expect("a valid document"));
    let pairs = pairs_of(&registry, &policies);
    let pinned = WireConstraint {
        runtime: RuntimeType::Vllm,
        connection: grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let refuses_one = |worker: &dyn Worker| worker.url() != "grpc://d:2";
    let placed_over = |wire: Option<WireConstraint>, rule: Option<CandidateFilter<'_>>| {
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..12 {
            let inputs = PlacementInputs {
                candidate_filter: rule,
                ..Default::default()
            };
            let pair = select_pair(
                &registry,
                &policies,
                MODEL,
                &pairs,
                wire,
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let pair = pair.expect("a pair the request may use");
            seen.insert((pair.prefill.url().to_owned(), pair.decode.url().to_owned()));
        }
        seen.into_iter().collect::<Vec<_>>()
    };
    let pair = |prefill: &str, decode: &str| (prefill.to_owned(), decode.to_owned());

    assert_eq!(
        placed_over(Some(pinned), Some(&refuses_one)),
        [pair("grpc://p:2", "grpc://d:3")]
    );
    assert_eq!(
        placed_over(Some(pinned), None),
        [
            pair("grpc://p:2", "grpc://d:2"),
            pair("grpc://p:2", "grpc://d:3")
        ]
    );
    let unpinned = placed_over(None, Some(&refuses_one));
    assert!(
        unpinned.contains(&pair("grpc://p:1", "grpc://d:1")),
        "{unpinned:?}"
    );
    assert!(
        unpinned.iter().all(|(_, decode)| decode != "grpc://d:2"),
        "{unpinned:?}"
    );
}

#[test]
fn the_engines_pair_finds_the_one_decode_its_routes_rule_takes() {
    let grpc = ConnectionMode::Grpc;
    let side =
        |name: &str| -> Vec<String> { (0..13).map(|at| format!("grpc://{name}:{at}")).collect() };
    let (prefills, decodes) = (side("p"), side("d"));
    let mut workers: Vec<_> = prefills
        .iter()
        .map(|url| (url.as_str(), WorkerType::Prefill, grpc, RuntimeType::Sglang))
        .collect();
    workers.extend(
        decodes
            .iter()
            .map(|url| (url.as_str(), WorkerType::Decode, grpc, RuntimeType::Sglang)),
    );
    let registry = registry_of(&workers);
    let policies = engine_registry();
    let document = PolicySpec::pair_presets("passthrough", "passthrough");
    let spec = AppliedSpec::validate(&document.expect("the pair presets"));
    engine_on(&policies, spec.expect("a valid document"));
    let pairs = pairs_of(&registry, &policies);
    let (prefill, decode) = (&pairs.prefill[12], &pairs.decode_pool[12]);
    let takes = |worker: &dyn Worker| [prefill.url(), decode.url()].contains(&worker.url());
    let inputs = PlacementInputs {
        candidate_filter: Some(&takes),
        ..Default::default()
    };
    let pick = |limit: Option<&PrefillSelectionContext<'_>>| {
        select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            limit,
            inputs,
            Stated::nothing,
            None,
        )
    };
    let placed = pick(None).ok().map(|pair| pair.decode.url().to_owned());
    assert_eq!(placed.as_deref(), Some(decode.url()));

    let placed = || {
        let pair = pick(None).ok()?;
        Some((pair.prefill.url().to_owned(), pair.decode.url().to_owned()))
    };
    let expected = Some((prefill.url().to_owned(), decode.url().to_owned()));
    prefill.set_stall(Some(StallReason::Wedged));
    assert_eq!(placed(), expected);
    prefill.set_stall(None);
    decode.set_stall(Some(StallReason::Wedged));
    assert_eq!(placed(), expected);
    decode.set_stall(None);

    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    let refused = || {
        let mut failure = None;
        let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
            failure = pick(Some(limit)).err();
            PrefillAdmissionAttempt::<()>::Unavailable
        });
        assert!(runtime.block_on(asked).is_err());
        failure.map(|failure| (failure.role, failure.is_at_capacity()))
    };
    prefill.increment_load();
    assert_eq!(refused(), Some((WorkerRole::Prefill, true)));
    decode.set_status(WorkerStatus::NotReady);
    assert_eq!(refused(), Some((WorkerRole::Decode, false)));
}

#[test]
fn the_engine_steers_a_pair_to_the_overloaded_decode_its_rule_takes() {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("MooncakeConnector")),
    ]);
    let policies = engine_registry();
    stock_pairs_on(&policies);
    let d1 = registry.get_by_url("grpc://d:1").expect("registered");
    registry.set_worker_overloaded(&d1, true);
    let shedding = engine_registry();
    shedding_pair_engine_on(&shedding);
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let pick =
        |policies: &PolicyRegistry, refused: &str, limit: Option<&PrefillSelectionContext<'_>>| {
            let takes = |worker: &dyn Worker| worker.url() != refused;
            let inputs = PlacementInputs {
                candidate_filter: Some(&takes),
                ..Default::default()
            };
            let pairs = pairs_of(&registry, policies);
            let stated = Stated::nothing;
            let _guard = metrics::set_default_local_recorder(&recorder);
            select_pair(
                &registry, policies, MODEL, &pairs, None, limit, inputs, stated, None,
            )
        };
    let steered = pick(&policies, "grpc://d:2", None).ok();
    let decode = steered.map(|pair| pair.decode.url().to_owned());
    assert_eq!(decode.as_deref(), Some("grpc://d:1"));
    assert_eq!(overload_fallbacks(&handle.render()), 1);

    registry.set_overload_shed(true);
    let shed = pick(&shedding, "grpc://d:2", None).err();
    let shed = shed.map(|failure| failure.verdict);
    assert!(matches!(shed, Some(PlacementFailure::AllOverloaded(_))));
    assert_eq!(overload_fallbacks(&handle.render()), 1);
    registry.set_overload_shed(false);

    let p1 = registry.get_by_url("grpc://p:1").expect("registered");
    p1.increment_load();
    let admission = PrefillAdmission::new(1, 0, Duration::ZERO);
    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let mut failure = None;
    let asked = admission.admit(None, |limit: &PrefillSelectionContext<'_>| {
        failure = pick(&policies, "grpc://p:2", Some(limit)).err();
        PrefillAdmissionAttempt::<()>::Unavailable
    });
    assert!(runtime.expect("a runtime").block_on(asked).is_err());
    let refused = failure.map(|failure| (failure.role, failure.is_at_capacity()));
    assert_eq!(refused, Some((WorkerRole::Decode, false)));
    assert_eq!(overload_fallbacks(&handle.render()), 1);
}

fn a_pinned_pair_is_held(policies: &PolicyRegistry) {
    let grpc = ConnectionMode::Grpc;
    let side =
        |name: &str| -> Vec<String> { (0..13).map(|at| format!("grpc://{name}:{at}")).collect() };
    let (prefills, decodes) = (side("p"), side("d"));
    let mut workers = vec![
        ("grpc://pv:0", WorkerType::Prefill, grpc, RuntimeType::Vllm),
        ("grpc://dv:0", WorkerType::Decode, grpc, RuntimeType::Vllm),
    ];
    let on_wire = RuntimeType::Sglang;
    workers.extend(
        prefills
            .iter()
            .map(|url| (url.as_str(), WorkerType::Prefill, grpc, on_wire)),
    );
    workers.extend(
        decodes
            .iter()
            .map(|url| (url.as_str(), WorkerType::Decode, grpc, on_wire)),
    );
    let registry = registry_of(&workers);
    let pinned = WireConstraint {
        runtime: on_wire,
        connection: grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let taken = ["grpc://pv:0", "grpc://dv:0", "grpc://p:12", "grpc://d:12"];
    let takes = |worker: &dyn Worker| taken.contains(&worker.url());
    let inputs = PlacementInputs {
        candidate_filter: Some(&takes),
        ..Default::default()
    };
    let placed = {
        let pairs = pairs_of(&registry, policies);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..8 {
            let pair = select_pair(
                &registry,
                policies,
                MODEL,
                &pairs,
                Some(pinned),
                None,
                inputs,
                Stated::nothing,
                None,
            );
            let pair = pair.expect("the pair the rule takes on the wire");
            seen.insert((pair.prefill.url().to_owned(), pair.decode.url().to_owned()));
        }
        seen.into_iter().collect::<Vec<_>>()
    };
    let on_the_wire = [("grpc://p:12".to_owned(), "grpc://d:12".to_owned())];
    assert_eq!(placed, on_the_wire);
}

#[test]
fn a_pinned_pair_asked_again_is_held_to_its_wire_and_to_its_routes_rule() {
    a_pinned_pair_is_held(&placing("passthrough"));
}

#[test]
fn classic_a_pinned_pair_asked_again_is_held_to_its_wire_and_to_its_routes_rule() {
    a_pinned_pair_is_held(&PolicyRegistry::new(PolicyConfig::RoundRobin));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a guard is sent on the answer it was made ahead of")]
fn a_guard_sent_on_another_answer_stops_a_debug_build() {
    let registry = one_pair();
    let policies = placing("round_robin");
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    let ahead = pair.decode.ahead(None);
    drop(pair.prefill.sent(ahead));
}

#[test]
fn a_worker_handed_on_behind_its_guard_tells_the_engine_nothing() {
    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, false);
    let said = || heard.lock().expect("the stage heard").clone();
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    let guard = pair.prefill.guard(None);
    assert_eq!(said()[2..], ["dispatched Prefill"]);
    let worker = pair.prefill.into_guarded_worker();
    assert_eq!((worker.url(), worker.load()), ("grpc://p:1", 1));
    assert_eq!(said().len(), 3, "the hand-over says nothing");
    drop(guard);
    assert_eq!(said()[3..], ["completed Cancelled"]);
}

#[test]
fn classic_a_worker_is_handed_on_with_no_guard() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pair = pair_from(&registry, &policies).expect("a classic pair");
    assert_eq!(pair.prefill.into_guarded_worker().url(), "grpc://p:1");
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "a worker is handed on behind its guard")]
fn a_worker_handed_on_ahead_of_its_guard_stops_a_debug_build() {
    let registry = one_pair();
    let policies = engine_registry();
    let _heard = hearing_pairs_on(&policies, false);
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    drop(pair.prefill.into_guarded_worker());
}

fn a_pair_behind_its_prefill() -> (
    WorkerRegistry,
    PolicyRegistry,
    Heard,
    PlacedPair,
    WorkerLoadGuard,
) {
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, true);
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    assert!(
        pair.decode.owed_behind_prefill(),
        "a route holds the engine's decode for its ask and its send"
    );
    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(Some("key"));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Prefill"],
        "the prefill's end waits for the decode's word"
    );
    (registry, policies, heard, pair, ahead)
}

fn asked_again(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    rule: Option<CandidateFilter<'_>>,
    pair: &PlacedPair,
    ahead: WorkerLoadGuard,
) -> (Option<Placed>, WorkerLoadGuard) {
    let pairs = || pairs_of(registry, policies);
    asked_again_over(registry, policies, &pairs, rule, pair, ahead)
}

fn asked_again_over(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pairs: PairsAgain<'_>,
    rule: Option<CandidateFilter<'_>>,
    pair: &PlacedPair,
    ahead: WorkerLoadGuard,
) -> (Option<Placed>, WorkerLoadGuard) {
    let inputs = PlacementInputs {
        candidate_filter: rule,
        ..Default::default()
    };
    decode_again(
        registry,
        policies,
        MODEL,
        pairs,
        None,
        inputs,
        &pair.decode,
        ahead,
        false,
    )
}

#[test]
fn a_decode_asked_again_moves_the_request_and_its_guard_to_the_decode_the_engine_takes() {
    let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
    let said = || heard.lock().expect("the stage heard").clone();
    let first = Arc::clone(pair.decode.worker());
    first.set_status(WorkerStatus::NotReady);

    let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
    let moved = moved.expect("the decode moved");
    assert_ne!(moved.url(), first.url());
    assert_eq!((first.load(), moved.load()), (0, 1));
    assert_eq!(
        (
            first.routing_key_inflight("key"),
            moved.routing_key_inflight("key")
        ),
        (0, 1)
    );
    assert_eq!(said()[2..], ["issued", "completed Cancelled"]);

    let guard = moved.sent(guard);
    assert_eq!(said()[4..], ["dispatched Decode"]);
    drop(pair);
    assert_eq!(said().len(), 5, "the first decode's answer says nothing");
    drop(guard);
    assert_eq!(said()[5..], ["completed Cancelled"]);
    assert_eq!(moved.load(), 0);
}

#[test]
fn a_decode_asked_again_that_takes_no_other_worker_leaves_the_first_standing() {
    let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
    let said = || heard.lock().expect("the stage heard").clone();
    for worker in &registry.get_all() {
        let decode = *worker.worker_type() == WorkerType::Decode;
        if decode && worker.url() != pair.decode.url() {
            worker.set_status(WorkerStatus::NotReady);
        }
    }
    let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
    assert!(moved.is_none());
    assert!(guard.counts(pair.decode.worker()));
    assert_eq!(said()[2..], ["issued", "completed Cancelled"]);
    let guard = pair.decode.sent(guard);
    assert_eq!(said()[4..], ["dispatched Decode"]);
    drop(guard);
    assert_eq!(said()[5..], ["completed Cancelled"]);

    let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
    let said = || heard.lock().expect("the stage heard").clone();
    let nobody = |_: &dyn Worker| false;
    let (moved, guard) = asked_again(&registry, &policies, Some(&nobody), &pair, ahead);
    assert!(moved.is_none());
    assert!(guard.counts(pair.decode.worker()));
    let before = said().len();
    let guard = pair.decode.sent(guard);
    let told = said()[before..].to_vec();
    assert!(
        told.contains(&"dispatched Decode".to_owned()),
        "the first decision's decode is booked at its send: {told:?}"
    );
    drop(guard);

    let (registry, policies, heard, pair, ahead) = a_pair_behind_its_prefill();
    let sent = pair.decode.sent(ahead);
    let before = heard.lock().expect("the stage heard").len();
    let unread: PairsAgain<'_> = &|| panic!("a sent decode reads no pair index");
    let inputs = PlacementInputs::default();
    let (moved, guard) = decode_again(
        &registry,
        &policies,
        MODEL,
        unread,
        None,
        inputs,
        &pair.decode,
        sent,
        false,
    );
    assert!(moved.is_none());
    assert!(guard.counts(pair.decode.worker()));
    assert_eq!(heard.lock().expect("the stage heard").len(), before);
    drop(guard);
}

#[test]
fn a_pairs_second_ask_reads_the_output_limit_its_first_decision_stated() {
    let stated = || Stated::of_limit(Some(64));
    let inputs = PlacementInputs::default();

    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, false);
    let pairs = pairs_of(&registry, &policies);
    let pair = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    drop(pair.expect("the engine places the pair"));
    assert_eq!(
        heard.lock().expect("the stage heard")[..2],
        ["limit 64", "issued"]
    );

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, true);
    let said = || heard.lock().expect("the stage heard").clone();
    let pairs = pairs_of(&registry, &policies);
    let pair = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    let pair = pair.expect("the engine places the pair");
    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(None);
    assert_eq!(said(), ["limit 64", "issued", "dispatched Prefill"]);

    let (_moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
    assert_eq!(said()[3..5], ["limit 64", "issued"]);
    drop(guard);
}

#[test]
fn a_pairs_decode_keeps_what_its_request_stated_through_a_move() {
    let stated = || Stated::of_limit(Some(64));
    let fleet = || {
        pd_registry(&[
            ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
            ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
            ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
        ])
    };
    let inputs = PlacementInputs::default();

    let registry = fleet();
    let policies = engine_registry();
    let _heard = hearing_pairs_on(&policies, true);
    let pairs = pairs_of(&registry, &policies);
    let pair = select_pair(
        &registry, &policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    let pair = pair.expect("the engine places the pair");
    assert_eq!(pair.prefill.stated(), Stated::nothing());
    assert_eq!(pair.decode.stated(), stated());

    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(None);
    pair.decode.worker().set_status(WorkerStatus::NotReady);
    let (moved, guard) = asked_again(&registry, &policies, None, &pair, ahead);
    let moved = moved.expect("the decode moved");
    assert_ne!(moved.url(), pair.decode.url());
    assert_eq!(moved.stated(), stated());
    drop(guard);
}

#[test]
fn classic_a_pair_keeps_nothing_its_request_stated() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pair = select_pair(
        &registry,
        &policies,
        MODEL,
        &pairs_of(&registry, &policies),
        None,
        None,
        PlacementInputs::default(),
        || Stated::of_limit(Some(64)),
        None,
    );
    let pair = pair.expect("a classic pair");
    assert_eq!(pair.prefill.stated(), Stated::nothing());
    assert_eq!(pair.decode.stated(), Stated::nothing());
}

#[test]
fn classic_a_decode_asked_again_reads_no_pair_index() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let pair = pair_from(&registry, &policies).expect("a classic pair");
    assert!(
        !pair.decode.owed_behind_prefill(),
        "a classic decode is owed no ask and no send of its own"
    );
    let ahead = pair.decode.ahead(None);
    let unread: PairsAgain<'_> = &|| panic!("a classic pair reads no pair index");
    let inputs = PlacementInputs::default();
    let (moved, guard) = decode_again(
        &registry,
        &policies,
        MODEL,
        unread,
        None,
        inputs,
        &pair.decode,
        ahead,
        false,
    );
    assert!(moved.is_none());
    assert!(guard.counts(pair.decode.worker()));
    assert_eq!(pair.decode.load(), 1);
    drop(guard);
    assert_eq!(pair.decode.load(), 0);
}

#[test]
fn a_decode_booked_with_its_prefill_answers_the_ask_as_the_first_decode_standing() {
    let reads = std::cell::Cell::new(0_usize);
    let asked = |registry: &WorkerRegistry, policies: &PolicyRegistry, pair: &PlacedPair, ahead| {
        let counted = || {
            reads.set(reads.get() + 1);
            pairs_of(registry, policies)
        };
        asked_again_over(registry, policies, &counted, None, pair, ahead)
    };

    let registry = one_pair();
    let policies = engine_registry();
    let heard = hearing_pairs_on(&policies, false);
    let said = || heard.lock().expect("the stage heard").clone();
    let pair = pair_from(&registry, &policies).expect("the engine places the pair");
    drop(pair.prefill.guard(None));
    let ahead = pair.decode.ahead(None);
    assert_eq!(
        said(),
        [
            "issued",
            "issued",
            "dispatched Prefill",
            "completed Cancelled"
        ]
    );

    let (moved, guard) = asked(&registry, &policies, &pair, ahead);
    assert!(moved.is_none());
    assert!(guard.counts(pair.decode.worker()));
    assert_eq!(said().len(), 4, "the ask says nothing");
    assert_eq!(reads.get(), 0, "no request is stated for this decode");

    let guard = pair.decode.sent(guard);
    assert_eq!(said()[4..], ["dispatched Decode"]);
    drop(guard);
    assert_eq!(said()[5..], ["completed Cancelled"]);
    assert_eq!(pair.decode.load(), 0);

    let (registry, policies, _heard, pair, ahead) = a_pair_behind_its_prefill();
    let (_moved, guard) = asked(&registry, &policies, &pair, ahead);
    assert_eq!(reads.get(), 1, "the one request reads the pair index");
    drop(guard);
}

#[test]
fn a_later_decode_under_a_sessions_rule_beside_a_match_finds_its_requests_binding() {
    fn inputs_of<'a>(tokens: &'a [u32], headers: &'a HeaderMap) -> PlacementInputs<'a> {
        PlacementInputs {
            tokens: Some(tokens),
            headers: Some(headers),
            ..Default::default()
        }
    }

    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let mut long = document.bindings[0].clone();
    let sized = serde_json::json!({"min": 8});
    long.matcher.prompt_tokens = serde_json::from_value(sized).expect("a size's bounds");
    let rule = r#"{"inflight_cap":65535}"#;
    let rule = serde_json::from_str(rule).expect("a sessions rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document.bindings[0].sessions = Some("sticky".to_owned());
    document.bindings.insert(0, long);
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(
        &policies,
        spec.expect("the gateway's check takes the rule on a pair's binding"),
    );

    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let worker = |url: &str| registry.get_by_url(url).expect("registered");
    let (named, other) = (worker("grpc://d:1"), worker("grpc://d:2"));
    let mut session = HeaderMap::new();
    session.insert("x-talk", "s-1".parse().expect("a header value"));
    let (long, short): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..4).collect());
    let placed = |tokens: &[u32]| {
        let pairs = pairs_of(&registry, &policies);
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs_of(tokens, &session),
            Stated::nothing,
            None,
        );
        pair.expect("the engine places the pair")
    };
    let again = |tokens: &[u32], pair: &PlacedPair, ahead: WorkerLoadGuard| {
        let pairs = || pairs_of(&registry, &policies);
        decode_again(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            inputs_of(tokens, &session),
            &pair.decode,
            ahead,
            false,
        )
    };

    other.increment_load();
    let first = placed(&short);
    assert_eq!(first.decode.url(), "grpc://d:1");
    drop(first.prefill.guard(None));
    let ahead = first.decode.ahead(None);
    let (moved, guard) = again(&short, &first, ahead);
    assert!(moved.is_none(), "the session's first decode stands");
    drop(first.decode.sent(guard));
    other.decrement_load();

    for (tokens, moves) in [(&short, None), (&long, Some("grpc://d:2"))] {
        let size = tokens.len();
        other.increment_load();
        let pair = placed(tokens);
        assert_eq!(pair.decode.url(), "grpc://d:1", "{size} token ids");
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        other.decrement_load();
        named.increment_load();
        let (moved, guard) = again(tokens, &pair, ahead);
        let moved_to = moved.as_ref().map(|decode| decode.url().to_owned());
        assert_eq!(moved_to.as_deref(), moves, "{size} token ids");
        let decode = moved.as_ref().unwrap_or(&pair.decode);
        drop(decode.sent(guard));
        named.decrement_load();
    }
}

fn talking(own: Option<&str>, key: Option<&str>) -> HeaderMap {
    let own_name = OWN_REQUEST_ID.as_str();
    let mut headers = HeaderMap::new();
    for (name, value) in [(own_name, own), ("x-talk", key)] {
        if let Some(value) = value {
            let name = HeaderName::try_from(name).expect("a header name");
            headers.insert(name, value.parse().expect("a header value"));
        }
    }
    headers
}

fn under_a_rule(mut document: PolicySpec, issues: bool) -> PolicySpec {
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::json!({"issue_session_id": issues});
    let rule = serde_json::from_value(rule).expect("a rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document.bindings[0].sessions = Some("sticky".to_owned());
    document
}

#[test]
fn a_gateway_issues_a_request_that_brings_no_key_one_session_id() {
    let gateway = |issues: bool| {
        let preset = PolicySpec::preset("round_robin").expect("a preset");
        let document = under_a_rule(preset, issues);
        let policies = supplied_with(&document, false);
        let settings = RouterConfig::default();
        let spec = settings.hosted_policy(&document, &settings.stage_table(None));
        engine_on(&policies, spec.expect("the gateway's check takes the word"));
        policies
    };
    let registry = http_registry(&["http://h:1", "http://h:2", "http://h:3", "http://h:4"]);
    let request = talking;
    let placed = |policies: &PolicyRegistry, headers: &HeaderMap, tried: &[String]| {
        let inputs = PlacementInputs {
            headers: Some(headers),
            tried,
            ..Default::default()
        };
        answered(&registry, policies, inputs)
    };
    let sent = |placed: Placed| {
        let url = placed.worker().url().to_owned();
        drop(placed.into_guard(None));
        url
    };

    let policies = gateway(true);
    let first = placed(&policies, &request(Some("req-1"), None), &[]);
    let id = first.issued_session().expect("an id is issued").to_owned();
    let hex = |byte: u8| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte);
    assert!(id.len() == 32 && id.bytes().all(hex), "{id}");
    assert_eq!(first.issued_session_header(), Some("x-talk"));
    let mut response = request(None, Some("an-upstream's"));
    insert_issued_session(&mut response, &first);
    let shown = response.get("x-talk").and_then(|value| value.to_str().ok());
    assert_eq!(shown, Some(id.as_str()));
    let owner = sent(first);
    for turn in 0..4 {
        let back = placed(&policies, &request(Some("req-2"), Some(&id)), &[]);
        assert_eq!(back.issued_session(), None, "turn {turn}");
        assert_eq!(sent(back), owner, "turn {turn}");
    }
    let attempt = placed(&policies, &request(Some("req-3"), None), &[]);
    let other = attempt
        .issued_session()
        .expect("an id is issued")
        .to_owned();
    assert_ne!(other, id);
    let tried = [sent(attempt)];
    let retry = placed(&policies, &request(Some("req-3"), None), &tried);
    assert_eq!(retry.issued_session(), Some(other.as_str()));
    drop(sent(retry));
    let bare = placed(&policies, &request(None, None), &[]);
    assert_eq!(bare.issued_session(), None);
    drop(sent(bare));
    let stated = request(Some("req-4"), None);
    let inputs = PlacementInputs {
        headers: Some(&stated),
        ..Default::default()
    };
    let own = OwnPlacer(policies.engine());
    let pool = RoutingPool::HttpRegular;
    let nothing = Stated::nothing;
    let setup =
        own.select_single_uncounted(&registry, &policies, MODEL, pool, inputs, nothing, None);
    let setup = setup.expect("an engine").expect("a worker");
    assert_eq!(setup.issued_session(), None);
    drop(sent(setup));
    let policies = gateway(false);
    let plain = placed(&policies, &request(Some("req-1"), None), &[]);
    assert_eq!(plain.issued_session(), None);
    assert_eq!(plain.issued_session_header(), None);
    let mut response = HeaderMap::new();
    insert_issued_session(&mut response, &plain);
    assert!(response.is_empty());
}

#[test]
fn classic_issues_no_session_id() {
    let registry = http_registry(&["http://h:1", "http://h:2"]);
    let headers = talking(Some("req-1"), None);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let plain = answered(&registry, &policies, with_headers(&headers));
    assert_eq!(plain.issued_session(), None);
    let mut response = HeaderMap::new();
    insert_issued_session(&mut response, &plain);
    assert!(response.is_empty());
}

#[test]
fn a_gateway_says_a_pairs_issued_session_id_on_the_decodes_answer() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let document = under_a_rule(presets, true);
    let policies = supplied_with(&document, true);
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(
        &policies,
        spec.expect("the gateway's check takes the word on a pair's binding"),
    );
    let registry = pd_registry(&[
        ("grpc://p:1", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://p:2", WorkerType::Prefill, Some("NixlConnector")),
        ("grpc://d:1", WorkerType::Decode, Some("NixlConnector")),
        ("grpc://d:2", WorkerType::Decode, Some("NixlConnector")),
    ]);
    let placed = |headers: &HeaderMap| {
        let pairs = pairs_of(&registry, &policies);
        let inputs = PlacementInputs {
            headers: Some(headers),
            ..Default::default()
        };
        let pair = select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            None,
        );
        pair.expect("the engine places the pair")
    };
    let sent = |pair: PlacedPair| {
        let urls = [&pair.prefill, &pair.decode].map(|side| side.worker().url().to_owned());
        drop(pair.prefill.guard(None));
        let ahead = pair.decode.ahead(None);
        drop(pair.decode.sent(ahead));
        urls
    };

    let first = placed(&talking(Some("req-1"), None));
    let id = first.decode.issued_session().expect("an id is issued");
    let id = id.to_owned();
    assert_eq!(first.decode.issued_session_header(), Some("x-talk"));
    assert_eq!(first.prefill.issued_session(), None);
    let issued = issued_session_header(&first.decode).expect("the response's header");
    assert_eq!(
        (issued.0.as_str(), issued.1.to_str().ok()),
        ("x-talk", Some(id.as_str()))
    );
    let owners = sent(first);
    for turn in 0..4 {
        let back = placed(&talking(Some("req-2"), Some(&id)));
        assert_eq!(back.decode.issued_session(), None, "turn {turn}");
        assert_eq!(sent(back), owners, "turn {turn}");
    }
}

#[test]
fn a_wire_pinned_retry_reads_the_snapshots_list() {
    let registry = registry_with(&[
        ("grpc://a:1", ConnectionMode::Grpc, RuntimeType::Sglang),
        ("grpc://b:1", ConnectionMode::Grpc, RuntimeType::Vllm),
        ("grpc://c:1", ConnectionMode::Grpc, RuntimeType::Sglang),
    ]);
    let wire = Some(WireConstraint {
        runtime: RuntimeType::Sglang,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    });
    let read = || candidates(&registry, MODEL, RoutingPool::GrpcPipelineRegular, wire);
    let (first, second) = (read(), read());
    let first = first.shared().expect("the snapshot's own list");
    assert!(Arc::ptr_eq(first, second.shared().expect("the same list")));
    let urls: Vec<_> = first.iter().map(|worker| worker.url()).collect();
    assert_eq!(
        urls,
        ["grpc://a:1", "grpc://c:1"],
        "the pool's part on the wire"
    );
}

#[test]
fn with_pair_request_forwards_the_snapshots_prepared_input_bit() {
    use smg_grand_central::{
        engine::{WorkerId, WorkerLists},
        store::{EncodeHandoff, EncodeOffer},
    };

    for prepared in [false, true] {
        let registry = WorkerRegistry::new();
        let encoder = BasicWorkerBuilder::new("grpc://e:1")
            .worker_type(WorkerType::Encode)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .model(ModelCard::new(MODEL))
            .build();
        registry.register(Arc::new(encoder)).unwrap();
        registry
            .register(Arc::new(pd_worker(
                "grpc://p:1",
                WorkerType::Prefill,
                Some("NixlConnector"),
            )))
            .unwrap();
        registry
            .register(Arc::new(pd_worker(
                "grpc://d:1",
                WorkerType::Decode,
                Some("NixlConnector"),
            )))
            .unwrap();
        let policies = engine_registry();
        let mut document =
            PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").unwrap();
        document.generation = 1;
        engine_on(&policies, AppliedSpec::validate(&document).unwrap());
        let engine = policies.engine().expect("the engine is on");
        let snap = registry.get_routing_snapshot(MODEL);
        let pairs = pairs_of(&registry, &policies);
        let columns = snap.encode_columns(false, false, |_| {
            let mut of = EncodeOffer::default();
            of.handoff = if prepared {
                EncodeHandoff::PreparedInput
            } else {
                EncodeHandoff::Rendezvous
            };
            of
        });
        let encode = EncodeAsk {
            retained: prepared.then_some([0, 0]),
            generation: &snap,
            columns,
            items: EncodeItems::default(),
            media: MediaCounts::default(),
            references: References::None,
            kept: None,
        };
        let seen = with_pair_request(
            engine,
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            None,
            PlacementInputs {
                tried: &["grpc://gone:1".into()],
                ..Default::default()
            },
            Stated::nothing(),
            Some(encode),
            |request| match request.lists {
                WorkerLists::Encode(lists) => {
                    if prepared {
                        assert_eq!(request.tried, [WorkerId::from_address("grpc://gone:1")]);
                        assert!(lists.encoders_stalled.is_empty());
                    }
                    lists.prepared_input
                }
                _ => panic!("expected encode lists"),
            },
            no_id,
        );
        assert_eq!(seen, prepared, "prepared={prepared}");
    }
}

#[tokio::test]
async fn with_copy_request_wire_selects_grpc_regular_pool_over_canonical_snapshot() {
    use smg_grand_central::{
        document::PolicySpec,
        engine::{ShedReason, Unplaced},
    };
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

    let registry = Arc::new(WorkerRegistry::new());
    let http_w = BasicWorkerBuilder::new("http://h:8000")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    let grpc_w = BasicWorkerBuilder::new("grpc://g:50051")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    registry.register_or_replace(Arc::new(http_w));
    registry.register_or_replace(Arc::new(grpc_w));

    let doc: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "bindings": [{ "profile": "p" }]
    }))
    .expect("spec");
    let engine = hold::engine_under(&registry, &doc);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);

    let wire = |runtime| WireConstraint {
        runtime,
        connection: ConnectionMode::Grpc,
        requires_media_refs: false,
        pipeline: PipelinePin::Any,
        hints: false,
        detail: false,
    };
    let grpc_list = registry.get_canonical_routing_snapshot(MODEL);
    let grpc_pick = with_copy_request(
        engine,
        &grpc_list,
        &policies,
        (MODEL, Some(wire(RuntimeType::Vllm))),
        &PlacementInputs::default(),
        Stated::nothing(),
        |request| Placed::try_from(engine.place(request).expect("grpc copy pick")).expect("placed"),
    );
    assert_eq!(grpc_pick.worker().url(), "grpc://g:50051");

    // Forwarded WireConstraint must reject a mismatched runtime on the same gRPC snapshot.
    let mismatched = with_copy_request(
        engine,
        &grpc_list,
        &policies,
        (MODEL, Some(wire(RuntimeType::Sglang))),
        &PlacementInputs::default(),
        Stated::nothing(),
        |request| engine.place(request).map(|_| ()),
    );
    assert!(
        matches!(
            mismatched,
            Err(Unplaced::Shed {
                reason: ShedReason::NoEndpoints,
                ..
            })
        ),
        "mismatched runtime wire must shed rather than select vLLM worker: {mismatched:?}"
    );

    let http_list = registry.get_routing_snapshot(MODEL);
    let http_pick = with_copy_request(
        engine,
        &http_list,
        &policies,
        (MODEL, None),
        &PlacementInputs::default(),
        Stated::nothing(),
        |request| Placed::try_from(engine.place(request).expect("http copy pick")).expect("placed"),
    );
    assert_eq!(http_pick.worker().url(), "http://h:8000");
}
