//! The gateway hands the engine the regular single lists of the routers that registered.

use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_grand_central::{
    document::PolicySpec,
    engine::{DecisionEngine, InProcess},
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    load::state::{one_rank_load_reqs_only, TestFeed},
    registry::WorkerId,
    test_support::no_health_check,
};

use super::{super::*, StubRouter};
use crate::{
    config::{
        types::{PolicyConfig, RouterConfig},
        RoutingMode,
    },
    routers::{
        common::placement::{
            self,
            hold::{engine_under, holding_spec, holding_spec_by},
            PlacementInputs, RequestHold, Stated,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "m";

fn reg(
    registry: &WorkerRegistry,
    url: &str,
    mode: ConnectionMode,
    role: WorkerType,
    card: ModelCard,
) -> WorkerId {
    let built = BasicWorkerBuilder::new(url)
        .connection_mode(mode)
        .worker_type(role)
        .runtime_type(RuntimeType::Sglang)
        .models(vec![card])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    registry.register(Arc::new(built)).expect("a free address")
}

fn holding_by_load(size: u16) -> PolicySpec {
    serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"single":[{{"limit":1,
                    "metrics":[{{"name":"load.queued"}},{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":{size},"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
    ))
    .expect("a policy document")
}

fn hosted(
    registry: &Arc<WorkerRegistry>,
    document: &PolicySpec,
    reports: &[(&str, i32)],
) -> (Arc<PolicyRegistry>, &'static InProcess, TestFeed) {
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let engine = engine_under(registry, document);
    policies.set_engine(engine);
    let feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("a feed channel")));
    let loads: HashMap<_, _> = reports
        .iter()
        .map(|&(url, q)| (url.to_owned(), one_rank_load_reqs_only(q, 0.0, 0.0)))
        .collect();
    feed.publish(&loads);
    (policies, engine, feed)
}

fn counted(engine: &InProcess) -> Vec<(String, u32)> {
    let mut rows = Vec::new();
    engine.admission_load_limits(|row| {
        if row.workers > 0 {
            rows.push((row.model.to_owned(), row.workers));
        }
    });
    rows
}

fn ask(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    pool: RoutingPool,
    hold: Option<&RequestHold>,
) -> Option<placement::Placed> {
    let inputs = PlacementInputs {
        hold,
        prefill_only: pool == RoutingPool::HttpPrefill,
        ..Default::default()
    };
    placement::select_single(
        registry,
        policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing,
    )
    .ok()
}

/// Real `Gateway::from_config` wiring: a held request stays held across a worker leave and across
/// a policy reload (past the 1 s upkeep check), and takes a joining worker with room.
#[tokio::test]
async fn from_config_keeps_a_held_request_across_leave_and_reload_and_places_on_join() {
    let first = holding_spec(60_000, false);
    let mut router_config = RouterConfig {
        grand_central: true,
        policy_spec: Some(first.clone()),
        ..RouterConfig::default()
    };
    router_config.mode = RoutingMode::Regular {
        worker_urls: Vec::new(),
    };
    let app = Arc::new(
        AppContext::from_config(router_config.clone(), 60, None, None)
            .await
            .expect("app context"),
    );
    let _gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &app)
        .await
        .expect("gateway");

    let (wreg, pol) = (&app.worker_registry, &app.policy_registry);
    let (http, regular) = (ConnectionMode::Http, WorkerType::Regular);
    let _id_a = reg(
        wreg,
        "http://127.0.0.1:9101",
        http,
        regular,
        ModelCard::new(MODEL),
    );
    let id_b = reg(
        wreg,
        "http://127.0.0.1:9102",
        http,
        regular,
        ModelCard::new(MODEL),
    );
    tokio::task::yield_now().await;

    let guard_a = ask(wreg, pol, RoutingPool::HttpRegular, None)
        .expect("room on a")
        .into_guard(None);
    let guard_b = ask(wreg, pol, RoutingPool::HttpRegular, None)
        .expect("room on b")
        .into_guard(None);

    let hold = RequestHold::default();
    assert!(ask(wreg, pol, RoutingPool::HttpRegular, Some(&hold)).is_none());
    let wait = placement::turn(hold, pol).expect("the request waits");
    tokio::pin!(wait);

    wreg.remove(&id_b).expect("worker b leaves");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "the request waits on across the leave");

    let mut second = first;
    second.generation = 2;
    let cfg = RouterConfig::default();
    let applied = cfg
        .hosted_policy(&second, &cfg.stage_table(None))
        .expect("a valid later policy");
    pol.engine()
        .expect("engine")
        .apply(applied)
        .expect("policy reload");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "the request waits on across the reload");

    let _id_c = reg(
        wreg,
        "http://127.0.0.1:9103",
        http,
        regular,
        ModelCard::new(MODEL),
    );
    let hold = tokio::time::timeout(Duration::from_millis(500), &mut wait)
        .await
        .expect("placed on the joining worker")
        .expect("a turn");
    assert!(ask(wreg, pol, RoutingPool::HttpRegular, Some(&hold)).is_some());
    drop((guard_a, guard_b));
}

#[tokio::test(start_paused = true)]
async fn a_quiet_fleet_keeps_gauges_across_leave_and_join_and_places_on_join_event() {
    let registry = Arc::new(WorkerRegistry::new());
    let (a, b, c) = (
        "http://127.0.0.1:9201",
        "http://127.0.0.1:9202",
        "http://127.0.0.1:9203",
    );
    let (http, regular) = (ConnectionMode::Http, WorkerType::Regular);
    let _id_a = reg(&registry, a, http, regular, ModelCard::new(MODEL));
    let id_b = reg(&registry, b, http, regular, ModelCard::new(MODEL));
    let (policies, engine, _feed) = hosted(
        &registry,
        &holding_spec_by(true, 60_000, false),
        &[(a, 0), (b, 0), (c, 0)],
    );
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    drop(ask(&registry, &policies, RoutingPool::HttpRegular, None).expect("warm"));
    assert_eq!(counted(engine), [(MODEL.to_owned(), 2)]);

    registry.remove(&id_b).unwrap();
    engine.sweep(Instant::now());
    assert_eq!(counted(engine), [(MODEL.to_owned(), 1)]);

    // Fill worker a, hold a request, then join idle worker c: the join event turns it ahead of 1 s.
    let guard_a = ask(&registry, &policies, RoutingPool::HttpRegular, None)
        .expect("room on a")
        .into_guard(None);
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpRegular, Some(&hold)).is_none());
    let wait = placement::turn(hold, &policies).expect("waits");
    tokio::pin!(wait);

    let _id_c = reg(&registry, c, http, regular, ModelCard::new(MODEL));
    let hold = tokio::time::timeout(Duration::from_millis(50), &mut wait)
        .await
        .expect("placed at the join event, ahead of the 1 s upkeep")
        .expect("a turn");
    assert!(ask(&registry, &policies, RoutingPool::HttpRegular, Some(&hold)).is_some());
    assert_eq!(counted(engine), [(MODEL.to_owned(), 2)]);
    drop(guard_a);
}

/// Only routers that registered lend lists (failed starts in IGW lend none); pair routers hand
/// pools (none for a regular-only model), provider routers hand none, and aliases hand none.
#[tokio::test(start_paused = true)]
async fn only_registered_routers_hand_matching_lists_and_aliases_hand_none() {
    assert_eq!(
        ROUTER_FAMILIES[GRPC_EPD_FAMILY].router,
        router_ids::GRPC_EPD
    );
    assert_eq!(ROUTER_FAMILIES[GRPC_PD_FAMILY].router, router_ids::GRPC_PD);
    assert_eq!(ROUTER_FAMILIES[HTTP_PD_FAMILY].router, router_ids::HTTP_PD);
    assert_eq!(
        ROUTER_FAMILIES[GRPC_REGULAR_FAMILY].router,
        router_ids::GRPC_REGULAR
    );
    assert_eq!(
        ROUTER_FAMILIES[HTTP_REGULAR_FAMILY].router,
        router_ids::HTTP_REGULAR
    );

    let registry = Arc::new(WorkerRegistry::new());
    let (http_url, grpc_url) = ("http://127.0.0.1:9301", "grpc://127.0.0.1:9302");
    let http_id = reg(
        &registry,
        http_url,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let _grpc_id = reg(
        &registry,
        grpc_url,
        ConnectionMode::Grpc,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let (policies, engine, _feed) = hosted(
        &registry,
        &holding_by_load(8),
        &[(http_url, 10), (grpc_url, 0)],
    );
    let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.enable_igw = true;
    gateway.try_register(
        router_ids::HTTP_REGULAR,
        "HTTP Regular",
        Ok(Box::new(StubRouter)),
    );
    gateway.try_register(
        router_ids::GRPC_REGULAR,
        "gRPC Regular",
        Err("init failed".to_owned()),
    );
    assert!(gateway.single_lists().hands_pools());
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let mut waits: Vec<Pin<Box<dyn Future<Output = _>>>> = Vec::new();
    for _ in 0..4 {
        let hold = RequestHold::default();
        assert!(ask(&registry, &policies, RoutingPool::HttpRegular, Some(&hold)).is_none());
        waits.push(Box::pin(placement::turn(hold, &policies).expect("waits")));
    }

    registry.publish_again();
    engine.sweep(Instant::now());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        waits
            .iter_mut()
            .all(|wait| wait.as_mut().poll(&mut cx).is_pending()),
        "an unmounted gRPC router's idle worker must not release held HTTP requests"
    );
    assert_eq!(counted(engine), [(MODEL.to_owned(), 1)]);

    // `GRPC_REGULAR` alone hands `GrpcPipelineRegular`; both regular routers hand per-model single
    // pools and withhold ambiguous models served by both transports.
    let grpc_only = Gateway::new(Arc::clone(&registry));
    grpc_only.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));
    assert!(grpc_only.single_lists().hands_pools());
    let snap = registry.get_canonical_routing_snapshot(MODEL);
    let mut handed = Vec::new();
    grpc_only
        .single_lists()
        .pools_of(MODEL, &mut |phase, lists| {
            assert_eq!(lists.len(), 1);
            assert!(Arc::ptr_eq(
                lists[0].workers,
                snap.pool(RoutingPool::GrpcPipelineRegular)
            ));
            handed.push(phase);
        });
    assert_eq!(handed, [Phase::Single]);
    drop(snap);

    let both = Gateway::new(Arc::clone(&registry));
    both.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    both.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));
    assert!(both.single_lists().hands_pools());
    both.single_lists().pools_of(MODEL, &mut |phase, _| {
        panic!("mixed model handed {phase:?}")
    });
    let m_http = reg(
        &registry,
        "http://127.0.0.1:9304",
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new("http-only"),
    );
    let m_grpc = reg(
        &registry,
        "grpc://127.0.0.1:9305",
        ConnectionMode::Grpc,
        WorkerType::Regular,
        ModelCard::new("grpc-only"),
    );
    for (name, pool) in [
        ("http-only", RoutingPool::HttpRegular),
        ("grpc-only", RoutingPool::GrpcPipelineRegular),
    ] {
        let snap = registry.get_canonical_routing_snapshot(name);
        let mut seen = 0usize;
        both.single_lists().pools_of(name, &mut |phase, lists| {
            assert_eq!((phase, lists.len()), (Phase::Single, 1));
            assert!(Arc::ptr_eq(lists[0].workers, snap.pool(pool)));
            seen += 1;
        });
        assert_eq!(seen, 1, "{name}");
    }
    registry.remove(&m_http).unwrap();
    registry.remove(&m_grpc).unwrap();

    for router in [
        router_ids::HTTP_PD,
        router_ids::GRPC_PD,
        router_ids::GRPC_EPD,
    ] {
        let only = Gateway::new(Arc::clone(&registry));
        only.register_router(router.clone(), Arc::new(StubRouter));
        assert!(
            only.single_lists().hands_pools(),
            "{router:?} hands pair/EPD pools"
        );
        only.single_lists()
            .pools_of(MODEL, &mut |phase, _| panic!("{router:?} handed {phase:?}"));
    }
    let provider_only = Gateway::new(Arc::clone(&registry));
    provider_only.register_router(router_ids::HTTP_OPENAI, Arc::new(StubRouter));
    assert!(
        !provider_only.single_lists().hands_pools(),
        "provider router hands no pools"
    );
    provider_only
        .single_lists()
        .pools_of(MODEL, &mut |phase, _| panic!("provider handed {phase:?}"));

    for (regular, pool) in [
        (router_ids::HTTP_REGULAR, RoutingPool::HttpRegular),
        (router_ids::GRPC_REGULAR, RoutingPool::GrpcPipelineRegular),
    ] {
        let with_pd = Gateway::new(Arc::clone(&registry));
        with_pd.register_router(regular.clone(), Arc::new(StubRouter));
        with_pd.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
        assert!(
            with_pd.single_lists().hands_pools(),
            "{regular:?} alongside HTTP_PD hands regular single pools"
        );
        let snap = registry.get_canonical_routing_snapshot(MODEL);
        let mut seen = 0usize;
        with_pd.single_lists().pools_of(MODEL, &mut |phase, lists| {
            assert_eq!((phase, lists.len()), (Phase::Single, 1));
            assert!(Arc::ptr_eq(lists[0].workers, snap.pool(pool)));
            seen += 1;
        });
        assert_eq!(seen, 1, "{regular:?}+HTTP_PD");
    }

    // Alias takeover: `m` loses its canonical workers and another model claims `m` as an alias.
    registry.remove(&http_id).unwrap();
    registry.remove_by_url(grpc_url).unwrap();
    reg(
        &registry,
        "http://127.0.0.1:9303",
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new("other").with_alias(MODEL),
    );
    gateway
        .single_lists()
        .pools_of(MODEL, &mut |phase, _| panic!("alias handed {phase:?}"));
    engine.sweep(Instant::now());
    let turned: usize = waits
        .iter_mut()
        .map(|wait| usize::from(wait.as_mut().poll(&mut cx).is_ready()))
        .sum();
    assert_eq!(
        turned, 1,
        "one waiting request turns to bring the alias's list"
    );
}

/// With both regular routers mounted on a model served by full HTTP and idle gRPC workers, upkeep
/// hands neither list, so the idle gRPC worker does not release queued HTTP-only requests.
#[tokio::test(start_paused = true)]
async fn a_mixed_http_and_grpc_model_does_not_let_an_idle_grpc_worker_release_http() {
    let registry = Arc::new(WorkerRegistry::new());
    let (http_url, grpc_url) = ("http://127.0.0.1:9351", "grpc://127.0.0.1:9352");
    reg(
        &registry,
        http_url,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        grpc_url,
        ConnectionMode::Grpc,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let (policies, engine, _feed) = hosted(
        &registry,
        &holding_by_load(8),
        &[(http_url, 10), (grpc_url, 0)],
    );
    let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let mut waits: Vec<Pin<Box<dyn Future<Output = _>>>> = Vec::new();
    for _ in 0..4 {
        let hold = RequestHold::default();
        assert!(ask(&registry, &policies, RoutingPool::HttpRegular, Some(&hold)).is_none());
        waits.push(Box::pin(placement::turn(hold, &policies).expect("waits")));
    }

    registry.publish_again();
    engine.sweep(Instant::now());
    let mut cx = Context::from_waker(Waker::noop());
    let turned: usize = waits
        .iter_mut()
        .map(|wait| usize::from(wait.as_mut().poll(&mut cx).is_ready()))
        .sum();
    assert_eq!(turned, 1, "only one unlisted turn, not idle gRPC room");
    assert!(counted(engine).is_empty(), "idle gRPC worker is not joined");
}

/// Provider workers are filed under both `HttpRegular` and `External`. When a provider takes over
/// a previously active model, upkeep hands nothing and the self-hosted room retires.
#[tokio::test(start_paused = true)]
async fn a_provider_takeover_stops_relisting_and_retires_the_room() {
    let registry = Arc::new(WorkerRegistry::new());
    let (own_url, ext_url) = ("http://127.0.0.1:9361", "https://api.example.invalid");
    let own_id = reg(
        &registry,
        own_url,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let (policies, engine, _feed) = hosted(
        &registry,
        &holding_spec_by(true, 60_000, false),
        &[(own_url, 0), (ext_url, 0)],
    );
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    drop(ask(&registry, &policies, RoutingPool::HttpRegular, None).expect("warm"));
    assert_eq!(counted(engine), [(MODEL.to_owned(), 1)]);

    registry.remove(&own_id).unwrap();
    let external = BasicWorkerBuilder::new(ext_url)
        .connection_mode(ConnectionMode::Http)
        .worker_type(WorkerType::Regular)
        .runtime_type(RuntimeType::External)
        .models(vec![ModelCard::new(MODEL)])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    registry.register(Arc::new(external)).unwrap();
    let snap = registry.get_canonical_routing_snapshot(MODEL);
    assert_eq!(snap.pool(RoutingPool::HttpRegular).len(), 1);
    assert_eq!(snap.pool(RoutingPool::External).len(), 1);

    gateway
        .single_lists()
        .pools_of(MODEL, &mut |phase, _| panic!("provider handed {phase:?}"));
    engine.sweep(Instant::now());
    assert!(
        counted(engine).is_empty(),
        "provider worker is not counted and the old room retires"
    );
}

/// With `HTTP_PD` mounted beside full regular workers, a token count held on `HttpPrefill` keeps
/// its unlisted retry both while prefills stand and after the sole prefill worker leaves.
#[tokio::test(start_paused = true)]
async fn a_held_http_pair_token_count_keeps_its_retry_beside_full_regular_workers() {
    let registry = Arc::new(WorkerRegistry::new());
    let (regular, prefill) = ("http://127.0.0.1:9401", "http://127.0.0.1:9402");
    reg(
        &registry,
        regular,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let prefill_id = reg(
        &registry,
        prefill,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let (policies, engine, feed) = hosted(
        &registry,
        &holding_by_load(4),
        &[(regular, 10), (prefill, 10)],
    );
    let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    // 1) Sole prefill leaves while token count waits and regular stays full: retry terminates
    // with `NoCandidates` (what `PDRouter` answers as `no_prefill_servers`), not a second hold.
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    let mut wait = Box::pin(placement::turn(hold, &policies).expect("token count waits"));
    registry.remove(&prefill_id).unwrap();
    engine.sweep(Instant::now());
    let mut cx = Context::from_waker(Waker::noop());
    let Poll::Ready(Ok(hold)) = wait.as_mut().poll(&mut cx) else {
        panic!("held token count must get its unlisted retry after the sole prefill leaves");
    };
    let retried = placement::select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpPrefill,
        None,
        PlacementInputs {
            hold: Some(&hold),
            prefill_only: true,
            ..Default::default()
        },
        Stated::nothing,
    );
    let Err(miss) = retried else {
        panic!("no prefill remains");
    };
    assert!(
        !hold.waits(),
        "retry must terminate instead of queuing again"
    );
    assert!(placement::turn(hold, &policies).is_none());
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    let mut resumed = Vec::new();
    gateway.single_lists().pools_of(MODEL, &mut |phase, lists| {
        resumed.push((phase, lists.len()));
    });
    assert_eq!(
        resumed,
        [(Phase::Single, 1)],
        "regular relisting must resume once the held prefill token count completes"
    );
    let prefills = placement::candidates(&registry, MODEL, RoutingPool::HttpPrefill, None);
    let verdict =
        placement::classify_miss(miss, prefills.as_slice(), prefills.summary(), MODEL, false);
    assert!(
        matches!(
            verdict,
            placement::MissVerdict::Other(placement::PlacementFailure::NoCandidates)
        ),
        "expected terminal NoCandidates (-> no_prefill_servers)"
    );

    // 2) Prefill returns, holds again, then recovers after a membership drop while regular stays full.
    reg(
        &registry,
        prefill,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    let mut wait = Box::pin(placement::turn(hold, &policies).expect("token count waits"));
    registry.publish_again();
    let loads = HashMap::from([
        (regular.to_owned(), one_rank_load_reqs_only(10, 0.0, 0.0)),
        (prefill.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
    ]);
    feed.publish(&loads);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    engine.sweep(Instant::now());

    let Poll::Ready(Ok(hold)) = wait.as_mut().poll(&mut cx) else {
        panic!("held token count must still get its unlisted retry toward the idle prefill");
    };
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_some());
    assert!(placement::turn(hold, &policies).is_none());
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    gateway.single_lists().pools_of(MODEL, &mut |phase, _| {
        panic!("standing prefill must still suppress regular list after hold ends, got {phase:?}")
    });
}

#[tokio::test]
async fn from_config_in_multi_router_mode_hands_unambiguous_regular_single_lists() {
    let first = holding_spec(60_000, false);
    let mut router_config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        policy_spec: Some(first.clone()),
        ..RouterConfig::default()
    };
    router_config.mode = RoutingMode::Regular {
        worker_urls: Vec::new(),
    };
    let app = Arc::new(
        AppContext::from_config(router_config.clone(), 60, None, None)
            .await
            .expect("app context"),
    );
    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &app)
        .await
        .expect("igw gateway");
    assert!(gateway.single_lists().hands_pools());

    let (wreg, pol) = (&app.worker_registry, &app.policy_registry);
    reg(
        wreg,
        "http://127.0.0.1:9501",
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let id_b = reg(
        wreg,
        "http://127.0.0.1:9502",
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    reg(
        wreg,
        "grpc://127.0.0.1:9503",
        ConnectionMode::Grpc,
        WorkerType::Regular,
        ModelCard::new("grpc-only"),
    );
    tokio::task::yield_now().await;

    assert!(
        gateway.single_lists().hands_pools(),
        "igw mounts regular routers and hands unambiguous regular single pools"
    );
    for (name, expected_url) in [
        (MODEL, "http://127.0.0.1:9501"),
        ("grpc-only", "grpc://127.0.0.1:9503"),
    ] {
        let mut seen = Vec::new();
        gateway.single_lists().pools_of(name, &mut |phase, lists| {
            assert_eq!(phase, Phase::Single);
            assert_eq!(lists.len(), 1);
            seen.extend(lists[0].workers.iter().map(|w| w.url().to_owned()));
        });
        assert!(
            seen.iter().any(|u| u == expected_url),
            "{name}: expected {expected_url} in {seen:?}"
        );
    }

    let guard_a = ask(wreg, pol, RoutingPool::HttpRegular, None)
        .expect("room on http a")
        .into_guard(None);
    let guard_b = ask(wreg, pol, RoutingPool::HttpRegular, None)
        .expect("room on http b")
        .into_guard(None);
    let hold = RequestHold::default();
    assert!(ask(wreg, pol, RoutingPool::HttpRegular, Some(&hold)).is_none());
    let wait = placement::turn(hold, pol).expect("http request waits");
    tokio::pin!(wait);

    wreg.remove(&id_b).expect("worker b leaves");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "igw regular request waits on across leave");

    let mut second = first;
    second.generation = 2;
    let cfg = RouterConfig::default();
    let applied = cfg
        .hosted_policy(&second, &cfg.stage_table(None))
        .expect("a valid later policy");
    pol.engine()
        .expect("engine")
        .apply(applied)
        .expect("reload applies");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "igw regular request waits on across reload");

    reg(
        wreg,
        "http://127.0.0.1:9504",
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let turned = tokio::time::timeout(Duration::from_millis(500), &mut wait)
        .await
        .expect("joining worker wakes held igw request promptly")
        .expect("turn");
    assert!(ask(wreg, pol, RoutingPool::HttpRegular, Some(&turned)).is_some());
    drop((guard_a, guard_b));
}

#[tokio::test(start_paused = true)]
async fn quiet_model_survives_another_models_join_in_multi_router_gateway() {
    let registry = Arc::new(WorkerRegistry::new());
    let (a1, a2, b1) = (
        "http://127.0.0.1:9511",
        "http://127.0.0.1:9512",
        "http://127.0.0.1:9513",
    );
    reg(
        &registry,
        a1,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let a2_id = reg(
        &registry,
        a2,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        b1,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new("other"),
    );
    let (policies, engine, _feed) =
        hosted(&registry, &holding_by_load(4), &[(a1, 0), (a2, 0), (b1, 0)]);
    let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    assert!(ask(&registry, &policies, RoutingPool::HttpRegular, None).is_some());
    assert_eq!(counted(engine), [(MODEL.to_owned(), 2)]);

    registry.remove(&a2_id).unwrap();
    let other_placed = placement::select_single(
        &registry,
        &policies,
        "other",
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    );
    assert!(other_placed.is_ok());
    engine.sweep(Instant::now());
    let mut seen = counted(engine);
    seen.sort();
    assert_eq!(seen, [(MODEL.to_owned(), 1), ("other".to_owned(), 1)]);
}

#[tokio::test(start_paused = true)]
async fn held_prefill_token_count_on_one_model_does_not_block_another_models_regular_upkeep() {
    let registry = Arc::new(WorkerRegistry::new());
    let (a_reg, a_pre, b_reg) = (
        "http://127.0.0.1:9521",
        "http://127.0.0.1:9522",
        "http://127.0.0.1:9523",
    );
    reg(
        &registry,
        a_reg,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new(MODEL),
    );
    let prefill_id = reg(
        &registry,
        a_pre,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        b_reg,
        ConnectionMode::Http,
        WorkerType::Regular,
        ModelCard::new("other"),
    );
    let (policies, _engine, _feed) = hosted(
        &registry,
        &holding_by_load(4),
        &[(a_reg, 10), (a_pre, 10), (b_reg, 0)],
    );
    let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    let wait = placement::turn(hold, &policies).expect("model A token count waits");
    registry.remove(&prefill_id).unwrap();

    gateway
        .single_lists()
        .pools_of(MODEL, &mut |phase, _| panic!("model A handed {phase:?}"));
    let mut b_seen = Vec::new();
    gateway
        .single_lists()
        .pools_of("other", &mut |phase, lists| {
            b_seen.push((phase, lists[0].workers[0].url().to_owned()));
        });
    assert_eq!(b_seen, [(Phase::Single, b_reg.to_owned())]);
    drop(wait);
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
}

#[tokio::test(start_paused = true)]
async fn dropped_cancelled_or_unheld_prefill_token_count_leaves_no_stale_prefill_hold() {
    let registry = Arc::new(WorkerRegistry::new());
    let prefill = "http://127.0.0.1:9531";
    let prefill_id = reg(
        &registry,
        prefill,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let (policies, engine, _feed) =
        hosted(&registry, &holding_spec(60_000, false), &[(prefill, 0)]);
    policies.single_pool_holds().set_enabled(true, false);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_some());
    assert!(placement::turn(hold, &policies).is_none());
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

    let full_guard = ask(&registry, &policies, RoutingPool::HttpPrefill, None)
        .expect("fill prefill")
        .into_guard(None);

    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    let wait = placement::turn(hold, &policies).expect("waits before drop");
    assert_eq!(policies.single_pool_holds().tracked(), (1, 1));
    drop(wait);
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    drop(full_guard);

    let mut short = holding_spec(200, false);
    short.generation = 2;
    let cfg = RouterConfig::default();
    let short_applied = cfg
        .hosted_policy(&short, &cfg.stage_table(None))
        .expect("short timeout spec");
    engine.apply(short_applied).expect("short timeout spec");
    let _guard = ask(&registry, &policies, RoutingPool::HttpPrefill, None)
        .expect("fill prefill")
        .into_guard(None);
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    let wait = placement::turn(hold, &policies).expect("waits until timeout");
    assert_eq!(policies.single_pool_holds().tracked(), (1, 1));
    tokio::time::advance(Duration::from_secs(2)).await;
    engine.sweep(Instant::now() + Duration::from_secs(2));
    assert!(wait.await.is_err());
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

    registry.remove(&prefill_id).unwrap();
    let hold = RequestHold::default();
    assert!(ask(&registry, &policies, RoutingPool::HttpPrefill, Some(&hold)).is_none());
    assert!(placement::turn(hold, &policies).is_none());
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
}

#[tokio::test]
async fn quiet_model_keeps_its_load_limit_gauges_across_another_models_join() {
    let registry = Arc::new(WorkerRegistry::new());
    let (policies, engine, _feed) = hosted(&registry, &holding_spec(60_000, false), &[]);
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    assert!(
        !gateway.single_lists().hands_pools(),
        "unmounted gateway hands no pools"
    );
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    gateway.hand_lists();

    let (http, regular) = (ConnectionMode::Http, WorkerType::Regular);
    let drop_a = reg(
        &registry,
        "http://127.0.0.1:9601",
        http,
        regular,
        ModelCard::new(MODEL),
    );
    let _keep_a = reg(
        &registry,
        "http://127.0.0.1:9602",
        http,
        regular,
        ModelCard::new(MODEL),
    );
    let _other = reg(
        &registry,
        "http://127.0.0.1:9603",
        http,
        regular,
        ModelCard::new("other"),
    );

    // Staff MODEL, then let it go quiet while its generation changes (one of two workers leaves).
    drop(
        ask(&registry, &policies, RoutingPool::HttpRegular, None)
            .expect("room on model A")
            .into_guard(None),
    );
    assert_eq!(counted(engine), vec![(MODEL.to_owned(), 2)]);
    registry.remove(&drop_a);

    // Another model joins before upkeep; MODEL's room must survive until the sweep relists it.
    let other_placed = placement::select_single(
        &registry,
        &policies,
        "other",
        RoutingPool::HttpRegular,
        None,
        PlacementInputs::default(),
        Stated::nothing,
    )
    .expect("room on model B")
    .into_guard(None);
    drop(other_placed);

    engine.sweep(Instant::now());
    let mut rows = counted(engine);
    rows.sort();
    assert_eq!(
        rows,
        vec![(MODEL.to_owned(), 1), ("other".to_owned(), 1)],
        "quiet model A must keep its load-limit gauge across model B's join until upkeep"
    );
    assert!(
        gateway.single_lists().hands_pools(),
        "single-router regular gateway hands pools"
    );
}

#[tokio::test(start_paused = true)]
async fn mixed_transport_held_request_retries_when_its_transport_leaves_while_other_pool_is_full() {
    for (leaving_pool, leaving_mode, leaving_url, surviving_pool, surviving_mode, surviving_url) in [
        (
            RoutingPool::HttpRegular,
            ConnectionMode::Http,
            "http://127.0.0.1:9611",
            RoutingPool::GrpcPipelineRegular,
            ConnectionMode::Grpc,
            "grpc://127.0.0.1:9612",
        ),
        (
            RoutingPool::GrpcPipelineRegular,
            ConnectionMode::Grpc,
            "grpc://127.0.0.1:9613",
            RoutingPool::HttpRegular,
            ConnectionMode::Http,
            "http://127.0.0.1:9614",
        ),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let leaving_id = reg(
            &registry,
            leaving_url,
            leaving_mode,
            WorkerType::Regular,
            ModelCard::new(MODEL),
        );
        reg(
            &registry,
            surviving_url,
            surviving_mode,
            WorkerType::Regular,
            ModelCard::new(MODEL),
        );
        let (policies, engine, _feed) = hosted(
            &registry,
            &holding_by_load(4),
            &[(leaving_url, 10), (surviving_url, 10)],
        );
        let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));
        gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
        gateway.hand_lists();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }

        let hold = RequestHold::default();
        assert!(ask(&registry, &policies, leaving_pool, Some(&hold)).is_none());
        let mut wait = Box::pin(placement::turn(hold, &policies).expect("request waits"));

        // Removing the held request's sole transport worker leaves only the full surviving pool.
        // Upkeep must withhold the surviving pool while the held request still waits.
        registry.remove(&leaving_id).unwrap();
        gateway.single_lists().pools_of(MODEL, &mut |phase, _| {
            panic!("{leaving_pool:?} hold must withhold {surviving_pool:?}, got {phase:?}")
        });
        engine.sweep(Instant::now());

        let mut cx = Context::from_waker(Waker::noop());
        let Poll::Ready(Ok(hold)) = wait.as_mut().poll(&mut cx) else {
            panic!("{leaving_pool:?} held request must get its unlisted retry despite full {surviving_pool:?}");
        };
        let retried = placement::select_single(
            &registry,
            &policies,
            MODEL,
            leaving_pool,
            None,
            PlacementInputs {
                hold: Some(&hold),
                ..Default::default()
            },
            Stated::nothing,
        );
        let Err(miss) = retried else {
            panic!("no worker remains in {leaving_pool:?}");
        };
        assert!(
            !hold.waits(),
            "retry must terminate instead of queuing again"
        );
        assert!(placement::turn(hold, &policies).is_none());
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

        let remaining = placement::candidates(&registry, MODEL, leaving_pool, None);
        let verdict = placement::classify_miss(
            miss,
            remaining.as_slice(),
            remaining.summary(),
            MODEL,
            false,
        );
        assert!(
            matches!(
                verdict,
                placement::MissVerdict::Other(placement::PlacementFailure::NoCandidates)
            ),
            "expected terminal NoCandidates for {leaving_pool:?}"
        );

        let mut resumed = Vec::new();
        let snap = registry.get_canonical_routing_snapshot(MODEL);
        gateway.single_lists().pools_of(MODEL, &mut |phase, lists| {
            assert!(Arc::ptr_eq(lists[0].workers, snap.pool(surviving_pool)));
            resumed.push((phase, lists.len()));
        });
        assert_eq!(
            resumed,
            [(Phase::Single, 1)],
            "{surviving_pool:?} relisting must resume once {leaving_pool:?} hold finishes"
        );
    }
}

#[test]
fn a_model_stays_held_until_its_last_pool_hold_drops() {
    use crate::policies::SinglePoolHolds;

    let holds = Arc::new(SinglePoolHolds::default());
    let hold = |m, p| holds.arm(m, p).map(|armed| holds.keep(armed));
    let hold_pair = |m, w| holds.arm_pair(m, w).map(|armed| holds.keep(armed));
    assert!(hold("m", RoutingPool::HttpPrefill).is_none());
    assert!(hold_pair("m", PdWire::Http).is_none());
    holds.set_enabled(true, true);

    let first = hold("m", RoutingPool::HttpPrefill).expect("first hold");
    let second = hold("m", RoutingPool::HttpPrefill).expect("second hold");
    let http = hold("m", RoutingPool::HttpRegular).expect("http hold");
    assert_eq!(holds.tracked(), (3, 1));
    assert!(holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));
    assert!(!holds.has_other_pair("m", PdWire::Http));
    assert!(!holds.has_other_pair("m", PdWire::Grpc));

    // Dropping the first of two prefill holds exercises the `*count > 1` decrement path.
    drop(first);
    assert_eq!(holds.tracked(), (2, 1));
    assert!(holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));

    let pair = hold_pair("m", PdWire::Http).expect("pair hold");
    assert!(holds.has_other_pair("m", PdWire::Grpc));
    assert!(!holds.has_other_pair("m", PdWire::Http));

    drop(second);
    assert_eq!(holds.tracked(), (2, 1));
    assert!(!holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));

    drop(http);
    assert_eq!(holds.tracked(), (1, 1));
    assert!(!holds.has_other("m", RoutingPool::HttpRegular));
    assert!(!holds.has_other("m", RoutingPool::GrpcPipelineRegular));
    assert!(holds.has_other_pair("m", PdWire::Grpc));

    drop(pair);
    assert_eq!(holds.tracked(), (0, 0));
    assert!(!holds.has_other_pair("m", PdWire::Grpc));
}

#[test]
fn single_router_gateways_skip_pool_hold_tracking() {
    for single_family in [
        router_ids::HTTP_REGULAR,
        router_ids::GRPC_REGULAR,
        router_ids::HTTP_PD,
        router_ids::GRPC_PD,
        router_ids::GRPC_EPD,
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.register_router(single_family.clone(), Arc::new(StubRouter));
        gateway.hand_lists();
        assert!(policies
            .single_pool_holds()
            .arm(MODEL, RoutingPool::HttpPrefill)
            .is_none());
        assert!(policies
            .single_pool_holds()
            .arm(MODEL, RoutingPool::HttpRegular)
            .is_none());
        assert!(policies
            .single_pool_holds()
            .arm_pair(MODEL, PdWire::Http)
            .is_none());
        assert!(policies
            .single_pool_holds()
            .arm_pair(MODEL, PdWire::Grpc)
            .is_none());
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    }

    for (first, second) in [
        (router_ids::HTTP_REGULAR, router_ids::HTTP_PD),
        (router_ids::HTTP_REGULAR, router_ids::GRPC_REGULAR),
        (router_ids::GRPC_REGULAR, router_ids::HTTP_PD),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.register_router(first.clone(), Arc::new(StubRouter));
        gateway.register_router(second.clone(), Arc::new(StubRouter));
        let armed = policies
            .single_pool_holds()
            .arm(MODEL, RoutingPool::HttpRegular);
        assert!(
            armed.is_some(),
            "{first:?} + {second:?} enables single holds"
        );
        if let Some(armed) = armed {
            policies.single_pool_holds().release(armed);
        }
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    }

    for (first, second) in [
        (router_ids::HTTP_PD, router_ids::GRPC_PD),
        (router_ids::HTTP_PD, router_ids::GRPC_EPD),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.register_router(first.clone(), Arc::new(StubRouter));
        gateway.register_router(second.clone(), Arc::new(StubRouter));
        let armed = policies.single_pool_holds().arm_pair(MODEL, PdWire::Http);
        assert!(armed.is_some(), "{first:?} + {second:?} enables pair holds");
        if let Some(armed) = armed {
            policies.single_pool_holds().release(armed);
        }
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    }

    // Two gRPC pair routers share one wire, so pair conflict tracking stays off.
    let registry = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::GRPC_PD, Arc::new(StubRouter));
    gateway.register_router(router_ids::GRPC_EPD, Arc::new(StubRouter));
    assert!(policies
        .single_pool_holds()
        .arm_pair(MODEL, PdWire::Grpc)
        .is_none());
}

fn pair_holding_by_load(encodes: bool, size: u16) -> PolicySpec {
    let (plan, profile, enc_limit) = if encodes {
        (
            "epd",
            r#"{"encode":"p","prefill":"p","decode":"p"}"#,
            r#""encode":[{"limit":1,"metrics":[{"name":"load.queued"}]}],"#,
        )
    } else {
        ("pd-pair", r#"{"prefill":"p","decode":"p"}"#, "")
    };
    serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{{enc_limit}
                    "prefill":[{{"limit":1,"metrics":[{{"name":"load.queued"}},{{"name":"sent.requests"}}]}}],
                    "decode":[{{"limit":1,"metrics":[{{"name":"load.queued"}},{{"name":"sent.requests"}}]}}]
                }},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":{size},"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"plan":"{plan}","profile":{profile},"admission":"batch"}}]}}"#
    ))
    .expect("a pair policy document")
}

fn counted_roles(engine: &InProcess) -> Vec<(String, String, u32)> {
    let mut rows = Vec::new();
    engine.admission_load_limits(|row| {
        if row.workers > 0 {
            rows.push((row.model.to_owned(), row.role.to_owned(), row.workers));
        }
    });
    rows.sort();
    rows
}

fn ask_pair(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    model: &str,
    wire: PdWire,
    hold: Option<&RequestHold>,
) -> Option<placement::PlacedPair> {
    let snap = registry.get_canonical_routing_snapshot(model);
    let pairs = snap.pd_pairs(wire, policies.pd_pairing_mode());
    let inputs = PlacementInputs {
        hold,
        ..Default::default()
    };
    placement::select_pair(
        registry,
        policies,
        model,
        &pairs,
        None,
        None,
        inputs,
        Stated::nothing,
        None,
    )
    .ok()
}

#[test]
fn single_router_pair_and_epd_routers_hand_exact_pair_and_encoder_lists() {
    use smg_worker::pd::pairing::PdPairingMode;

    let registry = Arc::new(WorkerRegistry::new());
    let (hp, hd) = ("http://127.0.0.1:9701", "http://127.0.0.1:9702");
    let (gp, gd, ge) = (
        "grpc://127.0.0.1:9703",
        "grpc://127.0.0.1:9704",
        "grpc://127.0.0.1:9705",
    );
    reg(
        &registry,
        hp,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        hd,
        ConnectionMode::Http,
        WorkerType::Decode,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        gp,
        ConnectionMode::Grpc,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    reg(
        &registry,
        gd,
        ConnectionMode::Grpc,
        WorkerType::Decode,
        ModelCard::new(MODEL),
    );
    let enc_id = reg(
        &registry,
        ge,
        ConnectionMode::Grpc,
        WorkerType::Encode,
        ModelCard::new(MODEL),
    );

    let snap = registry.get_canonical_routing_snapshot(MODEL);
    let http_pairs = snap.pd_pairs(PdWire::Http, PdPairingMode::default());
    let grpc_pairs = snap.pd_pairs(PdWire::Grpc, PdPairingMode::default());

    let http_pd = Gateway::new(Arc::clone(&registry));
    http_pd.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    assert!(http_pd.single_lists().hands_pools());
    let mut seen = Vec::new();
    http_pd.single_lists().pools_of(MODEL, &mut |phase, lists| {
        assert_eq!(lists.len(), 2);
        assert!(Arc::ptr_eq(lists[0].workers, &http_pairs.prefill_pool));
        assert!(Arc::ptr_eq(lists[1].workers, &http_pairs.decode_pool));
        seen.push(phase);
    });
    assert_eq!(seen, [Phase::Prefill]);

    let grpc_pd = Gateway::new(Arc::clone(&registry));
    grpc_pd.register_router(router_ids::GRPC_PD, Arc::new(StubRouter));
    assert!(grpc_pd.single_lists().hands_pools());
    let mut seen = Vec::new();
    grpc_pd.single_lists().pools_of(MODEL, &mut |phase, lists| {
        assert_eq!(
            lists.len(),
            2,
            "GRPC_PD must omit encoders even when they stand"
        );
        assert!(Arc::ptr_eq(lists[0].workers, &grpc_pairs.prefill_pool));
        assert!(Arc::ptr_eq(lists[1].workers, &grpc_pairs.decode_pool));
        seen.push(phase);
    });
    assert_eq!(seen, [Phase::Prefill]);

    let grpc_epd = Gateway::new(Arc::clone(&registry));
    grpc_epd.register_router(router_ids::GRPC_EPD, Arc::new(StubRouter));
    assert!(grpc_epd.single_lists().hands_pools());
    let mut seen = Vec::new();
    grpc_epd
        .single_lists()
        .pools_of(MODEL, &mut |phase, lists| {
            assert_eq!(lists.len(), 3);
            assert!(Arc::ptr_eq(lists[0].workers, &grpc_pairs.prefill_pool));
            assert!(Arc::ptr_eq(lists[1].workers, &grpc_pairs.decode_pool));
            assert!(Arc::ptr_eq(
                lists[2].workers,
                snap.pool(RoutingPool::GrpcEncode)
            ));
            seen.push(phase);
        });
    assert_eq!(seen, [Phase::Prefill]);

    registry.remove(&enc_id).unwrap();
    let snap2 = registry.get_canonical_routing_snapshot(MODEL);
    let grpc_pairs2 = snap2.pd_pairs(PdWire::Grpc, PdPairingMode::default());
    let mut seen = Vec::new();
    grpc_epd
        .single_lists()
        .pools_of(MODEL, &mut |phase, lists| {
            assert_eq!(lists.len(), 2, "empty encode pool must be omitted");
            assert!(Arc::ptr_eq(lists[0].workers, &grpc_pairs2.prefill_pool));
            assert!(Arc::ptr_eq(lists[1].workers, &grpc_pairs2.decode_pool));
            seen.push(phase);
        });
    assert_eq!(seen, [Phase::Prefill]);
}

#[tokio::test]
async fn from_config_single_router_http_pd_keeps_held_pair_across_leave_and_reload_and_places_on_join(
) {
    let first = holding_spec(60_000, true);
    let mut router_config = RouterConfig {
        grand_central: true,
        policy_spec: Some(first.clone()),
        ..RouterConfig::default()
    };
    router_config.mode = RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    };
    let app = Arc::new(
        AppContext::from_config(router_config.clone(), 60, None, None)
            .await
            .expect("app context"),
    );
    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &app)
        .await
        .expect("http pd gateway");
    assert!(gateway.single_lists().hands_pools());

    let (wreg, pol) = (&app.worker_registry, &app.policy_registry);
    let _p1 = reg(
        wreg,
        "http://127.0.0.1:9711",
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let p2 = reg(
        wreg,
        "http://127.0.0.1:9712",
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let _d1 = reg(
        wreg,
        "http://127.0.0.1:9713",
        ConnectionMode::Http,
        WorkerType::Decode,
        ModelCard::new(MODEL),
    );
    tokio::task::yield_now().await;

    let first_pair = ask_pair(wreg, pol, MODEL, PdWire::Http, None).expect("room on p1");
    let first_guard = (
        first_pair.prefill.into_guard(None),
        first_pair.decode.into_guard(None),
    );
    let second_pair = ask_pair(wreg, pol, MODEL, PdWire::Http, None).expect("room on p2");
    let second_guard = (
        second_pair.prefill.into_guard(None),
        second_pair.decode.into_guard(None),
    );

    let hold = RequestHold::default();
    assert!(ask_pair(wreg, pol, MODEL, PdWire::Http, Some(&hold)).is_none());
    let wait = placement::turn(hold, pol).expect("pair waits");
    tokio::pin!(wait);

    wreg.remove(&p2).expect("prefill p2 leaves");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "pair must stay held across prefill leave");

    let mut second = first;
    second.generation = 2;
    let cfg = RouterConfig::default();
    let applied = cfg
        .hosted_policy(&second, &cfg.stage_table(None))
        .expect("later spec");
    pol.engine()
        .expect("engine")
        .apply(applied)
        .expect("reload applies");
    let still = tokio::time::timeout(Duration::from_millis(1_400), &mut wait).await;
    assert!(still.is_err(), "pair must stay held across policy reload");

    let _p3 = reg(
        wreg,
        "http://127.0.0.1:9714",
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(MODEL),
    );
    let turned = tokio::time::timeout(Duration::from_millis(500), &mut wait)
        .await
        .expect("joining prefill wakes held pair promptly")
        .expect("turn");
    assert!(ask_pair(wreg, pol, MODEL, PdWire::Http, Some(&turned)).is_some());
    drop((first_guard, second_guard));
}

#[tokio::test(start_paused = true)]
async fn quiet_pair_model_survives_another_models_join_and_keeps_gauges() {
    let registry = Arc::new(WorkerRegistry::new());
    let (p1, d1, d2, op, od) = (
        "http://127.0.0.1:9721",
        "http://127.0.0.1:9722",
        "http://127.0.0.1:9723",
        "http://127.0.0.1:9724",
        "http://127.0.0.1:9725",
    );
    for (url, role, model) in [
        (p1, WorkerType::Prefill, MODEL),
        (d1, WorkerType::Decode, MODEL),
        (d2, WorkerType::Decode, MODEL),
        (op, WorkerType::Prefill, "other"),
        (od, WorkerType::Decode, "other"),
    ] {
        reg(
            &registry,
            url,
            ConnectionMode::Http,
            role,
            ModelCard::new(model),
        );
    }
    let d2_id = registry.get_id_by_url(d2).expect("d2");
    let (policies, engine, _feed) = hosted(
        &registry,
        &pair_holding_by_load(false, 4),
        &[(p1, 0), (d1, 0), (d2, 0), (op, 0), (od, 0)],
    );
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    drop(ask_pair(&registry, &policies, MODEL, PdWire::Http, None).expect("warm m"));
    assert_eq!(
        counted_roles(engine),
        [
            (MODEL.to_owned(), "decode".to_owned(), 2),
            (MODEL.to_owned(), "prefill".to_owned(), 1),
        ]
    );

    registry.remove(&d2_id).unwrap();
    drop(ask_pair(&registry, &policies, "other", PdWire::Http, None).expect("warm other"));
    engine.sweep(Instant::now());
    assert_eq!(
        counted_roles(engine),
        [
            (MODEL.to_owned(), "decode".to_owned(), 1),
            (MODEL.to_owned(), "prefill".to_owned(), 1),
            ("other".to_owned(), "decode".to_owned(), 1),
            ("other".to_owned(), "prefill".to_owned(), 1),
        ]
    );
}

fn ask_epd_media(
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
    engine: &'static InProcess,
    hold: Option<&RequestHold>,
) -> Result<placement::PlacedPair, placement::EngineMiss> {
    use smg_grand_central::{
        engine::{EncodeItems, Identity, MediaCounts, References},
        store::{EncodeHandoff, EncodeOffer},
    };

    let snap = registry.get_canonical_routing_snapshot(MODEL);
    let pairs = snap.pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
    let columns = snap.encode_columns(false, false, |_| {
        let mut offer = EncodeOffer::default();
        offer.handoff = EncodeHandoff::Rendezvous;
        offer
    });
    let keys = [Identity::plain("img-0")];
    let mut items = EncodeItems::default();
    items.keys = &keys;
    let encode = placement::EncodeAsk {
        retained: None,
        generation: &snap,
        columns,
        items,
        media: MediaCounts::default(),
        references: References::None,
        kept: None,
    };
    placement::pair_and_encoders_by_engine(
        engine,
        registry,
        policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs {
            hold,
            ..Default::default()
        },
        Stated::nothing,
        Some(encode),
        |_| {},
        None,
    )
    .map(|(pair, _)| pair)
}

#[tokio::test(start_paused = true)]
async fn grpc_epd_keeps_held_encode_request_and_updates_encoder_gauge_across_encoder_leave() {
    let registry = Arc::new(WorkerRegistry::new());
    let (p1, d1, e1, e2) = (
        "grpc://127.0.0.1:9731",
        "grpc://127.0.0.1:9732",
        "grpc://127.0.0.1:9733",
        "grpc://127.0.0.1:9734",
    );
    for (url, role) in [
        (p1, WorkerType::Prefill),
        (d1, WorkerType::Decode),
        (e1, WorkerType::Encode),
        (e2, WorkerType::Encode),
    ] {
        reg(
            &registry,
            url,
            ConnectionMode::Grpc,
            role,
            ModelCard::new(MODEL),
        );
    }
    let e1_id = registry.get_id_by_url(e1).expect("e1");
    let e2_id = registry.get_id_by_url(e2).expect("e2");
    let (policies, engine, feed) = hosted(
        &registry,
        &pair_holding_by_load(true, 4),
        &[(p1, 0), (d1, 10), (e1, 0), (e2, 0)],
    );
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::GRPC_EPD, Arc::new(StubRouter));
    gateway.hand_lists();
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    let hold = RequestHold::default();
    assert!(ask_epd_media(&registry, &policies, engine, Some(&hold)).is_err());
    assert!(hold.waits(), "media EPD request must wait behind full d1");
    let mut wait = Box::pin(placement::turn(hold, &policies).expect("epd request waits"));
    engine.sweep(Instant::now());
    assert_eq!(
        counted_roles(engine),
        [
            (MODEL.to_owned(), "decode".to_owned(), 1),
            (MODEL.to_owned(), "encode".to_owned(), 2),
            (MODEL.to_owned(), "prefill".to_owned(), 1),
        ]
    );

    registry.remove(&e2_id).unwrap();
    engine.sweep(Instant::now());
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        wait.as_mut().poll(&mut cx).is_pending(),
        "encoder leave must not turn a request held behind a full decode"
    );
    assert_eq!(
        counted_roles(engine),
        [
            (MODEL.to_owned(), "decode".to_owned(), 1),
            (MODEL.to_owned(), "encode".to_owned(), 1),
            (MODEL.to_owned(), "prefill".to_owned(), 1),
        ]
    );

    registry.remove(&e1_id).unwrap();
    engine.sweep(Instant::now());
    assert!(
        wait.as_mut().poll(&mut cx).is_pending(),
        "last encoder leaving still keeps prefill and decode staffed"
    );
    assert_eq!(
        counted_roles(engine),
        [
            (MODEL.to_owned(), "decode".to_owned(), 1),
            (MODEL.to_owned(), "prefill".to_owned(), 1),
        ]
    );

    tokio::time::advance(Duration::from_millis(10)).await;
    feed.publish(&HashMap::from([
        (p1.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
        (d1.to_owned(), one_rank_load_reqs_only(0, 0.0, 0.0)),
    ]));
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let Poll::Ready(Ok(hold)) = wait.as_mut().poll(&mut cx) else {
        panic!("held EPD request must receive Ready(Ok(hold)) once decode opens");
    };
    let retried = ask_epd_media(&registry, &policies, engine, Some(&hold));
    assert!(
        matches!(
            retried,
            Err(placement::EngineMiss::Pair(ref failure))
                if matches!(failure.verdict, placement::PlacementFailure::Unavailable)
        ),
        "retrying media EPD request after last encoder leaves must return Unavailable"
    );
    assert!(!hold.waits());
    assert!(placement::turn(hold, &policies).is_none());
}

#[tokio::test]
async fn from_config_in_multi_router_mode_hands_unambiguous_pair_and_epd_lists() {
    let mut router_config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        policy_spec: Some(holding_spec(60_000, true)),
        ..RouterConfig::default()
    };
    router_config.mode = RoutingMode::Regular {
        worker_urls: Vec::new(),
    };
    let app = Arc::new(
        AppContext::from_config(router_config.clone(), 60, None, None)
            .await
            .expect("app context"),
    );
    let gateway = Gateway::from_config(&ServerConfig::minimal(router_config), &app)
        .await
        .expect("igw gateway");
    let wreg = &app.worker_registry;
    // Reuse model names already interned by earlier unit tests so the process-wide model-label cap is not exhausted.
    const HTTP_PD: &str = "http-only";
    const GRPC_PD: &str = "grpc-only";
    const GRPC_EPD: &str = "m1";
    const REG_AND_PD: &str = "m2";
    const MIXED_WIRE: &str = "other";
    const BOTH_PHASES: &str = MODEL;

    for (url, mode, role, model) in [
        (
            "http://127.0.0.1:9741",
            ConnectionMode::Http,
            WorkerType::Prefill,
            HTTP_PD,
        ),
        (
            "http://127.0.0.1:9742",
            ConnectionMode::Http,
            WorkerType::Decode,
            HTTP_PD,
        ),
        (
            "grpc://127.0.0.1:9743",
            ConnectionMode::Grpc,
            WorkerType::Prefill,
            GRPC_PD,
        ),
        (
            "grpc://127.0.0.1:9744",
            ConnectionMode::Grpc,
            WorkerType::Decode,
            GRPC_PD,
        ),
        (
            "grpc://127.0.0.1:9745",
            ConnectionMode::Grpc,
            WorkerType::Prefill,
            GRPC_EPD,
        ),
        (
            "grpc://127.0.0.1:9746",
            ConnectionMode::Grpc,
            WorkerType::Decode,
            GRPC_EPD,
        ),
        (
            "grpc://127.0.0.1:9747",
            ConnectionMode::Grpc,
            WorkerType::Encode,
            GRPC_EPD,
        ),
        (
            "http://127.0.0.1:9748",
            ConnectionMode::Http,
            WorkerType::Regular,
            REG_AND_PD,
        ),
        (
            "http://127.0.0.1:9749",
            ConnectionMode::Http,
            WorkerType::Prefill,
            REG_AND_PD,
        ),
        (
            "http://127.0.0.1:9750",
            ConnectionMode::Http,
            WorkerType::Decode,
            REG_AND_PD,
        ),
        (
            "http://127.0.0.1:9751",
            ConnectionMode::Http,
            WorkerType::Prefill,
            MIXED_WIRE,
        ),
        (
            "http://127.0.0.1:9752",
            ConnectionMode::Http,
            WorkerType::Decode,
            MIXED_WIRE,
        ),
        (
            "grpc://127.0.0.1:9753",
            ConnectionMode::Grpc,
            WorkerType::Prefill,
            MIXED_WIRE,
        ),
        (
            "grpc://127.0.0.1:9754",
            ConnectionMode::Grpc,
            WorkerType::Decode,
            MIXED_WIRE,
        ),
        (
            "http://127.0.0.1:9755",
            ConnectionMode::Http,
            WorkerType::Regular,
            BOTH_PHASES,
        ),
        (
            "grpc://127.0.0.1:9756",
            ConnectionMode::Grpc,
            WorkerType::Prefill,
            BOTH_PHASES,
        ),
        (
            "grpc://127.0.0.1:9757",
            ConnectionMode::Grpc,
            WorkerType::Decode,
            BOTH_PHASES,
        ),
    ] {
        reg(wreg, url, mode, role, ModelCard::new(model));
    }

    let collect = |name: &str| {
        let mut out = Vec::new();
        gateway.single_lists().pools_of(name, &mut |phase, lists| {
            out.push((phase, lists.len()));
        });
        out
    };
    assert_eq!(collect(HTTP_PD), [(Phase::Prefill, 2)]);
    assert_eq!(collect(GRPC_PD), [(Phase::Prefill, 2)]);
    assert_eq!(collect(GRPC_EPD), [(Phase::Prefill, 3)]);
    assert_eq!(
        collect(REG_AND_PD),
        [(Phase::Prefill, 2)],
        "HttpPrefill withholds Phase::Single but still hands unambiguous HTTP pair"
    );
    assert!(
        collect(MIXED_WIRE).is_empty(),
        "both HTTP and gRPC pairs standing must withhold Phase::Prefill"
    );
    assert_eq!(
        collect(BOTH_PHASES),
        [(Phase::Single, 1), (Phase::Prefill, 2)],
        "unambiguous single and pair pools on one model must both be handed"
    );

    let holds = app.policy_registry.single_pool_holds();
    let single_conflict = holds
        .arm(BOTH_PHASES, RoutingPool::GrpcPipelineRegular)
        .expect("igw tracks single conflicts");
    assert_eq!(
        collect(BOTH_PHASES),
        [(Phase::Prefill, 2)],
        "conflicting single hold must withhold Phase::Single without suppressing Phase::Prefill"
    );
    holds.release(single_conflict);

    let pair_conflict = holds
        .arm_pair(BOTH_PHASES, PdWire::Http)
        .expect("igw tracks pair conflicts");
    assert_eq!(
        collect(BOTH_PHASES),
        [(Phase::Single, 1)],
        "conflicting pair hold must withhold Phase::Prefill without suppressing Phase::Single"
    );
    holds.release(pair_conflict);
    assert_eq!(holds.tracked(), (0, 0));
}

#[test]
fn pair_lists_respect_half_pairs_pairing_mode_providers_aliases_and_unknown_model_fallback() {
    use smg_worker::pd::pairing::PdPairingMode;

    const HALF_HTTP: &str = "http-only";
    const HALF_EPD: &str = "grpc-only";
    const MISMATCH: &str = "m1";
    const PROV: &str = "m2";
    const CANON: &str = MODEL;
    const ALIASED: &str = "other";

    let registry = Arc::new(WorkerRegistry::new());
    let policies = Arc::new(
        PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Strict),
    );
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    gateway.register_router(router_ids::GRPC_EPD, Arc::new(StubRouter));

    // Half-pair (prefill alone, or encode + prefill without decode) hands nothing.
    reg(
        &registry,
        "http://127.0.0.1:9761",
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(HALF_HTTP),
    );
    reg(
        &registry,
        "grpc://127.0.0.1:9762",
        ConnectionMode::Grpc,
        WorkerType::Prefill,
        ModelCard::new(HALF_EPD),
    );
    reg(
        &registry,
        "grpc://127.0.0.1:9763",
        ConnectionMode::Grpc,
        WorkerType::Encode,
        ModelCard::new(HALF_EPD),
    );
    for name in [HALF_HTTP, HALF_EPD] {
        gateway
            .single_lists()
            .pools_of(name, &mut |phase, _| panic!("{name} handed {phase:?}"));
    }

    // Incompatible descriptors under Strict withhold pairs; Off allows them.
    let p_incompat = BasicWorkerBuilder::new("http://127.0.0.1:9764")
        .connection_mode(ConnectionMode::Http)
        .worker_type(WorkerType::Prefill)
        .runtime_type(RuntimeType::Vllm)
        .kv_connector("NixlConnector")
        .models(vec![ModelCard::new(MISMATCH)])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    let d_incompat = BasicWorkerBuilder::new("http://127.0.0.1:9765")
        .connection_mode(ConnectionMode::Http)
        .worker_type(WorkerType::Decode)
        .runtime_type(RuntimeType::Vllm)
        .kv_connector("MooncakeConnector")
        .models(vec![ModelCard::new(MISMATCH)])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    registry.register(Arc::new(p_incompat)).unwrap();
    registry.register(Arc::new(d_incompat)).unwrap();
    gateway.single_lists().pools_of(MISMATCH, &mut |phase, _| {
        panic!("strict incompatible pair handed {phase:?}")
    });
    let off_policies = Arc::new(
        PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Off),
    );
    let off_gw = Gateway::new(Arc::clone(&registry)).with_policies(off_policies);
    off_gw.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    let mut off_seen = 0usize;
    off_gw
        .single_lists()
        .pools_of(MISMATCH, &mut |phase, lists| {
            assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
            off_seen += 1;
        });
    assert_eq!(off_seen, 1);

    // Provider worker alongside HTTP PD withholds pairs (verified under Off pairing).
    reg(
        &registry,
        "http://127.0.0.1:9766",
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(PROV),
    );
    reg(
        &registry,
        "http://127.0.0.1:9767",
        ConnectionMode::Http,
        WorkerType::Decode,
        ModelCard::new(PROV),
    );
    let mut prov_before = 0usize;
    off_gw.single_lists().pools_of(PROV, &mut |phase, lists| {
        assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
        prov_before += 1;
    });
    assert_eq!(prov_before, 1, "prov must pair before External joins");
    let ext = BasicWorkerBuilder::new("https://api.example.invalid")
        .connection_mode(ConnectionMode::Http)
        .worker_type(WorkerType::Regular)
        .runtime_type(RuntimeType::External)
        .models(vec![ModelCard::new(PROV)])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    registry.register(Arc::new(ext)).unwrap();
    off_gw
        .single_lists()
        .pools_of(PROV, &mut |phase, _| panic!("provider handed {phase:?}"));

    // Canonical model with matching transport pairs under Strict/Off; alias and unmounted hand none.
    for (url, role) in [
        ("http://127.0.0.1:9768", WorkerType::Prefill),
        ("http://127.0.0.1:9769", WorkerType::Decode),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Http)
            .worker_type(role)
            .runtime_type(RuntimeType::Vllm)
            .kv_connector("NixlConnector")
            .models(vec![ModelCard::new(CANON).with_alias(ALIASED)])
            .status(WorkerStatus::Ready)
            .health_config(no_health_check())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let mut canon_seen = 0usize;
    off_gw.single_lists().pools_of(CANON, &mut |phase, lists| {
        assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
        canon_seen += 1;
    });
    assert_eq!(canon_seen, 1, "canonical model must hand its pair");
    off_gw
        .single_lists()
        .pools_of(ALIASED, &mut |phase, _| panic!("alias handed {phase:?}"));
    let unmounted = Gateway::new(Arc::clone(&registry));
    unmounted.try_register(router_ids::HTTP_PD, "HTTP PD", Err("failed".to_owned()));
    unmounted.single_lists().pools_of(CANON, &mut |phase, _| {
        panic!("unmounted HTTP_PD handed {phase:?}")
    });

    // Dropping the PolicyRegistry attached via Weak withholds pair lists instead of defaulting.
    let dropped_policies = Arc::new(
        PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Strict),
    );
    let dropped_gw =
        Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&dropped_policies));
    dropped_gw.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    let dropped_lists = dropped_gw.single_lists();
    let mut live = 0usize;
    dropped_lists.pools_of(CANON, &mut |phase, lists| {
        assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
        live += 1;
    });
    assert_eq!(
        live, 1,
        "canon pairs under Strict while PolicyRegistry lives"
    );
    drop((dropped_gw, dropped_policies));
    dropped_lists.pools_of(CANON, &mut |phase, _| {
        panic!("dropped PolicyRegistry must hand no pair list, got {phase:?}")
    });

    // UNKNOWN_MODEL_ID HTTP pair prefers literal "unknown" canonical pair, else global fallback.
    let unk_reg = Arc::new(WorkerRegistry::new());
    let unk_gw = Gateway::new(Arc::clone(&unk_reg));
    unk_gw.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
    let (op, od) = ("http://127.0.0.1:9771", "http://127.0.0.1:9772");
    reg(
        &unk_reg,
        op,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new("other"),
    );
    reg(
        &unk_reg,
        od,
        ConnectionMode::Http,
        WorkerType::Decode,
        ModelCard::new("other"),
    );
    let mut urls = Vec::new();
    unk_gw
        .single_lists()
        .pools_of(UNKNOWN_MODEL_ID, &mut |phase, lists| {
            assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
            urls.extend(
                lists
                    .iter()
                    .flat_map(|l| l.workers.iter().map(|w| w.url().to_owned())),
            );
        });
    assert_eq!(urls, [op, od]);

    let (up, ud) = ("http://127.0.0.1:9773", "http://127.0.0.1:9774");
    reg(
        &unk_reg,
        up,
        ConnectionMode::Http,
        WorkerType::Prefill,
        ModelCard::new(UNKNOWN_MODEL_ID),
    );
    reg(
        &unk_reg,
        ud,
        ConnectionMode::Http,
        WorkerType::Decode,
        ModelCard::new(UNKNOWN_MODEL_ID),
    );
    let mut literal_urls = Vec::new();
    unk_gw
        .single_lists()
        .pools_of(UNKNOWN_MODEL_ID, &mut |phase, lists| {
            assert_eq!((phase, lists.len()), (Phase::Prefill, 2));
            literal_urls.extend(
                lists
                    .iter()
                    .flat_map(|l| l.workers.iter().map(|w| w.url().to_owned())),
            );
        });
    assert_eq!(literal_urls, [up, ud]);
}

#[tokio::test(start_paused = true)]
async fn mixed_pair_wires_withhold_across_originating_wire_leave_and_resume_after_retry() {
    for (leaving_wire, leaving_mode, surviving_mode, lp, ld, sp, sd) in [
        (
            PdWire::Http,
            ConnectionMode::Http,
            ConnectionMode::Grpc,
            "http://127.0.0.1:9781",
            "http://127.0.0.1:9782",
            "grpc://127.0.0.1:9783",
            "grpc://127.0.0.1:9784",
        ),
        (
            PdWire::Grpc,
            ConnectionMode::Grpc,
            ConnectionMode::Http,
            "grpc://127.0.0.1:9785",
            "grpc://127.0.0.1:9786",
            "http://127.0.0.1:9787",
            "http://127.0.0.1:9788",
        ),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let lp_id = reg(
            &registry,
            lp,
            leaving_mode,
            WorkerType::Prefill,
            ModelCard::new(MODEL),
        );
        reg(
            &registry,
            ld,
            leaving_mode,
            WorkerType::Decode,
            ModelCard::new(MODEL),
        );
        reg(
            &registry,
            sp,
            surviving_mode,
            WorkerType::Prefill,
            ModelCard::new(MODEL),
        );
        reg(
            &registry,
            sd,
            surviving_mode,
            WorkerType::Decode,
            ModelCard::new(MODEL),
        );
        let (policies, engine, _feed) = hosted(
            &registry,
            &pair_holding_by_load(false, 4),
            &[(lp, 10), (ld, 10), (sp, 10), (sd, 10)],
        );
        let mut gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_PD, Arc::new(StubRouter));
        gateway.register_router(router_ids::GRPC_PD, Arc::new(StubRouter));
        gateway.hand_lists();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }

        let hold = RequestHold::default();
        let armed = placement::arm_pair_hold(Some(&hold), &policies, MODEL, leaving_wire);
        assert!(ask_pair(&registry, &policies, MODEL, leaving_wire, Some(&hold)).is_none());
        drop(armed);
        let mut wait = Box::pin(placement::turn(hold, &policies).expect("pair waits"));

        registry.remove(&lp_id).unwrap();
        gateway.single_lists().pools_of(MODEL, &mut |phase, _| {
            panic!("{leaving_wire:?} pair hold must withhold surviving wire, got {phase:?}")
        });
        engine.sweep(Instant::now());

        let mut cx = Context::from_waker(Waker::noop());
        let Poll::Ready(Ok(hold)) = wait.as_mut().poll(&mut cx) else {
            panic!("{leaving_wire:?} held pair must get its unlisted retry despite full survivor");
        };
        let snap = registry.get_canonical_routing_snapshot(MODEL);
        let pairs = snap.pd_pairs(leaving_wire, policies.pd_pairing_mode());
        let retried = placement::select_pair(
            &registry,
            &policies,
            MODEL,
            &pairs,
            None,
            None,
            PlacementInputs {
                hold: Some(&hold),
                ..Default::default()
            },
            Stated::nothing,
            None,
        );
        assert!(retried.is_err());
        assert!(!hold.waits());
        assert!(placement::turn(hold, &policies).is_none());
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

        let mut resumed = Vec::new();
        gateway.single_lists().pools_of(MODEL, &mut |phase, lists| {
            resumed.push((phase, lists.len()));
        });
        assert_eq!(
            resumed,
            [(Phase::Prefill, 2)],
            "surviving pair wire must resume relisting once {leaving_wire:?} hold finishes"
        );
    }
}
