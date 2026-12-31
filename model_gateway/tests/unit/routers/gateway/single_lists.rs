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

/// Only routers that registered lend lists (failed starts in IGW lend none), pair/external routers
/// lend none, and an alias takeover lends no list of the other model.
#[tokio::test(start_paused = true)]
async fn only_registered_regular_routers_hand_their_lists_and_aliases_hand_none() {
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
        router_ids::HTTP_OPENAI,
    ] {
        let only = Gateway::new(Arc::clone(&registry));
        only.register_router(router.clone(), Arc::new(StubRouter));
        assert!(
            !only.single_lists().hands_pools(),
            "{router:?} hands no pools"
        );
        only.single_lists()
            .pools_of(MODEL, &mut |phase, _| panic!("{router:?} handed {phase:?}"));
    }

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
    policies.single_pool_holds().set_enabled(true);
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
    use crate::policies::{SinglePoolHold, SinglePoolHolds};

    let holds = Arc::new(SinglePoolHolds::default());
    let hold = |m, p| {
        holds
            .arm(m, p)
            .map(|(k, s)| SinglePoolHold(Arc::clone(&holds), k, s))
    };
    assert!(hold("m", RoutingPool::HttpPrefill).is_none());
    holds.set_enabled(true);

    let first = hold("m", RoutingPool::HttpPrefill).expect("first hold");
    let second = hold("m", RoutingPool::HttpPrefill).expect("second hold");
    let http = hold("m", RoutingPool::HttpRegular).expect("http hold");
    assert_eq!(holds.tracked(), (3, 1));
    assert!(holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));

    // Dropping the first of two prefill holds exercises the `*count > 1` decrement path.
    drop(first);
    assert_eq!(holds.tracked(), (2, 1));
    assert!(holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));

    drop(second);
    assert_eq!(holds.tracked(), (1, 1));
    assert!(!holds.has_other("m", RoutingPool::HttpRegular));
    assert!(holds.has_other("m", RoutingPool::GrpcPipelineRegular));

    drop(http);
    assert_eq!(holds.tracked(), (0, 0));
    assert!(!holds.has_other("m", RoutingPool::HttpRegular));
    assert!(!holds.has_other("m", RoutingPool::GrpcPipelineRegular));
}

#[test]
fn single_router_gateways_skip_pool_hold_tracking() {
    for single_family in [
        router_ids::HTTP_REGULAR,
        router_ids::GRPC_REGULAR,
        router_ids::HTTP_PD,
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.register_router(single_family.clone(), Arc::new(StubRouter));
        gateway.hand_lists();
        assert!(
            policies
                .single_pool_holds()
                .arm(MODEL, RoutingPool::HttpPrefill)
                .is_none(),
            "{single_family:?} alone must not allocate or lock SinglePoolHolds"
        );
        assert!(
            policies
                .single_pool_holds()
                .arm(MODEL, RoutingPool::HttpRegular)
                .is_none(),
            "{single_family:?} alone must skip HttpRegular hold tracking"
        );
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
            "{first:?} + {second:?} must enable SinglePoolHolds tracking"
        );
        if let Some((model, slot)) = armed {
            policies.single_pool_holds().release(&model, slot);
        }
        assert_eq!(policies.single_pool_holds().tracked(), (0, 0));
    }
}
