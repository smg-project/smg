use std::{
    collections::HashMap,
    num::NonZeroU32,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use smg_grand_central::{
    document::AppliedSpec,
    engine::{DecisionEngine, InProcess, PlaceRequest, PublishedList, WorkerData, WorkerLists},
};
use smg_mesh::{
    gossip::{NodeState, NodeStatus},
    MemberTable,
};
use smg_worker::{
    identity::basic::Worker,
    load::{
        monitor::WorkerMonitor,
        state::{one_rank_load, TestFeed},
    },
    model_card::ModelCard,
};
use tokio::sync::watch;
use tracing_test::traced_test;

use super::*;
use crate::{
    app_context::AppContext,
    config::types::{DiscoveryConfig, KubernetesDiscoveryConfig},
    mesh::discovery::MeshDiscoveryConfig,
    server::{
        gateway_count::CountSource, stages_of_the_count, start_discovery, watch_handed, MeshFeed,
        ServerConfig,
    },
};

struct Gateway {
    state: Arc<ProbeState>,
    engine: &'static InProcess,
    _policies: Arc<PolicyRegistry>,
}

fn discovering(selector: &[(&str, &str)]) -> RouterConfig {
    let pairs = selector
        .iter()
        .map(|&(label, value)| (label.to_owned(), value.to_owned()));
    let kubernetes = KubernetesDiscoveryConfig {
        router_selector: pairs.collect(),
        ..Default::default()
    };
    RouterConfig {
        discovery: Some(DiscoveryConfig::Kubernetes(kubernetes)),
        ..regular_config()
    }
}

fn counting() -> RouterConfig {
    discovering(&[("role", "router")])
}

fn under_a_controller() -> RouterConfig {
    RouterConfig {
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        ..regular_config()
    }
}

fn sharing(config: &RouterConfig, number: u64, share: Option<&str>) -> AppliedSpec {
    let document = sharing_document(number, share);
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    let spec = config.hosted_policy(&document, &stages);
    spec.expect("the gateway's table takes the spec")
}

fn sharing_document(number: u64, share: Option<&str>) -> PolicySpec {
    let share = share.map_or_else(String::new, |share| format!(r#""share":{share},"#));
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{number},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{{share}"rate_limits":
                [{{"requests_per_minute":600}}]}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"p","admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

fn gateway_under(config: &RouterConfig, spec: AppliedSpec) -> Gateway {
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let policies = Arc::new(PolicyRegistry::of_config(config));
    policies.set_engine(engine);
    let state = ProbeState::following(InFlightRequestTracker::new(), None, Some(&policies));
    let registry = WorkerRegistry::new();
    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .expect("register a ready worker");
    recompute(&state, &registry, config);
    Gateway {
        state,
        engine,
        _policies: policies,
    }
}

async fn answer(state: &ProbeState) -> (StatusCode, serde_json::Value) {
    let response = state.readiness_response();
    (response.status(), json_of(response).await)
}

/// The count's call alone ends no wait: the upkeep behind it does.
#[tokio::test]
async fn a_gateway_under_a_share_of_auto_is_not_ready_before_a_first_count() {
    let config = counting();
    for share in [Some(r#""auto""#), None] {
        let gateway = gateway_under(&config, sharing(&config, 1, share));
        let (status, body) = answer(&gateway.state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            body,
            json!({
                "status": "not ready",
                "reason": "no count of gateways yet for `share: auto` (the mesh, --router-selector or the controller)"
            })
        );
        gateway.engine.set_hosts(NonZeroU32::MIN);
        let (_, body) = answer(&gateway.state).await;
        assert_eq!(body["reason"], NO_COUNT_OF_GATEWAYS, "ahead of the upkeep");
        gateway.engine.sweep(Instant::now());
        assert_eq!(answer(&gateway.state).await.0, StatusCode::OK);
    }

    let numbered = gateway_under(&config, sharing(&config, 1, Some("0.5")));
    assert_eq!(answer(&numbered.state).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_gateway_that_is_told_no_count_waits_for_none() {
    for config in [under_a_controller(), discovering(&[]), regular_config()] {
        for share in [None, Some(r#""auto""#)] {
            let gateway = gateway_under(&config, sharing(&config, 1, share));
            assert!(!gateway.engine.awaits_hosts());
            assert_eq!(answer(&gateway.state).await.0, StatusCode::OK);
        }
    }
}

#[tokio::test]
async fn a_ready_gateway_turns_back_under_a_share_of_auto_before_any_count() {
    let config = counting();
    let gateway = gateway_under(&config, sharing(&config, 1, Some("1")));
    assert_eq!(answer(&gateway.state).await.0, StatusCode::OK);
    let auto = sharing(&config, 2, Some(r#""auto""#));
    gateway.engine.apply(auto).expect("a later generation");
    let (status, body) = answer(&gateway.state).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["reason"], NO_COUNT_OF_GATEWAYS);
    gateway.engine.set_hosts(NonZeroU32::MIN);
    gateway.engine.sweep(Instant::now());
    assert_eq!(answer(&gateway.state).await.0, StatusCode::OK);

    let told = gateway_under(&config, sharing(&config, 1, Some("1")));
    told.engine.set_hosts(NonZeroU32::MIN);
    let auto = sharing(&config, 2, Some(r#""auto""#));
    told.engine.apply(auto).expect("a later generation");
    assert_eq!(answer(&told.state).await.0, StatusCode::OK);
}

#[test]
fn a_gateway_with_a_mesh_or_a_selecting_watch_promises_its_engine_a_count() {
    let config = regular_config();
    let address: SocketAddr = "127.0.0.1:39528".parse().expect("an address");
    let mesh = smg_mesh::MeshServerConfig {
        self_name: "g1".to_owned(),
        bind_addr: address,
        advertise_addr: address,
        init_peers: Vec::new(),
        mtls_config: None,
    };
    let selecting = MeshDiscoveryConfig {
        router_selector: [("role".to_owned(), "router".to_owned())].into(),
        ..MeshDiscoveryConfig::default()
    };
    let cases = [
        (Some(mesh), None, true),
        (None, Some(selecting), true),
        (None, Some(MeshDiscoveryConfig::default()), false),
        (None, None, false),
    ];
    for (mesh, watch, waits) in cases {
        let server = ServerConfig {
            mesh_server_config: mesh,
            mesh_discovery_config: watch,
            ..ServerConfig::minimal(config.clone())
        };
        let stages = config.stage_table(stages_of_the_count(&server, None));
        let document = sharing_document(1, Some(r#""auto""#));
        let spec = config.hosted_policy(&document, &stages).expect("a spec");
        assert_eq!(InProcess::new(spec).awaits_hosts(), waits);
    }
}

#[tokio::test(start_paused = true)]
async fn a_gateway_with_no_count_finds_its_share_from_its_workers_reports() {
    let config = regular_config();
    let registry = Arc::new(WorkerRegistry::new());
    let mut reports = HashMap::new();
    let mut workers = Vec::new();
    for url in ["http://w1:8080", "http://w2:8080"] {
        let worker = http_worker(url, WorkerStatus::Ready);
        (0..8).for_each(|_| worker.increment_load());
        workers.push(Arc::clone(&worker));
        registry.register(worker).expect("register a ready worker");
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.loads[0].num_running_reqs = 16;
        reports.insert(url.to_owned(), report);
    }
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{"rate_limits":
                [{"requests_per_minute":16,"mode":"enforce"}]}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("a policy spec");
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    let spec = config.hosted_policy(&document, &stages).expect("a spec");
    let mut loads = None;
    let feed = TestFeed::attached_to(|attached| loads = attached);
    let data = WorkerData::of(registry, loads, None);
    let (engine, task) = InProcess::start(spec, data);
    assert!(!engine.awaits_hosts());
    #[expect(
        clippy::disallowed_methods,
        reason = "the case's runtime ends the engine's task"
    )]
    let _task = tokio::spawn(task);
    for _ in 0..8 {
        feed.publish(&reports);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
    }
    let list = PublishedList::new(Arc::from(workers));
    let asks = PlaceRequest::of("llama-3", WorkerLists::Single(list.lent()));
    let passed = (0..16).filter(|_| engine.place(&asks).is_ok()).count();
    assert_eq!(passed, 8, "half of 16 requests/min");
    assert_eq!(
        hosts_shown(engine),
        "smg_policy_hosts 0",
        "no host count stated"
    );
}

#[test]
fn a_standalone_rate_limit_under_auto_polls_backend_loads() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{"rate_limits":
                [{"requests_per_minute":16,"mode":"enforce"}]}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("rate-limit-only auto spec");
    let config = RouterConfig {
        grand_central: true,
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    let spec = config
        .hosted_policy(&document, &stages)
        .expect("valid spec");
    assert!(
        spec.needs().loads,
        "standalone host declares load-feed demand"
    );
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let policies = Arc::new(PolicyRegistry::of_config(&config));
    policies.set_engine(engine);
    let registry = Arc::new(WorkerRegistry::new());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9100")
            .model(ModelCard::new("llama-3"))
            .build(),
    );
    let _ = registry.register(Arc::clone(&worker));
    let monitor = WorkerMonitor::new(registry, Arc::clone(&policies), 10, false, true);
    assert!(policies.needs_backend_loads());
    assert!(monitor.loads_wanted(std::slice::from_ref(&worker)));
}

#[test]
fn a_standalone_round_robin_spec_without_admissions_does_not_poll_backend_loads() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let config = RouterConfig {
        grand_central: true,
        disable_load_monitoring: true,
        ..RouterConfig::default()
    };
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    for spec_json in [
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{"share":0.5,"rate_limits":
                [{"requests_per_minute":16,"mode":"enforce"}]}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    ] {
        let document: PolicySpec = serde_json::from_str(spec_json).expect("valid spec");
        let spec = config
            .hosted_policy(&document, &stages)
            .expect("valid hosted spec");
        assert!(
            !spec.needs().loads,
            "standalone spec with no share: auto admission must not demand load polling"
        );
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let policies = Arc::new(PolicyRegistry::of_config(&config));
        policies.set_engine(engine);
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:9100")
                .model(ModelCard::new("llama-3"))
                .build(),
        );
        let _ = registry.register(Arc::clone(&worker));
        let monitor = WorkerMonitor::new(registry, Arc::clone(&policies), 10, false, true);
        assert!(!policies.needs_backend_loads());
        assert!(!monitor.loads_wanted(std::slice::from_ref(&worker)));
    }
}

#[tokio::test(start_paused = true)]
async fn a_standalone_gateway_under_fan_out_keeps_full_rate_limit_and_resumes_after() {
    use smg_grand_central::engine::fingerprint;
    use smg_worker::load::inflight::WorkerLoadGuard;

    let config = regular_config();
    let registry = Arc::new(WorkerRegistry::new());
    let mut reports = HashMap::new();
    let mut workers = Vec::new();
    for url in ["http://w1:8080", "http://w2:8080"] {
        let worker = http_worker(url, WorkerStatus::Ready);
        (0..2).for_each(|_| worker.increment_load());
        workers.push(Arc::clone(&worker));
        registry.register(worker).expect("register a ready worker");
        let mut report = one_rank_load(0, 0.0, 0.0);
        report.loads[0].num_running_reqs = 16;
        reports.insert(url.to_owned(), report);
    }
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{"rate_limits":
                [{"by":"tenant","requests_per_minute":16,"mode":"enforce"}]}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("a policy spec");
    let server = ServerConfig::minimal(config.clone());
    let stages = config.stage_table(stages_of_the_count(&server, None));
    let spec = config.hosted_policy(&document, &stages).expect("a spec");
    let mut loads = None;
    let feed = TestFeed::attached_to(|attached| loads = attached);
    let data = WorkerData::of(registry, loads, None);
    let (engine, task) = InProcess::start(spec, data);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case's runtime ends the engine's task"
    )]
    let _task = tokio::spawn(task);

    let fan_out_guard = WorkerLoadGuard::with_key(Arc::clone(&workers[0]), None)
        .keeping_with_release(Box::new(engine.hold_fan_out()));
    for _ in 0..8 {
        feed.publish(&reports);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
    }
    let list = PublishedList::new(Arc::from(workers.clone()));
    let mut during = PlaceRequest::of("llama-3", WorkerLists::Single(list.lent()));
    during.tenant = Some("during");
    during.tenant_hash = fingerprint(b"during");
    let passed = (0..16).filter(|_| engine.place(&during).is_ok()).count();
    assert_eq!(passed, 16, "fanned-out lone gateway keeps full 16/min");

    drop(fan_out_guard);
    for worker in &workers {
        (0..6).for_each(|_| worker.increment_load());
    }
    tokio::time::advance(Duration::from_secs(1)).await;
    for _ in 0..14 {
        feed.publish(&reports);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
    }
    let mut after = PlaceRequest::of("llama-3", WorkerLists::Single(list.lent()));
    after.tenant = Some("after");
    after.tenant_hash = fingerprint(b"after");
    let passed = (0..16).filter(|_| engine.place(&after).is_ok()).count();
    assert_eq!(
        passed, 8,
        "after fan-out ends, 2-gateway 0.5 share enforces 8/min"
    );
}

fn hosts_shown(engine: &InProcess) -> String {
    let mut page = String::new();
    engine.render_series(&mut page);
    let shown = page
        .lines()
        .find(|line| line.starts_with("smg_policy_hosts "));
    shown.unwrap_or_default().to_owned()
}

fn mesh_of(members: &[(&str, &str)]) -> smg_mesh::ClusterState {
    let member = |&(name, address): &(&str, &str)| NodeState {
        name: name.to_owned(),
        address: address.to_owned(),
        status: NodeStatus::Alive as i32,
        ..Default::default()
    };
    let members = members
        .iter()
        .map(|named| (named.0.to_owned(), member(named)));
    Arc::new(parking_lot::RwLock::new(members.collect()))
}

#[tokio::test(start_paused = true)]
async fn a_mesh_only_start_tells_its_engine_1_once_it_has_sought_its_peers() {
    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let spec = sharing(&config, 1, None);
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = Arc::new(context.expect("a context"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    context.policy_registry.set_engine(engine);
    let sought = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&sought);
    let seeded = Arc::new(AtomicBool::new(true));
    let seed_flag = Arc::clone(&seeded);
    let restarted = [("g1", "10.1.0.1:7000"), ("g1-before", "10.1.0.1:7000")];
    let state = mesh_of(&restarted);
    let (membership_tx, changes) = watch::channel(0u64);
    let named = Some(MeshFeed {
        self_name: "g1".to_owned(),
        sought: Box::new(move || {
            let seed = seed_flag
                .load(Ordering::Relaxed)
                .then(|| NonZeroU32::new(3).expect("non-zero"));
            (flag.load(Ordering::Relaxed), seed)
        }),
        changes,
        members: MemberTable::new(Arc::clone(&state), "g1"),
    });
    let mesh = Some(state);
    let mesh_count = CountSource::Mesh;
    let tasks = start_discovery(None, None, &context, mesh, named, Some(39527), mesh_count);
    let tasks = tasks.await;
    assert_eq!(tasks.0.len(), 1, "the mesh's count");
    assert_eq!(hosts_shown(engine), "smg_policy_hosts 0");
    tokio::time::sleep(Duration::from_secs(600)).await;
    assert_eq!(
        hosts_shown(engine),
        "smg_policy_hosts 0",
        "peers not sought"
    );
    sought.store(true, Ordering::Relaxed);
    membership_tx.send_modify(|v| *v += 1);
    tokio::task::yield_now().await;
    assert_eq!(hosts_shown(engine), "smg_policy_hosts 3");
    seeded.store(false, Ordering::Relaxed);
    membership_tx.send_modify(|v| *v += 1);
    tokio::task::yield_now().await;
    assert_eq!(hosts_shown(engine), "smg_policy_hosts 1");
}

#[tokio::test(start_paused = true)]
async fn a_mesh_count_updates_auto_bound_in_classic_mode() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = Arc::new(context.expect("a context"));
    assert!(context.policy_registry.engine().is_none(), "classic");
    let bucket = context.rate_limiter.as_ref().expect("rate limiter");
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "200")
                .build(),
        ))
        .expect("register");
    for _ in 0..8 {
        if bucket.available_tokens() == 180.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 180.0);

    let peers = [("g0", "10.1.0.1:7000"), ("g1", "10.1.0.2:7000")];
    let state = mesh_of(&peers);
    let (_tx, changes) = watch::channel(0u64);
    let named = Some(MeshFeed {
        self_name: "g0".to_owned(),
        sought: Box::new(|| (true, None)),
        changes,
        members: MemberTable::new(Arc::clone(&state), "g0"),
    });
    let tasks = start_discovery(
        None,
        None,
        &context,
        Some(state),
        named,
        Some(39527),
        CountSource::Mesh,
    )
    .await;
    assert_eq!(tasks.0.len(), 1, "the mesh's count");
    for _ in 0..8 {
        if bucket.available_tokens() == 90.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 90.0);
}

#[tokio::test(start_paused = true)]
async fn a_start_whose_count_is_not_the_meshs_runs_no_mesh_count() {
    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let spec = sharing(&config, 1, None);
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = Arc::new(context.expect("a context"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    context.policy_registry.set_engine(engine);
    let peers = [("g0", "10.1.0.1:7000"), ("g2", "10.1.0.2:7000")];
    for source in [
        CountSource::Pods,
        CountSource::Controller,
        CountSource::Alone,
    ] {
        let state = mesh_of(&peers);
        let (_tx, changes) = watch::channel(0u64);
        let named = Some(MeshFeed {
            self_name: "g0".to_owned(),
            sought: Box::new(|| (true, None)),
            changes,
            members: MemberTable::new(Arc::clone(&state), "g0"),
        });
        let mesh = Some(state);
        let tasks = start_discovery(None, None, &context, mesh, named, Some(39527), source);
        let tasks = tasks.await;
        assert!(tasks.0.is_empty(), "{source:?}: no task");
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(hosts_shown(engine), "smg_policy_hosts 0", "{source:?}");
    }
}

#[traced_test]
#[tokio::test]
async fn a_start_under_classic_reads_no_router_watch_from_the_router_settings() {
    let mut config = counting();
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = Arc::new(context.expect("a context"));
    assert!(context.policy_registry.engine().is_none(), "classic");
    let mesh: smg_mesh::ClusterState = Arc::default();
    let alone = CountSource::Alone;
    let tasks = start_discovery(None, None, &context, Some(mesh), None, Some(39527), alone);
    let tasks = tasks.await;
    assert!(tasks.0.is_empty(), "no task");
    for line in ["Router discovery", "router discovery"] {
        assert!(!logs_contain(line), "no line of the watch");
    }

    let named = context.router_config.router_watch();
    assert!(named.is_some(), "the router settings name the watch");
    let tasks = start_discovery(None, named, &context, None, None, None, alone).await;
    assert!(tasks.0.is_empty(), "no task");
    assert!(logs_contain("Skipping router discovery"));
}

#[traced_test]
#[tokio::test]
async fn the_router_settings_watch_takes_no_state_of_a_callers_mesh() {
    if kube::Config::infer().await.is_ok() {
        return;
    }
    let mut config = counting();
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let spec = sharing(&config, 1, None);
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = Arc::new(context.expect("a context"));
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    context.policy_registry.set_engine(engine);
    let mesh: smg_mesh::ClusterState = Arc::default();
    let live = Some(Arc::clone(&mesh));
    let pods = CountSource::Pods;
    let tasks = start_discovery(None, None, &context, live, None, Some(39527), pods).await;
    assert!(tasks.0.is_empty(), "no client's settings: no watch runs");
    assert!(logs_contain(
        "Failed to start router discovery for the count of gateways"
    ));
    for line in ["Mesh router discovery", "mesh router discovery"] {
        assert!(!logs_contain(line), "no line of the mesh's discovery");
    }
    assert!(mesh.read().is_empty(), "no member written");
}

#[test]
fn the_watch_for_the_count_alone_is_handed_no_state_of_a_mesh() {
    let named = |app: &str| MeshDiscoveryConfig {
        router_selector: [("app".to_owned(), app.to_owned())].into(),
        ..MeshDiscoveryConfig::default()
    };
    let (own, told) = (named("own"), named("told"));
    let empty = MeshDiscoveryConfig::default();
    let handed = |own: Option<&MeshDiscoveryConfig>, told: Option<&MeshDiscoveryConfig>| {
        let mesh: smg_mesh::ClusterState = Arc::default();
        let handed = watch_handed(own.cloned(), told.cloned(), Some(mesh));
        handed.map(|(watch, mesh)| (watch.router_selector.get("app").cloned(), mesh.is_some()))
    };
    let of = |app: &str, mesh: bool| Some((Some(app.to_owned()), mesh));
    assert_eq!(handed(None, Some(&told)), of("told", false));
    assert_eq!(handed(Some(&empty), Some(&told)), of("told", false));
    assert_eq!(handed(Some(&own), Some(&told)), of("own", true));
    assert_eq!(handed(Some(&own), None), of("own", true));
    assert_eq!(handed(Some(&empty), None), Some((None, true)));
    assert_eq!(handed(None, None), None);
}

#[traced_test]
#[tokio::test(start_paused = true)]
async fn mesh_startup_seeds_auto_bound_until_gossip_converges() {
    use smg_mesh::MeshServerBuilder;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let context = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("a context"),
    );
    let bucket = context.rate_limiter.as_ref().expect("rate limiter");
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "5120")
                .build(),
        ))
        .expect("register");
    for _ in 0..8 {
        if bucket.available_tokens() == 4608.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 4608.0);

    let self_addr: SocketAddr = "10.0.0.1:39527".parse().expect("self addr");
    let peers: Vec<SocketAddr> = [
        "10.0.0.1:39527",
        "10.0.0.2:39527",
        "10.0.0.2:39527",
        "10.0.0.3:39527",
        "10.0.0.4:39527",
    ]
    .into_iter()
    .map(|addr| addr.parse().expect("peer addr"))
    .collect();
    let (_server, handler) =
        MeshServerBuilder::new("g1".to_owned(), self_addr, self_addr, peers).build();
    let handler = Arc::new(handler);
    let state = handler.state.clone();
    let (notify, changes) = watch::channel(0u64);
    let mut feed = MeshFeed::from_handler(Arc::clone(&handler));
    feed.changes = changes;
    let named = Some(feed);
    let _tasks = start_discovery(
        None,
        None,
        &context,
        Some(Arc::clone(&state)),
        named,
        Some(39527),
        CountSource::Mesh,
    )
    .await;
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1152.0, "seeded before any peer");
    assert!(logs_contain(
        "Admission bound: shared across 4 gateways, from --mesh-peer-urls"
    ));

    let alive = |name: &str, addr: &str| {
        (
            name.to_owned(),
            NodeState {
                name: name.to_owned(),
                address: addr.to_owned(),
                status: NodeStatus::Alive as i32,
                ..Default::default()
            },
        )
    };
    state.write().extend([alive("g2", "10.0.0.2:39527")]);
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1152.0, "2 of 4 live");

    state.write().extend([alive("g3", "10.0.0.3:39527")]);
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1152.0, "3 of 4 live");

    state.write().extend([alive("g4", "10.0.0.4:39527")]);
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1152.0, "converged at 4");

    if let Some(gone) = state.write().get_mut("g4") {
        gone.status = NodeStatus::Down as i32;
    }
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        if bucket.available_tokens() == 1536.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1536.0, "post-convergence leave");
}

#[tokio::test(start_paused = true)]
async fn mesh_startup_seed_drops_when_dead_peer_finishes_first_probe() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let context = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("a context"),
    );
    let bucket = context.rate_limiter.as_ref().expect("rate limiter");
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "5120")
                .build(),
        ))
        .expect("register");
    for _ in 0..8 {
        if bucket.available_tokens() == 4608.0 {
            break;
        }
        tokio::task::yield_now().await;
    }

    let state = mesh_of(&[
        ("g1", "10.0.0.1:39527"),
        ("g2", "10.0.0.2:39527"),
        ("g3", "10.0.0.3:39527"),
    ]);
    let all_sought = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&all_sought);
    let (notify, changes) = watch::channel(0u64);
    let named = Some(MeshFeed {
        self_name: "g1".to_owned(),
        sought: Box::new(move || {
            let seed = (!flag.load(Ordering::Acquire)).then(|| NonZeroU32::new(4).unwrap());
            (true, seed)
        }),
        changes,
        members: MemberTable::new(Arc::clone(&state), "g1"),
    });
    let _tasks = start_discovery(
        None,
        None,
        &context,
        Some(Arc::clone(&state)),
        named,
        Some(39527),
        CountSource::Mesh,
    )
    .await;
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1152.0);

    all_sought.store(true, Ordering::Release);
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        if bucket.available_tokens() == 1536.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 1536.0);
}

#[traced_test]
#[tokio::test(start_paused = true)]
async fn mesh_startup_seed_logs_retirement_when_sole_peer_fails() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let mut config = discovering(&[]);
    config.grand_central = false;
    config.health_check.disable_health_check = true;
    let context = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("a context"),
    );
    let bucket = context.rate_limiter.as_ref().expect("rate limiter");
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "5120")
                .build(),
        ))
        .expect("register");
    for _ in 0..8 {
        if bucket.available_tokens() == 4608.0 {
            break;
        }
        tokio::task::yield_now().await;
    }

    let state = mesh_of(&[("g1", "10.0.0.1:39527")]);
    let sought = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&sought);
    let (notify, changes) = watch::channel(0u64);
    let named = Some(MeshFeed {
        self_name: "g1".to_owned(),
        sought: Box::new(move || {
            let done = flag.load(Ordering::Acquire);
            (done, (!done).then(|| NonZeroU32::new(2).unwrap()))
        }),
        changes,
        members: MemberTable::new(Arc::clone(&state), "g1"),
    });
    let _tasks = start_discovery(
        None,
        None,
        &context,
        Some(Arc::clone(&state)),
        named,
        Some(39527),
        CountSource::Mesh,
    )
    .await;
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 2304.0);
    assert!(logs_contain("--mesh-peer-urls"));
    assert!(!logs_contain("bootstrap gateway count seed retired"));

    sought.store(true, Ordering::Release);
    notify.send_modify(|v| *v += 1);
    for _ in 0..8 {
        if bucket.available_tokens() == 4608.0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(bucket.available_tokens(), 4608.0);
    assert!(logs_contain("bootstrap gateway count seed retired"));
    assert!(logs_contain(
        "Admission bound: shared across 2 gateways, from --mesh-peer-urls"
    ));
}
