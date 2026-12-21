use std::{
    net::SocketAddr,
    pin::Pin,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use futures::{Stream, StreamExt as _};
use openai_protocol::{
    model_card::ModelCard,
    worker::{
        ConnectionMode, HealthCheckConfig, RuntimeType, WorkerModels, WorkerSpec, WorkerType,
    },
};
use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_grpc_client::{
    common_proto::{self as common, KvEventBatch},
    tokenspeed_scheduler::tokenspeed_proto::{
        self as ts,
        token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
    },
};
use smg_worker::{
    identity::basic::Worker,
    registry::{RemoteWorkerState, WorkerId},
};
use tokio::task::JoinHandle;
use tonic::{transport::Server, Request, Response, Status};
use tracing_test::traced_test;

use super::spawn_worker_event_reactions;
use crate::{
    app_context::AppContext,
    config::{PolicyConfig, RouterConfig},
    routers::grpc::{backend_client::BasicWorkerBuilder, test_engine::serve_on_loopback},
    workflow::steps::shared::UpdatePoliciesStep,
};

const MODEL: &str = "qwen3";

type ServerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;
type SeenRequests = Arc<Mutex<Vec<common::SubscribeKvEventsRequest>>>;

struct RecordingScheduler {
    seen: SeenRequests,
    batches_by_call: Vec<Vec<Result<KvEventBatch, Status>>>,
}

#[tonic::async_trait]
impl TokenSpeedScheduler for RecordingScheduler {
    type GenerateStream = ServerStream<ts::GenerateResponse>;
    type SubscribeKvEventsStream = ServerStream<KvEventBatch>;
    type GetTokenizerStream = ServerStream<common::GetTokenizerChunk>;

    async fn generate(
        &self,
        _: Request<ts::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn health_check(
        &self,
        _: Request<ts::HealthCheckRequest>,
    ) -> Result<Response<ts::HealthCheckResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn abort(
        &self,
        _: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_model_info(
        &self,
        _: Request<ts::GetModelInfoRequest>,
    ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_server_info(
        &self,
        _: Request<ts::GetServerInfoRequest>,
    ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_loads(
        &self,
        _: Request<ts::GetLoadsRequest>,
    ) -> Result<Response<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let call_idx = {
            let mut seen = self.seen.lock().unwrap();
            let idx = seen.len();
            seen.push(request.into_inner());
            idx
        };
        let batches = self
            .batches_by_call
            .get(call_idx)
            .or_else(|| self.batches_by_call.last())
            .cloned()
            .unwrap_or_default();
        Ok(Response::new(Box::pin(
            futures::stream::iter(batches).chain(futures::stream::pending()),
        )))
    }

    async fn flush_cache(
        &self,
        _: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn start_profile(
        &self,
        _: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn stop_profile(
        &self,
        _: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }

    async fn get_tokenizer(
        &self,
        _: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("test scheduler"))
    }
}

async fn serve_scheduler(
    batches: Vec<Result<KvEventBatch, Status>>,
) -> (SocketAddr, SeenRequests, JoinHandle<()>) {
    serve_scheduler_script(vec![batches]).await
}

async fn serve_scheduler_script(
    batches_by_call: Vec<Vec<Result<KvEventBatch, Status>>>,
) -> (SocketAddr, SeenRequests, JoinHandle<()>) {
    let seen = SeenRequests::default();
    let service = RecordingScheduler {
        seen: Arc::clone(&seen),
        batches_by_call,
    };
    let router = Server::builder().add_service(TokenSpeedSchedulerServer::new(service));
    let (addr, handle) = serve_on_loopback(router).await;
    (addr, seen, handle)
}

fn load_batch(running_requests: u32) -> KvEventBatch {
    KvEventBatch {
        dp_rank: Some(0),
        load: Some(common::EngineLoad {
            running_requests,
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn remote_grpc_state(worker_id: &str, addr: SocketAddr, version: u64) -> RemoteWorkerState {
    let url = format!("grpc://{addr}");
    let mut spec = WorkerSpec::new(&url);
    spec.connection_mode = ConnectionMode::Grpc;
    spec.runtime_type = RuntimeType::TokenSpeed;
    spec.models = WorkerModels::Single(Box::new(ModelCard::new(MODEL)));
    spec.health.disable_health_check = Some(true);
    RemoteWorkerState {
        worker_id: worker_id.to_owned(),
        model_id: MODEL.to_owned(),
        url,
        health: true,
        version,
        spec: serde_json::to_vec(&spec).expect("worker spec encodes"),
    }
}

fn local_grpc_worker(addr: SocketAddr) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn yaml_doc(yaml: &str, generation: u64) -> (PolicySpec, AppliedSpec) {
    let mut doc: PolicySpec = serde_yaml::from_str(yaml).expect("valid policy spec yaml");
    doc.generation = generation;
    let spec = AppliedSpec::validate(&doc).expect("valid policy spec");
    (doc, spec)
}

const PLAIN_ROUND_ROBIN: &str = "apiVersion: smg.policy/v1\nprofiles:\n  rr:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  - match: { model: \"*\" }\n    profile: rr\n";

fn preset_doc(name: &str, generation: u64) -> (PolicySpec, AppliedSpec) {
    let mut doc = PolicySpec::preset(name).expect("stock preset");
    doc.generation = generation;
    let spec = AppliedSpec::validate(&doc).expect("valid preset");
    (doc, spec)
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
}

async fn standalone_app(
    policy: PolicyConfig,
    disable_load_monitoring: bool,
    disable_tokenizer_autoload: bool,
) -> Arc<AppContext> {
    let mut config = RouterConfig::builder().policy(policy).build_unchecked();
    config.grand_central = true;
    config.disable_load_monitoring = disable_load_monitoring;
    config.disable_tokenizer_autoload = disable_tokenizer_autoload;
    Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("standalone context builds"),
    )
}

async fn spawn_and_await_reconciler_ready(app: &Arc<AppContext>) {
    let (addr, _seen, server) = serve_scheduler(Vec::new()).await;
    let barrier_id = "peer-startup-barrier";
    let barrier_url = format!("grpc://{addr}");
    let mut spec = WorkerSpec::new(&barrier_url);
    spec.connection_mode = ConnectionMode::Grpc;
    spec.runtime_type = RuntimeType::TokenSpeed;
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("barrier-model")));
    spec.health.disable_health_check = Some(true);
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: barrier_id.to_owned(),
            model_id: "barrier-model".to_owned(),
            url: barrier_url.clone(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&spec).expect("barrier spec encodes"),
        });

    spawn_worker_event_reactions(app);

    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    let deadline = Instant::now() + Duration::from_secs(3);
    while !monitor
        .subscribed_urls()
        .await
        .iter()
        .any(|u| u == &barrier_url)
    {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for startup barrier subscribe"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    app.worker_registry
        .remove_remote(&WorkerId::from_string(barrier_id.to_owned()))
        .expect("barrier worker removed");
    while !monitor.subscribed_urls().await.is_empty() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for startup barrier cleanup"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    server.abort();
}

#[tokio::test]
async fn a_mesh_imported_grpc_worker_opens_kv_events_stream_and_retires_on_removal() {
    let (addr, seen, server) = serve_scheduler(Vec::new()).await;
    let app = standalone_app(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096), true, true).await;
    spawn_and_await_reconciler_ready(&app).await;

    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state("peer-kv", addr, 1));

    wait_until("mesh-imported worker SubscribeKvEvents request", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    let requests = seen.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert!(!requests[0].loads_only, "{requests:?}");
    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    assert!(monitor.get_indexer(MODEL).is_some());

    app.worker_registry
        .remove_remote(&WorkerId::from_string("peer-kv".to_owned()))
        .expect("mesh worker removed");

    wait_until("kv index dropped after mesh removal", || {
        monitor.get_indexer(MODEL).is_none()
    })
    .await;
    monitor.stop().await;
    server.abort();
}

#[tokio::test]
async fn a_mesh_imported_grpc_worker_opens_loads_stream_and_restarts_on_replacement() {
    let (addr, seen, server) =
        serve_scheduler_script(vec![vec![Ok(load_batch(5))], vec![Ok(load_batch(11))]]).await;
    let app = standalone_app(PolicyConfig::RoundRobin, false, true).await;
    spawn_and_await_reconciler_ready(&app).await;

    let worker_url = format!("grpc://{addr}");
    let mut loads = app
        .worker_monitor
        .as_ref()
        .expect("worker monitor")
        .subscribe();

    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state("peer-load", addr, 1));

    wait_until("mesh-imported worker loads-only stream", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    assert!(seen.lock().unwrap()[0].loads_only);
    let snapshot = tokio::time::timeout(
        Duration::from_secs(3),
        loads.wait_for(|snap| snap.get(&worker_url).is_some()),
    )
    .await
    .expect("pushed load arrives on WorkerMonitor")
    .expect("watch stays open")
    .clone();
    assert_eq!(
        snapshot.get(&worker_url).unwrap().loads[0].num_running_reqs,
        5
    );

    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state("peer-load", addr, 2));

    wait_until("replacement restarts SubscribeKvEvents", || {
        seen.lock().unwrap().len() >= 2
    })
    .await;
    assert!(seen.lock().unwrap()[1].loads_only);
    tokio::time::timeout(
        Duration::from_secs(3),
        loads.wait_for(|snap| {
            snap.get(&worker_url)
                .is_some_and(|r| r.loads[0].num_running_reqs == 11)
        }),
    )
    .await
    .expect("replacement stream pushes updated load for the new worker object")
    .expect("watch stays open");

    app.kv_event_monitor.as_ref().unwrap().stop().await;
    server.abort();
}

#[tokio::test]
async fn put_pushed_hot_reload_reconciles_streams_under_disable_load_monitoring() {
    let (addr, seen, server) = serve_scheduler(vec![Ok(load_batch(9))]).await;
    let (initial_doc, _) = yaml_doc(PLAIN_ROUND_ROBIN, 1);
    let config = RouterConfig {
        grand_central: true,
        policy_spec: Some(initial_doc),
        disable_load_monitoring: true,
        disable_tokenizer_autoload: true,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("standalone context builds"),
    );
    spawn_worker_event_reactions(&app);

    let worker = local_grpc_worker(addr);
    let worker_url = worker.url().to_owned();
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&worker), None).await;

    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "round_robin under --disable-load-monitoring opens no stream"
    );

    let engine = app.policy_registry.engine().expect("in-process engine");
    let mut loads = app
        .worker_monitor
        .as_ref()
        .expect("worker monitor")
        .subscribe();

    let (doc, spec) = preset_doc("least_load", 2);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("least_load applies");

    wait_until("least_load opens loads-only stream", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    assert!(seen.lock().unwrap()[0].loads_only);
    let snapshot = tokio::time::timeout(
        Duration::from_secs(3),
        loads.wait_for(|snap| snap.get(&worker_url).is_some()),
    )
    .await
    .expect("pushed load arrives after hot-reload")
    .expect("watch stays open")
    .clone();
    assert_eq!(
        snapshot.get(&worker_url).unwrap().loads[0].num_running_reqs,
        9
    );

    let (doc, spec) = preset_doc("cache_aware", 3);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("cache_aware applies");

    wait_until("cache_aware upgrades stream to KV events", || {
        seen.lock().unwrap().iter().any(|req| !req.loads_only)
    })
    .await;
    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    assert!(monitor.get_indexer(MODEL).is_some());

    let (doc, spec) = yaml_doc(PLAIN_ROUND_ROBIN, 4);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("round_robin applies");

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        if monitor.get_indexer(MODEL).is_none() && monitor.subscribed_urls().await.is_empty() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for round_robin to retire stream under disable-load-monitoring"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        !worker.runtime_state().unwrap().pushes_load_records(),
        "retiring stream on reload clears pushed-load marker"
    );
    assert!(
        app.worker_monitor
            .as_ref()
            .unwrap()
            .load_snapshot()
            .get(&worker_url)
            .is_none(),
        "retiring stream on reload withdraws published load report"
    );
    monitor.stop().await;
    server.abort();
}

#[tokio::test]
async fn put_pushed_hot_reload_upgrades_and_downgrades_loads_and_events_streams() {
    let (addr, seen, server) = serve_scheduler(Vec::new()).await;
    let app = standalone_app(PolicyConfig::RoundRobin, false, true).await;
    spawn_worker_event_reactions(&app);

    let worker = local_grpc_worker(addr);
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("worker registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&worker), None).await;

    wait_until("initial round_robin opens loads-only stream", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    assert!(seen.lock().unwrap()[0].loads_only);
    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    assert!(monitor.get_indexer(MODEL).is_none());

    let engine = app.policy_registry.engine().expect("in-process engine");
    let (doc, spec) = preset_doc("cache_aware", 2);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("cache_aware applies");

    wait_until("cache_aware upgrades loads stream to events stream", || {
        seen.lock().unwrap().iter().any(|req| !req.loads_only)
    })
    .await;
    assert!(monitor.get_indexer(MODEL).is_some());

    let (doc, spec) = preset_doc("round_robin", 3);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("round_robin applies");

    wait_until("round_robin downgrades events stream back to loads", || {
        seen.lock().unwrap().len() >= 3 && monitor.get_indexer(MODEL).is_none()
    })
    .await;
    assert!(seen.lock().unwrap().last().unwrap().loads_only);
    monitor.stop().await;
    server.abort();
}

#[tokio::test]
async fn startup_and_broadcast_lag_reconcile_kv_streams_and_retire_missing_workers() {
    let (addr1, seen1, server1) = serve_scheduler(Vec::new()).await;
    let (addr2, seen2, server2) = serve_scheduler(Vec::new()).await;
    let app = standalone_app(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096), true, true).await;

    // Imported before spawn_worker_event_reactions starts.
    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state("peer-1", addr1, 1));
    spawn_worker_event_reactions(&app);

    wait_until("startup reconcile opens peer-1 stream", || {
        !seen1.lock().unwrap().is_empty()
    })
    .await;
    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    let first_url = format!("grpc://{addr1}");
    let first = app
        .worker_registry
        .get_by_url(&first_url)
        .expect("peer-1 registered");
    let first_weak = Arc::downgrade(&first);
    drop(first);

    // Overflow the 1024-slot broadcast channel without yielding so peer-1 removal and peer-2 import
    // must be picked up by lag reconciliation.
    app.worker_registry
        .remove_remote(&WorkerId::from_string("peer-1".to_owned()))
        .expect("peer-1 removed");
    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state("peer-2", addr2, 1));
    for i in 0..1100u32 {
        let http = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 20_000 + (i % 100)))
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("flood"))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        let id = app.worker_registry.register_or_replace(http);
        let _ = app.worker_registry.remove(&id);
    }

    wait_until("lag reconcile opens peer-2 and retires peer-1", || {
        !seen2.lock().unwrap().is_empty() && first_weak.upgrade().is_none()
    })
    .await;
    assert!(!seen2.lock().unwrap()[0].loads_only);

    monitor.stop().await;
    server1.abort();
    server2.abort();
}

#[tokio::test]
async fn gateway_under_controller_opens_no_kv_stream_on_events_or_put_pushed() {
    let (addr, seen, server) = serve_scheduler(Vec::new()).await;
    let mut config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .build_unchecked();
    config.grand_central = true;
    config.grand_central_address = Some("127.0.0.1:1".to_owned());
    config.disable_tokenizer_autoload = true;
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("controller-following context builds"),
    );
    assert!(app.follows_controller());
    spawn_worker_event_reactions(&app);

    let worker = local_grpc_worker(addr);
    app.worker_registry
        .register(worker)
        .expect("worker registers");
    let engine = app.policy_registry.engine().expect("engine");
    let (doc, spec) = preset_doc("cache_aware", 2);
    app.policy_registry
        .put_pushed(engine, &app.worker_registry, doc, spec)
        .expect("pushed spec applies");

    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        seen.lock().unwrap().is_empty(),
        "remote gateway under controller opens no SubscribeKvEvents stream"
    );
    assert!(app
        .kv_event_monitor
        .as_ref()
        .unwrap()
        .get_indexer(MODEL)
        .is_none());

    app.kv_event_monitor.as_ref().unwrap().stop().await;
    server.abort();
}

#[tokio::test]
async fn local_registration_skips_reconciler_until_policy_step_applies_hint() {
    let (addr, seen, server) = serve_scheduler(Vec::new()).await;
    let app = standalone_app(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        false,
        true,
    )
    .await;
    spawn_and_await_reconciler_ready(&app).await;

    let worker = local_grpc_worker(addr);
    app.worker_registry
        .register(Arc::clone(&worker))
        .expect("local worker registers");

    tokio::time::sleep(Duration::from_millis(150)).await;
    let monitor = app.kv_event_monitor.as_ref().expect("kv monitor");
    assert!(
        seen.lock().unwrap().is_empty(),
        "local registration must wait for UpdatePoliciesStep instead of opening default-policy stream"
    );
    assert!(monitor.get_indexer(MODEL).is_none());

    UpdatePoliciesStep::register(&app, std::slice::from_ref(&worker), Some("round_robin")).await;
    wait_until("policy step opens loads-only stream", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    let requests = seen.lock().unwrap().clone();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].loads_only, "{requests:?}");
    assert!(monitor.get_indexer(MODEL).is_none());

    monitor.stop().await;
    server.abort();
}

#[tokio::test]
#[traced_test]
async fn reap_removal_logs_panic_without_unwinding_reconciler() {
    let mut set = tokio::task::JoinSet::new();
    set.spawn(async { panic!("boom") });
    let ended = set.join_next().await.expect("task joins");
    super::reap_removal(ended);
    assert!(logs_contain("KV stream removal task failed"));
}

#[tokio::test]
async fn local_replacement_reconciles_after_timed_out_policy_step() {
    let (addr, seen, server) =
        serve_scheduler_script(vec![vec![Ok(load_batch(3))], vec![Ok(load_batch(13))]]).await;
    let app = standalone_app(
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        false,
        true,
    )
    .await;
    spawn_and_await_reconciler_ready(&app).await;

    let worker_url = format!("grpc://{addr}");
    let mut loads = app
        .worker_monitor
        .as_ref()
        .expect("worker monitor")
        .subscribe();

    let worker_id = WorkerId::from_string("peer-claimed-local".to_owned());
    app.worker_registry
        .on_remote_worker_state(&remote_grpc_state(worker_id.as_str(), addr, 1));
    wait_until("initial mesh worker opens events stream", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    tokio::time::timeout(
        Duration::from_secs(3),
        loads.wait_for(|snap| {
            snap.get(&worker_url)
                .is_some_and(|r| r.loads[0].num_running_reqs == 3)
        }),
    )
    .await
    .expect("initial pushed load arrives")
    .expect("watch stays open");
    let expected_revision = app
        .worker_registry
        .get(&worker_id)
        .expect("mesh worker present")
        .revision();

    let replacement = local_grpc_worker(addr);
    assert!(app.worker_registry.replace_claiming_local(
        &worker_id,
        Arc::clone(&replacement),
        expected_revision,
    ));

    wait_until(
        "reconciler restarts local replacement stream without UpdatePoliciesForWorkerStep",
        || seen.lock().unwrap().len() >= 2,
    )
    .await;
    let requests = seen.lock().unwrap().clone();
    assert_eq!(requests.len(), 2);
    assert!(!requests[1].loads_only, "{requests:?}");
    tokio::time::timeout(
        Duration::from_secs(3),
        loads.wait_for(|snap| {
            snap.get(&worker_url)
                .is_some_and(|r| r.loads[0].num_running_reqs == 13)
        }),
    )
    .await
    .expect("replacement stream delivers loads for the new worker object")
    .expect("watch stays open");

    app.kv_event_monitor.as_ref().unwrap().stop().await;
    server.abort();
}
