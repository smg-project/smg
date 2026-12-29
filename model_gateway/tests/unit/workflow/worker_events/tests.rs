#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    collections::HashMap,
    fs,
    io::{Cursor, Write},
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::{header::RETRY_AFTER, StatusCode};
use futures::Stream;
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::{
    messages::CountMessageTokensRequest, model_card::ModelCard, UNKNOWN_MODEL_ID,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use smg_grand_central::service::{
    controller::{Controller, Scope, State},
    proto::{
        grand_central_client::GrandCentralClient, worker_event::Event, DeregisterWorkerRequest,
        HealthPolicy, RegisterWorkerRequest, Role, WatchWorkersRequest, WireMode,
        WorkerEvent as ProtoWorkerEvent, WorkerRow, WorkerSpec, WorkerStatus as ProtoWorkerStatus,
    },
    protocol::PRINCIPAL_ENTRY,
};
use smg_grpc_client::{
    common_proto as common,
    tokenizer_bundle::StreamBundle,
    tokenspeed_proto::{
        self as ts,
        token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
    },
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    jobs::queue::testing::QueueTest,
    registry::WorkerId,
    test_support::RefusedAddress,
    worker::WorkerStatus,
};
use tokio::sync::{broadcast::error::TryRecvError, oneshot, Notify};
use tonic::{
    transport::{Channel, Server},
    Request, Response, Status,
};
use zip::{write::SimpleFileOptions, ZipWriter};

use super::{is_standing_ready_import, spawn_worker_event_reactions};
use crate::{
    app_context::{
        testing::app_context_for_tests,
        worker_follower_tests::{controller_config, controller_shutdown},
        AppContext,
    },
    config::RouterConfig,
    middleware::{test_support::json_of, TenantRequestMeta},
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    routers::{
        common::snapshot::WorkerRegistry,
        error,
        grpc::{
            backend_client::BasicWorkerBuilder, mode::Mode, router::GrpcRouter,
            test_engine::serve_on_loopback,
        },
        RouterTrait,
    },
    server::health::ProbeState,
    tenant::TenantKey,
    workflow::{
        note_tokenizer_load_outcome,
        tokenizer_registration::{
            note_tokenizer_removed, test_support::tokenizer_dir, PendingReadyRecovery,
        },
        Job, JobQueue, JobQueueConfig, TokenizerConfigRequest, TokenizerLoadFailure,
        WorkflowEngines,
    },
};

const WAIT: Duration = Duration::from_secs(15);

type TokenizerStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

struct AttemptGate {
    fail_up_to: usize,
    pause_on: &'static [usize],
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

struct TokenizerStubEngine {
    calls: Arc<AtomicUsize>,
    bundle: Arc<StreamBundle>,
    healthy: Arc<AtomicBool>,
    gate: Option<AttemptGate>,
}

#[tonic::async_trait]
impl TokenSpeedScheduler for TokenizerStubEngine {
    type GenerateStream = TokenizerStream<ts::GenerateResponse>;
    type SubscribeKvEventsStream = TokenizerStream<common::KvEventBatch>;
    type GetTokenizerStream = TokenizerStream<common::GetTokenizerChunk>;

    async fn generate(
        &self,
        _request: Request<ts::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn health_check(
        &self,
        _request: Request<ts::HealthCheckRequest>,
    ) -> Result<Response<ts::HealthCheckResponse>, Status> {
        let healthy = self.healthy.load(Ordering::SeqCst);
        Ok(Response::new(ts::HealthCheckResponse {
            healthy,
            message: if healthy { "ok" } else { "unhealthy" }.to_owned(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_model_info(
        &self,
        _request: Request<ts::GetModelInfoRequest>,
    ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_server_info(
        &self,
        _request: Request<ts::GetServerInfoRequest>,
    ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_loads(
        &self,
        _request: Request<ts::GetLoadsRequest>,
    ) -> Result<Response<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn subscribe_kv_events(
        &self,
        _request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(gate) = &self.gate {
            if gate.pause_on.contains(&call) {
                gate.entered.notify_one();
                gate.release.notified().await;
            }
            if call <= gate.fail_up_to {
                return Err(Status::unavailable("engine warming up"));
            }
        }
        let chunk = common::GetTokenizerChunk {
            data: self
                .bundle
                .read_bytes()
                .map_err(|err| Status::internal(err.to_string()))?,
            sha256: self.bundle.sha256.clone(),
        };
        Ok(Response::new(Box::pin(futures::stream::once(async move {
            Ok(chunk)
        }))))
    }
}

fn chat_tokenizer_dir() -> tempfile::TempDir {
    let dir = tokenizer_dir();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template": "hello"}"#,
    )
    .expect("tokenizer_config.json");
    dir
}

fn bundle_from_dir(dir: &tempfile::TempDir) -> Arc<StreamBundle> {
    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        archive
            .start_file(name, SimpleFileOptions::default())
            .expect("zip entry");
        let bytes = fs::read(dir.path().join(name)).expect("read tokenizer file");
        archive.write_all(&bytes).expect("write zip entry");
    }
    let compressed = archive.finish().expect("finish zip").into_inner();
    let sha256 = Sha256::digest(&compressed)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Arc::new(StreamBundle::from_bytes(&compressed, sha256).expect("stream bundle"))
}

async fn spawn_tokenizer_engine(
    calls: Arc<AtomicUsize>,
    bundle: Arc<StreamBundle>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    spawn_tokenizer_engine_with_health(calls, bundle, Arc::new(AtomicBool::new(true))).await
}

async fn spawn_tokenizer_engine_with_health(
    calls: Arc<AtomicUsize>,
    bundle: Arc<StreamBundle>,
    healthy: Arc<AtomicBool>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    spawn_tokenizer_engine_inner(calls, bundle, healthy, None).await
}

async fn spawn_gated_tokenizer_engine(
    calls: Arc<AtomicUsize>,
    bundle: Arc<StreamBundle>,
    gate: AttemptGate,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    spawn_tokenizer_engine_inner(calls, bundle, Arc::new(AtomicBool::new(true)), Some(gate)).await
}

async fn spawn_tokenizer_engine_inner(
    calls: Arc<AtomicUsize>,
    bundle: Arc<StreamBundle>,
    healthy: Arc<AtomicBool>,
    gate: Option<AttemptGate>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let service = TokenSpeedSchedulerServer::new(TokenizerStubEngine {
        calls,
        bundle,
        healthy,
        gate,
    });
    let router = Server::builder().add_service(service);
    serve_on_loopback(router).await
}

fn operator<T>(body: T) -> Request<T> {
    let mut request = Request::new(body);
    request
        .metadata_mut()
        .insert(PRINCIPAL_ENTRY, "test-operator".parse().expect("principal"));
    request
}

fn count_request(model: &str) -> CountMessageTokensRequest {
    serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .expect("count request")
}

async fn readiness_answer(state: &ProbeState) -> (StatusCode, Value) {
    let response = state.readiness_response();
    (response.status(), json_of(response).await)
}

async fn build_followed_gateway(
    gateway_address: SocketAddr,
    tokenizer_path: Option<String>,
) -> (Arc<AppContext>, Arc<ProbeState>) {
    let config = RouterConfig {
        port: 0,
        grand_central: true,
        grand_central_address: Some(gateway_address.to_string()),
        tokenizer_path,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts"),
    );
    app.worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&app),
        ))
        .ok();
    app.workflow_engines
        .set(WorkflowEngines::new(&app.router_config))
        .ok();
    let state = ProbeState::new(app.inflight_tracker.clone());
    (app, state)
}

async fn start_followed_gateway(
    gateway_address: SocketAddr,
    tokenizer_path: Option<String>,
) -> (Arc<AppContext>, Arc<ProbeState>) {
    let (app, state) = build_followed_gateway(gateway_address, tokenizer_path).await;
    spawn_worker_event_reactions(&app);
    (app, state)
}

/// Wait until `spawn_worker_event_reactions` has processed all registry events emitted so far.
async fn wait_for_event_fence(app: &AppContext, sentinel: &str) {
    assert!(app
        .tokenizer_load_failures
        .record(sentinel, TokenizerLoadFailure::Failed("fence".to_owned())));
    let marker = Arc::new(
        BasicWorkerBuilder::new(format!("http://{sentinel}:8000"))
            .model(ModelCard::new(sentinel))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    let marker_id = app
        .worker_registry
        .register(marker)
        .expect("register fence worker");
    app.worker_registry.remove(&marker_id);
    tokio::time::timeout(WAIT, async {
        while app.tokenizer_load_failures.get(sentinel).is_some() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("worker event reactions reached fence");
}

async fn register_grpc_worker(
    control: &mut GrandCentralClient<Channel>,
    url: &str,
    models: Vec<String>,
    labels: HashMap<String, String>,
    disable_probes: bool,
) -> WorkerRow {
    let health_policy = disable_probes.then(|| {
        let mut policy = HealthPolicy::default();
        policy.disabled = true;
        policy
    });
    register_grpc_worker_with_policy(control, url, models, labels, health_policy).await
}

async fn register_grpc_worker_with_policy(
    control: &mut GrandCentralClient<Channel>,
    url: &str,
    models: Vec<String>,
    labels: HashMap<String, String>,
    health_policy: Option<HealthPolicy>,
) -> WorkerRow {
    let mut spec = WorkerSpec::default();
    spec.url = url.to_owned();
    spec.wire = WireMode::Grpc.into();
    spec.role = Role::Single.into();
    spec.runtime = "tokenspeed".to_owned();
    spec.models = models;
    spec.labels = labels;
    spec.health_policy = health_policy;
    let mut request = RegisterWorkerRequest::default();
    request.spec = Some(spec);
    let event = control
        .register_worker(operator(request))
        .await
        .expect("RegisterWorker succeeds")
        .into_inner();
    match event.event {
        Some(Event::Registered(row)) => row,
        other => panic!("expected Registered event, got {other:?}"),
    }
}

async fn wait_for_watch_status(
    stream: &mut tonic::Streaming<ProtoWorkerEvent>,
    expected: ProtoWorkerStatus,
) {
    tokio::time::timeout(WAIT, async {
        while let Some(event) = stream.message().await.expect("watch stream") {
            let matched = match event.event {
                Some(Event::Status(status)) => status.new == expected as i32,
                Some(Event::Registered(row)) => row.status == expected as i32,
                Some(Event::Snapshot(snap)) => {
                    snap.workers.iter().any(|row| row.status == expected as i32)
                }
                _ => false,
            };
            if matched {
                return;
            }
        }
        panic!("watch stream ended before status {expected:?}");
    })
    .await
    .expect("worker reached expected status");
}

async fn wait_for_healthy_workers(app: &AppContext, count: usize) {
    tokio::time::timeout(WAIT, async {
        loop {
            let healthy = app
                .worker_registry
                .get_all()
                .iter()
                .filter(|worker| worker.is_healthy())
                .count();
            if healthy >= count {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("followed workers became healthy");
}

async fn wait_for_readiness_ok(app: &AppContext, state: &ProbeState) {
    let ready = tokio::time::timeout(WAIT, async {
        loop {
            state.recompute(
                &app.worker_registry,
                &app.tokenizer_registry,
                &app.router_config,
            );
            if readiness_answer(state).await.0 == StatusCode::OK {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let (status, body) = readiness_answer(state).await;
    assert!(ready.is_ok(), "readiness stays at {status}: {body}");
}

async fn bind_test_controller() -> (Controller, SocketAddr, SocketAddr) {
    let mut controller = Controller::bind(controller_config()).await.expect("bind");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .identity_as_told("control")
        .expect("control listener");
    let gateway_addr = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let control_addr = controller
        .addresses()
        .of(Scope::Control)
        .expect("control address");
    (controller, gateway_addr, control_addr)
}

#[tokio::test]
async fn register_worker_grpc_with_empty_labels_loads_tokenizer_from_model_id() {
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let model_id = dir.path().to_str().expect("utf-8 path").to_owned();
    let unserved = RefusedAddress::reserve();
    let worker_url = format!("grpc://{}", unserved.addr());

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        register_grpc_worker(
            &mut control,
            &worker_url,
            vec![model_id.clone()],
            HashMap::new(),
            true,
        )
        .await;
        wait_for_healthy_workers(&app, 1).await;
        wait_for_readiness_ok(&app, &state).await;

        assert!(app.tokenizer_registry.contains(&model_id));
        assert_eq!(app.tokenizer_load_failures.get(&model_id), None);
        let router = GrpcRouter::new(&app, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router
            .route_messages_count_tokens(None, &tenant, count_request(&model_id), &model_id)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn register_worker_grpc_with_empty_labels_fetches_tokenizer_via_get_tokenizer() {
    const MODEL: &str = "/engine-only/registered-model";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let bundle = bundle_from_dir(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let (engine_addr, engine_handle) = spawn_tokenizer_engine(Arc::clone(&calls), bundle).await;
    let worker_url = format!("grpc://{engine_addr}");

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        let row = register_grpc_worker(
            &mut control,
            &worker_url,
            vec![MODEL.to_owned()],
            HashMap::new(),
            false,
        )
        .await;
        wait_for_healthy_workers(&app, 1).await;
        wait_for_readiness_ok(&app, &state).await;

        assert!(app.tokenizer_registry.contains(MODEL));
        assert!(calls.load(Ordering::SeqCst) >= 1);
        let router = GrpcRouter::new(&app, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router
            .route_messages_count_tokens(None, &tenant, count_request(MODEL), MODEL)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let mut removal = DeregisterWorkerRequest::default();
        removal.worker_id = row.id;
        removal.revision = row.revision;
        removal.drain = false;
        control
            .deregister_worker(operator(removal))
            .await
            .expect("deregister worker");
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_registry.contains(MODEL) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("tokenizer released on deregister");
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
async fn register_worker_grpc_with_unresolvable_model_id_records_load_failure() {
    const MODEL: &str = "/nonexistent/unresolvable-model";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let unserved = RefusedAddress::reserve();
    let worker_url = format!("grpc://{}", unserved.addr());

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        register_grpc_worker(
            &mut control,
            &worker_url,
            vec![MODEL.to_owned()],
            HashMap::new(),
            true,
        )
        .await;
        wait_for_healthy_workers(&app, 1).await;

        let failure = tokio::time::timeout(WAIT, async {
            loop {
                if let Some(failure) = app.tokenizer_load_failures.get(MODEL) {
                    break failure;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("failure recorded for unresolvable model");
        assert!(
            matches!(failure, TokenizerLoadFailure::Failed(_)),
            "expected Failed after attempting load and GetTokenizer, got {failure:?}"
        );

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["models"][0]["reason"], "tokenizer_not_ready");

        let router = GrpcRouter::new(&app, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router
            .route_messages_count_tokens(None, &tenant, count_request(MODEL), MODEL)
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "tokenizer_load_failed"
        );
        assert!(response.headers().get(RETRY_AFTER).is_none());
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn register_worker_grpc_precedence_and_wildcard_behavior() {
    const LABELED_MODEL: &str = "/nonexistent/labeled-model";
    const FLAGGED_MODEL: &str = "/nonexistent/flagged-model";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let source = dir.path().to_str().expect("utf-8 path").to_owned();
    let (w1, w2, w3) = (
        RefusedAddress::reserve(),
        RefusedAddress::reserve(),
        RefusedAddress::reserve(),
    );

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app_plain, _) = start_followed_gateway(gateway_addr, None).await;
        let (app_flagged, _) = start_followed_gateway(gateway_addr, Some(source.clone())).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        register_grpc_worker(
            &mut control,
            &format!("grpc://{}", w1.addr()),
            vec![LABELED_MODEL.to_owned()],
            HashMap::from([("tokenizer_path".to_owned(), source.clone())]),
            true,
        )
        .await;
        register_grpc_worker(
            &mut control,
            &format!("grpc://{}", w2.addr()),
            vec![FLAGGED_MODEL.to_owned()],
            HashMap::new(),
            true,
        )
        .await;
        register_grpc_worker(
            &mut control,
            &format!("grpc://{}", w3.addr()),
            Vec::new(),
            HashMap::new(),
            true,
        )
        .await;

        wait_for_healthy_workers(&app_plain, 3).await;
        wait_for_healthy_workers(&app_flagged, 3).await;

        tokio::time::timeout(WAIT, async {
            while !app_plain.tokenizer_registry.contains(LABELED_MODEL)
                || !app_flagged.tokenizer_registry.contains(FLAGGED_MODEL)
                || app_plain.tokenizer_load_failures.get(UNKNOWN_MODEL_ID)
                    != Some(TokenizerLoadFailure::NoSource)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("explicit label, router flag, and wildcard NoSource all held");
        assert!(app_plain.tokenizer_registry.contains(LABELED_MODEL));
        assert!(app_flagged.tokenizer_registry.contains(FLAGGED_MODEL));
        assert!(!app_plain.tokenizer_registry.contains(UNKNOWN_MODEL_ID));
        assert_eq!(
            app_plain.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
            Some(TokenizerLoadFailure::NoSource)
        );
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

fn model_entry<'a>(body: &'a Value, model: &str) -> &'a Value {
    body["models"]
        .as_array()
        .expect("models array")
        .iter()
        .find(|entry| entry["model"] == model)
        .unwrap_or_else(|| panic!("model {model} missing from {body}"))
}

#[tokio::test]
async fn register_worker_grpc_multi_model_loads_serves_and_releases_every_model() {
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir_a = chat_tokenizer_dir();
    let dir_b = chat_tokenizer_dir();
    let model_a = dir_a.path().to_str().expect("utf-8 path").to_owned();
    let model_b = dir_b.path().to_str().expect("utf-8 path").to_owned();
    let unserved = RefusedAddress::reserve();
    let worker_url = format!("grpc://{}", unserved.addr());

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        let row = register_grpc_worker(
            &mut control,
            &worker_url,
            vec![model_a.clone(), model_b.clone()],
            HashMap::new(),
            true,
        )
        .await;
        wait_for_healthy_workers(&app, 1).await;
        wait_for_readiness_ok(&app, &state).await;

        assert!(
            app.tokenizer_registry.contains(&model_a),
            "primary model tokenizer missing"
        );
        assert!(
            app.tokenizer_registry.contains(&model_b),
            "secondary model tokenizer missing"
        );
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(model_entry(&body, &model_a)["ready"], true);
        assert_eq!(model_entry(&body, &model_b)["ready"], true);

        let router = GrpcRouter::new(&app, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for model in [&model_a, &model_b] {
            let response = router
                .route_messages_count_tokens(None, &tenant, count_request(model), model)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "model {model} failed");
        }

        let mut removal = DeregisterWorkerRequest::default();
        removal.worker_id = row.id;
        removal.revision = row.revision;
        removal.drain = false;
        control
            .deregister_worker(operator(removal))
            .await
            .expect("deregister worker");
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_registry.contains(&model_a)
                || app.tokenizer_registry.contains(&model_b)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both model tokenizers released on deregister");
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn register_worker_grpc_multi_model_holds_readiness_until_secondary_model_is_ready() {
    const SECONDARY: &str = "/nonexistent/secondary-model";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir_a = chat_tokenizer_dir();
    let model_a = dir_a.path().to_str().expect("utf-8 path").to_owned();
    let unserved = RefusedAddress::reserve();
    let worker_url = format!("grpc://{}", unserved.addr());

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        let row = register_grpc_worker(
            &mut control,
            &worker_url,
            vec![model_a.clone(), SECONDARY.to_owned()],
            HashMap::new(),
            true,
        )
        .await;
        wait_for_healthy_workers(&app, 1).await;

        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(&model_a) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("primary model tokenizer loaded");

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body={body}");
        assert_eq!(model_entry(&body, &model_a)["ready"], true);
        assert_eq!(model_entry(&body, SECONDARY)["ready"], false);
        assert_eq!(
            model_entry(&body, SECONDARY)["reason"],
            "tokenizer_not_ready"
        );

        let failure = tokio::time::timeout(WAIT, async {
            loop {
                if let Some(failure) = app.tokenizer_load_failures.get(SECONDARY) {
                    break failure;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("secondary model failure recorded");
        assert!(
            matches!(failure, TokenizerLoadFailure::Failed(_)),
            "expected Failed for secondary model, got {failure:?}"
        );

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body={body}");
        assert_eq!(model_entry(&body, SECONDARY)["ready"], false);

        let router = GrpcRouter::new(&app, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let ok_response = router
            .route_messages_count_tokens(None, &tenant, count_request(&model_a), &model_a)
            .await;
        assert_eq!(ok_response.status(), StatusCode::OK);
        let err_response = router
            .route_messages_count_tokens(None, &tenant, count_request(SECONDARY), SECONDARY)
            .await;
        assert_eq!(err_response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&err_response),
            "tokenizer_load_failed"
        );
        assert!(err_response.headers().get(RETRY_AFTER).is_none());

        app.worker_job_queue
            .get()
            .expect("job queue")
            .submit(Job::AddTokenizer {
                config: Box::new(TokenizerConfigRequest {
                    id: TokenizerRegistry::generate_id(),
                    name: SECONDARY.to_owned(),
                    source: model_a.clone(),
                    chat_template_path: None,
                    cache_config: None,
                    fail_on_duplicate: false,
                    for_worker: true,
                }),
            })
            .await
            .expect("submit secondary tokenizer");
        wait_for_readiness_ok(&app, &state).await;
        let ready_secondary = router
            .route_messages_count_tokens(None, &tenant, count_request(SECONDARY), SECONDARY)
            .await;
        assert_eq!(ready_secondary.status(), StatusCode::OK);

        let mut removal = DeregisterWorkerRequest::default();
        removal.worker_id = row.id;
        removal.revision = row.revision;
        removal.drain = false;
        control
            .deregister_worker(operator(removal))
            .await
            .expect("deregister worker");
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_registry.contains(&model_a)
                || app.tokenizer_registry.contains(SECONDARY)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both tokenizers released on deregister");
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn register_worker_grpc_recovers_failed_tokenizer_when_worker_becomes_ready() {
    const SECONDARY: &str = "/engine-only/recovered-secondary";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir_a = chat_tokenizer_dir();
    let model_a = dir_a.path().to_str().expect("utf-8 path").to_owned();
    let bundle = bundle_from_dir(&dir_a);
    let calls = Arc::new(AtomicUsize::new(0));
    let healthy = Arc::new(AtomicBool::new(true));
    let (engine_addr, engine_handle) =
        spawn_tokenizer_engine_with_health(Arc::clone(&calls), bundle, Arc::clone(&healthy)).await;
    let worker_url = format!("grpc://{engine_addr}");

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");
        let mut watcher = GrandCentralClient::connect(format!("http://{gateway_addr}"))
            .await
            .expect("connect gateway");
        let mut stream = watcher
            .watch_workers(operator(WatchWorkersRequest::default()))
            .await
            .expect("watch workers")
            .into_inner();

        let mut policy = HealthPolicy::default();
        policy.failure_threshold = 1;
        policy.success_threshold = 1;
        policy.check_interval_ms = 2500;
        policy.timeout_ms = 500;
        policy.disabled = false;
        register_grpc_worker_with_policy(
            &mut control,
            &worker_url,
            vec![model_a.clone(), SECONDARY.to_owned()],
            HashMap::new(),
            Some(policy),
        )
        .await;
        wait_for_watch_status(&mut stream, ProtoWorkerStatus::Ready).await;
        healthy.store(false, Ordering::SeqCst);
        wait_for_watch_status(&mut stream, ProtoWorkerStatus::NotReady).await;
        drop(stream);

        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let failure = tokio::time::timeout(WAIT, async {
            loop {
                if app.tokenizer_registry.contains(&model_a) {
                    if let Some(failure) = app.tokenizer_load_failures.get(SECONDARY) {
                        break failure;
                    }
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("secondary tokenizer load failed while worker was NotReady");
        assert!(matches!(failure, TokenizerLoadFailure::Failed(_)));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(!app.tokenizer_registry.contains(SECONDARY));
        assert!(app
            .worker_registry
            .get_all()
            .iter()
            .all(|w| w.status() == WorkerStatus::NotReady));

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (status, _) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        healthy.store(true, Ordering::SeqCst);
        wait_for_healthy_workers(&app, 1).await;
        wait_for_readiness_ok(&app, &state).await;

        assert!(app.tokenizer_registry.contains(SECONDARY));
        assert!(calls.load(Ordering::SeqCst) >= 1);
        assert_eq!(app.tokenizer_load_failures.get(SECONDARY), None);
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn status_changed_to_ready_skips_removed_in_flight_and_deregistered_imports() {
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let model_id = dir.path().to_str().expect("utf-8 path").to_owned();

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = start_followed_gateway(gateway_addr, None).await;
        tokio::task::yield_now().await;
        let http_peer = Arc::new(
            BasicWorkerBuilder::new("http://http-peer:8000")
                .model(ModelCard::new(&model_id))
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        app.worker_registry
            .register(http_peer)
            .expect("register http peer");

        let grpc_worker = Arc::new(
            BasicWorkerBuilder::new("grpc://import-guard:30000")
                .model(ModelCard::new(&model_id))
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(grpc_worker)
            .expect("register grpc worker");
        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(&model_id)
                || app.tokenizer_load_failures.blocks_auto_reload(&model_id)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("initial load completed");
        app.tokenizer_registry.remove(&model_id);

        app.tokenizer_load_failures.load_started(&model_id);
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "phase1-fence").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert!(app.tokenizer_load_failures.load_ended(&model_id));

        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "phase2-prep-fence").await;
        assert!(app
            .tokenizer_load_failures
            .record(&model_id, TokenizerLoadFailure::Removed));
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "phase2-fence").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert_eq!(
            app.tokenizer_load_failures.get(&model_id),
            Some(TokenizerLoadFailure::Removed)
        );

        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "phase3-prep-fence").await;
        app.tokenizer_load_failures.clear(&model_id);
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        app.worker_registry.remove(&worker_id);
        wait_for_event_fence(&app, "phase3-fence").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert!(!app.tokenizer_load_failures.blocks_auto_reload(&model_id));
        assert_eq!(app.tokenizer_load_failures.get(&model_id), None);

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn failed_untracked_load_via_note_tokenizer_load_outcome_submits_ready_recovery() {
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let model_id = dir.path().to_str().expect("utf-8 path").to_owned();

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = start_followed_gateway(gateway_addr, None).await;
        wait_for_event_fence(&app, "untracked-start").await;

        let http_peer = Arc::new(
            BasicWorkerBuilder::new("http://untracked-http-peer:8000")
                .model(ModelCard::new(&model_id))
                .connection_mode(ConnectionMode::Http)
                .build(),
        );
        app.worker_registry
            .register(http_peer)
            .expect("register http peer");

        let grpc_worker = Arc::new(
            BasicWorkerBuilder::new("grpc://untracked-import:30000")
                .model(ModelCard::new(&model_id))
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(grpc_worker)
            .expect("register grpc worker");
        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(&model_id)
                || app.tokenizer_load_failures.in_flight_count(&model_id) > 0
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("initial load completed");
        assert!(app.tokenizer_registry.remove(&model_id).is_some());

        app.tokenizer_load_failures.load_started(&model_id);
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "untracked-ready-queued").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert_eq!(app.tokenizer_load_failures.in_flight_count(&model_id), 1);

        note_tokenizer_load_outcome(
            &app.tokenizer_load_failures,
            &app.tokenizer_registry,
            &app.worker_registry,
            &model_id,
            &Err("untracked load failed".to_owned()),
        );
        tokio::time::timeout(WAIT, async {
            while (!app.tokenizer_registry.contains(&model_id)
                || app.tokenizer_load_failures.in_flight_count(&model_id) > 0)
                && app.tokenizer_load_failures.get(&model_id).is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("deferred Ready recovery settled");
        assert!(
            app.tokenizer_registry.contains(&model_id),
            "failed untracked load must hand queued Ready recovery back to worker events (failure={:?})",
            app.tokenizer_load_failures.get(&model_id),
        );
        assert_eq!(app.tokenizer_load_failures.in_flight_count(&model_id), 0);
        assert_eq!(app.tokenizer_load_failures.get(&model_id), None);

        assert!(app.tokenizer_registry.remove(&model_id).is_some());
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "untracked-notready-prep").await;
        app.tokenizer_load_failures.load_started(&model_id);
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "untracked-notready-queued").await;
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "untracked-notready-flipped").await;
        note_tokenizer_load_outcome(
            &app.tokenizer_load_failures,
            &app.tokenizer_registry,
            &app.worker_registry,
            &model_id,
            &Err("worker no longer ready".to_owned()),
        );
        wait_for_event_fence(&app, "untracked-notready-settled").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert_eq!(app.tokenizer_load_failures.in_flight_count(&model_id), 0);
        assert_eq!(
            app.tokenizer_load_failures.get(&model_id),
            Some(TokenizerLoadFailure::Failed(
                "worker no longer ready".to_owned()
            ))
        );

        app.tokenizer_load_failures.load_started(&model_id);
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "untracked-removed-queued").await;
        note_tokenizer_removed(
            &app.tokenizer_load_failures,
            &app.worker_registry,
            &model_id,
        );
        note_tokenizer_load_outcome(
            &app.tokenizer_load_failures,
            &app.tokenizer_registry,
            &app.worker_registry,
            &model_id,
            &Err("deleted while in flight".to_owned()),
        );
        wait_for_event_fence(&app, "untracked-removed-settled").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert_eq!(app.tokenizer_load_failures.in_flight_count(&model_id), 0);
        assert_eq!(
            app.tokenizer_load_failures.get(&model_id),
            Some(TokenizerLoadFailure::Removed)
        );

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn status_changed_to_ready_while_load_in_flight_retries_once_on_final_failure() {
    const MODEL: &str = "/engine-only/in-flight-ready-recovery";
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let bundle = bundle_from_dir(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (engine_addr, engine_handle) = spawn_gated_tokenizer_engine(
        Arc::clone(&calls),
        bundle,
        AttemptGate {
            fail_up_to: 3,
            pause_on: &[3],
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        },
    )
    .await;

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = start_followed_gateway(gateway_addr, None).await;
        wait_for_event_fence(&app, "ready-inflight-start").await;

        let worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{engine_addr}"))
                .model(ModelCard::new(MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(worker)
            .expect("register pending worker");

        tokio::time::timeout(WAIT, entered.notified())
            .await
            .expect("final attempt of initial load entered");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);
        assert!(app.tokenizer_load_failures.blocks_auto_reload(MODEL));

        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "ready-inflight-processed").await;
        assert_eq!(
            app.tokenizer_load_failures.in_flight_count(MODEL),
            1,
            "Ready event while in-flight must not submit a duplicate job"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            3,
            "Ready event while in-flight must not start a concurrent duplicate load"
        );
        assert!(!app.tokenizer_registry.contains(MODEL));

        release.notify_one();
        tokio::time::timeout(WAIT, async {
            while (!app.tokenizer_registry.contains(MODEL)
                || app.tokenizer_load_failures.in_flight_count(MODEL) > 0)
                && app.tokenizer_load_failures.get(MODEL).is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("in-flight load reached an outcome and drained");

        assert!(
            app.tokenizer_registry.contains(MODEL),
            "remembered Ready event must trigger one retry after final failure (failure={:?}, calls={})",
            app.tokenizer_load_failures.get(MODEL),
            calls.load(Ordering::SeqCst)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 0);
        assert_eq!(app.tokenizer_load_failures.get(MODEL), None);
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
async fn reconciliation_preserves_distinct_source_and_template_candidates_across_in_flight_load() {
    const MODEL_SRC: &str = "reconcile-distinct-source";
    const MODEL_TPL: &str = "reconcile-distinct-template";
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let good_dir = dir.path().to_str().expect("utf-8 path").to_owned();
    let tpl_dir = tempfile::tempdir().expect("template dir");
    let good_tpl_file = tpl_dir.path().join("good-template.jinja");
    fs::write(&good_tpl_file, "from-second-worker").expect("write chat template");
    let good_tpl = good_tpl_file.to_str().expect("utf-8 path").to_owned();
    let bad_src = "/nonexistent/smg-reconcile-bad-source";
    let bad_tpl = "/nonexistent/smg-reconcile-bad-template.jinja";
    let refused_a = RefusedAddress::reserve();
    let refused_b = RefusedAddress::reserve();
    let refused_c = RefusedAddress::reserve();
    let refused_d = RefusedAddress::reserve();

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = build_followed_gateway(gateway_addr, None).await;

        let bad_src_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{}", refused_a.addr()))
                .model(ModelCard::new(MODEL_SRC))
                .label("tokenizer_path", bad_src)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let good_src_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{}", refused_b.addr()))
                .model(ModelCard::new(MODEL_SRC))
                .label("tokenizer_path", &good_dir)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let bad_tpl_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{}", refused_c.addr()))
                .model(ModelCard::new(MODEL_TPL).with_chat_template(bad_tpl))
                .label("tokenizer_path", &good_dir)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let good_tpl_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{}", refused_d.addr()))
                .model(ModelCard::new(MODEL_TPL).with_chat_template(&good_tpl))
                .label("tokenizer_path", &good_dir)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry.register(bad_src_worker).unwrap();
        app.worker_registry.register(good_src_worker).unwrap();
        app.worker_registry.register(bad_tpl_worker).unwrap();
        app.worker_registry.register(good_tpl_worker).unwrap();

        let queue = app.worker_job_queue.get().expect("job queue");
        queue
            .submit(Job::AddTokenizer {
                config: Box::new(TokenizerConfigRequest {
                    id: TokenizerRegistry::generate_id(),
                    name: MODEL_SRC.to_owned(),
                    source: bad_src.to_owned(),
                    chat_template_path: None,
                    cache_config: None,
                    fail_on_duplicate: false,
                    for_worker: true,
                }),
            })
            .await
            .expect("submit bad source job");
        queue
            .submit(Job::AddTokenizer {
                config: Box::new(TokenizerConfigRequest {
                    id: TokenizerRegistry::generate_id(),
                    name: MODEL_TPL.to_owned(),
                    source: good_dir.clone(),
                    chat_template_path: Some(bad_tpl.to_owned()),
                    cache_config: None,
                    fail_on_duplicate: false,
                    for_worker: true,
                }),
            })
            .await
            .expect("submit bad template job");
        assert!(app.tokenizer_load_failures.blocks_auto_reload(MODEL_SRC));
        assert!(app.tokenizer_load_failures.blocks_auto_reload(MODEL_TPL));

        spawn_worker_event_reactions(&app);
        wait_for_event_fence(&app, "reconcile-walk-done").await;

        tokio::time::timeout(WAIT, async {
            while (!app.tokenizer_registry.contains(MODEL_SRC)
                && app.tokenizer_load_failures.get(MODEL_SRC).is_none())
                || (!app.tokenizer_registry.contains(MODEL_TPL)
                    && app.tokenizer_load_failures.get(MODEL_TPL).is_none())
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both reconciled models reached an outcome");

        assert!(
            app.tokenizer_registry.contains(MODEL_SRC),
            "valid second tokenizer_path must load after unreadable first fails (failure={:?})",
            app.tokenizer_load_failures.get(MODEL_SRC)
        );
        assert_eq!(app.tokenizer_load_failures.get(MODEL_SRC), None);

        let entry = app
            .tokenizer_registry
            .get_by_name(MODEL_TPL)
            .unwrap_or_else(|| {
                panic!(
                    "valid second chat_template must load after unreadable first fails (failure={:?})",
                    app.tokenizer_load_failures.get(MODEL_TPL)
                )
            });
        let messages = [json!({"role": "user", "content": "hi"})];
        assert_eq!(
            entry
                .tokenizer
                .apply_chat_template(&messages, Default::default())
                .expect("chat template"),
            "from-second-worker"
        );
        assert_eq!(app.tokenizer_load_failures.get(MODEL_TPL), None);
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn lag_reconciliation_clears_unserved_failed_tokenizer_state() {
    let app = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    let served = Arc::new(
        BasicWorkerBuilder::new("http://served-peer:8000")
            .model(ModelCard::new("served-failed"))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    app.worker_registry
        .register(served)
        .expect("register served worker");
    assert!(app.tokenizer_load_failures.record(
        "unserved-failed",
        TokenizerLoadFailure::Failed("boom".to_owned())
    ));
    assert!(app.tokenizer_load_failures.record(
        "served-failed",
        TokenizerLoadFailure::Failed("boom".to_owned())
    ));

    spawn_worker_event_reactions(&app);
    tokio::time::timeout(Duration::from_secs(2), async {
        while app.tokenizer_load_failures.get("unserved-failed").is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("lag reconciliation cleared unserved failure");
    assert_eq!(app.tokenizer_load_failures.get("unserved-failed"), None);
    assert!(matches!(
        app.tokenizer_load_failures.get("served-failed"),
        Some(TokenizerLoadFailure::Failed(_))
    ));
}

#[tokio::test]
async fn in_flight_ready_recovery_rechecks_worker_and_removal_and_retries_only_once() {
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = build_followed_gateway(gateway_addr, None).await;
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://recheck:30000")
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(Arc::clone(&worker))
            .expect("register worker");

        let cand = ("/src/a".to_owned(), None);
        app.tokenizer_load_failures
            .load_started_job("m", "j1", cand.clone());
        assert!(app
            .tokenizer_load_failures
            .blocks_reconcile("m", "/src/a", None));
        assert!(!app
            .tokenizer_load_failures
            .blocks_reconcile("m", "/src/b", None));
        assert!(!app
            .tokenizer_load_failures
            .blocks_reconcile("m", "/src/a", Some("/tpl/b.jinja")));

        let recovery = PendingReadyRecovery {
            worker_id: worker_id.clone(),
            worker: Arc::downgrade(&worker),
            candidate: cand.clone(),
        };
        assert!(!app
            .tokenizer_load_failures
            .should_submit_ready_recovery("m", recovery.clone()));
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        let retry = app.tokenizer_load_failures.finish_failed_load(
            &app.tokenizer_registry,
            &app.worker_registry,
            "m",
            Some("j1"),
            "boom",
            |r| {
                r.worker
                    .upgrade()
                    .is_some_and(|w| is_standing_ready_import(&app, &r.worker_id, &w))
            },
        );
        assert!(
            retry.is_none(),
            "worker that left Ready must not be retried"
        );
        assert!(matches!(
            app.tokenizer_load_failures.get("m"),
            Some(TokenizerLoadFailure::Failed(_))
        ));

        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        app.tokenizer_load_failures
            .load_started_job("m", "j2", cand.clone());
        assert!(!app
            .tokenizer_load_failures
            .should_submit_ready_recovery("m", recovery.clone()));
        note_tokenizer_removed(&app.tokenizer_load_failures, &app.worker_registry, "m");
        assert!(app
            .tokenizer_load_failures
            .blocks_reconcile("m", "/src/b", None));
        let retry_after_remove = app.tokenizer_load_failures.finish_failed_load(
            &app.tokenizer_registry,
            &app.worker_registry,
            "m",
            Some("j2"),
            "boom",
            |r| {
                r.worker
                    .upgrade()
                    .is_some_and(|w| is_standing_ready_import(&app, &r.worker_id, &w))
            },
        );
        assert!(
            retry_after_remove.is_none(),
            "deliberately removed tokenizer must not be retried"
        );
        assert_eq!(
            app.tokenizer_load_failures.get("m"),
            Some(TokenizerLoadFailure::Removed)
        );

        app.tokenizer_load_failures
            .load_started_job("m", "j3", cand.clone());
        assert!(!app
            .tokenizer_load_failures
            .should_submit_ready_recovery("m", recovery));
        let (handoff_id, handoff_cand) = app
            .tokenizer_load_failures
            .finish_failed_load(
                &app.tokenizer_registry,
                &app.worker_registry,
                "m",
                Some("j3"),
                "first failure",
                |r| {
                    r.worker
                        .upgrade()
                        .is_some_and(|w| is_standing_ready_import(&app, &r.worker_id, &w))
                },
            )
            .expect("standing Ready worker gets one retry");
        assert_eq!(handoff_cand, cand);
        app.tokenizer_load_failures
            .load_started_job("m", &handoff_id, handoff_cand);
        let second_retry = app.tokenizer_load_failures.finish_failed_load(
            &app.tokenizer_registry,
            &app.worker_registry,
            "m",
            Some(&handoff_id),
            "second failure",
            |r| {
                r.worker
                    .upgrade()
                    .is_some_and(|w| is_standing_ready_import(&app, &r.worker_id, &w))
            },
        );
        assert!(
            second_retry.is_none(),
            "remembered Ready recovery must retry at most once"
        );
        assert_eq!(
            app.tokenizer_load_failures.get("m"),
            Some(TokenizerLoadFailure::Failed("second failure".to_owned()))
        );
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

#[tokio::test]
async fn controller_pending_grpc_worker_retries_failed_get_tokenizer_on_pending_to_ready_and_clears_readiness(
) {
    const MODEL: &str = "/engine-only/pending-to-ready-model";
    let (controller, gateway_addr, control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let bundle = bundle_from_dir(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let healthy = Arc::new(AtomicBool::new(false));
    let retry_entered = Arc::new(Notify::new());
    let retry_release = Arc::new(Notify::new());
    let (engine_addr, engine_handle) = spawn_tokenizer_engine_inner(
        Arc::clone(&calls),
        bundle,
        Arc::clone(&healthy),
        Some(AttemptGate {
            fail_up_to: 3,
            pause_on: &[4],
            entered: Arc::clone(&retry_entered),
            release: Arc::clone(&retry_release),
        }),
    )
    .await;
    let worker_url = format!("grpc://{engine_addr}");

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        let mut control = GrandCentralClient::connect(format!("http://{control_addr}"))
            .await
            .expect("connect control");

        let mut policy = HealthPolicy::default();
        policy.failure_threshold = 3;
        policy.success_threshold = 1;
        policy.check_interval_ms = 1000;
        policy.timeout_ms = 500;
        policy.disabled = false;
        register_grpc_worker_with_policy(
            &mut control,
            &worker_url,
            vec![MODEL.to_owned()],
            HashMap::new(),
            Some(policy),
        )
        .await;

        let failure = tokio::time::timeout(WAIT, async {
            loop {
                if let Some(failure) = app.tokenizer_load_failures.get(MODEL) {
                    break failure;
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("initial GetTokenizer attempts exhausted while worker stayed Pending");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert!(
            app.worker_registry
                .get_all()
                .iter()
                .all(|w| w.status() == WorkerStatus::Pending),
            "worker must still be Pending when initial GetTokenizer retries exhaust"
        );
        match failure {
            TokenizerLoadFailure::Failed(msg) => {
                assert!(
                    msg.contains("ready or pending gRPC worker(s)"),
                    "unexpected failure message: {msg}"
                );
            }
            other => panic!("expected Failed after Pending GetTokenizer retries, got {other:?}"),
        }
        assert!(!app.tokenizer_registry.contains(MODEL));

        healthy.store(true, Ordering::SeqCst);
        wait_for_healthy_workers(&app, 1).await;
        tokio::time::timeout(WAIT, retry_entered.notified())
            .await
            .expect("Pending -> Ready triggered GetTokenizer retry");
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        state.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["reason"], "tokenizer not yet registered");
        assert_eq!(model_entry(&body, MODEL)["reason"], "tokenizer_not_ready");

        retry_release.notify_one();
        wait_for_readiness_ok(&app, &state).await;
        let (status, body) = readiness_answer(&state).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(model_entry(&body, MODEL)["ready"], true);
        assert!(app.tokenizer_registry.contains(MODEL));
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(app.tokenizer_load_failures.get(MODEL), None);
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
async fn status_changed_to_ready_replaces_sibling_no_source_keeps_sourceless_and_removed_and_ignores_non_ready(
) {
    use tracing::Level;

    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let model_id = dir.path().to_str().expect("utf-8 path").to_owned();
    let bundle = bundle_from_dir(&dir);
    let non_ready_calls = Arc::new(AtomicUsize::new(0));
    let (non_ready_addr, non_ready_handle) = spawn_tokenizer_engine_inner(
        Arc::clone(&non_ready_calls),
        bundle,
        Arc::new(AtomicBool::new(false)),
        Some(AttemptGate {
            fail_up_to: 10,
            pause_on: &[],
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        }),
    )
    .await;

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = start_followed_gateway(gateway_addr, None).await;
        wait_for_event_fence(&app, "guard-start").await;

        let worker = Arc::new(
            BasicWorkerBuilder::new("grpc://no-source-guard:30000")
                .model(ModelCard::new(&model_id))
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(worker)
            .expect("register pending worker");
        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(&model_id)
                || app.tokenizer_load_failures.in_flight_count(&model_id) > 0
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("initial load completed");
        assert!(app.tokenizer_registry.remove(&model_id).is_some());

        assert!(app
            .tokenizer_load_failures
            .record(&model_id, TokenizerLoadFailure::NoSource));
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "no-source-pending-ready").await;
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_load_failures.in_flight_count(&model_id) > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("Pending -> Ready reload settled");
        assert!(
            app.tokenizer_registry.contains(&model_id),
            "sourced worker Pending -> Ready must replace a sibling's NoSource"
        );
        assert_eq!(app.tokenizer_load_failures.get(&model_id), None);

        assert!(app.tokenizer_registry.remove(&model_id).is_some());
        assert!(app
            .tokenizer_load_failures
            .record(&model_id, TokenizerLoadFailure::NoSource));
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "no-source-not-ready").await;
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "no-source-not-ready-to-ready").await;
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_load_failures.in_flight_count(&model_id) > 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("NotReady -> Ready reload settled");
        assert!(
            app.tokenizer_registry.contains(&model_id),
            "sourced worker NotReady -> Ready must replace a sibling's NoSource"
        );
        assert_eq!(app.tokenizer_load_failures.get(&model_id), None);

        let wildcard = Arc::new(
            BasicWorkerBuilder::new("grpc://wildcard-guard:30001")
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let wildcard_id = app
            .worker_registry
            .register(wildcard)
            .expect("register wildcard worker");
        wait_for_event_fence(&app, "wildcard-registered").await;
        assert_eq!(
            app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
            Some(TokenizerLoadFailure::NoSource)
        );
        let count_no_source_warns = || {
            warns
                .lines()
                .iter()
                .filter(|(lvl, msg)| {
                    *lvl == Level::WARN
                        && msg.contains("No tokenizer source for model")
                        && msg.contains(UNKNOWN_MODEL_ID)
                })
                .count()
        };
        let initial_warns = count_no_source_warns();
        assert_eq!(initial_warns, 1);

        app.worker_registry
            .transition_status(&wildcard_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "wildcard-pending-ready").await;
        app.worker_registry
            .transition_status(&wildcard_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "wildcard-not-ready").await;
        app.worker_registry
            .transition_status(&wildcard_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "wildcard-not-ready-ready").await;
        assert_eq!(
            count_no_source_warns(),
            initial_warns,
            "Ready transitions on a wildcard NoSource worker must not re-run submit_tokenizer_job"
        );
        assert_eq!(
            app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
            Some(TokenizerLoadFailure::NoSource)
        );

        assert!(app.tokenizer_registry.remove(&model_id).is_some());
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Pending);
        wait_for_event_fence(&app, "removed-prep").await;
        note_tokenizer_removed(
            &app.tokenizer_load_failures,
            &app.worker_registry,
            &model_id,
        );
        app.worker_registry
            .transition_status(&worker_id, WorkerStatus::Ready);
        wait_for_event_fence(&app, "removed-pending-ready").await;
        assert!(!app.tokenizer_registry.contains(&model_id));
        assert_eq!(
            app.tokenizer_load_failures.get(&model_id),
            Some(TokenizerLoadFailure::Removed)
        );

        const FAIL_MODEL: &str = "/engine-only/non-ready-transitions";
        let pending_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{non_ready_addr}"))
                .model(ModelCard::new(FAIL_MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let pending_id = app
            .worker_registry
            .register(pending_worker)
            .expect("register failing pending worker");
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_load_failures.get(FAIL_MODEL).is_none() {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("initial failed load settled");
        assert_eq!(non_ready_calls.load(Ordering::SeqCst), 3);

        for status in [
            WorkerStatus::NotReady,
            WorkerStatus::Failed,
            WorkerStatus::Draining,
        ] {
            app.worker_registry.transition_status(&pending_id, status);
            wait_for_event_fence(&app, &format!("non-ready-pending-{status:?}")).await;
            assert_eq!(
                non_ready_calls.load(Ordering::SeqCst),
                3,
                "transition to {status:?} must not trigger a retry"
            );
            assert_eq!(app.tokenizer_load_failures.in_flight_count(FAIL_MODEL), 0);
        }

        let ready_worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{non_ready_addr}"))
                .model(ModelCard::new(FAIL_MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry.remove(&pending_id);
        wait_for_event_fence(&app, "non-ready-removed-old").await;
        let ready_id = app
            .worker_registry
            .register(ready_worker)
            .expect("register failing ready worker");
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_load_failures.get(FAIL_MODEL).is_none() {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("ready worker failed load settled");
        let calls_after_ready_reg = non_ready_calls.load(Ordering::SeqCst);
        assert_eq!(calls_after_ready_reg, 6);

        app.worker_registry
            .transition_status(&ready_id, WorkerStatus::NotReady);
        wait_for_event_fence(&app, "ready-to-not-ready").await;
        assert_eq!(
            non_ready_calls.load(Ordering::SeqCst),
            calls_after_ready_reg,
            "Ready -> NotReady must not trigger a retry"
        );
        assert_eq!(app.tokenizer_load_failures.in_flight_count(FAIL_MODEL), 0);

        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    non_ready_handle.abort();
    served.expect("controller stops");
}

fn churn_worker_events_until_lagged(
    registry: &WorkerRegistry,
    churn_id: &WorkerId,
    before_churn: impl FnOnce(),
) {
    // Exceed the 1024-slot broadcast capacity without yielding so the event task lags.
    let mut probe = registry.subscribe_events();
    before_churn();
    for step in 0..1100 {
        let next = if step % 2 == 0 {
            WorkerStatus::NotReady
        } else {
            WorkerStatus::Ready
        };
        registry.transition_status(churn_id, next);
    }
    assert!(
        matches!(probe.try_recv(), Err(TryRecvError::Lagged(_))),
        "churn must overflow the 1024-slot event channel so the event task sees a lag walk"
    );
}

#[tokio::test]
async fn broadcast_lag_during_in_flight_pending_load_retries_once_for_standing_ready_worker() {
    const MODEL: &str = "/engine-only/lagged-pending-to-ready";
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let bundle = bundle_from_dir(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (engine_addr, engine_handle) = spawn_gated_tokenizer_engine(
        Arc::clone(&calls),
        bundle,
        AttemptGate {
            fail_up_to: 3,
            pause_on: &[3],
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        },
    )
    .await;

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, state) = start_followed_gateway(gateway_addr, None).await;
        wait_for_event_fence(&app, "lag-ready-start").await;

        let churn = Arc::new(
            BasicWorkerBuilder::new("http://lag-churn:8000")
                .model(ModelCard::new("lag-churn-model"))
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let churn_id = app
            .worker_registry
            .register(churn)
            .expect("register churn worker");

        let worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{engine_addr}"))
                .model(ModelCard::new(MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(worker)
            .expect("register pending worker");

        tokio::time::timeout(WAIT, entered.notified())
            .await
            .expect("final attempt of initial load entered");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);

        churn_worker_events_until_lagged(&app.worker_registry, &churn_id, || {
            app.worker_registry
                .transition_status(&worker_id, WorkerStatus::Ready);
        });
        wait_for_event_fence(&app, "lag-reconcile-done").await;
        assert_eq!(
            app.tokenizer_load_failures.in_flight_count(MODEL),
            1,
            "lag walk while load is in flight must not start a duplicate concurrent load"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        release.notify_one();
        tokio::time::timeout(WAIT, async {
            while (!app.tokenizer_registry.contains(MODEL)
                || app.tokenizer_load_failures.in_flight_count(MODEL) > 0)
                && app.tokenizer_load_failures.get(MODEL).is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("in-flight load settled after lag walk");

        assert!(
            app.tokenizer_registry.contains(MODEL),
            "lag walk after Pending -> Ready must still retry once after final failure (failure={:?}, calls={})",
            app.tokenizer_load_failures.get(MODEL),
            calls.load(Ordering::SeqCst)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 4);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 0);
        assert_eq!(app.tokenizer_load_failures.get(MODEL), None);
        wait_for_readiness_ok(&app, &state).await;
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
async fn broadcast_lag_during_handoff_retry_does_not_arm_third_attempt() {
    const MODEL: &str = "/engine-only/double-lag-capped";
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));
    let dir = chat_tokenizer_dir();
    let bundle = bundle_from_dir(&dir);
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (engine_addr, engine_handle) = spawn_gated_tokenizer_engine(
        Arc::clone(&calls),
        bundle,
        AttemptGate {
            fail_up_to: 12,
            pause_on: &[3, 6],
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        },
    )
    .await;

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = start_followed_gateway(gateway_addr, None).await;
        wait_for_event_fence(&app, "double-lag-start").await;

        let churn = Arc::new(
            BasicWorkerBuilder::new("http://double-lag-churn:8000")
                .model(ModelCard::new("double-lag-churn-model"))
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let churn_id = app
            .worker_registry
            .register(churn)
            .expect("register churn worker");

        let worker = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{engine_addr}"))
                .model(ModelCard::new(MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Pending)
                .build(),
        );
        let worker_id = app
            .worker_registry
            .register(worker)
            .expect("register pending worker");

        tokio::time::timeout(WAIT, entered.notified())
            .await
            .expect("final attempt of initial load entered");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);

        churn_worker_events_until_lagged(&app.worker_registry, &churn_id, || {
            app.worker_registry
                .transition_status(&worker_id, WorkerStatus::Ready);
        });
        wait_for_event_fence(&app, "double-lag-1-done").await;
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        release.notify_one();
        tokio::time::timeout(WAIT, entered.notified())
            .await
            .expect("final attempt of handoff retry entered");
        assert_eq!(calls.load(Ordering::SeqCst), 6);
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);

        churn_worker_events_until_lagged(&app.worker_registry, &churn_id, || {});
        wait_for_event_fence(&app, "double-lag-2-done").await;
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 6);

        release.notify_one();
        tokio::time::timeout(WAIT, async {
            while app.tokenizer_load_failures.get(MODEL).is_none() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("handoff retry settled to terminal failure");
        wait_for_event_fence(&app, "double-lag-settled").await;

        assert_eq!(
            calls.load(Ordering::SeqCst),
            6,
            "second lag during handoff retry must not arm a third attempt"
        );
        assert_eq!(app.tokenizer_load_failures.in_flight_count(MODEL), 0);
        assert!(!app.tokenizer_registry.contains(MODEL));
        assert!(matches!(
            app.tokenizer_load_failures.get(MODEL),
            Some(TokenizerLoadFailure::Failed(_))
        ));
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    engine_handle.abort();
    served.expect("controller stops");
}

#[tokio::test]
async fn reconcile_walk_skips_sourceless_grpc_worker_and_preserves_existing_failure() {
    use tracing::Level;

    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let (controller, gateway_addr, _control_addr) = bind_test_controller().await;
    let mut leads = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(controller_shutdown(stopped));

    let run = async {
        assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
        let (app, _) = build_followed_gateway(gateway_addr, None).await;

        let wildcard = Arc::new(
            BasicWorkerBuilder::new("grpc://wildcard-reconcile-walk:30001")
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry
            .register(wildcard)
            .expect("register card-less gRPC worker");

        let churn = Arc::new(
            BasicWorkerBuilder::new("http://wildcard-reconcile-churn:8000")
                .model(ModelCard::new("wildcard-reconcile-churn-model"))
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let churn_id = app
            .worker_registry
            .register(churn)
            .expect("register churn worker");

        let sibling_failure = TokenizerLoadFailure::Failed("sibling failed".to_owned());
        assert!(app
            .tokenizer_load_failures
            .record(UNKNOWN_MODEL_ID, sibling_failure.clone()));

        let count_no_source_warns = || {
            warns
                .lines()
                .iter()
                .filter(|(lvl, msg)| {
                    *lvl == Level::WARN
                        && msg.contains("No tokenizer source for model")
                        && msg.contains(UNKNOWN_MODEL_ID)
                })
                .count()
        };
        let before_warns = count_no_source_warns();

        spawn_worker_event_reactions(&app);
        wait_for_event_fence(&app, "wildcard-startup-walk-done").await;

        assert_eq!(
            count_no_source_warns(),
            before_warns,
            "startup reconcile walk must not emit a No tokenizer source warning when a failure is already recorded"
        );
        assert_eq!(
            app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
            Some(sibling_failure),
            "startup reconcile walk for a sourceless worker must preserve a sibling's Failed state"
        );

        assert!(app
            .tokenizer_load_failures
            .record(UNKNOWN_MODEL_ID, TokenizerLoadFailure::NoSource));
        churn_worker_events_until_lagged(&app.worker_registry, &churn_id, || {});
        wait_for_event_fence(&app, "wildcard-lag-walk-done").await;

        assert_eq!(
            count_no_source_warns(),
            before_warns,
            "lag reconcile walk must not re-run submit_tokenizer_job or log duplicate NoSource warnings"
        );
        assert_eq!(
            app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
            Some(TokenizerLoadFailure::NoSource)
        );
        stop.send(()).expect("stop controller");
    };
    let (served, ()) = tokio::join!(serve, run);
    served.expect("controller stops");
}

async fn followed_recording_gateway() -> (Arc<AppContext>, impl FnMut() -> Option<Job>) {
    let config = RouterConfig {
        port: 0,
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("followed gateway starts"),
    );
    let (queue, next) = QueueTest::recording(&app);
    app.worker_job_queue.set(queue).ok();
    (app, next)
}

fn drain_tokenizer_jobs(
    mut next: impl FnMut() -> Option<Job>,
) -> Vec<(String, String, Option<String>)> {
    let mut queued = Vec::new();
    while let Some(job) = next() {
        let Job::AddTokenizer { config } = job else {
            panic!("expected AddTokenizer, got {}", job.job_type());
        };
        queued.push((config.name, config.source, config.chat_template_path));
    }
    queued
}

fn register_grpc_import(
    app: &AppContext,
    url: &str,
    dp: Option<(usize, usize)>,
    model: &str,
    source: &str,
    template: Option<&str>,
) {
    let mut card = ModelCard::new(model);
    if let Some(tpl) = template {
        card = card.with_chat_template(tpl);
    }
    let mut builder = BasicWorkerBuilder::new(url)
        .model(card)
        .label("tokenizer_path", source)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .status(WorkerStatus::Ready);
    if let Some((rank, size)) = dp {
        builder = builder.dp_config(rank, size);
    }
    app.worker_registry
        .register(Arc::new(builder.build()))
        .expect("register imported gRPC worker");
}

#[tokio::test]
async fn imported_dp_ranks_queue_one_load_and_distinct_templates_or_sources_queue_each() {
    let (app, next) = followed_recording_gateway().await;

    let tpl_dir = tempfile::tempdir().expect("template dir");
    let tpl_a = tpl_dir.path().join("a.jinja");
    let tpl_b = tpl_dir.path().join("b.jinja");
    fs::write(&tpl_a, "tpl-a").expect("write tpl-a");
    fs::write(&tpl_b, "tpl-b").expect("write tpl-b");
    let tpl_a = tpl_a.to_str().expect("utf-8 path").to_owned();
    let tpl_b = tpl_b.to_str().expect("utf-8 path").to_owned();

    spawn_worker_event_reactions(&app);
    wait_for_event_fence(&app, "dp-import-start").await;

    // Four imported DP ranks of one model share (source, chat_template) -> one load.
    for rank in 0..4 {
        register_grpc_import(
            &app,
            "grpc://10.0.0.7:8000",
            Some((rank, 4)),
            "dp-model",
            "/engines/dp-tok",
            Some(&tpl_a),
        );
    }

    // Two imported workers of one model with distinct chat templates -> two loads.
    for (idx, tpl) in [&tpl_a, &tpl_b].into_iter().enumerate() {
        register_grpc_import(
            &app,
            &format!("grpc://10.0.0.8:800{idx}"),
            None,
            "tpl-model",
            "/engines/tpl-tok",
            Some(tpl),
        );
    }

    // Two imported workers of one model with distinct tokenizer sources -> two loads.
    for (idx, src) in ["/engines/src-a", "/engines/src-b"].into_iter().enumerate() {
        register_grpc_import(
            &app,
            &format!("grpc://10.0.0.9:800{idx}"),
            None,
            "src-model",
            src,
            None,
        );
    }

    wait_for_event_fence(&app, "dp-import-done").await;

    let load = |model: &str, src: &str, tpl: Option<&str>| {
        (model.to_owned(), src.to_owned(), tpl.map(str::to_owned))
    };
    assert_eq!(
        drain_tokenizer_jobs(next),
        vec![
            load("dp-model", "/engines/dp-tok", Some(&tpl_a)),
            load("tpl-model", "/engines/tpl-tok", Some(&tpl_a)),
            load("tpl-model", "/engines/tpl-tok", Some(&tpl_b)),
            load("src-model", "/engines/src-a", None),
            load("src-model", "/engines/src-b", None),
        ]
    );
}

#[tokio::test]
async fn fresh_import_loads_tokenizer_after_removal_and_deduplicates_remaining_ranks() {
    let (app, next) = followed_recording_gateway().await;

    spawn_worker_event_reactions(&app);
    wait_for_event_fence(&app, "removed-import-start").await;

    // 1. Idle Removed: fresh 4-rank DP import still loads once, deduplicating ranks 1..4.
    assert!(app.tokenizer_load_failures.record_removed("removed-idle"));
    for rank in 0..4 {
        register_grpc_import(
            &app,
            "grpc://10.0.0.10:8000",
            Some((rank, 4)),
            "removed-idle",
            "/engines/removed-idle",
            None,
        );
    }

    // 2. Mid-flight removal (`removed_during_flight`): fresh import still loads once even when
    //    the pre-removal job had the same (source, chat_template), and rank 1 is deduplicated.
    app.tokenizer_load_failures.load_started_job(
        "removed-in-flight",
        "pre-delete-job",
        ("/engines/removed-in-flight".to_owned(), None),
    );
    app.tokenizer_load_failures
        .record_removed("removed-in-flight");
    for rank in 0..2 {
        register_grpc_import(
            &app,
            "grpc://10.0.0.11:8000",
            Some((rank, 2)),
            "removed-in-flight",
            "/engines/removed-in-flight",
            None,
        );
    }

    // 3. Mid-flight removal followed by a fresh import with a different source must not let
    //    the pre-removal candidate suppress a subsequent fresh import of the original source.
    app.tokenizer_load_failures.load_started_job(
        "removed-cross-source",
        "pre-delete-src-a",
        ("/engines/src-a".to_owned(), None),
    );
    app.tokenizer_load_failures
        .record_removed("removed-cross-source");
    register_grpc_import(
        &app,
        "grpc://10.0.0.12:8000",
        None,
        "removed-cross-source",
        "/engines/src-b",
        None,
    );
    for rank in 0..2 {
        register_grpc_import(
            &app,
            "grpc://10.0.0.13:8000",
            Some((rank, 2)),
            "removed-cross-source",
            "/engines/src-a",
            None,
        );
    }

    wait_for_event_fence(&app, "removed-import-done").await;

    let load = |model: &str, src: &str| (model.to_owned(), src.to_owned(), None);
    assert_eq!(
        drain_tokenizer_jobs(next),
        vec![
            load("removed-idle", "/engines/removed-idle"),
            load("removed-in-flight", "/engines/removed-in-flight"),
            load("removed-cross-source", "/engines/src-b"),
            load("removed-cross-source", "/engines/src-a"),
        ]
    );
}
