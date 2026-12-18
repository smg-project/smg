use smg_worker::UNKNOWN_MODEL_ID;

use super::{tokenizer_source, ResolvedTokenizerSource};
use crate::workflow::steps::local::test_support::labels_of;

fn explicit(source: &str) -> ResolvedTokenizerSource<'_> {
    ResolvedTokenizerSource {
        source,
        inferred_from_model_id: false,
    }
}

fn inferred(source: &str) -> ResolvedTokenizerSource<'_> {
    ResolvedTokenizerSource {
        source,
        inferred_from_model_id: true,
    }
}

/// A worker that names its model by id only (in labels or `spec.models`),
/// with neither a card path, path label, nor a router flag: the id is an
/// inferred source; an empty id or `UNKNOWN_MODEL_ID` is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(UNKNOWN_MODEL_ID, None, &id_only, None, None),
        Some(inferred("/engines/served"))
    );
    assert_eq!(
        tokenizer_source(UNKNOWN_MODEL_ID, None, &id_only, Some(""), Some("")),
        Some(inferred("/engines/served"))
    );
    assert_eq!(
        tokenizer_source("/engines/registered", None, &labels_of(&[]), None, None),
        Some(inferred("/engines/registered"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            Some(""),
            &labels_of(&[("model_id", "")]),
            Some(""),
            Some("")
        ),
        Some(inferred("/engines/registered"))
    );
    assert_eq!(
        tokenizer_source(
            UNKNOWN_MODEL_ID,
            None,
            &labels_of(&[("model_id", "")]),
            None,
            None
        ),
        None
    );
    assert_eq!(
        tokenizer_source(UNKNOWN_MODEL_ID, None, &labels_of(&[]), None, None),
        None
    );
    assert_eq!(
        tokenizer_source("", None, &labels_of(&[]), None, None),
        None
    );
}

/// Explicit sources keep their precedence over inferred IDs:
/// `ModelCard.tokenizer_path`, then `tokenizer_path` / `model_path` labels,
/// then `--tokenizer-path` / `--model-path` router flags.
#[test]
fn tokenizer_source_reads_the_model_id_only_after_the_flags_and_path_labels() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source("/engines/registered", None, &id_only, None, None),
        Some(inferred("/engines/served"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            Some("/card/tok"),
            &labels_of(&[("tokenizer_path", "/engines/tok")]),
            Some("/opt/tok"),
            None
        ),
        Some(explicit("/card/tok"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &labels_of(&[]),
            Some("/opt/tok"),
            None
        ),
        Some(explicit("/opt/tok"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &labels_of(&[]),
            None,
            Some("/opt/model")
        ),
        Some(explicit("/opt/model"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &id_only,
            Some("/opt/tok"),
            None
        ),
        Some(explicit("/opt/tok"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &id_only,
            None,
            Some("/opt/model")
        ),
        Some(explicit("/opt/model"))
    );
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &id_only,
            Some("/opt/tok"),
            Some("/opt/model")
        ),
        Some(explicit("/opt/tok"))
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &with_paths,
            Some("/opt/tok"),
            None
        ),
        Some(explicit("/engines/tok"))
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(
            "/engines/registered",
            None,
            &with_model_path,
            Some("/opt/tok"),
            None
        ),
        Some(explicit("/engines/weights"))
    );
}

#[test]
fn tokenizer_source_ignores_unknown_model_id_label() {
    let unknown_label = labels_of(&[("model_id", UNKNOWN_MODEL_ID)]);
    assert_eq!(
        tokenizer_source("/engines/registered", None, &unknown_label, None, None),
        Some(inferred("/engines/registered"))
    );
    assert_eq!(
        tokenizer_source(UNKNOWN_MODEL_ID, None, &unknown_label, None, None),
        None
    );
}

/// A worker whose model ID is `UNKNOWN_MODEL_ID` (and no labels or flags) hits
/// the `NoSource` branch: it records `NoSource` when idle and defers when a
/// load is already in flight.
#[tokio::test]
async fn submit_tokenizer_job_records_no_source_for_unknown_model_and_defers_while_load_in_flight()
{
    use std::sync::Arc;

    use openai_protocol::worker::WorkerSpec as GatewayWorkerSpec;
    use smg_worker::{
        identity::basic::{ConnectionMode, Worker},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        registry::WorkerRegistry,
        worker::WorkerStatus,
        workflow::WorkerKind,
    };
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use super::SubmitTokenizerJobStep;
    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{create_worker_workflow_data, JobQueue, JobQueueConfig, TokenizerLoadFailure},
    };

    let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    app.worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&app),
        ))
        .ok();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wildcard:30000")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert_eq!(worker.model_id(), UNKNOWN_MODEL_ID);

    let make_step = || {
        let mut data = create_worker_workflow_data(
            GatewayWorkerSpec::new(worker.url()),
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        data.actual_workers = Some(vec![Arc::clone(&worker)]);
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    // With a load in flight, NoSource must defer rather than clobbering the pending state.
    app.tokenizer_load_failures.load_started(UNKNOWN_MODEL_ID);
    SubmitTokenizerJobStep
        .execute(&mut make_step())
        .await
        .expect("step runs");
    assert_eq!(app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID), None);

    // Once no load is in flight, NoSource is recorded.
    assert!(app.tokenizer_load_failures.load_ended(UNKNOWN_MODEL_ID));
    SubmitTokenizerJobStep
        .execute(&mut make_step())
        .await
        .expect("step runs");
    assert_eq!(
        app.tokenizer_load_failures.get(UNKNOWN_MODEL_ID),
        Some(TokenizerLoadFailure::NoSource)
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod registered_via_controller {
    use std::{
        io::{Cursor, Write},
        pin::Pin,
        sync::Arc,
        time::Duration,
    };

    use axum::http::StatusCode;
    use futures::Stream;
    use sha2::{Digest, Sha256};
    use smg_grand_central::service::{
        controller::{Controller, Scope, State, PRINCIPAL_ENTRY},
        proto::{
            grand_central_client::GrandCentralClient, worker_event::Event, HealthPolicy,
            RegisterWorkerRequest, Role, WireMode, WorkerSpec,
        },
    };
    use smg_grpc_client::{
        common_proto as common,
        tokenspeed_proto::{
            self as ts,
            token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
        },
    };
    use smg_worker::test_support::RefusedAddress;
    use tokio::{net::TcpListener, sync::oneshot};
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{transport::Server, Request, Response, Status};
    use zip::{write::SimpleFileOptions, ZipWriter};

    use crate::{
        app_context::{worker_follower_tests::controller_config, AppContext},
        config::RouterConfig,
        server::health::ProbeState,
        workflow::{
            tokenizer_registration::test_support::tokenizer_dir,
            worker_events::spawn_worker_event_reactions, JobQueue, JobQueueConfig,
            TokenizerLoadFailure, WorkflowEngines,
        },
    };

    const WAIT: Duration = Duration::from_secs(10);

    #[derive(Clone)]
    struct BundleEngine {
        chunk: common::GetTokenizerChunk,
    }

    type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

    #[tonic::async_trait]
    impl TokenSpeedScheduler for BundleEngine {
        type GenerateStream = BoxStream<ts::GenerateResponse>;
        type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;
        type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;

        async fn generate(
            &self,
            _: Request<ts::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn health_check(
            &self,
            _: Request<ts::HealthCheckRequest>,
        ) -> Result<Response<ts::HealthCheckResponse>, Status> {
            Ok(Response::new(ts::HealthCheckResponse {
                healthy: true,
                message: "ok".to_string(),
            }))
        }

        async fn abort(
            &self,
            _: Request<ts::AbortRequest>,
        ) -> Result<Response<ts::AbortResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn get_model_info(
            &self,
            _: Request<ts::GetModelInfoRequest>,
        ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn get_server_info(
            &self,
            _: Request<ts::GetServerInfoRequest>,
        ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn get_loads(
            &self,
            _: Request<ts::GetLoadsRequest>,
        ) -> Result<Response<ts::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn subscribe_kv_events(
            &self,
            _: Request<common::SubscribeKvEventsRequest>,
        ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn flush_cache(
            &self,
            _: Request<common::FlushCacheRequest>,
        ) -> Result<Response<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn start_profile(
            &self,
            _: Request<common::StartProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn stop_profile(
            &self,
            _: Request<common::StopProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("bundle engine"))
        }

        async fn get_tokenizer(
            &self,
            _: Request<common::GetTokenizerRequest>,
        ) -> Result<Response<Self::GetTokenizerStream>, Status> {
            Ok(Response::new(Box::pin(futures::stream::iter([Ok(self
                .chunk
                .clone())]))))
        }
    }

    fn tokenizer_chunk(dir: &std::path::Path) -> common::GetTokenizerChunk {
        let json = std::fs::read_to_string(dir.join("tokenizer.json")).expect("tokenizer.json");
        let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
        archive
            .start_file("tokenizer.json", SimpleFileOptions::default())
            .expect("zip entry");
        archive.write_all(json.as_bytes()).expect("zip bytes");
        let config_path = dir.join("tokenizer_config.json");
        if config_path.exists() {
            let config = std::fs::read_to_string(&config_path).expect("tokenizer_config.json");
            archive
                .start_file("tokenizer_config.json", SimpleFileOptions::default())
                .expect("zip config entry");
            archive
                .write_all(config.as_bytes())
                .expect("zip config bytes");
        }
        let data = archive.finish().expect("zip finish").into_inner();
        let sha256 = Sha256::digest(&data)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        common::GetTokenizerChunk { data, sha256 }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test server stops when the test drops its shutdown channel"
    )]
    async fn spawn_bundle_engine(dir: &std::path::Path) -> (String, oneshot::Sender<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind engine");
        let addr = listener.local_addr().expect("engine addr");
        let (stop, stopped) = oneshot::channel::<()>();
        let engine = BundleEngine {
            chunk: tokenizer_chunk(dir),
        };
        tokio::spawn(async move {
            let _ = Server::builder()
                .add_service(TokenSpeedSchedulerServer::new(engine))
                .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                    let _ = stopped.await;
                })
                .await;
        });
        (format!("grpc://{addr}"), stop)
    }

    async fn readiness_json(state: &ProbeState) -> (StatusCode, serde_json::Value) {
        let response = state.readiness_response();
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("readiness body");
        (
            status,
            serde_json::from_slice(&body).expect("readiness json"),
        )
    }

    /// A gRPC worker registered via `RegisterWorker` with models in `WorkerSpec.models` and empty
    /// labels must load its tokenizer (directly or via `GetTokenizer`) so remote gateways turn
    /// ready instead of staying at 503 `tokenizer_not_ready`.
    #[tokio::test]
    async fn a_grpc_worker_registered_without_labels_loads_its_tokenizer_and_turns_ready() {
        const REMOTE_MODEL: &str = "/engines/registered-without-labels";

        let dir = tokenizer_dir();
        let local_model = dir.path().to_str().expect("utf-8 tokenizer dir").to_owned();
        let (bundle_url, stop_engine) = spawn_bundle_engine(dir.path()).await;
        let refused = RefusedAddress::reserve();
        let local_url = format!("grpc://{}", refused.addr());

        let mut controller = Controller::bind(controller_config()).await.expect("bind");
        controller.identity_as_told("gateway").expect("gateway");
        controller.identity_as_told("control").expect("control");
        let gateway_addr = controller.addresses().of(Scope::Gateway).expect("gateway");
        let control_addr = controller.addresses().of(Scope::Control).expect("control");
        let mut leads = controller.readiness();
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(async {
            let _ = stopped.await;
        });

        let followed = async {
            assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
            let config = RouterConfig {
                grand_central: true,
                grand_central_address: Some(gateway_addr.to_string()),
                ..RouterConfig::default()
            };
            let app = Arc::new(
                AppContext::from_config(config, 60, None, None)
                    .await
                    .expect("gateway starts"),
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
            spawn_worker_event_reactions(&app);
            let state = ProbeState::new(app.inflight_tracker.clone());

            let mut client = GrandCentralClient::connect(format!("http://{control_addr}"))
                .await
                .expect("connect control");
            for (url, runtime, model) in [
                (&bundle_url, "tokenspeed", REMOTE_MODEL),
                (&local_url, "sglang", local_model.as_str()),
            ] {
                let mut health = HealthPolicy::default();
                health.disabled = true;
                let mut spec = WorkerSpec::default();
                spec.url = url.clone();
                spec.wire = WireMode::Grpc.into();
                spec.role = Role::Single.into();
                spec.runtime = runtime.to_owned();
                spec.models = vec![model.to_owned()];
                spec.health_policy = Some(health);
                let mut body = RegisterWorkerRequest::default();
                body.spec = Some(spec);
                let mut req = Request::new(body);
                req.metadata_mut()
                    .insert(PRINCIPAL_ENTRY, "test-operator".parse().expect("principal"));
                let event = client
                    .register_worker(req)
                    .await
                    .expect("register worker")
                    .into_inner();
                assert!(
                    matches!(event.event, Some(Event::Registered(_))),
                    "unexpected register response: {event:?}"
                );
            }

            tokio::time::timeout(WAIT, async {
                while app
                    .worker_registry
                    .get_all()
                    .iter()
                    .filter(|w| w.is_healthy())
                    .count()
                    < 2
                {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("both registered workers are followed");

            let ready = tokio::time::timeout(WAIT, async {
                loop {
                    state.recompute(
                        &app.worker_registry,
                        &app.tokenizer_registry,
                        &app.router_config,
                    );
                    if readiness_json(&state).await.0 == StatusCode::OK {
                        break true;
                    }
                    if app.tokenizer_load_failures.get(REMOTE_MODEL)
                        == Some(TokenizerLoadFailure::NoSource)
                        && app.tokenizer_load_failures.get(&local_model)
                            == Some(TokenizerLoadFailure::NoSource)
                    {
                        break false;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;

            let (status, body) = readiness_json(&state).await;
            assert!(
                matches!(ready, Ok(true)),
                "readiness stayed at {status}: {body} (failures: remote={:?}, local={:?})",
                app.tokenizer_load_failures.get(REMOTE_MODEL),
                app.tokenizer_load_failures.get(&local_model),
            );
            assert!(app.tokenizer_registry.contains(REMOTE_MODEL));
            assert!(app.tokenizer_registry.contains(&local_model));
            assert_eq!(app.tokenizer_load_failures.get(REMOTE_MODEL), None);
            assert_eq!(app.tokenizer_load_failures.get(&local_model), None);

            let _ = stop_engine.send(());
            stop.send(()).expect("stop controller");
        };

        let (served, ()) = tokio::join!(serve, followed);
        served.expect("controller stops");
    }

    #[tokio::test]
    async fn model_card_tokenizer_path_wins_over_model_id_for_local_and_imported_workers() {
        use openai_protocol::{model_card::ModelCard, worker::WorkerSpec as GatewayWorkerSpec};
        use smg_worker::{
            identity::basic::{ConnectionMode, Worker},
            jobs::{WorkerJobAsker, WorkerRegistrationMode},
            registry::{RemoteWorkerState, WorkerRegistry},
            worker::WorkerStatus,
            workflow::WorkerKind,
        };
        use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

        use super::super::SubmitTokenizerJobStep;
        use crate::{
            app_context::testing::app_context_for_tests,
            routers::grpc::backend_client::BasicWorkerBuilder,
            workflow::create_worker_workflow_data,
        };

        let card_dir = tokenizer_dir();
        let local_id_dir = tokenizer_dir();
        let mesh_id_dir = tokenizer_dir();
        let card_path = card_dir.path().to_str().expect("utf-8").to_owned();
        let local_id = local_id_dir.path().to_str().expect("utf-8").to_owned();
        let mesh_id = mesh_id_dir.path().to_str().expect("utf-8").to_owned();

        let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
        app.worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&app),
            ))
            .ok();
        app.workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .ok();
        spawn_worker_event_reactions(&app);

        // Local registration via SubmitTokenizerJobStep with ModelCard.tokenizer_path and no labels.
        let refused = RefusedAddress::reserve();
        let local_card = ModelCard::new(&local_id).with_tokenizer_path(&card_path);
        let local_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{}", refused.addr()))
                .model(local_card.clone())
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry
            .register(Arc::clone(&local_worker))
            .expect("register local worker");
        let mut config = GatewayWorkerSpec::new(local_worker.url());
        config.models = vec![local_card].into();
        let mut data = create_worker_workflow_data(
            config,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        data.actual_workers = Some(vec![local_worker]);
        let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        SubmitTokenizerJobStep
            .execute(&mut step_ctx)
            .await
            .expect("step runs");

        // Mesh import via worker_events with ModelCard.tokenizer_path and no labels.
        let mesh_refused = RefusedAddress::reserve();
        let mesh_card = ModelCard::new(&mesh_id).with_tokenizer_path(&card_path);
        let mesh_worker = BasicWorkerBuilder::new(format!("grpc://{}", mesh_refused.addr()))
            .model(mesh_card)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: "peer-card-tok".to_string(),
                model_id: mesh_id.clone(),
                url: mesh_worker.url().to_owned(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&mesh_worker.metadata().spec).expect("spec"),
            });

        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(&local_id)
                || !app.tokenizer_registry.contains(&mesh_id)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both tokenizers loaded");

        assert_eq!(
            app.tokenizer_registry
                .get_by_name(&local_id)
                .expect("local entry")
                .source,
            card_path
        );
        assert_eq!(
            app.tokenizer_registry
                .get_by_name(&mesh_id)
                .expect("mesh entry")
                .source,
            card_path
        );
    }

    #[tokio::test]
    async fn imported_missing_card_tokenizer_path_falls_back_to_local_router_flag() {
        use openai_protocol::model_card::ModelCard;
        use smg_worker::{
            identity::basic::{ConnectionMode, Worker},
            registry::{RemoteWorkerState, WorkerRegistry},
            worker::WorkerStatus,
        };

        use crate::{
            app_context::testing::app_context_for_tests,
            routers::grpc::{backend_client::BasicWorkerBuilder, multimodal::HubEnv},
        };

        let home = tempfile::tempdir().expect("hub home");
        let hub_refused = RefusedAddress::reserve();
        let hub_endpoint = format!("http://{}", hub_refused.addr());
        let _env = HubEnv::set(home.path(), &hub_endpoint).await;

        let local_dir = tokenizer_dir();
        let local_path = local_dir.path().to_str().expect("utf-8").to_owned();
        let config = RouterConfig {
            tokenizer_path: Some(local_path.clone()),
            ..RouterConfig::default()
        };
        let app = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
        app.worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&app),
            ))
            .ok();
        app.workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .ok();
        spawn_worker_event_reactions(&app);

        // Missing owner-local filesystem path must be skipped so this node's --tokenizer-path loads.
        let refused_path_worker = RefusedAddress::reserve();
        let path_card =
            ModelCard::new("peer-local-path").with_tokenizer_path("/nonexistent/node-a/tokenizer");
        let path_worker = BasicWorkerBuilder::new(format!("grpc://{}", refused_path_worker.addr()))
            .model(path_card)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: "peer-missing-path".to_string(),
                model_id: "peer-local-path".to_string(),
                url: path_worker.url().to_owned(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&path_worker.metadata().spec).expect("spec"),
            });

        // A Hub repo ID in the card is not filesystem-only and must stay ahead of local flags.
        let refused_hub_worker = RefusedAddress::reserve();
        let hub_card = ModelCard::new("peer-hub-id").with_tokenizer_path("org/custom-tokenizer");
        let hub_worker = BasicWorkerBuilder::new(format!("grpc://{}", refused_hub_worker.addr()))
            .model(hub_card)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: "peer-hub-card".to_string(),
                model_id: "peer-hub-id".to_string(),
                url: hub_worker.url().to_owned(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&hub_worker.metadata().spec).expect("spec"),
            });

        tokio::time::timeout(WAIT, async {
            while (!app.tokenizer_registry.contains("peer-local-path")
                && app.tokenizer_load_failures.get("peer-local-path").is_none())
                || (!app.tokenizer_registry.contains("peer-hub-id")
                    && app.tokenizer_load_failures.get("peer-hub-id").is_none())
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both imports settled");

        assert_eq!(
            app.tokenizer_registry
                .get_by_name("peer-local-path")
                .map(|e| e.source),
            Some(local_path),
            "missing owner-local card path must fall back to local --tokenizer-path (failure={:?})",
            app.tokenizer_load_failures.get("peer-local-path")
        );
        assert!(
            !app.tokenizer_registry.contains("peer-hub-id"),
            "Hub ID in card must not be silently replaced by local --tokenizer-path"
        );
        assert!(
            matches!(
                app.tokenizer_load_failures.get("peer-hub-id"),
                Some(TokenizerLoadFailure::Failed(_))
            ),
            "Hub ID card should attempt its own Hub load, got {:?}",
            app.tokenizer_load_failures.get("peer-hub-id")
        );
    }

    #[tokio::test]
    async fn submit_tokenizer_job_step_forwards_inferred_flag_to_fetch_worker_bundle() {
        use openai_protocol::{
            model_card::ModelCard,
            worker::{RuntimeType, WorkerSpec as GatewayWorkerSpec},
        };
        use smg_worker::{
            identity::basic::{ConnectionMode, Worker},
            jobs::{WorkerJobAsker, WorkerRegistrationMode},
            registry::WorkerRegistry,
            worker::WorkerStatus,
            workflow::WorkerKind,
        };
        use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

        use super::super::SubmitTokenizerJobStep;
        use crate::{
            app_context::testing::app_context_for_tests,
            routers::grpc::{backend_client::BasicWorkerBuilder, multimodal::HubEnv},
            workflow::create_worker_workflow_data,
        };

        const MODEL: &str = "org/gpt-4o";
        let home = tempfile::tempdir().expect("hub home");
        let hub_refused = RefusedAddress::reserve();
        let hub_endpoint = format!("http://{}", hub_refused.addr());
        let _env = HubEnv::set(home.path(), &hub_endpoint).await;

        let dir = tokenizer_dir();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({"chat_template": "from-worker-bundle"}).to_string(),
        )
        .expect("tokenizer_config.json");
        let (bundle_url, stop_engine) = spawn_bundle_engine(dir.path()).await;

        let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
        app.worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&app),
            ))
            .ok();
        app.workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .ok();

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(bundle_url)
                .model(ModelCard::new(MODEL))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .status(WorkerStatus::Ready)
                .build(),
        );
        app.worker_registry
            .register(Arc::clone(&worker))
            .expect("register worker");

        let mut config = GatewayWorkerSpec::new(worker.url());
        config.models = vec![ModelCard::new(MODEL)].into();
        let mut data = create_worker_workflow_data(
            config,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        data.actual_workers = Some(vec![worker]);
        let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        SubmitTokenizerJobStep
            .execute(&mut step_ctx)
            .await
            .expect("step runs");

        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains(MODEL)
                && app.tokenizer_load_failures.get(MODEL).is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("tokenizer job settled");

        let _ = stop_engine.send(());

        let tok = app
            .tokenizer_registry
            .get(MODEL)
            .expect("tokenizer registered from worker bundle");
        let messages = [serde_json::json!({"role": "user", "content": "hello"})];
        let rendered = tok
            .apply_chat_template(&messages, Default::default())
            .expect("bundle chat template rendered instead of built-in tiktoken");
        assert_eq!(rendered, "from-worker-bundle");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn imported_unreadable_card_tokenizer_path_is_preserved_over_router_flag() {
        use std::os::unix::fs::symlink;

        use openai_protocol::model_card::ModelCard;
        use smg_worker::{
            identity::basic::{ConnectionMode, Worker},
            registry::{RemoteWorkerState, WorkerRegistry},
            worker::WorkerStatus,
        };

        use crate::{
            app_context::testing::app_context_for_tests,
            routers::grpc::backend_client::BasicWorkerBuilder,
        };

        let loop_dir = tempfile::tempdir().expect("temp dir");
        let loop_path = loop_dir.path().join("eloop");
        symlink(&loop_path, &loop_path).expect("self-referencing symlink");
        assert!(
            tokio::fs::try_exists(&loop_path).await.is_err(),
            "symlink loop must yield an I/O error from try_exists"
        );
        let unreadable = loop_path.to_str().expect("utf-8").to_owned();

        let local_dir = tokenizer_dir();
        let local_path = local_dir.path().to_str().expect("utf-8").to_owned();
        let config = RouterConfig {
            tokenizer_path: Some(local_path),
            ..RouterConfig::default()
        };
        let app = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
        app.worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&app),
            ))
            .ok();
        app.workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .ok();
        spawn_worker_event_reactions(&app);

        let refused = RefusedAddress::reserve();
        let card = ModelCard::new("peer-eloop-path").with_tokenizer_path(&unreadable);
        let worker = BasicWorkerBuilder::new(format!("grpc://{}", refused.addr()))
            .model(card)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build();
        app.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: "peer-eloop".to_string(),
                model_id: "peer-eloop-path".to_string(),
                url: worker.url().to_owned(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("spec"),
            });

        tokio::time::timeout(WAIT, async {
            while !app.tokenizer_registry.contains("peer-eloop-path")
                && app.tokenizer_load_failures.get("peer-eloop-path").is_none()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("tokenizer job settled");

        assert!(
            app.tokenizer_registry.get_by_name("peer-eloop-path").is_none(),
            "filesystem error on imported card path must not silently substitute local --tokenizer-path (registered: {:?})",
            app.tokenizer_registry
                .get_by_name("peer-eloop-path")
                .map(|e| e.source)
        );
        assert!(
            matches!(
                app.tokenizer_load_failures.get("peer-eloop-path"),
                Some(TokenizerLoadFailure::Failed(_))
            ),
            "expected Failed outcome for unreadable card path, got {:?}",
            app.tokenizer_load_failures.get("peer-eloop-path")
        );
    }
}
