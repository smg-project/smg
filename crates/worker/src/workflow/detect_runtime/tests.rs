use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use axum::{
    http::{StatusCode, Uri},
    routing::get,
    Json, Router,
};
use serde_json::json;
use tokio::net::TcpListener;
use wfaas::WorkflowInstanceId;

use self::held_clock::{on_held_clock, run_on_held_clock};
use super::*;
use crate::{
    connection::engine::HealthAnswer,
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    test_support::{RefusedAddress, ScriptedAnswers, ScriptedConnector},
    worker::WorkerSpec,
    workflow::host::testing::{worker_client, ProbingHost},
};

mod checked_deadline;
mod held_clock;

#[tokio::test]
async fn grpc_detection_identifies_a_runtime_that_reports_not_healthy() {
    let runtime = GRPC_DETECTION_ORDER[3];
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: false,
        message: "not serving".to_string(),
    })));
    let connector = ScriptedConnector::default().with_engine(runtime, engine);

    assert_eq!(
        detect_grpc_runtime(&connector, "grpc://worker-a:9000", 5, None).await,
        Ok(runtime)
    );
    assert_eq!(connector.connects(), 4);

    let nobody = ScriptedConnector::default();
    let err = detect_grpc_runtime(&nobody, "grpc://user:secret@worker-a:9000", 1, None)
        .await
        .expect_err("no runtime's service answers");
    let head = format!(
        "gRPC backend detection failed for grpc://***@worker-a:9000 (tried {}): ",
        listed(&GRPC_DETECTION_ORDER)
    );
    assert!(err.starts_with(&head), "{err}");
    let mut rest = &err[head.len()..];
    for runtime in GRPC_DETECTION_ORDER {
        let reason = format!("{runtime}: gRPC health check failed");
        let at = rest.find(&reason);
        assert!(at.is_some(), "{runtime}'s reason is not in its turn: {err}");
        rest = &rest[at.unwrap_or_default() + reason.len()..];
    }
    assert!(err.contains("runtime_type"), "{err}");
}

async fn serve_router(router: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only mock backend server; handle is aborted at test end"
    )]
    let handle = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });
    (format!("http://{addr}"), handle)
}

fn models_route(payload: serde_json::Value) -> Router {
    Router::new().route(
        "/v1/models",
        get(move || {
            let payload = payload.clone();
            async move { Json(payload) }
        }),
    )
}

#[tokio::test]
async fn http_detection_falls_back_to_generic_for_unrecognized_owned_by() {
    let (url, server) = serve_router(models_route(json!({
        "object": "list",
        "data": [{"id": "kimi-k3-256k", "object": "model", "created": 0, "owned_by": "self_hosted"}]
    })))
    .await;

    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .unwrap();
    server.abort();

    assert_eq!(runtime, RuntimeType::Generic);
}

#[tokio::test]
async fn http_detection_falls_back_to_generic_when_owned_by_missing() {
    let (url, server) = serve_router(models_route(json!({
        "object": "list",
        "data": [{"id": "some-model", "object": "model"}]
    })))
    .await;

    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .unwrap();
    server.abort();

    assert_eq!(runtime, RuntimeType::Generic);
}

#[tokio::test]
async fn http_detection_prefers_version_probe_over_generic_fallback() {
    let router = models_route(json!({
        "object": "list",
        "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
    }))
    .route(
        "/version",
        get(|uri: Uri| async move {
            assert_eq!(uri.query(), Some("token=v"));
            Json(json!({"version": "0.9.0"}))
        }),
    );
    let (url, server) = serve_router(router).await;

    let runtime = detect_http_runtime(&format!("{url}?token=v"), 5, &worker_client(), None, None)
        .await
        .expect("the fallback route answers");
    server.abort();

    assert_eq!(runtime, RuntimeType::Vllm);
}

#[tracing_test::traced_test]
#[tokio::test]
async fn http_detection_failures_name_the_worker_masked() {
    let refused = RefusedAddress::reserve();
    let port = refused.port();

    let err = detect_http_runtime(
        &format!("http://user:secret@127.0.0.1:{port}"),
        1,
        &worker_client(),
        None,
        None,
    )
    .await
    .unwrap_err();

    assert!(!err.contains("secret"), "{err}");
    assert!(
        err.contains(&format!("http://***@127.0.0.1:{port}/version")),
        "{err}"
    );
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(logs_contain(&format!(
        "http://***@127.0.0.1:{port}/v1/models"
    )));
}

/// The HTTP client's own error text carries the request URL, query included.
#[tokio::test]
async fn http_detection_failures_go_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = detect_http_runtime(&url, 1, &worker_client(), None, None)
        .await
        .unwrap_err();

    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn an_unparsed_models_answer_goes_without_the_clients_url() {
    let (url, server) = serve_router(Router::new().fallback(|uri: Uri| async move {
        if uri.path() == "/v1/models" && uri.query() == Some("token=s3cret") {
            (StatusCode::OK, "not json")
        } else {
            (StatusCode::NOT_FOUND, "")
        }
    }))
    .await;

    let result = detect_http_runtime(
        &format!("{url}?token=s3cret"),
        1,
        &worker_client(),
        None,
        None,
    )
    .await;
    server.abort();

    let err = result.unwrap_err();
    assert!(err.contains("failed to parse"), "{err}");
    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn http_detection_fails_when_models_endpoint_unreachable() {
    // A backend that is not up must stay an error so the retryable step keeps polling.
    let refused = RefusedAddress::reserve();
    let addr = refused.addr();

    let err = detect_http_runtime(&format!("http://{addr}"), 1, &worker_client(), None, None)
        .await
        .unwrap_err();

    assert!(err.contains("Could not detect HTTP backend"), "got: {err}");
}

#[tokio::test]
async fn http_detection_fails_when_models_data_empty() {
    // Server is up but no model is loaded yet — keep failing so the step
    // retries instead of registering a backend with nothing to serve.
    let (url, server) = serve_router(models_route(json!({"object": "list", "data": []}))).await;

    let result = detect_http_runtime(&url, 5, &worker_client(), None, None).await;
    server.abort();

    result.unwrap_err();
}

#[tokio::test]
async fn http_detection_maps_a_second_owner_name_to_its_runtime() {
    let (url, server) = serve_router(models_route(json!({
        "object": "list",
        "data": [{"id": "test-model", "object": "model", "owned_by": "nvidia"}]
    })))
    .await;

    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .unwrap();
    server.abort();

    assert_eq!(runtime, RuntimeType::Sglang);
}

fn no_engine_host() -> Arc<ProbingHost> {
    ProbingHost::new(false, ScriptedConnector::default())
}

fn local_context(
    host: Arc<ProbingHost>,
    spec: WorkerSpec,
    connection_mode: Option<ConnectionMode>,
) -> WorkflowContext<WorkerRegistrationWorkflowData<ProbingHost>> {
    let mut data = WorkerRegistrationWorkflowData::new(
        spec,
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = connection_mode;
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn a_declared_runtime_is_taken_without_a_probe() {
    let declared = GRPC_DETECTION_ORDER[4];
    let host = no_engine_host();
    let mut spec = WorkerSpec::new("grpc://worker-a:9000");
    spec.runtime_type = declared;
    let mut ctx = local_context(Arc::clone(&host), spec, Some(ConnectionMode::Grpc));

    let result = DetectRuntimeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(
        ctx.data.detected_runtime_type.as_deref(),
        Some(declared.as_str())
    );
    assert_eq!(host.connects(), 0);
}

#[tokio::test]
async fn a_grpc_workers_runtime_is_written_by_its_id() {
    let runtime = GRPC_DETECTION_ORDER[1];
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let connector = ScriptedConnector::default().with_engine(runtime, engine);
    let mut ctx = local_context(
        ProbingHost::new(false, connector),
        WorkerSpec::new("grpc://worker-a:9000"),
        Some(ConnectionMode::Grpc),
    );

    let result = DetectRuntimeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(
        ctx.data.detected_runtime_type.as_deref(),
        Some(runtime.as_str())
    );
}

#[tokio::test]
async fn an_http_workers_runtime_is_written_by_its_id() {
    let row = &HTTP_RUNTIMES[1];
    let (url, server) = serve_router(models_route(json!({
        "object": "list",
        "data": [{"id": "model-a", "object": "model", "owned_by": row.owners[0]}]
    })))
    .await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );

    let result = DetectRuntimeStep.execute(&mut ctx).await.unwrap();
    server.abort();

    assert_eq!(result, StepResult::Success);
    assert_eq!(
        ctx.data.detected_runtime_type.as_deref(),
        Some(row.runtime.as_str())
    );
}

#[tokio::test]
async fn a_failed_detection_fails_the_step_naming_the_worker_masked() {
    let spec = WorkerSpec::new("grpc://user:secret@worker-a:9000");
    let mut ctx = local_context(no_engine_host(), spec, Some(ConnectionMode::Grpc));

    let err = DetectRuntimeStep.execute(&mut ctx).await.unwrap_err();

    assert!(
        matches!(&err, WorkflowError::StepFailed { step_id, .. } if *step_id == StepId::new(DETECT_RUNTIME_STEP)),
        "{err:?}"
    );
    let message = err.to_string();
    assert!(
        message.contains("gRPC backend detection failed for grpc://***@worker-a:9000"),
        "{message}"
    );
    assert!(!message.contains("secret"), "{message}");
    assert_eq!(ctx.data.detected_runtime_type, None);
}

#[tokio::test]
async fn a_zmq_worker_that_declares_no_runtime_keeps_none() {
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new("ipc:///tmp/engine-a.sock"),
        Some(ConnectionMode::Zmq),
    );

    let result = DetectRuntimeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type, None);
}

#[tokio::test]
async fn the_step_wants_a_local_worker_and_its_connection_mode() {
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new("http://worker-a:8000"),
        None,
    );

    let err = DetectRuntimeStep.execute(&mut ctx).await.unwrap_err();
    assert!(matches!(err, WorkflowError::ContextValueNotFound(name) if name == "connection_mode"));

    ctx.data.worker_kind = Some(WorkerKind::External);
    assert_eq!(
        DetectRuntimeStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
}

#[tokio::test]
async fn http_detection_aborts_before_fallback_probes_when_policy_guard_goes_stale() {
    use std::{
        collections::{HashMap, HashSet},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use crate::{
        connection::backend_tls::BackendTlsPolicyConfig,
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    let host = no_engine_host();
    let pool_key = InferencePoolKey::new("ml", "llama").unwrap();
    host.pool_backend_tls()
        .replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));
    let guard =
        PoolTlsPolicyGuard::plaintext(Arc::clone(host.pool_backend_tls()), pool_key.clone());

    let registry_for_handler = host.pool_backend_tls().clone();
    let pool_key_for_handler = pool_key.clone();
    let fallback_hits = Arc::new(AtomicUsize::new(0));
    let fallback_hits_for_handler = Arc::clone(&fallback_hits);
    let router = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let registry = registry_for_handler.clone();
                let key = pool_key_for_handler.clone();
                async move {
                    let policy = Arc::new(BackendTlsPolicyConfig {
                        ca_certificates: vec![b"ca-v1".to_vec()],
                        sni_hostname: Some("llama.ml.svc".to_string()),
                        ..BackendTlsPolicyConfig::default()
                    });
                    registry.replace(HashMap::from([(key, policy)]));
                    Json(json!({
                        "object": "list",
                        "data": [{"id": "m", "object": "model", "owned_by": "unknown"}]
                    }))
                }
            }),
        )
        .fallback(move || {
            let hits = Arc::clone(&fallback_hits_for_handler);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                StatusCode::OK
            }
        });
    let (url, server) = serve_router(router).await;

    let mut spec = WorkerSpec::new(url);
    spec.api_key = Some("secret-token".to_string());
    spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    spec.labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let mut ctx = local_context(Arc::clone(&host), spec, Some(ConnectionMode::Http));
    ctx.data.http_client_handle = Some(worker_client());
    ctx.data.pool_tls_policy_guard = Some(guard);

    let err = DetectRuntimeStep
        .execute(&mut ctx)
        .await
        .expect_err("stale guard must abort before Strategy 2 fallback probes");
    server.abort();

    assert_eq!(
        fallback_hits.load(Ordering::SeqCst),
        0,
        "Strategy 2 fallback probes must not fire after pool policy became stale"
    );
    assert!(
        err.to_string().contains(POOL_TLS_SUPERSEDED),
        "stale error must carry POOL_TLS_SUPERSEDED: {err}"
    );
    assert!(
        !<DetectRuntimeStep as StepExecutor<WorkerRegistrationWorkflowData<ProbingHost>>>::is_retryable(
            &DetectRuntimeStep,
            &err
        ),
        "superseded error in DetectRuntimeStep must be non-retryable"
    );
}

#[tokio::test(start_paused = true)]
async fn detect_runtime_step_identifies_slow_sglang_within_step_budget() {
    const ANSWERS_AFTER: Duration = Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2 + 1);
    let entered = Arc::new(AtomicBool::new(false));
    let step_done = AtomicBool::new(false);

    let entered_h = Arc::clone(&entered);
    let router = models_route(json!({
        "object": "list",
        "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
    }))
    .route(
        "/server_info",
        get(move || {
            let entered = Arc::clone(&entered_h);
            async move {
                entered.store(true, Ordering::Release);
                tokio::time::sleep(ANSWERS_AFTER).await;
                Json(json!({}))
            }
        }),
    );
    let (url, server) = serve_router(router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    let (result, ()) = tokio::join!(
        async {
            let res = tokio::time::timeout(
                Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                DetectRuntimeStep.execute(&mut ctx),
            )
            .await;
            step_done.store(true, Ordering::Release);
            res
        },
        // The clock stands while a request or an answer crosses the real socket.
        async {
            if hold_clock_until(&step_done, || entered.load(Ordering::Acquire)).await {
                tokio::time::sleep(ANSWERS_AFTER).await;
                hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await;
            }
        }
    );
    server.abort();

    let result = result
        .expect("detection must finish within the step timeout")
        .unwrap();
    assert!(
        entered.load(Ordering::Acquire),
        "/server_info never reached server"
    );
    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("sglang"));
}

#[tokio::test(start_paused = true)]
async fn detect_runtime_step_returns_decisive_http_match_without_waiting_for_stalled_lower_priority_probe(
) {
    let models_asked = Arc::new(AtomicBool::new(false));
    let models_asked_h = Arc::clone(&models_asked);
    let router = Router::new()
        .route(
            "/v1/models",
            get(move || async move {
                models_asked_h.store(true, Ordering::Release);
                tokio::time::sleep(Duration::from_secs(1)).await;
                Json(json!({
                    "object": "list",
                    "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
                }))
            }),
        )
        .route(
            "/version",
            get(|| async { Json(json!({"version": "0.9"})) }),
        )
        .route(
            "/server_info",
            get(|| async { std::future::pending::<StatusCode>().await }),
        );
    let (url, server) = serve_router(router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    // The clock stands from the answer on: waiting for the stalled /server_info fails the test.
    let result = on_held_clock(
        DetectRuntimeStep.execute(&mut ctx),
        || models_asked.load(Ordering::Acquire),
        Duration::from_secs(1),
    )
    .await
    .unwrap();
    server.abort();
    assert!(models_asked.load(Ordering::Acquire));

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("vllm"));
}

#[tokio::test(start_paused = true)]
async fn detect_runtime_step_reserves_budget_for_fallback_when_models_stalls() {
    let models_asked = Arc::new(AtomicBool::new(false));
    let models_asked_h = Arc::clone(&models_asked);
    let router = Router::new()
        .route(
            "/v1/models",
            get(move || async move {
                models_asked_h.store(true, Ordering::Release);
                std::future::pending::<StatusCode>().await
            }),
        )
        .route(
            "/version",
            get(|| async { Json(json!({"version": "0.9"})) }),
        );
    let (url, server) = serve_router(router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    // The clock stands from half of the budget on: the fallback has to answer without more time.
    let result = on_held_clock(
        DetectRuntimeStep.execute(&mut ctx),
        || models_asked.load(Ordering::Acquire),
        Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS) / 2,
    )
    .await
    .unwrap();
    server.abort();
    assert!(models_asked.load(Ordering::Acquire));

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("vllm"));
}

#[tokio::test(start_paused = true)]
async fn detect_grpc_runtime_reserves_budget_when_first_runtime_stalls() {
    use crate::connection::engine::{EngineConnection, ZmqLink};

    #[derive(Debug)]
    struct StallingFirstConnector {
        second: Arc<ScriptedAnswers>,
    }

    #[async_trait]
    impl EngineConnector for StallingFirstConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            if runtime == GRPC_DETECTION_ORDER[0] {
                std::future::pending::<()>().await;
            }
            if runtime == GRPC_DETECTION_ORDER[1] {
                tokio::time::sleep(Duration::from_millis(10)).await;
                return Ok(Arc::clone(&self.second) as Arc<dyn EngineConnection>);
            }
            Ok(Arc::new(ScriptedAnswers::answering_health(Err(
                tonic::Code::Unimplemented,
            ))))
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let connector = StallingFirstConnector {
        second: Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
            healthy: true,
            message: String::new(),
        }))),
    };
    let runtime = tokio::time::timeout(
        Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
        detect_grpc_runtime(
            &connector,
            "grpc://worker-a:9000",
            DETECT_RUNTIME_TIMEOUT_SECS,
            None,
        ),
    )
    .await
    .expect("stalled first gRPC runtime must leave budget for later runtimes")
    .expect("second gRPC runtime should be detected");

    assert_eq!(runtime, GRPC_DETECTION_ORDER[1]);
}

#[tokio::test]
async fn http_detection_error_preserves_fallback_http_status_code() {
    let router = Router::new()
        .route("/version", get(|| async { StatusCode::FORBIDDEN }))
        .route("/server_info", get(|| async { StatusCode::NOT_FOUND }));
    let (url, server) = serve_router(router).await;

    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("all probes failed");
    server.abort();

    assert!(err.contains("/version: returned 403"), "{err}");
    assert!(err.contains("/server_info: returned 404"), "{err}");
    assert!(err.contains("/get_server_info: returned 404"), "{err}");
    assert!(err.contains("runtime_type"), "{err}");
}

#[tokio::test(start_paused = true)]
async fn worker_registration_fails_when_inconclusive_runtime_detection_exhausts_retries() {
    use wfaas::{StepStatus, WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::workflow::registration::{
        worker_registration_workflow, RegistrationGates, DETECT_CONNECTION_MODE_STEP,
        WORKER_REGISTRATION_WORKFLOW,
    };

    let cases = [
        (
            "persistent /version 503 beside answering multi-rank /server_info",
            Router::new()
                .route("/health", get(|| async { StatusCode::OK }))
                .route(
                    "/v1/models",
                    get(|| async {
                        Json(json!({
                            "object": "list",
                            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
                        }))
                    }),
                )
                .route(
                    "/version",
                    get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
                )
                .route(
                    "/server_info",
                    get(|| async { Json(json!({"dp_size": 2, "model_path": "m"})) }),
                )
                .route(
                    "/v1/loads",
                    get(|| async { Json(json!({"loads": [{"dp_rank": 0}, {"dp_rank": 1}]})) }),
                ),
        ),
        (
            "persistent 503 on both fallback paths",
            Router::new()
                .route("/health", get(|| async { StatusCode::OK }))
                .route(
                    "/v1/models",
                    get(|| async {
                        Json(json!({
                            "object": "list",
                            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
                        }))
                    }),
                )
                .route(
                    "/version",
                    get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
                )
                .route(
                    "/server_info",
                    get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
                ),
        ),
    ];

    for (label, router) in cases {
        let (url, server) = serve_router(router).await;
        let host = no_engine_host();
        let engine = WorkflowEngine::new();
        engine
            .register_workflow(worker_registration_workflow::<ProbingHost>(
                host.registration_settings(),
                RegistrationGates::default(),
            ))
            .unwrap();
        let mut data = WorkerRegistrationWorkflowData::new(
            WorkerSpec::new(&url),
            WorkerRegistrationMode::Upsert,
            Arc::clone(&host),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        let definition = WorkflowId::new(WORKER_REGISTRATION_WORKFLOW);
        let started = Instant::now();
        let id = tokio::time::timeout(
            Duration::from_secs(60),
            run_on_held_clock(&engine, definition, data),
        )
        .await
        .expect("retries must end within 60 s of the paused clock");
        let elapsed = started.elapsed();
        let state = engine
            .wait_for_terminal_state(id, &url, Duration::from_secs(60))
            .await
            .unwrap();
        server.abort();

        assert_eq!(state.status, WorkflowStatus::Failed, "{label}");
        assert!(state.context.data.actual_workers.is_none(), "{label}");
        let conn = &state.step_states[&StepId::new(DETECT_CONNECTION_MODE_STEP)];
        assert_eq!(conn.status, StepStatus::Succeeded, "{label}");
        let detect = &state.step_states[&StepId::new(DETECT_RUNTIME_STEP)];
        assert_eq!(detect.status, StepStatus::Failed, "{label}");
        assert_eq!(detect.attempt, 3, "{label}");
        assert!(
            detect
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("/version") && e.contains("503")),
            "{label}: {:?}",
            detect.last_error
        );
        // The clock follows any pause, so their sum is checked: 1 s and 2 s.
        assert_eq!(elapsed, Duration::from_secs(3), "{label}");
    }
}

#[tokio::test(start_paused = true)]
async fn detect_grpc_runtime_keeps_slow_first_runtime_eligible_under_shared_deadline() {
    use crate::connection::engine::{EngineConnection, ZmqLink};

    #[derive(Debug)]
    struct SlowFirstConnector {
        delay: Duration,
        first: Arc<ScriptedAnswers>,
    }

    #[async_trait]
    impl EngineConnector for SlowFirstConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            if runtime == GRPC_DETECTION_ORDER[0] {
                tokio::time::sleep(self.delay).await;
                return Ok(Arc::clone(&self.first) as Arc<dyn EngineConnection>);
            }
            Ok(Arc::new(ScriptedAnswers::answering_health(Err(
                tonic::Code::Unimplemented,
            ))))
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    for secs in [3, 7] {
        let connector = SlowFirstConnector {
            delay: Duration::from_secs(secs),
            first: Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
                healthy: true,
                message: String::new(),
            }))),
        };
        let runtime = tokio::time::timeout(
            Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
            detect_grpc_runtime(
                &connector,
                "grpc://worker-a:9000",
                DETECT_RUNTIME_TIMEOUT_SECS,
                None,
            ),
        )
        .await
        .expect("slow first gRPC runtime must finish within step budget")
        .expect("slow first gRPC runtime must stay eligible under shared deadline");

        assert_eq!(runtime, GRPC_DETECTION_ORDER[0], "{secs}s response");
    }
}

async fn hold_clock_until(done: &AtomicBool, mut ready: impl FnMut() -> bool) -> bool {
    for _ in 0..1_000_000 {
        if ready() {
            return true;
        }
        if done.load(Ordering::Acquire) {
            return ready();
        }
        tokio::task::yield_now().await;
    }
    panic!("condition not reached while paused clock stood still");
}

#[tokio::test(start_paused = true)]
async fn detect_runtime_step_keeps_slow_models_request_alive_past_halfway_mark() {
    let cases = [
        ("404 fallbacks", StatusCode::NOT_FOUND),
        ("503 /version fallback", StatusCode::SERVICE_UNAVAILABLE),
    ];

    for (label, version_status) in cases {
        let models_entered = Arc::new(AtomicBool::new(false));
        let fallback_hit = Arc::new(AtomicBool::new(false));
        let release_models = Arc::new(tokio::sync::Notify::new());
        let step_done = Arc::new(AtomicBool::new(false));

        let models_entered_h = Arc::clone(&models_entered);
        let release_models_h = Arc::clone(&release_models);
        let fallback_hit_h = Arc::clone(&fallback_hit);
        let router = Router::new()
            .route(
                "/v1/models",
                get(move || {
                    let entered = Arc::clone(&models_entered_h);
                    let release = Arc::clone(&release_models_h);
                    async move {
                        entered.store(true, Ordering::Release);
                        release.notified().await;
                        Json(json!({
                            "object": "list",
                            "data": [{"id": "m", "object": "model", "owned_by": "vllm"}]
                        }))
                    }
                }),
            )
            .route(
                "/version",
                get(move || {
                    let hit = Arc::clone(&fallback_hit_h);
                    async move {
                        hit.store(true, Ordering::Release);
                        version_status
                    }
                }),
            );
        let (url, server) = serve_router(router).await;
        let mut ctx = local_context(
            no_engine_host(),
            WorkerSpec::new(url),
            Some(ConnectionMode::Http),
        );
        ctx.data.http_client_handle = Some(worker_client());

        let (result, ()) = tokio::join!(
            async {
                let res = tokio::time::timeout(
                    Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                    DetectRuntimeStep.execute(&mut ctx),
                )
                .await;
                step_done.store(true, Ordering::Release);
                res
            },
            async {
                assert!(
                    hold_clock_until(&step_done, || models_entered.load(Ordering::Acquire)).await,
                    "{label}: /v1/models never reached server"
                );
                tokio::time::sleep(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2)).await;
                assert!(
                    hold_clock_until(&step_done, || fallback_hit.load(Ordering::Acquire)).await,
                    "{label}: fallback probe did not start at halfway mark"
                );
                tokio::time::sleep(Duration::from_secs(1)).await;
                release_models.notify_one();
                hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await;
            }
        );
        server.abort();

        let result = result
            .expect("slow /v1/models must finish within the step timeout")
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(result, StepResult::Success, "{label}");
        assert_eq!(
            ctx.data.detected_runtime_type.as_deref(),
            Some("vllm"),
            "{label}"
        );
    }
}

#[tokio::test]
async fn worker_registration_detects_legacy_sglang_via_get_server_info_fallback() {
    use wfaas::{WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::workflow::registration::{
        worker_registration_workflow, RegistrationGates, WORKER_REGISTRATION_WORKFLOW,
    };

    let router = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/get_server_info",
            get(|| async { Json(json!({"model_path": "m"})) }),
        );
    let (url, server) = serve_router(router).await;
    let host = no_engine_host();
    let engine = WorkflowEngine::new();
    engine
        .register_workflow(worker_registration_workflow::<ProbingHost>(
            host.registration_settings(),
            RegistrationGates::default(),
        ))
        .unwrap();
    let mut data = WorkerRegistrationWorkflowData::new(
        WorkerSpec::new(&url),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    let id = engine
        .start_workflow(WorkflowId::new(WORKER_REGISTRATION_WORKFLOW), data)
        .await
        .unwrap();
    let state = engine
        .wait_for_terminal_state(id, &url, Duration::from_secs(60))
        .await
        .unwrap();
    server.abort();

    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(
        state.context.data.detected_runtime_type.as_deref(),
        Some("sglang")
    );
    let workers = state
        .context
        .data
        .actual_workers
        .expect("legacy sglang worker should be created");
    assert_eq!(workers.len(), 1);
    assert_eq!(workers[0].metadata().spec.runtime_type, RuntimeType::Sglang);
    assert_eq!(workers[0].model_id(), "m");

    let (url, server) = serve_router(Router::new().route(
        "/get_server_info",
        get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
    ))
    .await;
    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("503 /get_server_info must fail when /v1/models and /server_info return 404");
    server.abort();
    assert!(err.contains("/get_server_info"), "{err}");
    assert!(err.contains("503"), "{err}");
}

#[tokio::test]
async fn http_detection_keeps_nested_smg_gateway_generic_despite_proxied_get_server_info() {
    use std::sync::atomic::AtomicUsize;

    use axum::http::{HeaderName, HeaderValue};

    let smg_not_found = || {
        (
            StatusCode::NOT_FOUND,
            [(
                HeaderName::from_static("x-smg-error-code"),
                HeaderValue::from_static("unknown_url"),
            )],
        )
    };
    let self_hosted_models = || {
        models_route(json!({
            "object": "list",
            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
        }))
    };

    for (label, legacy_status) in [
        ("healthy SGLang backend (200)", StatusCode::OK),
        ("no healthy workers (503)", StatusCode::SERVICE_UNAVAILABLE),
    ] {
        let legacy_hits = Arc::new(AtomicUsize::new(0));
        let legacy_hits_h = Arc::clone(&legacy_hits);
        let router = self_hosted_models()
            .route(
                "/get_server_info",
                get(move || {
                    let hits = Arc::clone(&legacy_hits_h);
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        (legacy_status, Json(json!({"model_path": "m"})))
                    }
                }),
            )
            .fallback(move || async move { smg_not_found() });
        let (url, server) = serve_router(router).await;

        let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
            .await
            .unwrap_or_else(|e| panic!("nested SMG gateway ({label}): {e}"));
        server.abort();

        assert_eq!(runtime, RuntimeType::Generic, "{label}");
        assert_eq!(legacy_hits.load(Ordering::SeqCst), 0, "{label}");
    }

    let legacy_hits = Arc::new(AtomicUsize::new(0));
    let legacy_hits_h = Arc::clone(&legacy_hits);
    let empty_smg = models_route(json!({"object": "list", "data": []}))
        .route(
            "/get_server_info",
            get(move || {
                let hits = Arc::clone(&legacy_hits_h);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(json!({"model_path": "m"}))
                }
            }),
        )
        .fallback(move || async move { smg_not_found() });
    let (url, server) = serve_router(empty_smg).await;
    detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("SMG unknown_url 404 must not fall through to legacy SGLang");
    server.abort();
    assert_eq!(legacy_hits.load(Ordering::SeqCst), 0);

    for (label, legacy_status) in [
        ("proxy without SMG header (200)", StatusCode::OK),
        (
            "proxy without SMG header (503)",
            StatusCode::SERVICE_UNAVAILABLE,
        ),
    ] {
        let legacy_hits = Arc::new(AtomicUsize::new(0));
        let legacy_hits_h = Arc::clone(&legacy_hits);
        let router = self_hosted_models().route(
            "/get_server_info",
            get(move || {
                let hits = Arc::clone(&legacy_hits_h);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    (legacy_status, Json(json!({"model_path": "m"})))
                }
            }),
        );
        let (url, server) = serve_router(router).await;

        let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
            .await
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        server.abort();

        assert_eq!(runtime, RuntimeType::Generic, "{label}");
        assert_eq!(legacy_hits.load(Ordering::SeqCst), 0, "{label}");
    }
}

#[tokio::test(start_paused = true)]
async fn http_detection_ignores_legacy_answer_when_slow_models_reports_unrecognized_owner() {
    let models_entered = Arc::new(AtomicBool::new(false));
    let version_consumed = Arc::new(AtomicBool::new(false));
    let legacy_consumed = Arc::new(AtomicBool::new(false));
    let release_models = Arc::new(tokio::sync::Notify::new());
    let step_done = Arc::new(AtomicBool::new(false));

    let models_entered_h = Arc::clone(&models_entered);
    let release_models_h = Arc::clone(&release_models);
    let version_consumed_h = Arc::clone(&version_consumed);
    let legacy_consumed_h = Arc::clone(&legacy_consumed);
    let router =
        Router::new()
            .route(
                "/v1/models",
                get(move || {
                    let entered = Arc::clone(&models_entered_h);
                    let release = Arc::clone(&release_models_h);
                    async move {
                        entered.store(true, Ordering::Release);
                        release.notified().await;
                        Json(json!({
                            "object": "list",
                            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
                        }))
                    }
                }),
            )
            .route(
                "/version",
                get(move || {
                    let consumed = Arc::clone(&version_consumed_h);
                    async move {
                        (
                            StatusCode::NOT_FOUND,
                            body_notifying_on_drop(move || consumed.store(true, Ordering::Release)),
                        )
                    }
                }),
            )
            .route(
                "/get_server_info",
                get(move || {
                    let consumed = Arc::clone(&legacy_consumed_h);
                    async move {
                        body_notifying_on_drop(move || consumed.store(true, Ordering::Release))
                    }
                }),
            );
    let (url, server) = serve_router(router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    let (result, ()) = tokio::join!(
        async {
            let res = tokio::time::timeout(
                Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                DetectRuntimeStep.execute(&mut ctx),
            )
            .await;
            step_done.store(true, Ordering::Release);
            res
        },
        async {
            assert!(
                hold_clock_until(&step_done, || models_entered.load(Ordering::Acquire)).await,
                "/v1/models never reached server"
            );
            tokio::time::sleep(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2)).await;
            assert!(
                hold_clock_until(&step_done, || {
                    version_consumed.load(Ordering::Acquire)
                        && legacy_consumed.load(Ordering::Acquire)
                })
                .await,
                "fallback probes were not consumed by client at halfway mark"
            );
            assert!(
                !step_done.load(Ordering::Acquire),
                "legacy-only answer must wait for pending /v1/models"
            );
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert!(
                !step_done.load(Ordering::Acquire),
                "legacy-only answer must remain pending until /v1/models arrives"
            );
            release_models.notify_one();
            hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await;
        }
    );
    server.abort();

    let result = result
        .expect("detection must finish within step timeout")
        .unwrap();
    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("generic"));

    let legacy_hit = Arc::new(AtomicBool::new(false));
    let step_done = Arc::new(AtomicBool::new(false));
    let legacy_hit_h = Arc::clone(&legacy_hit);
    let stalled_router = Router::new()
        .route(
            "/v1/models",
            get(|| async { std::future::pending::<StatusCode>().await }),
        )
        .route(
            "/get_server_info",
            get(move || {
                let hit = Arc::clone(&legacy_hit_h);
                async move {
                    hit.store(true, Ordering::Release);
                    Json(json!({"model_path": "m"}))
                }
            }),
        );
    let (url, server) = serve_router(stalled_router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());
    let (result, ()) = tokio::join!(
        async {
            let res = tokio::time::timeout(
                Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                DetectRuntimeStep.execute(&mut ctx),
            )
            .await;
            step_done.store(true, Ordering::Release);
            res
        },
        async {
            tokio::time::sleep(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2)).await;
            assert!(
                hold_clock_until(&step_done, || legacy_hit.load(Ordering::Acquire)).await,
                "/get_server_info did not run at halfway mark"
            );
            for _ in 0..4 {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await;
        }
    );
    server.abort();
    assert_eq!(
        result
            .expect("stalled /v1/models with answering /get_server_info must finish before step timeout")
            .unwrap(),
        StepResult::Success
    );
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("sglang"));
}

fn body_notifying_on_drop(on_drop: impl FnOnce() + Send + 'static) -> axum::body::Body {
    struct DropStream {
        on_drop: Option<Box<dyn FnOnce() + Send>>,
        sent_chunk: bool,
    }
    impl Drop for DropStream {
        fn drop(&mut self) {
            if let Some(f) = self.on_drop.take() {
                f();
            }
        }
    }
    impl futures::Stream for DropStream {
        type Item = Result<&'static [u8], std::convert::Infallible>;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            if self.sent_chunk {
                std::task::Poll::Pending
            } else {
                self.sent_chunk = true;
                std::task::Poll::Ready(Some(Ok(b"{")))
            }
        }
    }
    axum::body::Body::from_stream(DropStream {
        on_drop: Some(Box::new(on_drop)),
        sent_chunk: false,
    })
}

#[tokio::test(start_paused = true)]
async fn http_detection_detects_legacy_sglang_when_owned_by_missing() {
    use std::sync::atomic::AtomicUsize;

    use axum::http::{HeaderName, HeaderValue};

    let run_fast = |url: String| async move {
        let done = Arc::new(AtomicBool::new(false));
        let (res, ()) = tokio::join!(
            async {
                let res = detect_http_runtime(&url, 5, &worker_client(), None, None).await;
                done.store(true, Ordering::Release);
                res
            },
            async {
                hold_clock_until(&done, || done.load(Ordering::Acquire)).await;
            }
        );
        res
    };

    for (label, payload) in [
        (
            "missing owned_by",
            json!({"object": "list", "data": [{"id": "served-b"}]}),
        ),
        (
            "empty owned_by",
            json!({"object": "list", "data": [{"id": "served-b", "owned_by": ""}]}),
        ),
    ] {
        let router = models_route(payload).route(
            "/get_server_info",
            get(|| async { Json(json!({"model_path": "m"})) }),
        );
        let (url, server) = serve_router(router).await;
        let runtime = run_fast(url)
            .await
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        server.abort();
        assert_eq!(runtime, RuntimeType::Sglang, "{label}");
    }

    let router = models_route(json!({"object": "list", "data": [{"id": "served-b"}]})).route(
        "/get_server_info",
        get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
    );
    let (url, server) = serve_router(router).await;
    let err = run_fast(url)
        .await
        .expect_err("503 /get_server_info must fail when owned_by is missing");
    server.abort();
    assert!(err.contains("/get_server_info"), "{err}");
    assert!(err.contains("503"), "{err}");

    let legacy_hits = Arc::new(AtomicUsize::new(0));
    let legacy_hits_h = Arc::clone(&legacy_hits);
    let smg_router = models_route(json!({"object": "list", "data": [{"id": "served-b"}]}))
        .route(
            "/get_server_info",
            get(move || {
                let hits = Arc::clone(&legacy_hits_h);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(json!({"model_path": "m"}))
                }
            }),
        )
        .fallback(|| async {
            (
                StatusCode::NOT_FOUND,
                [(
                    HeaderName::from_static("x-smg-error-code"),
                    HeaderValue::from_static("unknown_url"),
                )],
            )
        });
    let (url, server) = serve_router(smg_router).await;
    let runtime = run_fast(url)
        .await
        .expect("SMG unknown_url 404 keeps ownerless gateway Generic");
    server.abort();
    assert_eq!(runtime, RuntimeType::Generic);
    assert_eq!(legacy_hits.load(Ordering::SeqCst), 0);

    let models_entered = Arc::new(AtomicBool::new(false));
    let version_consumed = Arc::new(AtomicBool::new(false));
    let legacy_consumed = Arc::new(AtomicBool::new(false));
    let release_models = Arc::new(tokio::sync::Notify::new());
    let step_done = Arc::new(AtomicBool::new(false));
    let models_entered_h = Arc::clone(&models_entered);
    let release_models_h = Arc::clone(&release_models);
    let version_consumed_h = Arc::clone(&version_consumed);
    let legacy_consumed_h = Arc::clone(&legacy_consumed);
    let slow_router =
        Router::new()
            .route(
                "/v1/models",
                get(move || {
                    let entered = Arc::clone(&models_entered_h);
                    let release = Arc::clone(&release_models_h);
                    async move {
                        entered.store(true, Ordering::Release);
                        release.notified().await;
                        Json(json!({"object": "list", "data": [{"id": "served-b"}]}))
                    }
                }),
            )
            .route(
                "/version",
                get(move || {
                    let consumed = Arc::clone(&version_consumed_h);
                    async move {
                        (
                            StatusCode::NOT_FOUND,
                            body_notifying_on_drop(move || consumed.store(true, Ordering::Release)),
                        )
                    }
                }),
            )
            .route(
                "/get_server_info",
                get(move || {
                    let consumed = Arc::clone(&legacy_consumed_h);
                    async move {
                        body_notifying_on_drop(move || consumed.store(true, Ordering::Release))
                    }
                }),
            );
    let (url, server) = serve_router(slow_router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    let (result, ()) = tokio::join!(
        async {
            let res = tokio::time::timeout(
                Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                DetectRuntimeStep.execute(&mut ctx),
            )
            .await;
            step_done.store(true, Ordering::Release);
            res
        },
        async {
            assert!(
                hold_clock_until(&step_done, || models_entered.load(Ordering::Acquire)).await,
                "/v1/models never reached server"
            );
            tokio::time::sleep(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2)).await;
            assert!(
                hold_clock_until(&step_done, || {
                    version_consumed.load(Ordering::Acquire)
                        && legacy_consumed.load(Ordering::Acquire)
                })
                .await,
                "fallback probes were not consumed by client at halfway mark"
            );
            assert!(
                !step_done.load(Ordering::Acquire),
                "legacy-only answer must wait for pending /v1/models"
            );
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert!(
                !step_done.load(Ordering::Acquire),
                "legacy-only answer must remain pending until /v1/models arrives"
            );
            release_models.notify_one();
            hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await;
        }
    );
    server.abort();

    let result = result
        .expect("slow ownerless /v1/models must finish within step timeout")
        .unwrap();
    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("sglang"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn http_detection_preserves_legacy_endpoint_identity_in_errors_and_logs() {
    let legacy_consumed = Arc::new(tokio::sync::Notify::new());
    let legacy_consumed_v = Arc::clone(&legacy_consumed);
    let legacy_consumed_s = Arc::clone(&legacy_consumed);
    let router = Router::new()
        .route(
            "/version",
            get(move || {
                let consumed = Arc::clone(&legacy_consumed_v);
                async move {
                    consumed.notified().await;
                    StatusCode::SERVICE_UNAVAILABLE
                }
            }),
        )
        .route(
            "/get_server_info",
            get(move || {
                let consumed = Arc::clone(&legacy_consumed_s);
                async move { body_notifying_on_drop(move || consumed.notify_one()) }
            }),
        );
    let (url, server) = serve_router(router).await;
    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("503 /version must fail even when /get_server_info answers");
    server.abort();
    assert!(
        err.contains("/server_info: returned 404 Not Found (/get_server_info: answered)"),
        "{err}"
    );
    assert!(!err.contains("/server_info: answered"), "{err}");

    let legacy_entered = Arc::new(tokio::sync::Notify::new());
    let legacy_entered_v = Arc::clone(&legacy_entered);
    let legacy_entered_s = Arc::clone(&legacy_entered);
    let cancelled_legacy_router =
        models_route(json!({"object": "list", "data": [{"id": "served-b"}]}))
            .route(
                "/version",
                get(move || {
                    let entered = Arc::clone(&legacy_entered_v);
                    async move {
                        entered.notified().await;
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                }),
            )
            .route(
                "/get_server_info",
                get(move || {
                    let entered = Arc::clone(&legacy_entered_s);
                    async move {
                        entered.notify_one();
                        std::future::pending::<StatusCode>().await
                    }
                }),
            );
    let (url, server) = serve_router(cancelled_legacy_router).await;
    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("503 /version must fail while /get_server_info is pending");
    server.abort();
    assert!(
        err.contains("/server_info: returned 404 Not Found (/get_server_info: not completed)"),
        "{err}"
    );
    assert!(!err.contains("/server_info: not completed"), "{err}");

    let (url, server) = serve_router(Router::new().route(
        "/get_server_info",
        get(|| async { Json(json!({"model_path": "m"})) }),
    ))
    .await;
    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect("legacy /get_server_info should detect sglang");
    server.abort();
    assert_eq!(runtime, RuntimeType::Sglang);
    assert!(logs_contain(
        "Detected HTTP backend via /get_server_info (no /version): sglang"
    ));
    assert!(!logs_contain("via /server_info"));
}

#[tokio::test(start_paused = true)]
async fn http_detection_does_not_fall_back_to_generic_on_inconclusive_probe() {
    let models = || {
        models_route(json!({
            "object": "list",
            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
        }))
    };

    let version_consumed = Arc::new(AtomicBool::new(false));
    let version_consumed_h = Arc::clone(&version_consumed);
    let version = get(move || async move {
        let consumed = move || version_consumed_h.store(true, Ordering::Release);
        (StatusCode::NOT_FOUND, body_notifying_on_drop(consumed))
    });
    let (url, server) = serve_router(models().route("/version", version).route(
        "/server_info",
        get(|| async {
            tokio::time::sleep(Duration::from_secs(2)).await;
            Json(json!({}))
        }),
    ))
    .await;
    let started = Instant::now();
    let (result, elapsed) = on_held_clock(
        async {
            let result = detect_http_runtime(&url, 1, &worker_client(), None, None).await;
            (result, started.elapsed())
        },
        || version_consumed.load(Ordering::Acquire),
        Duration::from_secs(1),
    )
    .await;
    let err =
        result.expect_err("timed-out /server_info must retry instead of falling back to Generic");
    server.abort();
    // The other servers answer at once: their detections need no paused clock.
    tokio::time::resume();
    assert!(err.contains("/version: returned 404"), "{err}");
    assert!(err.contains("/server_info: Failed to reach"), "{err}");
    assert_eq!(elapsed, Duration::from_secs(1), "{err}");

    let (url, server) = serve_router(models().route(
        "/server_info",
        get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
    ))
    .await;
    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("503 /server_info must retry instead of falling back to Generic");
    server.abort();
    assert!(err.contains("503"), "{err}");

    let (url, server) = serve_router(
        models()
            .route(
                "/version",
                get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
            )
            .route("/server_info", get(|| async { Json(json!({})) })),
    )
    .await;
    let err = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect_err("inconclusive earlier row must block later row");
    server.abort();
    assert!(err.contains("/version"), "{err}");

    let (url, server) = serve_router(
        models()
            .route(
                "/version",
                get(|| async { Json(json!({"version": "0.9"})) }),
            )
            .route(
                "/server_info",
                get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
            ),
    )
    .await;
    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect("earlier answered row wins over later inconclusive row");
    server.abort();
    assert_eq!(runtime, RuntimeType::Vllm);

    let (url, server) = serve_router(
        models()
            .route("/version", get(|| async { StatusCode::NOT_IMPLEMENTED }))
            .route(
                "/server_info",
                get(|| async { StatusCode::NOT_IMPLEMENTED }),
            ),
    )
    .await;
    let runtime = detect_http_runtime(&url, 5, &worker_client(), None, None)
        .await
        .expect("501 means absent route");
    server.abort();
    assert_eq!(runtime, RuntimeType::Generic);
}

#[tokio::test(start_paused = true)]
async fn http_detection_exits_early_when_slow_models_ignores_pending_legacy_probe() {
    let models_entered = Arc::new(AtomicBool::new(false));
    let version_consumed = Arc::new(AtomicBool::new(false));
    let legacy_entered = Arc::new(AtomicBool::new(false));
    let release_models = Arc::new(tokio::sync::Notify::new());
    let step_done = Arc::new(AtomicBool::new(false));

    let models_entered_h = Arc::clone(&models_entered);
    let release_models_h = Arc::clone(&release_models);
    let version_consumed_h = Arc::clone(&version_consumed);
    let legacy_entered_h = Arc::clone(&legacy_entered);
    let router = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let entered = Arc::clone(&models_entered_h);
                let release = Arc::clone(&release_models_h);
                async move {
                    entered.store(true, Ordering::Release);
                    release.notified().await;
                    Json(json!({
                        "object": "list",
                        "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
                    }))
                }
            }),
        )
        .route(
            "/version",
            get(move || {
                let consumed = Arc::clone(&version_consumed_h);
                async move {
                    (
                        StatusCode::NOT_FOUND,
                        body_notifying_on_drop(move || consumed.store(true, Ordering::Release)),
                    )
                }
            }),
        )
        .route(
            "/get_server_info",
            get(move || {
                let entered = Arc::clone(&legacy_entered_h);
                async move {
                    entered.store(true, Ordering::Release);
                    std::future::pending::<StatusCode>().await
                }
            }),
        );
    let (url, server) = serve_router(router).await;
    let mut ctx = local_context(
        no_engine_host(),
        WorkerSpec::new(url),
        Some(ConnectionMode::Http),
    );
    ctx.data.http_client_handle = Some(worker_client());

    let (result, ()) = tokio::join!(
        async {
            let res = tokio::time::timeout(
                Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS),
                DetectRuntimeStep.execute(&mut ctx),
            )
            .await;
            step_done.store(true, Ordering::Release);
            res
        },
        async {
            assert!(
                hold_clock_until(&step_done, || models_entered.load(Ordering::Acquire)).await,
                "/v1/models never reached server"
            );
            tokio::time::sleep(Duration::from_secs(DETECT_RUNTIME_TIMEOUT_SECS / 2)).await;
            assert!(
                hold_clock_until(&step_done, || {
                    version_consumed.load(Ordering::Acquire)
                        && legacy_entered.load(Ordering::Acquire)
                })
                .await,
                "/get_server_info did not enter while /version completed at halfway mark"
            );
            assert!(!step_done.load(Ordering::Acquire));
            release_models.notify_one();
            assert!(
                hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await,
                "step must exit early without waiting for hanging /get_server_info"
            );
        }
    );
    server.abort();

    let result = result
        .expect("detection must finish without advancing past halfway")
        .unwrap();
    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("generic"));
}

#[tokio::test(start_paused = true)]
async fn http_detection_aborts_when_policy_rotates_before_skipped_legacy_404() {
    use std::{
        collections::{HashMap, HashSet},
        sync::atomic::AtomicUsize,
    };

    use crate::{
        connection::backend_tls::BackendTlsPolicyConfig,
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    let rotated_policy = || {
        Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![b"ca-v1".to_vec()],
            sni_hostname: Some("llama.ml.svc".to_string()),
            ..BackendTlsPolicyConfig::default()
        })
    };

    let run_case = |stall_version: bool| async move {
        let host = no_engine_host();
        let pool_key = InferencePoolKey::new("ml", "llama").unwrap();
        host.pool_backend_tls()
            .replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));
        let guard =
            PoolTlsPolicyGuard::plaintext(Arc::clone(host.pool_backend_tls()), pool_key.clone());

        let server_info_done = Arc::new(tokio::sync::Notify::new());
        let legacy_hits = Arc::new(AtomicUsize::new(0));
        let registry_h = host.pool_backend_tls().clone();
        let key_h = pool_key.clone();
        let server_info_done_s = Arc::clone(&server_info_done);
        let server_info_done_v = Arc::clone(&server_info_done);
        let legacy_hits_h = Arc::clone(&legacy_hits);
        let router = models_route(json!({
            "object": "list",
            "data": [{"id": "m", "object": "model", "owned_by": "self_hosted"}]
        }))
        .route(
            "/server_info",
            get(move || {
                let registry = registry_h.clone();
                let key = key_h.clone();
                let done = Arc::clone(&server_info_done_s);
                async move {
                    registry.replace(HashMap::from([(key, rotated_policy())]));
                    (
                        StatusCode::NOT_FOUND,
                        body_notifying_on_drop(move || done.notify_one()),
                    )
                }
            }),
        )
        .route(
            "/version",
            get(move || {
                let done = Arc::clone(&server_info_done_v);
                async move {
                    if stall_version {
                        std::future::pending::<StatusCode>().await
                    } else {
                        done.notified().await;
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                }
            }),
        )
        .route(
            "/get_server_info",
            get(move || {
                let hits = Arc::clone(&legacy_hits_h);
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    Json(json!({"model_path": "m"}))
                }
            }),
        );
        let (url, server) = serve_router(router).await;

        let mut spec = WorkerSpec::new(url);
        spec.api_key = Some("secret-token".to_string());
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
        let mut ctx = local_context(Arc::clone(&host), spec, Some(ConnectionMode::Http));
        ctx.data.http_client_handle = Some(worker_client());
        ctx.data.pool_tls_policy_guard = Some(guard);

        let step_done = Arc::new(AtomicBool::new(false));
        let (result, ()) = tokio::join!(
            async {
                let res = DetectRuntimeStep.execute(&mut ctx).await;
                step_done.store(true, Ordering::Release);
                res
            },
            async {
                assert!(
                    hold_clock_until(&step_done, || step_done.load(Ordering::Acquire)).await,
                    "stale guard must abort immediately without waiting on /version"
                );
            }
        );
        server.abort();

        let err = result.expect_err("superseded registration must fail");
        assert_eq!(legacy_hits.load(Ordering::SeqCst), 0);
        assert!(
            err.to_string().contains(POOL_TLS_SUPERSEDED),
            "stale error must carry POOL_TLS_SUPERSEDED: {err}"
        );
        assert!(
            !<DetectRuntimeStep as StepExecutor<WorkerRegistrationWorkflowData<ProbingHost>>>::is_retryable(
                &DetectRuntimeStep,
                &err
            ),
            "superseded error must be non-retryable: {err}"
        );
    };

    run_case(false).await;
    run_case(true).await;
}

#[tokio::test]
async fn keyed_grpcs_runtime_detection_honors_connector_tls() {
    use crate::identity::metadata::{KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL, KEYED_GRPC_NEEDS_TLS};

    let runtime = GRPC_DETECTION_ORDER[0];
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let dial = EngineDial::for_key(Some("secret"));

    let tls = ScriptedConnector::default()
        .with_tls()
        .with_engine(runtime, Arc::clone(&engine));
    assert_eq!(
        detect_grpc_runtime_with(&tls, "grpcs://worker-a:9000", 5, &dial).await,
        Ok(runtime)
    );
    assert_eq!(
        tls.dials(),
        [(
            "grpcs://worker-a:9000".to_owned(),
            Some("secret".to_owned())
        )]
    );

    let plain = ScriptedConnector::default().with_engine(runtime, Arc::clone(&engine));
    let plain_err = detect_grpc_runtime_with(&plain, "grpcs://worker-a:9000", 5, &dial)
        .await
        .expect_err("plaintext connector refuses keyed grpcs://");
    assert_eq!(plain_err, KEYED_GRPC_NEEDS_TLS);
    assert_eq!(plain.connects(), 0);

    let tls_upper = ScriptedConnector::default()
        .with_tls()
        .with_engine(runtime, engine);
    let upper_err = detect_grpc_runtime_with(&tls_upper, "GRPCS://worker-a:9000", 5, &dial)
        .await
        .expect_err("uppercase GRPCS:// is refused even with TLS");
    assert_eq!(upper_err, KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL);
    assert_eq!(tls_upper.connects(), 0);
}
