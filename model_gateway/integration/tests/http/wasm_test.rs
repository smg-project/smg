use std::{sync::Arc, time::Duration};

use axum::{
    body::{to_bytes, Body},
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::worker::WorkerErrorResponse;
use smg::{
    app_context::AppContext,
    config::RouterConfig,
    policies::PolicyRegistry,
    routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        RouterFactory,
    },
    server::{build_app, health::ProbeState, AppState},
    wasm::{
        module::{
            MiddlewareAttachPoint, WasmModuleAddRequest, WasmModuleAddResponse,
            WasmModuleAddResult, WasmModuleAttachPoint, WasmModuleDescriptor,
            WasmModuleListResponse, WasmModuleType,
        },
        module_manager::WasmModuleManager,
    },
};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use tempfile::TempDir;
use tokio::fs;
use tower::ServiceExt;
use uuid::Uuid;

#[expect(clippy::expect_used)]
async fn create_test_context_with_wasm() -> Arc<AppContext> {
    let config = RouterConfig::default();

    let wasm_manager = Arc::new(WasmModuleManager::with_default_config());

    let client = smg::server::http_client();

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::for_engine(
        config.policy.clone(),
        config.routing_key_override.clone(),
    ));

    let response_storage = Arc::new(MemoryResponseStorage::new());
    let conversation_storage = Arc::new(MemoryConversationStorage::new());
    let conversation_item_storage = Arc::new(MemoryConversationItemStorage::new());

    let worker_monitor = Some(Arc::new(WorkerMonitor::new(
        worker_registry.clone(),
        policy_registry.clone(),
        config.load_monitor_interval_secs,
        config.engine_metrics,
        config.disable_load_monitoring,
    )));

    use std::sync::OnceLock;
    let worker_job_queue = Arc::new(OnceLock::new());
    let workflow_engines = Arc::default();
    let mcp_orchestrator_lock = Arc::new(OnceLock::new());

    let app_context = Arc::new(
        AppContext::builder()
            .router_config(config.clone())
            .client(client)
            .rate_limiter(None)
            .tokenizer_registry(tokenizer_registry)
            .worker_registry(worker_registry)
            .policy_registry(policy_registry)
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_monitor(worker_monitor)
            .worker_job_queue(worker_job_queue)
            .workflow_engines(workflow_engines)
            .mcp_orchestrator(mcp_orchestrator_lock)
            .wasm_manager(Some(wasm_manager))
            .build()
            .expect("Failed to build AppContext with WASM manager"),
    );

    if let Some(monitor) = &app_context.worker_monitor {
        monitor.start_event_loop();
    }

    let weak_context = Arc::downgrade(&app_context);
    let job_queue =
        smg::workflow::JobQueue::new(smg::workflow::JobQueueConfig::default(), weak_context);
    app_context
        .worker_job_queue
        .set(job_queue)
        .expect("JobQueue should only be initialized once");

    use smg::workflow::WorkflowEngines;
    let engines = WorkflowEngines::new(&config);
    app_context
        .workflow_engines
        .set(engines)
        .expect("WorkflowEngines should only be initialized once");

    use smg_mcp::{McpConfig, McpOrchestrator};
    let empty_config = McpConfig {
        servers: vec![],
        pool: Default::default(),
        proxy: None,
        warmup: vec![],
        inventory: Default::default(),
        policy: Default::default(),
    };
    let mcp_orchestrator = McpOrchestrator::new(empty_config)
        .await
        .expect("Failed to create MCP orchestrator");
    app_context
        .mcp_orchestrator
        .set(Arc::new(mcp_orchestrator))
        .ok()
        .expect("McpOrchestrator should only be initialized once");

    app_context
}

#[expect(clippy::expect_used, clippy::unwrap_used)]
async fn create_test_wasm_component(temp_dir: &TempDir) -> String {
    use wasm_encoder::{Component, Module};

    let mut module = Module::new();

    let type_section = wasm_encoder::TypeSection::new();
    module.section(&type_section);
    let mut component = Component::new();
    component.section(&wasm_encoder::ModuleSection(&module));
    let component_bytes = component.as_slice().to_vec();
    let component_path = temp_dir.path().join("test_module.component.wasm");
    fs::write(&component_path, component_bytes)
        .await
        .expect("Failed to write WASM component file");

    component_path
        .canonicalize()
        .expect("Failed to canonicalize path")
        .to_str()
        .unwrap()
        .to_string()
}

#[expect(clippy::expect_used)]
async fn create_test_app_with_wasm() -> (axum::Router, Arc<AppContext>, TempDir) {
    let temp_dir = TempDir::new().expect("Failed to create temp directory");
    let app_context = create_test_context_with_wasm().await;

    let router = RouterFactory::create_router(&app_context)
        .await
        .expect("Failed to create router");
    let router = Arc::from(router);

    let app_state = Arc::new(AppState {
        router,
        probe_state: ProbeState::new(app_context.inflight_tracker.clone()),
        context: app_context.clone(),
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });

    let request_id_headers = vec!["x-request-id".to_string(), "x-correlation-id".to_string()];

    #[expect(
        clippy::expect_used,
        reason = "test helper assumes router config is already validated"
    )]
    let app = build_app(
        app_state,
        smg::middleware::AuthConfig::new(None),
        smg::middleware::AuthConfig::new(None),
        None, // No control plane auth for tests
        256 * 1024 * 1024,
        request_id_headers,
        vec![], // cors_allowed_origins
    )
    .expect("valid tenant resolution config");

    (app, app_context, temp_dir)
}

#[tokio::test]
async fn test_wasm_api_add_module() {
    let (app, app_context, temp_dir) = create_test_app_with_wasm().await;
    let wasm_file_path = create_test_wasm_component(&temp_dir).await;

    let add_request = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module".to_string(),
            file_path: wasm_file_path.clone(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    let status = response.status();
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();

    assert_eq!(response_json.modules.len(), 1);
    let module_result = &response_json.modules[0].add_result;

    assert!(
        !matches!(module_result, Some(WasmModuleAddResult::Error(_))),
        "Module registration failed: {module_result:?}"
    );

    assert_eq!(
        status,
        StatusCode::OK,
        "Expected OK status but got {status:?}. Error: {module_result:?}. Body: {}",
        String::from_utf8_lossy(&body)
    );

    assert!(module_result.is_some());

    if let Some(wasm_manager) = app_context.wasm_manager.as_ref() {
        let modules = wasm_manager.get_modules().expect("Failed to get modules");
        assert!(!modules.is_empty(), "Module should be registered");

        if let Some(WasmModuleAddResult::Success(uuid)) = module_result {
            let module = wasm_manager
                .get_module(*uuid)
                .expect("Failed to get module");
            assert!(module.is_some(), "Module should exist in manager");
        }
    }
}

#[tokio::test]
async fn test_wasm_api_add_module_invalid_file() {
    let (app, _app_context, _temp_dir) = create_test_app_with_wasm().await;

    let add_request = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module".to_string(),
            file_path: "/nonexistent/path/to/module.component.wasm".to_string(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();

    assert_eq!(response_json.modules.len(), 1);
    let module_result = &response_json.modules[0].add_result;
    assert!(module_result.is_some());

    if let Some(WasmModuleAddResult::Error(_)) = module_result {
    } else {
        panic!("Expected error result for invalid file path");
    }
}

#[tokio::test]
async fn test_wasm_api_add_module_invalid_wasm() {
    let (app, _app_context, temp_dir) = create_test_app_with_wasm().await;

    let invalid_wasm_path = temp_dir.path().join("invalid.component.wasm");
    fs::write(&invalid_wasm_path, b"not a valid wasm file")
        .await
        .expect("Failed to write invalid WASM file");

    let add_request = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "invalid_module".to_string(),
            file_path: invalid_wasm_path.to_str().unwrap().to_string(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();

    assert_eq!(response_json.modules.len(), 1);
    let module_result = &response_json.modules[0].add_result;
    assert!(module_result.is_some());

    if let Some(WasmModuleAddResult::Error(_)) = module_result {
    } else {
        panic!("Expected error result for invalid WASM file");
    }
}

#[tokio::test]
async fn test_wasm_api_list_modules() {
    let (app, _app_context, temp_dir) = create_test_app_with_wasm().await;
    let wasm_file_path = create_test_wasm_component(&temp_dir).await;

    let add_request = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module_list".to_string(),
            file_path: wasm_file_path.clone(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let add_response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    // The add route answers once its job has run: the module is registered.
    assert_eq!(add_response.status(), StatusCode::OK);

    let list_response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/wasm")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(list_response.status(), StatusCode::OK);

    let body = to_bytes(list_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let response_json: WasmModuleListResponse = serde_json::from_slice(&body).unwrap();

    assert!(
        !response_json.modules.is_empty(),
        "Should have at least one module"
    );
    assert!(response_json
        .modules
        .iter()
        .any(|m| m.module_meta.name == "test_module_list"));

    let _ = response_json.metrics.total_executions;
}

#[tokio::test]
async fn test_wasm_api_remove_module() {
    let (app, app_context, temp_dir) = create_test_app_with_wasm().await;
    let wasm_file_path = create_test_wasm_component(&temp_dir).await;

    let add_request = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module_remove".to_string(),
            file_path: wasm_file_path.clone(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let add_response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(add_response.status(), StatusCode::OK);

    let body = to_bytes(add_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();

    let module_uuid =
        if let Some(WasmModuleAddResult::Success(uuid)) = &response_json.modules[0].add_result {
            *uuid
        } else {
            if let Some(wasm_manager) = app_context.wasm_manager.as_ref() {
                let modules = wasm_manager.get_modules().expect("Failed to get modules");
                modules
                    .iter()
                    .find(|m| m.module_meta.name == "test_module_remove")
                    .map(|m| m.module_uuid)
                    .expect("Module should be registered")
            } else {
                panic!("WASM manager not available");
            }
        };

    let remove_response = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/wasm/{module_uuid}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    let remove_status = remove_response.status();
    assert_eq!(
        remove_status,
        StatusCode::OK,
        "Expected OK status for remove but got {remove_status:?}"
    );

    // The remove route answers once its job has run.
    if let Some(wasm_manager) = app_context.wasm_manager.as_ref() {
        let module = wasm_manager
            .get_module(module_uuid)
            .expect("Failed to get module");
        assert!(module.is_none(), "Module should be removed");
    }
}

#[tokio::test]
async fn test_wasm_api_remove_module_not_found() {
    let (app, _app_context, _temp_dir) = create_test_app_with_wasm().await;

    let fake_uuid = Uuid::now_v7();
    let remove_response = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri(format!("/wasm/{fake_uuid}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(remove_response.status(), StatusCode::NOT_FOUND);
    let refusal = envelope(remove_response).await;
    assert_eq!(refusal.code, "WASM_MODULE_NOT_FOUND");
    assert!(
        refusal.error.contains(&fake_uuid.to_string()),
        "{}",
        refusal.error
    );
}

#[expect(clippy::expect_used, clippy::unwrap_used)]
async fn create_second_test_wasm_component(temp_dir: &TempDir) -> String {
    use wasm_encoder::{Component, Module};

    let mut module = Module::new();
    module.section(&wasm_encoder::TypeSection::new());
    let mut component = Component::new();
    component.section(&wasm_encoder::ModuleSection(&module));
    component.section(&wasm_encoder::ModuleSection(&module));
    let component_path = temp_dir.path().join("second_module.component.wasm");
    fs::write(&component_path, component.as_slice())
        .await
        .expect("Failed to write the second WASM component file");
    component_path
        .canonicalize()
        .expect("Failed to canonicalize path")
        .to_str()
        .unwrap()
        .to_string()
}

#[tokio::test]
async fn test_wasm_api_add_two_modules_of_one_name_get_their_own_uuids() {
    let (app, app_context, temp_dir) = create_test_app_with_wasm().await;
    let descriptor = |file_path: String| WasmModuleDescriptor {
        name: "twin".to_string(),
        file_path,
        module_type: WasmModuleType::Middleware,
        attach_points: vec![WasmModuleAttachPoint::Middleware(
            MiddlewareAttachPoint::OnRequest,
        )],
        add_result: None,
    };
    let add_request = WasmModuleAddRequest {
        modules: vec![
            descriptor(create_test_wasm_component(&temp_dir).await),
            descriptor(create_second_test_wasm_component(&temp_dir).await),
        ],
    };

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();
    let uuids: Vec<Uuid> = response_json
        .modules
        .iter()
        .map(|module| match &module.add_result {
            Some(WasmModuleAddResult::Success(uuid)) => *uuid,
            other => panic!("expected a success result, got {other:?}"),
        })
        .collect();
    assert_eq!(uuids.len(), 2);
    assert_ne!(uuids[0], uuids[1], "two modules of one name share a uuid");

    let wasm_manager = app_context.wasm_manager.as_ref().unwrap();
    for uuid in uuids {
        let module = wasm_manager.get_module(uuid).unwrap();
        assert_eq!(
            module.map(|m| m.module_meta.name),
            Some("twin".to_string()),
            "{uuid} is not the registered module"
        );
    }
}

#[expect(clippy::expect_used)]
async fn envelope(response: axum::response::Response) -> WorkerErrorResponse {
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    serde_json::from_slice(&body).expect("the control plane's envelope")
}

#[tokio::test]
async fn test_wasm_api_remove_module_malformed_uuid_is_a_400_in_the_envelope() {
    let (app, _app_context, _temp_dir) = create_test_app_with_wasm().await;

    let response = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/wasm/not-a-uuid")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let refusal = envelope(response).await;
    assert_eq!(refusal.code, "BAD_REQUEST");
    assert!(refusal.error.contains("not-a-uuid"), "{}", refusal.error);
}

#[tokio::test]
async fn test_wasm_api_add_module_body_the_type_does_not_take_is_a_400_in_the_envelope() {
    let (app, _app_context, _temp_dir) = create_test_app_with_wasm().await;

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"modules":[{"name":"m"}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let refusal = envelope(response).await;
    assert_eq!(refusal.code, "BAD_REQUEST");
    assert!(refusal.error.contains("file_path"), "{}", refusal.error);
}

#[tokio::test]
async fn test_wasm_module_duplicate_sha256() {
    let (app, _app_context, temp_dir) = create_test_app_with_wasm().await;
    let wasm_file_path = create_test_wasm_component(&temp_dir).await;

    let add_request1 = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module_dup1".to_string(),
            file_path: wasm_file_path.clone(),
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let response1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request1).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response1.status(), StatusCode::OK);

    let add_request2 = WasmModuleAddRequest {
        modules: vec![WasmModuleDescriptor {
            name: "test_module_dup2".to_string(),
            file_path: wasm_file_path.clone(), // Same file
            module_type: WasmModuleType::Middleware,
            attach_points: vec![WasmModuleAttachPoint::Middleware(
                MiddlewareAttachPoint::OnRequest,
            )],
            add_result: None,
        }],
    };

    let response2 = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/wasm")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&add_request2).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response2.status(), StatusCode::BAD_REQUEST);

    let body = to_bytes(response2.into_body(), usize::MAX).await.unwrap();
    let response_json: WasmModuleAddResponse = serde_json::from_slice(&body).unwrap();

    assert_eq!(response_json.modules.len(), 1);
    let module_result = &response_json.modules[0].add_result;
    assert!(module_result.is_some());

    if let Some(WasmModuleAddResult::Error(err_msg)) = module_result {
        assert!(
            err_msg.contains("duplicate")
                || err_msg.contains("Duplicate")
                || err_msg.contains("SHA256")
        );
    } else {
        panic!("Expected error result for duplicate SHA256");
    }
}

#[tokio::test]
async fn test_wasm_module_execution() {
    let (_app, app_context, temp_dir) = create_test_app_with_wasm().await;
    let wasm_file_path = create_test_wasm_component(&temp_dir).await;

    let wasm_manager = app_context
        .wasm_manager
        .as_ref()
        .expect("WASM manager should be initialized");

    let engines = app_context
        .workflow_engines
        .get()
        .expect("Workflow engines should be initialized");

    use smg::workflow::{WasmModuleConfigRequest, WasmRegistrationWorkflowData};
    use wfaas::WorkflowId;

    let descriptor = WasmModuleDescriptor {
        name: "test_execution_module".to_string(),
        file_path: wasm_file_path.clone(),
        module_type: WasmModuleType::Middleware,
        attach_points: vec![WasmModuleAttachPoint::Middleware(
            MiddlewareAttachPoint::OnRequest,
        )],
        add_result: None,
    };

    let config_request = WasmModuleConfigRequest::new(descriptor, Uuid::now_v7());
    let workflow_data = WasmRegistrationWorkflowData {
        config: config_request,
        wasm_bytes: None,
        sha256_hash: None,
        file_size_bytes: None,
        module_uuid: None,
        app_context: Some(app_context.clone()),
    };

    let instance_id = engines
        .wasm_registration
        .start_workflow(WorkflowId::new("wasm_module_registration"), workflow_data)
        .await
        .expect("Failed to start workflow");

    let timeout = Duration::from_secs(30);
    let start = std::time::Instant::now();

    let module_uuid = loop {
        assert!(start.elapsed() <= timeout, "Workflow timeout");

        let state = engines
            .wasm_registration
            .get_status(instance_id)
            .await
            .expect("Failed to get workflow status");

        match state.status {
            wfaas::WorkflowStatus::Completed => {
                break state
                    .context
                    .data
                    .module_uuid
                    .expect("Module UUID should be in context");
            }
            wfaas::WorkflowStatus::Failed => {
                panic!("Workflow failed: {state:?}");
            }
            _ => {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    };

    let module = wasm_manager
        .get_module(module_uuid)
        .expect("Failed to get module");
    assert!(module.is_some(), "Module should be registered");

    let (initial_total, initial_success, initial_failed, _, _) = wasm_manager.get_metrics();

    use smg::wasm::{
        spec::smg::gateway::middleware_types,
        types::{WasmComponentInput, WasmComponentOutput},
    };

    let request = middleware_types::Request {
        method: "GET".to_string(),
        path: "/test".to_string(),
        query: String::new(),
        headers: vec![],
        body: vec![],
        request_id: "test-request-id".to_string(),
        now_epoch_ms: 1000,
    };

    let input = WasmComponentInput::MiddlewareRequest(request);
    let attach_point = WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest);

    let result = wasm_manager
        .execute_module_interface(module_uuid, attach_point, input)
        .await;

    match result {
        Ok(WasmComponentOutput::MiddlewareAction(action)) => {
            match action {
                middleware_types::Action::Continue => {
                    // Expected for a simple middleware
                }
                middleware_types::Action::Reject(_) => {
                    // Also valid
                }
                middleware_types::Action::Modify(_) => {
                    // Also valid
                }
            }
        }
        Err(_e) => {
            // Execution might fail if the WASM component is not properly built
            // This is acceptable for testing - we're testing the execution path, not the component itself
        }
    }

    let (final_total, final_success, final_failed, _, _) = wasm_manager.get_metrics();

    assert!(
        final_total > initial_total
            || final_failed > initial_failed
            || final_success > initial_success,
        "Metrics should be updated after execution"
    );
}
