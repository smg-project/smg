//! The experimental transport must reuse production Responses routing.
use std::{net::SocketAddr, sync::Arc, time::Duration};

use axum::{body::Body, http::Request};
use futures::{SinkExt, StreamExt};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::{json, Value};
use smg::{
    config::{RouterConfig, RoutingMode},
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
};
use smg_test_harness::{
    grpc_harness::grpc_test_context_with_tokenizer, scripted_tokenizer::ScriptedTokenizer,
    scripted_worker::ScriptedWorker, test_app::create_test_app_with_context,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, task::AbortHandle, time::timeout};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Error as WsError, Message},
};
use tower::ServiceExt;

struct Servers(Vec<AbortHandle>);
impl Drop for Servers {
    fn drop(&mut self) {
        for server in &self.0 {
            server.abort();
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "synthetic CPU fixture: failed startup or protocol assertions must fail the test"
)]
#[tokio::test]
async fn native_responses_websocket_uses_auth_validation_and_grpc_tool_pipeline() {
    const MODEL: &str = "responses-websocket-fixture";
    let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_address = worker_listener.local_addr().unwrap();
    let worker = ScriptedWorker {
        output_tokens: 2,
        finish_reasons: vec!["tool_calls"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let requests = worker.requests.clone();
    let worker_server = tokio::spawn(worker.serve(worker_listener));
    let mut servers = Servers(vec![worker_server.abort_handle()]);
    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config.tool_call_parser = Some("qwen3".into());
    config.api_key = Some("fixture-key".into());
    config.enable_responses_websocket = true;
    config.max_concurrent_requests = 1;
    config.cors_allowed_origins = vec!["https://allowed.example".into()];
    let tokenizer = Arc::new(ScriptedTokenizer::new(
        r#"<tool_call>{"name":"echo","arguments":{"message":"fixture"}}</tool_call>"#,
    ));
    let context = grpc_test_context_with_tokenizer(config, MODEL, tokenizer).await;
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{worker_address}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    let router = RouterFactory::create_router(&context).await.unwrap();
    let tracker = context.inflight_tracker.clone();
    let app = create_test_app_with_context(router.into(), context);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });
    servers.0.push(server.abort_handle());
    let url = format!("ws://{address}/v1/responses");
    let denied = connect_async(&url).await.unwrap_err();
    assert!(matches!(denied, WsError::Http(response) if response.status() == 401));
    let mut denied_origin = url.as_str().into_client_request().unwrap();
    denied_origin
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    denied_origin
        .headers_mut()
        .insert("origin", "https://unlisted.example".parse().unwrap());
    let denied_origin = connect_async(denied_origin).await.unwrap_err();
    assert!(matches!(denied_origin, WsError::Http(response) if response.status() == 403));
    let mut upgrade = url.as_str().into_client_request().unwrap();
    upgrade
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    upgrade
        .headers_mut()
        .insert("origin", "https://allowed.example".parse().unwrap());
    let (mut socket, _) = connect_async(upgrade).await.unwrap();
    socket
        .send(Message::Text(
            json!({
                "type": "response.create", "model": "missing", "generate": false, "input": "fixture",
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let refusal = timeout(Duration::from_secs(3), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_text()
        .unwrap();
    let refusal: Value = serde_json::from_str(&refusal).unwrap();
    assert_eq!(refusal["status"], 404);
    assert_eq!(refusal["error"]["code"], "model_not_found");
    assert!(requests.lock().unwrap().is_empty());
    socket
        .send(Message::Text(
            json!({"type":"response.create","model":MODEL,"store":null,"input":"fixture input"})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
    let rejected = timeout(Duration::from_secs(3), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_text()
        .unwrap();
    let rejected: Value = serde_json::from_str(&rejected).unwrap();
    assert_eq!(rejected["error"]["code"], "invalid_type");
    assert_eq!(rejected["error"]["param"], "store");
    assert!(requests.lock().unwrap().is_empty());
    let tools = json!([{"type":"function","name":"echo","parameters":{"type":"object","properties":{"message":{"type":"string"}}}}]);
    let mut parent = Value::Null;
    let mut call_id = Value::Null;
    for turn in 0..3 {
        let input = if turn == 2 {
            json!([{"type":"function_call_output","call_id":call_id,"output":"fixture result"}])
        } else {
            json!("fixture input")
        };
        let mut request = json!({"type":"response.create","model":MODEL,"store":false,"generate":turn != 0,"input":input,"tools":tools,"max_output_tokens":16});
        if !parent.is_null() {
            request["previous_response_id"] = parent.clone();
        }
        socket
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
        let terminal = timeout(Duration::from_secs(20), async {
            loop {
                let event = socket.next().await.unwrap().unwrap().into_text().unwrap();
                let event: Value = serde_json::from_str(&event).unwrap();
                assert_ne!(event["type"], "error", "{event}");
                if matches!(
                    event["type"].as_str(),
                    Some("response.completed" | "response.incomplete" | "response.failed")
                ) {
                    break event;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(terminal["type"], "response.completed", "{terminal}");
        parent = terminal["response"]["id"].clone();
        if turn == 0 {
            assert_eq!(terminal["response"]["store"], false);
            assert_eq!(terminal["response"]["usage"]["total_tokens"], 0);
            assert_eq!(
                terminal["response"]["usage"]["input_tokens_details"]["cached_tokens"],
                0
            );
            let tool = &terminal["response"]["tools"][0];
            assert_eq!(tool["type"], "function");
            assert_eq!(tool["name"], "echo");
            assert_eq!(tool["parameters"], tools[0]["parameters"]);
            assert!(terminal["response"]["output"]
                .as_array()
                .unwrap()
                .is_empty());
            assert!(
                requests.lock().unwrap().is_empty(),
                "prewarming must not dispatch inference"
            );
        } else {
            let output = &terminal["response"]["output"][0];
            assert_eq!(output["type"], "function_call");
            assert_eq!(output["name"], "echo");
            assert_eq!(
                serde_json::from_str::<Value>(output["arguments"].as_str().unwrap()).unwrap(),
                json!({"message":"fixture"})
            );
            assert_ne!(output["call_id"], call_id);
            call_id = output["call_id"].clone();
        }
    }
    assert_eq!(requests.lock().unwrap().len(), 2);
    assert!(tracker.wait_for_drain(Duration::from_secs(3)).await);
    tracker.begin_drain();
    let close = timeout(Duration::from_secs(3), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(close, Message::Close(Some(frame)) if u16::from(frame.code) == 1012));
}

#[tokio::test]
async fn responses_get_is_disabled_by_default() {
    let config = RouterConfig::default();
    let context = smg_test_harness::test_app::create_test_app_context_with_config(&config).await;
    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);
    let response = app
        .oneshot(
            Request::builder()
                .uri("/v1/responses")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), 405);
}

#[cfg(feature = "provider-openai")]
#[expect(
    clippy::disallowed_methods,
    reason = "synthetic loopback servers are owned by the fixture"
)]
#[tokio::test]
async fn prewarm_discovers_openai_models_before_the_first_generation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{http::HeaderMap, routing::get, Json, Router};
    use smg_test_harness::test_app::create_test_app_context_with_config;

    const MODEL: &str = "cold-openai-fixture";
    let discovery_calls = Arc::new(AtomicUsize::new(0));
    let observed = discovery_calls.clone();
    // The fixture publishes model inventory but has no generation endpoint.
    let worker = Router::new().route(
        "/v1/models",
        get(move |headers: HeaderMap| async move {
            assert!(!headers.contains_key("authorization"));
            observed.fetch_add(1, Ordering::SeqCst);
            Json(json!({"object": "list", "data": [{"id": MODEL, "object": "model"}]}))
        }),
    );
    let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_url = format!("http://{}", worker_listener.local_addr().unwrap());
    let worker_server =
        tokio::spawn(async move { axum::serve(worker_listener, worker).await.unwrap() });
    let mut servers = Servers(vec![worker_server.abort_handle()]);
    let mut config = RouterConfig::builder()
        .openai_mode(vec![])
        .build_unchecked();
    config.api_key = Some("fixture-key".into());
    config.enable_responses_websocket = true;
    config.health_check.disable_health_check = true;
    let context = create_test_app_context_with_config(&config).await;
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(worker_url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    let registry = context.worker_registry.clone();
    assert!(!registry.contains_model(MODEL));
    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}/v1/responses", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    servers.0.push(server.abort_handle());

    let mut request = url.into_client_request().unwrap();
    request
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();
    for expected_model in [MODEL, MODEL, "unknown-fixture"] {
        socket.send(Message::Text(json!({
            "type": "response.create", "generate": false, "model": expected_model, "input": "fixture"
        }).to_string().into())).await.unwrap();
        let result = timeout(Duration::from_secs(6), async {
            loop {
                let event = socket.next().await.unwrap().unwrap().into_text().unwrap();
                let value: Value = serde_json::from_str(&event).unwrap();
                if value["type"] != "response.created" {
                    break value;
                }
            }
        })
        .await
        .unwrap();
        if expected_model == MODEL {
            assert_eq!(result["type"], "response.completed", "{result}");
            assert_eq!(result["response"]["usage"]["total_tokens"], 0);
            assert_eq!(discovery_calls.load(Ordering::SeqCst), 1);
        } else {
            assert_eq!(result["status"], 404, "{result}");
            assert_eq!(result["error"]["code"], "model_not_found");
        }
    }
}

#[cfg(feature = "provider-openai")]
#[expect(
    clippy::disallowed_methods,
    reason = "synthetic CPU fixture: failed startup or protocol assertions must fail the test"
)]
#[tokio::test]
async fn responses_websocket_prewarm_rejects_ultra_for_preserved_zai_slot() {
    use openai_protocol::{profile::ProviderProfile, worker::WorkerStatus};
    use smg_test_harness::test_app::create_test_app_context_with_config;
    use smg_worker::identity::basic::Worker;

    let slot = "ws-prewarm-ultra-test/slot";
    let ds = "ws-prewarm-ultra-test/deepseek-v4-pro";
    let shared_fast = "ws-prewarm-ultra-test/shared-fast";
    let shared_glm = "ws-prewarm-ultra-test/shared/glm-5.3";
    let shared_ds = "ws-prewarm-ultra-test/shared/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([("ws-prewarm-ultra-test/glm-5.3", slot), (slot, ds)]);

    let mut config = RouterConfig::builder()
        .openai_mode(vec![])
        .build_unchecked();
    config.api_key = Some("fixture-key".into());
    config.enable_responses_websocket = true;
    config.health_check.disable_health_check = true;
    let context = create_test_app_context_with_config(&config).await;
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("https://external-prewarm-zai.example")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new(slot))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    // Register an unavailable GLM worker claiming `shared_fast` FIRST, then an
    // available DeepSeek worker claiming the same alias. Prewarm must inspect
    // available candidates rather than the first-claimant registry alias.
    let unavailable_glm: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://external-prewarm-glm-down.example")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(shared_glm).with_alias(shared_fast))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    unavailable_glm.set_status(WorkerStatus::NotReady);
    context.worker_registry.register(unavailable_glm).unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("https://external-prewarm-ds-up.example")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new(shared_ds).with_alias(shared_fast))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}/v1/responses", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let _servers = Servers(vec![server.abort_handle()]);

    let mut request = url.into_client_request().unwrap();
    request
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();

    // Deferred body validation lets `slot` + `ultra` past ValidatedJson; the
    // WebSocket prewarm path must reject it using the preserved Z.ai contract.
    socket
        .send(Message::Text(
            json!({
                "type": "response.create",
                "generate": false,
                "model": slot,
                "input": "fixture",
                "reasoning": { "effort": "ultra" }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let refusal = timeout(Duration::from_secs(3), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_text()
        .unwrap();
    let refusal: Value = serde_json::from_str(&refusal).unwrap();
    assert_eq!(refusal["status"], 400, "{refusal}");
    assert_eq!(refusal["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(refusal["error"]["param"], "reasoning.effort");

    // Allowed effort on `slot` and `ultra` on `shared_fast` (where the only
    // available candidate is DeepSeek) both complete prewarm cleanly.
    for (req_model, effort) in [(slot, "high"), (shared_fast, "ultra")] {
        socket
            .send(Message::Text(
                json!({
                    "type": "response.create",
                    "generate": false,
                    "model": req_model,
                    "input": "fixture",
                    "reasoning": { "effort": effort }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        let completed = timeout(Duration::from_secs(3), async {
            loop {
                let event = socket.next().await.unwrap().unwrap().into_text().unwrap();
                let value: Value = serde_json::from_str(&event).unwrap();
                if value["type"] != "response.created" {
                    break value;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(
            completed["type"], "response.completed",
            "{req_model}/{effort}: {completed}"
        );
        assert_eq!(completed["response"]["usage"]["total_tokens"], 0);
    }
}

#[cfg(feature = "provider-openai")]
#[expect(
    clippy::disallowed_methods,
    reason = "synthetic loopback servers are owned by the fixture"
)]
#[tokio::test]
async fn external_openai_responses_validates_effort_against_selected_worker_card() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };

    use axum::{
        body::to_bytes,
        http::StatusCode,
        routing::{get, post},
        Json, Router,
    };
    use openai_protocol::{profile::ProviderProfile, worker::WorkerStatus};
    use smg::workflow::steps::{external::ModelInfo, group_models_into_cards};
    use smg_test_harness::test_app::create_test_app_context_with_config;
    use smg_worker::identity::basic::Worker;

    let slot = "ext-openai-ultra-test/slot";
    let dated_slot = "ext-openai-ultra-test/slot-2025-01-01";
    let ds = "ext-openai-ultra-test/deepseek-v4-pro";
    let shared_fast = "ext-openai-ultra-test/shared-fast";
    let shared_glm = "ext-openai-ultra-test/shared/glm-5.3";
    let shared_ds = "ext-openai-ultra-test/shared/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([("ext-openai-ultra-test/glm-5.3", slot), (slot, ds)]);

    let spawn_stub = |recorded: Arc<Mutex<Vec<Value>>>,
                      models_served: Vec<String>,
                      models_calls: Arc<AtomicUsize>| async move {
        let app = Router::new()
            .route(
                "/v1/models",
                get(move || {
                    let models_served = models_served.clone();
                    let models_calls = Arc::clone(&models_calls);
                    async move {
                        models_calls.fetch_add(1, Ordering::SeqCst);
                        let data: Vec<Value> = models_served
                            .iter()
                            .map(|id| json!({ "id": id, "object": "model" }))
                            .collect();
                        Json(json!({ "object": "list", "data": data }))
                    }
                }),
            )
            .route(
                "/v1/responses",
                post(move |Json(payload): Json<Value>| {
                    let recorded = Arc::clone(&recorded);
                    async move {
                        let model = payload["model"].as_str().unwrap_or("m").to_owned();
                        recorded.lock().unwrap().push(payload);
                        Json(json!({
                            "id": "resp_stub",
                            "object": "response",
                            "created_at": 1,
                            "status": "completed",
                            "model": model,
                            "output": [],
                        }))
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, handle.abort_handle())
    };

    let slot_recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let glm_recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let ds_recorded = Arc::new(Mutex::new(Vec::<Value>::new()));
    let slot_models_calls = Arc::new(AtomicUsize::new(0));
    let (slot_url, slot_abort) = spawn_stub(
        Arc::clone(&slot_recorded),
        vec![slot.to_owned(), dated_slot.to_owned()],
        Arc::clone(&slot_models_calls),
    )
    .await;
    let (glm_url, glm_abort) = spawn_stub(
        Arc::clone(&glm_recorded),
        vec![shared_glm.to_owned()],
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    let (ds_url, ds_abort) = spawn_stub(
        Arc::clone(&ds_recorded),
        vec![shared_ds.to_owned()],
        Arc::new(AtomicUsize::new(0)),
    )
    .await;
    let _servers = Servers(vec![slot_abort, glm_abort, ds_abort]);

    let mut config = RouterConfig::builder()
        .openai_mode(vec![])
        .build_unchecked();
    config.health_check.disable_health_check = true;
    let context = create_test_app_context_with_config(&config).await;

    // Seed `slot_worker` with the grouped discovery cards (`slot` + dated alias
    // `slot-2025-01-01`), matching `DiscoverModelsStep`.
    let slot_cards = group_models_into_cards(vec![
        ModelInfo {
            id: slot.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        },
        ModelInfo {
            id: dated_slot.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        },
    ]);
    let slot_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(slot_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .models(slot_cards)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context.worker_registry.register(slot_worker).unwrap();

    // Register the GLM worker claiming `shared_fast` FIRST (so it owns the
    // registry's first-claimant alias entry) and mark it unavailable, then
    // register an available DeepSeek worker advertising the same `shared_fast`
    // alias.
    let glm_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(glm_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(shared_glm).with_alias(shared_fast))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    glm_worker.set_status(WorkerStatus::NotReady);
    context
        .worker_registry
        .register(Arc::clone(&glm_worker))
        .unwrap();

    let ds_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ds_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(shared_ds).with_alias(shared_fast))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context
        .worker_registry
        .register(Arc::clone(&ds_worker))
        .unwrap();
    assert_eq!(
        context
            .worker_registry
            .resolve_model_alias(shared_fast)
            .as_deref(),
        Some(shared_glm),
        "first-claimant registry alias must point to the unavailable GLM card"
    );

    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);

    let post_responses = |payload: Value| {
        let app = app.clone();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            (status, body)
        }
    };

    // 1. Preserved Z.ai `slot` and its dated alias `slot-2025-01-01` reject
    //    `ultra` with 400 and never hit upstream.
    for target_model in [slot, dated_slot] {
        let (status, err) = post_responses(json!({
            "model": target_model,
            "input": "hello",
            "reasoning": { "effort": "ultra" }
        }))
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{target_model}: {err}");
        assert_eq!(err["error"]["code"], "reasoning_effort_not_allowed");
        assert_eq!(err["error"]["param"], "reasoning.effort");
    }
    assert!(slot_recorded.lock().unwrap().is_empty());

    // 2. Allowed effort on `slot` reaches upstream with `model` unchanged.
    let (status, ok) = post_responses(json!({
        "model": slot,
        "input": "hello",
        "reasoning": { "effort": "high" }
    }))
    .await;
    assert_eq!(status, StatusCode::OK, "{ok}");
    {
        let calls = slot_recorded.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["model"], slot);
    }

    // 3. `shared_fast` + `ultra` selects the available DeepSeek worker, passes
    //    validation against its card (not the unavailable GLM claimant),
    //    normalizes `ultra` -> `max` for DeepSeek upstream, and forwards
    //    `model == shared_fast` verbatim.
    let (status, ok) = post_responses(json!({
        "model": shared_fast,
        "input": "hello",
        "reasoning": { "effort": "ultra" }
    }))
    .await;
    assert_eq!(status, StatusCode::OK, "{ok}");
    {
        let calls = ds_recorded.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["model"], shared_fast);
        assert_eq!(calls[0]["reasoning"]["effort"], "max");
    }
    assert!(glm_recorded.lock().unwrap().is_empty());

    // 4. Flip availability: GLM is now the only available worker for
    //    `shared_fast`, so `ultra` is rejected with 400 and GLM is never hit.
    ds_worker.set_status(WorkerStatus::NotReady);
    glm_worker.set_status(WorkerStatus::Ready);
    let (status, err) = post_responses(json!({
        "model": shared_fast,
        "input": "hello",
        "reasoning": { "effort": "ultra" }
    }))
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
    assert_eq!(err["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(err["error"]["param"], "reasoning.effort");
    assert!(glm_recorded.lock().unwrap().is_empty());

    // 5. An unrelated selection miss triggers `refresh_worker_models` against
    //    `/v1/models` returning `[slot, slot-2025-01-01]`. Date-suffix grouping
    //    must survive refresh so `slot-2025-01-01` + `ultra` is STILL rejected.
    let (miss_status, _) = post_responses(json!({
        "model": "ext-openai-ultra-test/nonexistent-model",
        "input": "hello"
    }))
    .await;
    assert_eq!(miss_status, StatusCode::NOT_FOUND);
    assert!(
        slot_models_calls.load(Ordering::SeqCst) >= 1,
        "selection miss must have refreshed slot worker's /v1/models"
    );
    let (status_after, err_after) = post_responses(json!({
        "model": dated_slot,
        "input": "hello",
        "reasoning": { "effort": "ultra" }
    }))
    .await;
    assert_eq!(
        status_after,
        StatusCode::BAD_REQUEST,
        "dated alias must remain grouped under Z.ai slot after /v1/models refresh: {err_after}"
    );
    assert_eq!(err_after["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(err_after["error"]["param"], "reasoning.effort");
    assert_eq!(
        slot_recorded.lock().unwrap().len(),
        1,
        "rejected dated-alias ultra request after refresh must not hit upstream"
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "synthetic CPU fixture: failed startup or protocol assertions must fail the test"
)]
#[tokio::test]
async fn native_responses_websocket_prewarm_uses_registry_alias_resolution() {
    use smg_test_harness::test_app::create_test_app_context_with_config;

    let shared_fast = "native-ws-prewarm-test/shared-fast";
    let native_glm = "native-ws-prewarm-test/glm-5.3";
    let native_ds = "native-ws-prewarm-test/deepseek-v4-pro";

    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .build_unchecked();
    config.api_key = Some("fixture-key".into());
    config.enable_responses_websocket = true;
    config.health_check.disable_health_check = true;
    let context = create_test_app_context_with_config(&config).await;

    // Register two ready native workers advertising `shared_fast`: GLM first,
    // DeepSeek second. Native generation resolves `shared_fast` -> GLM via the
    // registry and rejects `ultra` with 400, so prewarm must reject it too.
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://native-glm-first:50051")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(native_glm).with_alias(shared_fast))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://native-ds-second:50052")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(native_ds).with_alias(shared_fast))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}/v1/responses", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let _servers = Servers(vec![server.abort_handle()]);

    let mut request = url.into_client_request().unwrap();
    request
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();

    socket
        .send(Message::Text(
            json!({
                "type": "response.create",
                "generate": false,
                "model": shared_fast,
                "input": "fixture",
                "reasoning": { "effort": "ultra" }
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
    let refusal = timeout(Duration::from_secs(3), socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_text()
        .unwrap();
    let refusal: Value = serde_json::from_str(&refusal).unwrap();
    assert_eq!(refusal["status"], 400, "{refusal}");
    assert_eq!(refusal["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(refusal["error"]["param"], "reasoning.effort");
}

#[expect(
    clippy::disallowed_methods,
    reason = "synthetic CPU fixture: failed startup or protocol assertions must fail the test"
)]
#[tokio::test]
async fn igw_responses_websocket_prewarm_follows_resolved_model_snapshot() {
    use openai_protocol::profile::ProviderProfile;
    use smg_test_harness::test_app::create_test_app_context_with_config;
    use smg_worker::identity::basic::Worker;

    let native_fast = "igw-ws-prewarm-test/native-fast";
    let ext_fast = "igw-ws-prewarm-test/ext-fast";
    let ext_shared = "igw-ws-prewarm-test/ext-shared";
    let lazy_slot = "igw-ws-prewarm-test/lazy-slot";
    let lazy_dated = "igw-ws-prewarm-test/lazy-slot-2025-01-01";
    let default_slot = "igw-ws-prewarm-test/default-slot";
    let default_dated = "igw-ws-prewarm-test/default-slot-2025-01-01";
    let mixed_fast = "igw-ws-prewarm-test/mixed-fast";
    let native_ds = "igw-ws-prewarm-test/deepseek-v4-pro";
    let ext_glm = "igw-ws-prewarm-test/glm-5.3";
    ProviderProfile::register_model_aliases([
        ("igw-ws-prewarm-test/glm-5.3-lazy", lazy_slot),
        ("igw-ws-prewarm-test/glm-5.3-default", default_dated),
        (default_dated, "igw-ws-prewarm-test/deepseek-v4-default"),
    ]);

    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .build_unchecked();
    config.enable_igw = true;
    config.api_key = Some("fixture-key".into());
    config.enable_responses_websocket = true;
    config.health_check.disable_health_check = true;
    let context = create_test_app_context_with_config(&config).await;

    // 1. Native DeepSeek owns `native_fast` (registered first), while an
    //    external GLM worker also advertises `native_fast`. IGW generation
    //    resolves `native_fast` to the native DeepSeek snapshot and accepts
    //    `ultra`, so WebSocket prewarm must accept it too.
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://igw-native-ds:50051")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(native_ds).with_alias(native_fast))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://igw-ext-glm-shadow:8080")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new(ext_glm).with_alias(native_fast))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    // 2. External GLM owns `ext_fast` and `ext_shared` (registered first),
    //    while a native DeepSeek worker also advertises `ext_fast` and a
    //    second external DeepSeek worker also advertises `ext_shared`.
    //    - `ext_fast` has only GLM in the external pool -> rejects `ultra`.
    //    - `ext_shared` has both GLM (first claimant in registry) and external
    //      DeepSeek -> external candidate check accepts `ultra` (unlike the
    //      registry-only path, which would refuse via GLM).
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://igw-ext-glm-owner:8081")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(
                    ModelCard::new("igw-ws-prewarm-test/glm-5.3-owner")
                        .with_alias(ext_fast)
                        .with_alias(ext_shared),
                )
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://igw-ext-ds-peer:8082")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::External)
                .model(
                    ModelCard::new("igw-ws-prewarm-test/ext/deepseek-v4-pro")
                        .with_alias(ext_shared),
                )
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://igw-native-ds-shadow:50052")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(
                    ModelCard::new("igw-ws-prewarm-test/deepseek-v4-pro-shadow")
                        .with_alias(ext_fast),
                )
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    // 3. External worker registered with `lazy_slot` only, then refreshed to
    //    return `[lazy_slot, lazy_slot-2025-01-01]` (grouped card). Refresh
    //    leaves `model_alias_index` empty for `lazy_dated`, so the routing
    //    snapshot is empty; IGW prewarm must still validate the discovered
    //    external Z.ai card and reject `ultra` with 400.
    let lazy_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://igw-ext-lazy-zai:8083")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(lazy_slot))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context
        .worker_registry
        .register(Arc::clone(&lazy_worker))
        .unwrap();
    assert!(context.worker_registry.refresh_models(
        &lazy_worker,
        vec![ModelCard::new(lazy_slot).with_alias(lazy_dated)]
    ));
    assert!(
        context
            .worker_registry
            .resolve_model_alias(lazy_dated)
            .is_none(),
        "lazy refresh must leave model_alias_index untouched for the dated alias"
    );

    // 4. External worker registered with Generic `default_slot` only, then
    //    refreshed to return `[default_slot, default_slot-2025-01-01]`, while
    //    `default_dated` is aliased to both Z.ai (preserved contract) and a
    //    Generic target. Because the routing snapshot for `default_dated` is
    //    empty, IGW generation falls back to the default HTTP router, which
    //    rejects `ultra` under `default_dated`'s preserved Z.ai contract — so
    //    prewarm must reject it too.
    let default_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://igw-ext-default-generic:8084")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(default_slot))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    context
        .worker_registry
        .register(Arc::clone(&default_worker))
        .unwrap();
    assert!(context.worker_registry.refresh_models(
        &default_worker,
        vec![ModelCard::new(default_slot).with_alias(default_dated)],
    ));

    // 5. Mixed fleet for `mixed_fast`: external GLM worker owns `mixed_fast`
    //    (registered first, with higher load) while a less-loaded native HTTP
    //    DeepSeek worker also advertises `mixed_fast`. Both IGW generation and
    //    prewarm share the `RuntimeType::External` filter so neither leaks to
    //    the native DeepSeek worker and both reject `ultra`.
    let mixed_ext_glm: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://igw-mixed-ext-glm:8085")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("igw-ws-prewarm-test/glm-5.3-mixed").with_alias(mixed_fast))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    mixed_ext_glm.increment_load();
    mixed_ext_glm.increment_load();
    context.worker_registry.register(mixed_ext_glm).unwrap();
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://igw-mixed-native-ds:8086")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Sglang)
                .model(
                    ModelCard::new("igw-ws-prewarm-test/deepseek-v4-pro-mixed")
                        .with_alias(mixed_fast),
                )
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    let router = RouterFactory::create_router(&context).await.unwrap();
    let app = create_test_app_with_context(router.into(), context);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("ws://{addr}/v1/responses");
    let http_url = format!("http://{addr}/v1/responses");
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let _servers = Servers(vec![server.abort_handle()]);

    let mut request = url.into_client_request().unwrap();
    request
        .headers_mut()
        .insert("authorization", "Bearer fixture-key".parse().unwrap());
    let (mut socket, _) = connect_async(request).await.unwrap();

    // Native-owned `native_fast` and externally shared `ext_shared` + `ultra`
    // both complete prewarm.
    for allowed_model in [native_fast, ext_shared] {
        socket
            .send(Message::Text(
                json!({
                    "type": "response.create",
                    "generate": false,
                    "model": allowed_model,
                    "input": "fixture",
                    "reasoning": { "effort": "ultra" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        let completed = timeout(Duration::from_secs(3), async {
            loop {
                let event = socket.next().await.unwrap().unwrap().into_text().unwrap();
                let value: Value = serde_json::from_str(&event).unwrap();
                if value["type"] != "response.created" {
                    break value;
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(
            completed["type"], "response.completed",
            "{allowed_model} must accept ultra on IGW prewarm: {completed}"
        );
    }

    // External GLM-owned `ext_fast`, lazy-discovered Z.ai `lazy_dated`,
    // unindexed default-router Z.ai `default_dated`, and mixed-fleet external
    // GLM-owned `mixed_fast` all reject `ultra` with 400 on prewarm.
    for rejected_model in [ext_fast, lazy_dated, default_dated, mixed_fast] {
        socket
            .send(Message::Text(
                json!({
                    "type": "response.create",
                    "generate": false,
                    "model": rejected_model,
                    "input": "fixture",
                    "reasoning": { "effort": "ultra" }
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        let refusal = timeout(Duration::from_secs(3), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_text()
            .unwrap();
        let refusal: Value = serde_json::from_str(&refusal).unwrap();
        assert_eq!(refusal["status"], 400, "{rejected_model}: {refusal}");
        assert_eq!(refusal["error"]["code"], "reasoning_effort_not_allowed");
        assert_eq!(refusal["error"]["param"], "reasoning.effort");
    }

    // Generation on `mixed_fast` also uses the shared `RuntimeType::External`
    // filter (never selecting the less-loaded native HTTP DeepSeek worker) and
    // rejects `ultra` with the same 400.
    let gen_resp = reqwest::Client::new()
        .post(&http_url)
        .header("authorization", "Bearer fixture-key")
        .json(&json!({
            "model": mixed_fast,
            "input": "fixture",
            "stream": false,
            "reasoning": { "effort": "ultra" }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), reqwest::StatusCode::BAD_REQUEST);
    let gen_err: Value = gen_resp.json().await.unwrap();
    assert_eq!(gen_err["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(gen_err["error"]["param"], "reasoning.effort");
}
