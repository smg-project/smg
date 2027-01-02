//! Exercise both typed HTTP routes against the bodies the workers actually receive.

use axum::extract::FromRequest;
use openai_protocol::{profile::ProviderProfile, validated::ValidatedJson, worker::WorkerStatus};
use serde_json::json;
use smg_worker::test_support::worker_with_model_aliases;

use super::{tests::spawn_recording_stub, *};
use crate::{
    app_context::testing::{app_context_placed_by, create_test_app_context},
    config::RouterConfig,
    routers::common::{placement::tests::placing, snapshot::WorkerRegistry},
    tenant::TenantKey,
};

const ALIAS: &str = "http-live-target/kimi-k2";
const K3: &str = "http-live-target/kimi-k3";
const K2: &str = "http-live-target/moonshotai/Kimi-K2.6";

async fn send(
    router: &dyn RouterTrait,
    tenant: &TenantRequestMeta,
    alias: &str,
    mut fields: Value,
) -> Response {
    fields["model"] = json!(alias);
    if fields.get("messages").is_none() {
        fields["messages"] = json!([{"role":"user", "content":"hi"}]);
    }
    let request = Request::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(fields.to_string()))
        .expect("chat request");
    let ValidatedJson(chat) = ValidatedJson::<ChatCompletionRequest>::from_request(request, &())
        .await
        .expect("valid ingress");
    router.route_chat(None, tenant, Arc::new(chat), alias).await
}

type Recorded = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

async fn http_workers(live: &str, alias: &str) -> (Router, PDRouter, Vec<Recorded>) {
    let app = app_context_placed_by(
        placing("round_robin"),
        RouterConfig::default(),
        Arc::new(WorkerRegistry::new()),
    );
    let mut recorded = Vec::new();
    for role in [WorkerType::Regular, WorkerType::Prefill, WorkerType::Decode] {
        let (url, log) = spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
        let worker = worker_with_model_aliases(&url, live, &[alias], role);
        worker.set_status(WorkerStatus::Ready);
        app.worker_registry
            .register(worker)
            .expect("registered worker");
        recorded.push(log);
    }
    let single = Router::new(&app).await.expect("regular router");
    let pair = PDRouter::new(&app).await.expect("PD router");
    (single, pair, recorded)
}

fn assert_chat_refusal(rendered: &str, model: &str, backend: &str) {
    for name in [
        "smg_router_requests_total",
        "smg_router_request_errors_total",
    ] {
        smg_worker::test_support::assert_metric(
            rendered,
            name,
            &[
                &format!("model=\"{model}\""),
                r#"endpoint="chat""#,
                &format!("backend_type=\"{backend}\""),
            ],
            "1",
        );
    }
}

#[tokio::test]
async fn a_grpc_only_card_cannot_supply_an_http_validation_error() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    const FAST: &str = "http-other-family/fast";
    let app = create_test_app_context();
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9111")
        .model(ModelCard::new("http-other-family/kimi-k3").with_alias(FAST))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .build();
    app.worker_registry
        .register(Arc::new(worker))
        .expect("worker");
    let regular = Router::new(&app).await.expect("regular router");
    let pair = PDRouter::new(&app).await.expect("PD router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [(&dyn RouterTrait, _, _); 2] = [
        (&regular, StatusCode::NOT_FOUND, "model_not_found"),
        (
            &pair,
            StatusCode::SERVICE_UNAVAILABLE,
            "no_available_workers",
        ),
    ];
    for (router, status, code) in routes {
        for fields in [json!({}), json!({"top_p":0.8})] {
            let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
            let _guard = metrics::set_default_local_recorder(&recorder);
            let response = send(router, &tenant, FAST, fields).await;
            if status == StatusCode::SERVICE_UNAVAILABLE {
                assert!(response
                    .extensions()
                    .get::<crate::middleware::ReportedRefusal>()
                    .is_some());
                assert_chat_refusal(
                    &recorder.handle().render(),
                    "http-other-family/kimi-k3",
                    "pd",
                );
            }
            assert_eq!(response.status(), status, "{code}");
            assert_eq!(error::extract_error_code_from_response(&response), code);
        }
    }
}

#[tokio::test]
async fn both_http_routes_apply_the_live_stop_limit_under_a_deepseek_alias() {
    async fn assert_stop_400(
        router: &dyn RouterTrait,
        tenant: &TenantRequestMeta,
        model: &str,
        n: usize,
    ) {
        let resp = send(router, tenant, model, json!({"stop": vec!["end"; n]})).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .expect("body"),
        )
        .expect("json");
        assert_eq!(
            (&body["error"]["code"], &body["error"]["param"]),
            (&json!("array_above_max_length"), &json!("stop"))
        );
    }

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let (regular, pair, recorded) =
        http_workers("older-glm/glm-5.2", "older-glm/deepseek-v4-pro").await;
    for router in [&regular as &dyn RouterTrait, &pair] {
        for count in [5, 16] {
            assert_stop_400(router, &tenant, "older-glm/deepseek-v4-pro", count).await;
        }
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
    for router in [&regular as &dyn RouterTrait, &pair] {
        assert_eq!(
            send(
                router,
                &tenant,
                "older-glm/deepseek-v4-pro",
                json!({"stop": vec!["end"; 4]})
            )
            .await
            .status(),
            StatusCode::OK
        );
    }

    let (ds_regular, ds_pair, ds_recorded) = http_workers(
        "http-pairing/deepseek-v4-pro",
        "partial-grpc/deepseek-v4-pro",
    )
    .await;
    let sixteen: Vec<_> = (0..16).map(|i| format!("s{i}")).collect();
    for router in [&ds_regular as &dyn RouterTrait, &ds_pair] {
        assert_eq!(
            send(
                router,
                &tenant,
                "partial-grpc/deepseek-v4-pro",
                json!({"stop": sixteen})
            )
            .await
            .status(),
            StatusCode::OK
        );
    }
    for log in &ds_recorded {
        let calls = log.lock().expect("requests");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            (&calls[0].1["model"], &calls[0].1["stop"]),
            (&json!("http-pairing/deepseek-v4-pro"), &json!(sixteen))
        );
    }

    const SHADOWED: &str = "live-k2-override/kimi-k3";
    const BESIDE_DEEPSEEK: &str = "served-beside-an-alias-of-deepseek";
    ProviderProfile::register_model_aliases([
        (SHADOWED, "live-k2-override/deepseek-v4-pro"),
        (BESIDE_DEEPSEEK, "deepseek-v4-pro"),
    ]);
    let (shadow_reg, shadow_pd, shadow_rec) =
        http_workers(SHADOWED, "http-pairing/deepseek-v4-pro").await;
    for router in [&shadow_reg as &dyn RouterTrait, &shadow_pd] {
        assert_stop_400(router, &tenant, SHADOWED, 5).await;
    }
    assert!(shadow_rec
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
    for router in [&shadow_reg as &dyn RouterTrait, &shadow_pd] {
        assert_eq!(
            send(router, &tenant, SHADOWED, json!({"stop": vec!["end"; 4]}))
                .await
                .status(),
            StatusCode::OK
        );
    }

    let (direct_reg, direct_pd, _) =
        http_workers(BESIDE_DEEPSEEK, "http-pairing/deepseek-v4-pro").await;
    for count in [5, 16] {
        for router in [&direct_reg as &dyn RouterTrait, &direct_pd] {
            assert_eq!(
                send(
                    router,
                    &tenant,
                    BESIDE_DEEPSEEK,
                    json!({"stop": vec!["end"; count]})
                )
                .await
                .status(),
                StatusCode::OK
            );
        }
    }

    // Unstripped `:adapter` selector rejected by `ResolvedModel::prepare_chat` (no new labels).
    let mut unstripped: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "deepseek-v4-pro:adapter",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": vec!["end"; 5],
    }))
    .expect("chat req");
    let err_resp = ResolvedModel::new(&WorkerRegistry::new(), "deepseek-v4-pro:adapter")
        .prepare_chat(&mut unstripped)
        .expect_err("unstripped colon selector enforces 4-stop cap");
    assert_eq!(err_resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn both_http_routes_reject_orphan_tool_results_for_a_deepseek_card() {
    const FAST: &str = "http-pairing/fast";
    let (regular, pair, recorded) = http_workers("http-pairing/deepseek-v4-pro", FAST).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [(&dyn RouterTrait, &str); 2] = [(&regular, "regular"), (&pair, "pd")];
    for (router, backend) in routes {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let body = json!({"messages":[{"role":"user", "content":"hi"},
            {"role":"tool", "tool_call_id":"missing", "content":"ok"}]});
        let response = send(router, &tenant, FAST, body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let error: Value = serde_json::from_slice(&bytes).expect("json error");
        assert_eq!(error["error"]["code"], "tool_message_without_tool_calls");
        assert_chat_refusal(
            &recorder.handle().render(),
            "http-pairing/deepseek-v4-pro",
            backend,
        );
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[tokio::test]
async fn regular_and_pd_http_apply_k3_rules_only_for_the_live_target() {
    ProviderProfile::register_model_aliases([(ALIAS, K3)]);
    for live in [K3, K2] {
        let (single, pair, recorded) = http_workers(live, ALIAS).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let routes: [&dyn RouterTrait; 2] = [&single, &pair];
        for router in routes {
            let response = send(router, &tenant, ALIAS, json!({"top_p":0.8})).await;
            if live == K3 {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body");
                let body: Value = serde_json::from_slice(&bytes).expect("error");
                assert_eq!(body["error"]["code"], "top_p_not_allowed");
            } else {
                assert_eq!(response.status(), StatusCode::OK);
            }
        }
        if live == K3 {
            assert!(recorded
                .iter()
                .all(|log| log.lock().expect("requests").is_empty()));
        }
        for router in routes {
            assert_eq!(
                send(router, &tenant, ALIAS, json!({})).await.status(),
                StatusCode::OK
            );
        }
        for log in recorded {
            let calls = log.lock().expect("requests");
            assert_eq!(calls.len(), if live == K3 { 1 } else { 2 });
            for (path, body) in calls.iter() {
                assert_eq!(path, "/v1/chat/completions");
                assert_eq!(body["model"], live);
            }
            if live == K3 {
                assert_eq!(calls[0].1["temperature"], 1.0);
                assert_eq!(calls[0].1["top_p"], 0.95);
                assert_eq!(calls[0].1["n"], 1);
            } else {
                assert_eq!(calls[0].1["top_p"], 0.8);
                assert!(calls[1].1.get("top_p").is_none());
                assert!(calls[1].1.get("temperature").is_none());
            }
        }
    }
}

#[tokio::test]
async fn both_http_routers_map_effort_only_for_the_live_deepseek_target() {
    const CARD: &str = "effort-routing/fast";
    const K31: &str = "effort-routing/kimi-k3.1-pro";
    const DEEPSEEK: &str = "effort-routing/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([(K31, DEEPSEEK)]);
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for (live, expected) in [(K31, "medium"), (DEEPSEEK, "high")] {
        let (single, pair, recorded) = http_workers(live, CARD).await;
        let routes: [&dyn RouterTrait; 2] = [&single, &pair];
        for router in routes {
            for fields in [
                json!({"thinking":{"effort":"medium"}}),
                json!({"reasoning_effort":"medium"}),
            ] {
                assert_eq!(
                    send(router, &tenant, CARD, fields).await.status(),
                    StatusCode::OK
                );
            }
        }
        for log in recorded {
            let calls = log.lock().expect("worker requests");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].1["model"], live);
            assert_eq!(calls[0].1["thinking"]["effort"], expected);
            assert_eq!(calls[1].1["reasoning_effort"], expected);
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn an_out_of_pool_alias_cannot_replace_a_scope_refusal_with_a_k3_error() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        error::extract_error_code_from_response, inference_pool::InferencePoolScope,
    };

    const CARD: &str = "scope-before-effort/fast";
    let (single, pair, recorded) = http_workers("scope-before-effort/kimi-k3", CARD).await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let routes: [(&dyn RouterTrait, &str, &str); 2] = [
        (&single, "regular", "inference_pool_unavailable"),
        (&pair, "pd", "inference_pool_unsupported_mode"),
    ];
    for (router, backend, code) in routes {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let response = send(router, &tenant, CARD, json!({"top_p":0.8})).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&response), code);
        assert_chat_refusal(
            &recorder.handle().render(),
            "scope-before-effort/kimi-k3",
            backend,
        );
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[tokio::test]
async fn flash_sampling_is_not_reapplied_by_either_non_flash_http_route() {
    const FLASH: &str = "http-restore/glm-5.3-flash";
    let (single, pair, recorded) = http_workers("http-restore/glm-5.3", FLASH).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [&dyn RouterTrait; 2] = [&single, &pair];
    for router in routes {
        let response = send(
            router,
            &tenant,
            FLASH,
            json!({"top_p":0,"temperature":0.7,"top_k":42}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = send(
            router,
            &tenant,
            FLASH,
            json!({"do_sample":false,"temperature":0.7,"top_p":0.8,"top_k":42}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    for log in recorded {
        let calls = log.lock().expect("worker requests");
        assert_eq!(calls.len(), 1);
        let body = &calls[0].1;
        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["top_k"], 42);
    }
}

#[tokio::test]
async fn neither_http_route_grants_medium_to_a_direct_k3_with_an_inactive_k31_alias() {
    const BASE: &str = "direct-http/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "direct-http/kimi-k3.1-pro")]);
    let (single, pair, recorded) = http_workers(BASE, "direct-http/unused").await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [&dyn RouterTrait; 2] = [&single, &pair];
    for router in routes {
        let response = send(
            router,
            &tenant,
            BASE,
            json!({"thinking":{"effort":"medium"}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("error");
        let body: Value = serde_json::from_slice(&bytes).expect("error");
        assert_eq!(body["error"]["code"], "thinking_effort_invalid");
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_direct_k3_outside_the_http_pool_cannot_refuse_medium() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        error::extract_error_code_from_response, inference_pool::InferencePoolScope,
    };
    const BASE: &str = "scoped-direct-http/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "scoped-direct-http/kimi-k3.1-pro")]);
    let (single, pair, recorded) = http_workers(BASE, "scoped-direct-http/unused").await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let routes: [(&dyn RouterTrait, &str); 2] = [
        (&single, "inference_pool_unavailable"),
        (&pair, "inference_pool_unsupported_mode"),
    ];
    for (router, code) in routes {
        let response = send(
            router,
            &tenant,
            BASE,
            json!({"thinking":{"effort":"medium"}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&response), code);
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[tokio::test]
async fn http_regular_and_pd_apply_deepseek_messages_controls_and_role_precedence() {
    use openai_protocol::messages::{
        validate_with_betas, CountMessageTokensRequest, CreateMessageRequest, MessagesBetas,
    };

    const DS_STARTUP: &str = "served-beside-an-alias-of-deepseek";
    const DS_CARD: &str = "fast";
    const DS_LIVE: &str = "deepseek-v4-pro";
    const GLM_ALIAS: &str = "card-alias/deepseek-v4-pro";
    const GLM_LIVE: &str = "glm-5.2";
    ProviderProfile::register_model_aliases([(DS_STARTUP, DS_LIVE)]);

    async fn extract_msg(
        model: &str,
        mut body: Value,
        betas: MessagesBetas,
    ) -> CreateMessageRequest {
        body["model"] = json!(model);
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        if body.get("max_tokens").is_none() {
            body["max_tokens"] = json!(64);
        }
        let req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let ValidatedJson(msg) = ValidatedJson::<CreateMessageRequest>::from_request(req, &())
            .await
            .expect("ingress");
        validate_with_betas(&msg, betas).expect("beta ingress");
        msg
    }
    async fn extract_count(model: &str, mut body: Value) -> CountMessageTokensRequest {
        body["model"] = json!(model);
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        let req = Request::builder()
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        ValidatedJson::<CountMessageTokensRequest>::from_request(req, &())
            .await
            .expect("count ingress")
            .0
    }

    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let plain = MessagesBetas::default();

    // Startup alias passes ValidatedJson with budget_tokens: 0, omitted count budget, and top_k: 0.
    let (single, pair, recorded) = http_workers(DS_LIVE, DS_STARTUP).await;
    for router in [&single as &dyn RouterTrait, &pair] {
        let bad = extract_msg(
            DS_STARTUP,
            json!({"output_config": {"effort": "extreme"}}),
            plain,
        )
        .await;
        assert_eq!(
            router
                .route_messages(None, &tenant, Arc::new(bad), DS_STARTUP)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
        let ok = extract_msg(DS_STARTUP, json!({"thinking": {"type": "enabled", "budget_tokens": 0}, "top_k": 0, "output_config": {"effort": "ultra"}}), plain).await;
        assert_eq!(
            router
                .route_messages(None, &tenant, Arc::new(ok), DS_STARTUP)
                .await
                .status(),
            StatusCode::OK
        );
        let cnt = extract_count(
            DS_STARTUP,
            json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "minimal"}}),
        )
        .await;
        assert_eq!(
            router
                .route_messages_count_tokens(None, &tenant, cnt, DS_STARTUP)
                .await
                .status(),
            StatusCode::OK
        );
    }
    for (idx, log) in recorded.iter().enumerate() {
        let calls = log.lock().unwrap();
        let msg = &calls.iter().find(|(p, _)| p == "/v1/messages").unwrap().1;
        assert_eq!(
            (
                &msg["model"],
                &msg["thinking"]["budget_tokens"],
                msg.get("top_k"),
                &msg["output_config"]["effort"]
            ),
            (&json!(DS_LIVE), &json!(0), None, &json!("max"))
        );
        if idx < 2 {
            let cnt = &calls
                .iter()
                .find(|(p, _)| p == "/v1/messages/count_tokens")
                .unwrap()
                .1;
            assert_eq!(
                (
                    &cnt["model"],
                    cnt["thinking"].get("budget_tokens"),
                    &cnt["output_config"]["effort"]
                ),
                (&json!(DS_LIVE), None, &json!("low"))
            );
        }
    }

    // Unregistered worker-card alias keeps strict ingress bounds while dispatch clears top_k and maps effort.
    let bad_card_body = json!({"model": DS_CARD, "max_tokens": 32, "top_k": 0, "messages": [{"role": "user", "content": "hi"}]});
    let bad_card_req = Request::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(bad_card_body.to_string()))
        .unwrap();
    assert!(
        ValidatedJson::<CreateMessageRequest>::from_request(bad_card_req, &())
            .await
            .is_err()
    );
    let (single_c, pair_c, rec_c) = http_workers(DS_LIVE, DS_CARD).await;
    for router in [&single_c as &dyn RouterTrait, &pair_c] {
        let bad = extract_msg(
            DS_CARD,
            json!({"output_config": {"effort": "extreme"}}),
            plain,
        )
        .await;
        assert_eq!(
            router
                .route_messages(None, &tenant, Arc::new(bad), DS_CARD)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
        let ok = extract_msg(DS_CARD, json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 40, "output_config": {"effort": "ultra"}}), plain).await;
        assert_eq!(
            router
                .route_messages(None, &tenant, Arc::new(ok), DS_CARD)
                .await
                .status(),
            StatusCode::OK
        );
    }
    for log in &rec_c {
        let calls = log.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            (
                &calls[0].1["model"],
                &calls[0].1["thinking"]["budget_tokens"],
                calls[0].1.get("top_k"),
                &calls[0].1["output_config"]["effort"]
            ),
            (&json!(DS_LIVE), &json!(2048), None, &json!("max"))
        );
    }

    // GLM shadowing enforces strict Anthropic budget/top_k and honors interleaved-thinking beta.
    let (single_g, pair_g, rec_g) = http_workers(GLM_LIVE, GLM_ALIAS).await;
    let mut beta_headers = HeaderMap::new();
    beta_headers.insert(
        "anthropic-beta",
        "interleaved-thinking-2025-05-14".parse().unwrap(),
    );
    let interleaved = MessagesBetas::from_header_values(["interleaved-thinking-2025-05-14"]);
    for router in [&single_g as &dyn RouterTrait, &pair_g] {
        for bad in [
            json!({"thinking": {"type": "enabled"}}),
            json!({"top_k": 0}),
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        ] {
            let req = extract_msg(GLM_ALIAS, bad, plain).await;
            assert_eq!(
                router
                    .route_messages(None, &tenant, Arc::new(req), GLM_ALIAS)
                    .await
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }
        let ok = extract_msg(
            GLM_ALIAS,
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 40}),
            interleaved,
        )
        .await;
        assert_eq!(
            router
                .route_messages(Some(&beta_headers), &tenant, Arc::new(ok), GLM_ALIAS)
                .await
                .status(),
            StatusCode::OK
        );
    }
    for log in &rec_g {
        let calls = log.lock().unwrap();
        assert_eq!(
            (
                calls.len(),
                &calls[0].1["thinking"]["budget_tokens"],
                &calls[0].1["top_k"]
            ),
            (1, &json!(2048), &json!(40))
        );
    }

    // PD missing-role 503 precedence over 400 on /v1/messages and /v1/messages/count_tokens.
    let (p_url, _) = spawn_recording_stub(r#"{"id":"m"}"#).await;
    for (role, is_count) in [(WorkerType::Prefill, false), (WorkerType::Decode, true)] {
        let app = app_context_placed_by(
            placing("round_robin"),
            RouterConfig::default(),
            Arc::new(WorkerRegistry::new()),
        );
        let w = worker_with_model_aliases(&p_url, GLM_LIVE, &[GLM_ALIAS], role);
        w.set_status(WorkerStatus::Ready);
        app.worker_registry.register(w).unwrap();
        let pd = PDRouter::new(&app).await.unwrap();
        let resp = if is_count {
            let cnt = extract_count(GLM_ALIAS, json!({"thinking": {"type": "enabled"}})).await;
            pd.route_messages_count_tokens(None, &tenant, cnt, GLM_ALIAS)
                .await
        } else {
            let msg = extract_msg(GLM_ALIAS, json!({"top_k": 0}), plain).await;
            pd.route_messages(None, &tenant, Arc::new(msg), GLM_ALIAS)
                .await
        };
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        if is_count {
            assert_eq!(
                error::extract_error_code_from_response(&resp),
                "no_prefill_servers"
            );
        }
    }
}
