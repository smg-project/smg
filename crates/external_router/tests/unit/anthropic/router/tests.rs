use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router as AxumRouter,
};
use openai_protocol::{
    messages::CreateMessageRequest, profile::ProviderProfile, worker::ProviderType,
};
use serde_json::{json, Value};
use smg_mcp::{McpConfig, McpOrchestrator};
use tokio::net::TcpListener;

use super::*;
use crate::{
    openai_bridge::FormatRegistry,
    tenant::{TenantKey, TenantRequestMeta},
    test_support::{RefusedAddress, StubWorker},
    worker::{
        ExternalWorker, ExternalWorkerModel, LoadHold, SelectWorkerRequest, WorkerSource,
        WorkerStats,
    },
    RetryConfig,
};

#[derive(Debug)]
struct CanonicalWorker {
    inner: Arc<dyn ExternalWorker>,
    model: Mutex<ExternalWorkerModel>,
    eligible: AtomicBool,
}

impl CanonicalWorker {
    fn card(inner: Arc<dyn ExternalWorker>, canonical: &str) -> Arc<Self> {
        Arc::new(Self {
            inner,
            model: Mutex::new(ExternalWorkerModel::Card(canonical.to_owned())),
            eligible: AtomicBool::new(true),
        })
    }

    fn unsupported(inner: Arc<dyn ExternalWorker>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            model: Mutex::new(ExternalWorkerModel::Unsupported),
            eligible: AtomicBool::new(true),
        })
    }
}

impl ExternalWorker for CanonicalWorker {
    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn redacted_url(&self) -> &str {
        self.inner.redacted_url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    fn resolve_model(&self, _model_id: &str) -> ExternalWorkerModel {
        self.model.lock().unwrap().clone()
    }
    fn is_healthy(&self) -> bool {
        self.inner.is_healthy()
    }
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.inner.provider_for_model(model_id)
    }
    fn record_outcome(&self, status_code: u16) {
        self.inner.record_outcome(status_code);
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold {
        self.inner.hold_load(headers)
    }
}

#[derive(Debug)]
struct FixedSource(Arc<dyn ExternalWorker>);

#[async_trait]
impl WorkerSource for FixedSource {
    async fn select(
        &self,
        _req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        Ok(Arc::clone(&self.0))
    }
    fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
        None
    }
    fn stats(&self) -> WorkerStats {
        WorkerStats::default()
    }
    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
        vec![Arc::clone(&self.0)]
    }
}

#[tokio::test]
async fn anthropic_router_preserves_direct_startup_alias_and_vendor_shadow_profiles() {
    const DIRECT_FAST: &str = "ext-msg-direct/fast";
    const DIRECT_GLM: &str = "ext-msg-shadow/glm-5.2";
    ProviderProfile::register_model_aliases([
        (DIRECT_FAST, "ext-msg-direct/deepseek-v4-pro"),
        (DIRECT_GLM, "ext-msg-shadow/deepseek-v4-pro"),
    ]);

    let temps: Arc<Mutex<Vec<Value>>> = Arc::default();
    let srv_temps = Arc::clone(&temps);
    let app = AxumRouter::new().route(
        "/v1/messages",
        post(move |Json(b): Json<Value>| {
            srv_temps.lock().unwrap().push(b["temperature"].clone());
            std::future::ready(Json(json!({
                "id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],
                "model":"m","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}
            })))
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    #[expect(clippy::disallowed_methods, reason = "test stub aborted at test end")]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mcp = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    let tenant = TenantRequestMeta::new(TenantKey::new("t-ext"));
    let send = |canonical: &str, model: &str, temp: f64, off: bool| {
        let worker: Arc<dyn ExternalWorker> =
            CanonicalWorker::card(StubWorker::at(&url), canonical);
        let router = AnthropicRouter {
            router_ctx: RouterContext {
                mcp_orchestrator: Arc::clone(&mcp),
                mcp_format_registry: FormatRegistry::new(),
                workers: Arc::new(FixedSource(worker)),
                request_timeout: Duration::from_secs(5),
            },
        };
        let thinking = if off {
            json!({"type": "disabled"})
        } else {
            Value::Null
        };
        let req: CreateMessageRequest = serde_json::from_value(json!({
            "model": model, "max_tokens": 32, "temperature": temp, "thinking": thinking,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let model = model.to_owned();
        let tenant = tenant.clone();
        async move { router.route_messages(None, &tenant, req, &model).await }
    };

    // Directly advertised startup DeepSeek alias keeps DeepSeek rules (`canonical == None`).
    assert_eq!(
        send(DIRECT_FAST, DIRECT_FAST, 1.5, true).await.status(),
        StatusCode::OK
    );
    assert_eq!(
        send(DIRECT_FAST, DIRECT_FAST, 0.25, false).await.status(),
        StatusCode::OK
    );

    // Directly advertised vendor model shadows a startup DeepSeek alias on its name.
    assert_eq!(
        send(DIRECT_GLM, DIRECT_GLM, 1.5, false).await.status(),
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        send(DIRECT_GLM, DIRECT_GLM, 0.25, false).await.status(),
        StatusCode::OK
    );

    // Card alias to an opaque canonical model falls back to Generic (0..=1).
    assert_eq!(
        send("opaque", DIRECT_FAST, 1.5, false).await.status(),
        StatusCode::BAD_REQUEST
    );

    // Missing card on an explicit-card worker returns retryable 503 instead of direct DeepSeek.
    let dropped_router = AnthropicRouter {
        router_ctx: RouterContext {
            mcp_orchestrator: Arc::clone(&mcp),
            mcp_format_registry: FormatRegistry::new(),
            workers: Arc::new(FixedSource(CanonicalWorker::unsupported(StubWorker::at(
                &url,
            )))),
            request_timeout: Duration::from_secs(5),
        },
    };
    let dropped_req: CreateMessageRequest = serde_json::from_value(json!({
        "model": DIRECT_FAST,
        "max_tokens": 32,
        "temperature": 1.5,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .unwrap();
    assert_eq!(
        dropped_router
            .route_messages(None, &tenant, dropped_req, DIRECT_FAST)
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    // Invalid temperature rejects with 400 before MCP setup; valid temperature reaches MCP (502).
    let dead_mcp = RefusedAddress::reserve();
    let mut mcp_headers = HeaderMap::new();
    mcp_headers.insert("x-smg-mcp", "enabled".parse().unwrap());
    for (temp, expected_status) in [
        (1.5, StatusCode::BAD_REQUEST),
        (0.25, StatusCode::BAD_GATEWAY),
    ] {
        let worker: Arc<dyn ExternalWorker> =
            CanonicalWorker::card(StubWorker::at(&url), DIRECT_GLM);
        let router = AnthropicRouter {
            router_ctx: RouterContext {
                mcp_orchestrator: Arc::clone(&mcp),
                mcp_format_registry: FormatRegistry::new(),
                workers: Arc::new(FixedSource(worker)),
                request_timeout: Duration::from_secs(5),
            },
        };
        let req: CreateMessageRequest = serde_json::from_value(json!({
            "model": DIRECT_GLM,
            "max_tokens": 32,
            "temperature": temp,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "dead"}],
            "mcp_servers": [{"type": "url", "name": "dead", "url": format!("http://{}", dead_mcp.addr())}],
        }))
        .unwrap();
        let resp = router
            .route_messages(Some(&mcp_headers), &tenant, req, DIRECT_GLM)
            .await;
        assert_eq!(resp.status(), expected_status, "temp={temp}");
    }

    server.abort();
    assert_eq!(
        *temps.lock().unwrap(),
        vec![json!(1.5), json!(1.0), json!(0.25)]
    );
}

#[derive(Debug)]
struct SequenceSource {
    picks: Mutex<VecDeque<Result<Arc<dyn ExternalWorker>, StatusCode>>>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl WorkerSource for SequenceSource {
    async fn select(
        &self,
        _req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match self.picks.lock().unwrap().pop_front() {
            Some(Ok(w)) => Ok(w),
            Some(Err(status)) => Err(status.into_response()),
            None => Err(StatusCode::SERVICE_UNAVAILABLE.into_response()),
        }
    }
    fn is_still_eligible(
        &self,
        worker: &dyn ExternalWorker,
        _req: &SelectWorkerRequest<'_>,
        _require_available: bool,
    ) -> bool {
        worker
            .as_any()
            .and_then(|a| a.downcast_ref::<CanonicalWorker>())
            .is_some_and(|w| w.eligible.load(Ordering::SeqCst))
    }
    fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
        None
    }
    fn stats(&self) -> WorkerStats {
        WorkerStats::default()
    }
    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
        Vec::new()
    }
}

#[tokio::test]
async fn anthropic_router_reselects_and_revalidates_after_mcp_setup() {
    const SHADOW_GLM: &str = "ext-mcp-swap/glm-5.2";
    const DS_CANONICAL: &str = "ext-mcp-swap/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([(SHADOW_GLM, DS_CANONICAL)]);

    let temps: Arc<Mutex<Vec<Value>>> = Arc::default();
    let srv_temps = Arc::clone(&temps);
    let backend_app = AxumRouter::new().route(
        "/v1/messages",
        post(move |Json(b): Json<Value>| {
            srv_temps.lock().unwrap().push(b["temperature"].clone());
            std::future::ready(Json(json!({
                "id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],
                "model":"m","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}
            })))
        }),
    );
    let backend_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let backend_url = format!("http://{}", backend_listener.local_addr().unwrap());
    #[expect(clippy::disallowed_methods, reason = "test stub aborted at test end")]
    let backend_server = tokio::spawn(async move {
        let _ = axum::serve(backend_listener, backend_app).await;
    });

    type OnMcp = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;
    let on_mcp: OnMcp = Arc::default();
    let mcp_hook = Arc::clone(&on_mcp);
    let mcp_app = AxumRouter::new().route(
        "/mcp",
        post(move |Json(msg): Json<Value>| {
            let mcp_hook = Arc::clone(&mcp_hook);
            async move {
                if msg["method"].as_str() == Some("initialize") {
                    if let Some(hook) = mcp_hook.lock().unwrap().take() {
                        hook();
                    }
                }
                let result = match msg["method"].as_str() {
                    Some("initialize") => json!({
                        "protocolVersion": msg["params"]["protocolVersion"],
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "stub", "version": "1"}
                    }),
                    Some("tools/list") => json!({"tools": []}),
                    Some("prompts/list") => json!({"prompts": []}),
                    Some("resources/list") => json!({"resources": []}),
                    _ => return StatusCode::ACCEPTED.into_response(),
                };
                Json(json!({"jsonrpc": "2.0", "id": msg["id"], "result": result})).into_response()
            }
        }),
    );
    let mcp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mcp_url = format!("http://{}/mcp", mcp_listener.local_addr().unwrap());
    #[expect(clippy::disallowed_methods, reason = "test stub aborted at test end")]
    let mcp_server = tokio::spawn(async move {
        let _ = axum::serve(mcp_listener, mcp_app).await;
    });

    let tenant = TenantRequestMeta::new(TenantKey::new("t-mcp-swap"));
    let mut mcp_headers = HeaderMap::new();
    mcp_headers.insert("x-smg-mcp", "enabled".parse().unwrap());
    let run = |picks: Vec<Result<Arc<dyn ExternalWorker>, StatusCode>>,
               use_mcp: bool,
               temp: f64,
               off: bool,
               hook: Option<Box<dyn FnOnce() + Send>>| {
        let calls = Arc::new(AtomicUsize::new(0));
        *on_mcp.lock().unwrap() = hook;
        let thinking = if off {
            json!({"type": "disabled"})
        } else {
            Value::Null
        };
        let mut body = json!({
            "model": SHADOW_GLM,
            "max_tokens": 32,
            "temperature": temp,
            "thinking": thinking,
            "messages": [{"role": "user", "content": "hi"}],
        });
        if use_mcp {
            body["tools"] = json!([{"type": "mcp_toolset", "mcp_server_name": "stub"}]);
            body["mcp_servers"] = json!([{"type": "url", "name": "stub", "url": mcp_url}]);
        }
        let req: CreateMessageRequest = serde_json::from_value(body).unwrap();
        let headers = use_mcp.then(|| mcp_headers.clone());
        let tenant = tenant.clone();
        async move {
            // Fresh orchestrator per case so each MCP connect triggers the `initialize` hook.
            let mcp = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
            let router = AnthropicRouter {
                router_ctx: RouterContext {
                    mcp_orchestrator: mcp,
                    mcp_format_registry: FormatRegistry::new(),
                    workers: Arc::new(SequenceSource {
                        picks: Mutex::new(VecDeque::from(picks)),
                        calls: Arc::clone(&calls),
                    }),
                    request_timeout: Duration::from_secs(5),
                },
            };
            let resp = router
                .route_messages(headers.as_ref(), &tenant, req, SHADOW_GLM)
                .await;
            (resp.status(), calls.load(Ordering::SeqCst))
        }
    };

    // Non-MCP fast path selects once without preflight.
    assert_eq!(
        run(
            vec![Ok(CanonicalWorker::card(
                StubWorker::at(&backend_url),
                DS_CANONICAL
            ))],
            false,
            0.25,
            false,
            None,
        )
        .await,
        (StatusCode::OK, 1)
    );

    // Normal MCP request (temperature <= 1.0) skips preflight and selects once after MCP setup.
    assert_eq!(
        run(
            vec![Ok(CanonicalWorker::card(
                StubWorker::at(&backend_url),
                DS_CANONICAL
            ))],
            true,
            0.25,
            false,
            None,
        )
        .await,
        (StatusCode::OK, 1)
    );

    // High-temp MCP request whose validated proxy stays eligible and unchanged reuses it once
    // without rescanning (even if a GLM sibling would be selected next).
    let steady = CanonicalWorker::card(StubWorker::at(&backend_url), DS_CANONICAL);
    let glm_sibling = CanonicalWorker::card(StubWorker::at(&backend_url), SHADOW_GLM);
    assert_eq!(
        run(vec![Ok(steady), Ok(glm_sibling)], true, 1.5, true, None).await,
        (StatusCode::OK, 1)
    );

    // Proxy retired during MCP setup: recheck fails and post-MCP reselection dispatches to the
    // healthy replacement.
    let retired_addr = RefusedAddress::reserve();
    let retired_url = format!("http://{}", retired_addr.addr());
    let retired = CanonicalWorker::card(StubWorker::at(&retired_url), DS_CANONICAL);
    let retire_hook = Arc::clone(&retired);
    assert_eq!(
        run(
            vec![
                Ok(retired),
                Ok(CanonicalWorker::card(
                    StubWorker::at(&backend_url),
                    DS_CANONICAL
                )),
            ],
            true,
            1.5,
            true,
            Some(Box::new(move || {
                retire_hook.eligible.store(false, Ordering::SeqCst);
            })),
        )
        .await,
        (StatusCode::OK, 2)
    );

    // Card refresh turns DeepSeek alias into directly served GLM during MCP with thinking on:
    // preflight did not mutate 1.5 -> 1.0, so post-MCP reselection rejects 1.5 with 400.
    let refreshed = CanonicalWorker::card(StubWorker::at(&backend_url), DS_CANONICAL);
    let refresh_hook = Arc::clone(&refreshed);
    let refreshed_dyn: Arc<dyn ExternalWorker> = refreshed;
    assert_eq!(
        run(
            vec![Ok(Arc::clone(&refreshed_dyn)), Ok(refreshed_dyn)],
            true,
            1.5,
            false,
            Some(Box::new(move || {
                *refresh_hook.model.lock().unwrap() =
                    ExternalWorkerModel::Card(SHADOW_GLM.to_owned());
            })),
        )
        .await,
        (StatusCode::BAD_REQUEST, 2)
    );

    // Replacement whose card dropped the alias returns retryable 503 instead of forwarding 1.5.
    let stale_first = CanonicalWorker::card(StubWorker::at(&backend_url), DS_CANONICAL);
    let drop_hook = Arc::clone(&stale_first);
    assert_eq!(
        run(
            vec![
                Ok(stale_first),
                Ok(CanonicalWorker::unsupported(StubWorker::at(&backend_url))),
            ],
            true,
            1.5,
            true,
            Some(Box::new(move || {
                drop_hook.eligible.store(false, Ordering::SeqCst);
            })),
        )
        .await,
        (StatusCode::SERVICE_UNAVAILABLE, 2)
    );

    // Reselect returning a superseded/ineligible handle (e.g. mid-replace_as before fleet swap)
    // returns retryable 503 instead of dispatching with its stale card.
    let superseded = CanonicalWorker::card(StubWorker::at(&backend_url), DS_CANONICAL);
    let supersede_hook = Arc::clone(&superseded);
    let superseded_dyn: Arc<dyn ExternalWorker> = superseded;
    assert_eq!(
        run(
            vec![Ok(Arc::clone(&superseded_dyn)), Ok(superseded_dyn)],
            true,
            1.5,
            true,
            Some(Box::new(move || {
                supersede_hook.eligible.store(false, Ordering::SeqCst);
            })),
        )
        .await,
        (StatusCode::SERVICE_UNAVAILABLE, 2)
    );

    // All proxies gone after MCP returns 503 without dispatching to the retired preflight worker.
    let dying = CanonicalWorker::card(StubWorker::at(&retired_url), DS_CANONICAL);
    let dying_hook = Arc::clone(&dying);
    assert_eq!(
        run(
            vec![Ok(dying), Err(StatusCode::SERVICE_UNAVAILABLE)],
            true,
            1.5,
            true,
            Some(Box::new(move || {
                dying_hook.eligible.store(false, Ordering::SeqCst);
            })),
        )
        .await,
        (StatusCode::SERVICE_UNAVAILABLE, 2)
    );

    mcp_server.abort();
    backend_server.abort();
    assert_eq!(
        *temps.lock().unwrap(),
        vec![json!(1.0), json!(1.0), json!(1.5), json!(1.5)]
    );
}
