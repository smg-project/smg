//! A policy spec's rate limits on models that a provider's router serves.

use std::{convert::Infallible, io::Write as _, panic::AssertUnwindSafe};

use axum::{
    body::Bytes,
    http::header::{CONTENT_LENGTH, CONTENT_TYPE, RETRY_AFTER},
    Json,
};
use futures_util::{future::BoxFuture, stream, FutureExt, StreamExt};
use openai_protocol::model_card::ModelCard;
use smg_external_router::{
    usage::{CallUsage, UsageSink},
    BuildFuture,
};
use smg_grand_central::document::PolicySpec;
use smg_worker::{test_support::no_health_check, worker::WorkerStatus};

use super::*;
use crate::{
    app_context::AppContextBuilder,
    config::RouterConfig,
    routers::{
        error::extract_error_code_from_response,
        http::router::{take_handback, Router as HttpRouter},
    },
};

const MODEL: &str = "gpt-4o";
const REFUSED: &str = "policy_rate_limit_exceeded";

/// Answers by the prompt, so a test needs no handle on it.
#[derive(Debug)]
struct Scripted;

/// More tokens than any budget of these tests has.
fn usage() -> Value {
    json!({ "prompt_tokens": 10, "completion_tokens": 200 })
}

fn whole() -> Response {
    Json(json!({ "id": "a", "usage": usage() })).into_response()
}

#[async_trait]
impl ExternalRouter for Scripted {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "scripted"
    }

    async fn route_chat(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        body: ChatCompletionRequest,
        _: &str,
    ) -> Response {
        let prompt = body.extract_text_for_routing();
        if prompt == "failing" {
            return StatusCode::BAD_GATEWAY.into_response();
        }
        if !body.stream {
            return whole();
        }
        let event = |data: Value| Ok::<_, Infallible>(Bytes::from(format!("data: {data}\n\n")));
        let first = event(json!({ "choices": [], "posted": body.stream_options }));
        let last = event(json!({ "choices": [], "usage": usage() }));
        match prompt.as_str() {
            "endless" => {
                let sent = stream::iter([first]).chain(stream::pending());
                Body::from_stream(sent).into_response()
            }
            _ => Body::from_stream(stream::iter([first, last])).into_response(),
        }
    }

    /// States one call where the prompt asks for it, and answers whether it could.
    async fn route_responses(
        &self,
        _: Option<&HeaderMap>,
        caller: &TenantRequestMeta,
        body: ResponsesRequest,
        _: &str,
    ) -> Response {
        let prompt = body.extract_text_for_routing();
        let sink = caller.extension::<UsageSink>();
        if let Some(sink) = sink.filter(|_| prompt.contains("stated")) {
            (sink.0)(CallUsage {
                input: 100,
                output: 300,
                cached: 0,
            });
        }
        assert!(!prompt.contains("panicking"), "the router panics");
        Json(json!({ "counted": sink.is_some() })).into_response()
    }

    async fn route_messages(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        _: CreateMessageRequest,
        _: &str,
    ) -> Response {
        whole()
    }

    async fn route_interactions(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        _: InteractionsRequest,
        _: Option<&str>,
    ) -> Response {
        whole()
    }
}

fn scripted() -> ExternalRouterSpec {
    fn build(_: ExternalContext) -> BuildFuture {
        Box::pin(async { Ok(Arc::new(Scripted) as Arc<dyn ExternalRouter>) })
    }
    ExternalRouterSpec {
        build,
        compiled: true,
        ..spec_for_provider(None).expect("the OpenAI-compatible spec")
    }
}

/// One binding for `model`, whose admission `limited` is `admission`.
fn spec_of(model: &str, admission: Value) -> PolicySpec {
    let spec = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "limited": admission },
        "bindings": [{ "match": { "model": model }, "profile": "default", "admission": "limited" }],
    });
    serde_json::from_value(spec).expect("a well-formed spec")
}

fn limited(model: &str, mut limit: Value) -> PolicySpec {
    limit["mode"] = json!("enforce");
    spec_of(model, json!({ "rate_limits": [limit] }))
}

async fn context(config: RouterConfig, provider_url: &str) -> Arc<AppContext> {
    let config = RouterConfig {
        enable_igw: true,
        ..config
    };
    let ctx = AppContextBuilder::from_config(config, 30, None, None)
        .await
        .expect("a context builder")
        .build()
        .expect("an app context");
    let worker = BasicWorkerBuilder::new(provider_url)
        .runtime_type(RuntimeType::External)
        .health_config(no_health_check())
        .models(vec![
            ModelCard::new(MODEL).with_provider(ProviderType::OpenAI)
        ])
        .build();
    worker.set_status(WorkerStatus::Ready);
    ctx.worker_registry.register(Arc::new(worker));
    Arc::new(ctx)
}

fn under(spec: PolicySpec) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        policy_spec: Some(spec),
        ..RouterConfig::default()
    }
}

struct Served {
    router: Box<dyn RouterTrait>,
    ctx: Arc<AppContext>,
}

impl Served {
    async fn by(router: ExternalRouterSpec, config: RouterConfig, url: &str) -> Self {
        let ctx = context(config, url).await;
        let router = ExternalRouterAdapter::mount(router, &ctx).await;
        let router = router.expect("a mounted router");
        Self { router, ctx }
    }

    fn scripted(config: RouterConfig) -> BoxFuture<'static, Self> {
        Box::pin(Self::by(scripted(), config, "https://provider.example"))
    }

    async fn responses(&self, tenant: &str, input: &str, stream: bool) -> Response {
        let body = json!({ "model": MODEL, "input": input, "stream": stream });
        let body = serde_json::from_value(body).expect("a responses request");
        self.router
            .route_responses(None, &caller(tenant), body, MODEL)
            .await
    }

    async fn chat(&self, tenant: &str, prompt: &str, more: Value) -> Response {
        self.chat_of(&caller(tenant), prompt, more).await
    }

    async fn chat_of(&self, caller: &TenantRequestMeta, prompt: &str, more: Value) -> Response {
        self.chat_with(None, caller, prompt, more).await
    }

    async fn chat_with(
        &self,
        headers: Option<&HeaderMap>,
        caller: &TenantRequestMeta,
        prompt: &str,
        more: Value,
    ) -> Response {
        let mut body = json!({
            "model": MODEL,
            "messages": [{ "role": "user", "content": prompt }],
        });
        for (key, value) in more.as_object().into_iter().flatten() {
            body[key] = value.clone();
        }
        let body = serde_json::from_value(body).expect("a chat request");
        self.router
            .route_chat(headers, caller, Arc::new(body), MODEL)
            .await
    }
}

fn caller(tenant: &str) -> TenantRequestMeta {
    RouteRequestMeta::new(TenantKey::from(tenant))
}

fn assert_refused(response: &Response, why: &str) {
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{why}");
    assert_eq!(extract_error_code_from_response(response), REFUSED, "{why}");
}

#[tokio::test]
async fn provider_chat_request_is_refused_by_spec_request_rate_limit() {
    let refusal = json!({ "status": 429, "headers": { "x-limited-by": "spec" } });
    let limit = json!({ "requests_per_minute": 1, "refusal": refusal });
    let served = Served::scripted(under(limited("*", limit))).await;

    let within = served.chat("alice", "hi", json!({})).await;
    assert_eq!(within.status(), StatusCode::OK);
    let over = served.chat("alice", "hi", json!({})).await;
    assert_refused(&over, "the second request of one a minute");
    assert!(over.headers().contains_key(RETRY_AFTER));
    assert_eq!(over.headers()["x-limited-by"], "spec");
    let other = served.chat("bob", "hi", json!({})).await;
    assert_eq!(other.status(), StatusCode::OK, "another tenant's budget");
}

/// One word is charged as 2 tokens, so a budget of 5 passes two such requests and no third.
#[tokio::test]
async fn a_request_counts_by_its_estimated_input_whatever_its_answer_is() {
    let limit = json!({ "tokens_per_minute": 5 });
    let served = Served::scripted(under(limited("*", limit))).await;
    for (prompt, stream) in [
        ("answered", false),
        ("streamed", true),
        ("failing", false),
        ("endless", true),
    ] {
        let send = || served.chat(prompt, prompt, json!({ "stream": stream }));
        for _ in 0..2 {
            let response = send().await;
            assert_ne!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{prompt}");
            let mut body = response.into_body().into_data_stream();
            let mut read = Vec::new();
            while let Some(chunk) = body.next().await {
                read.extend(chunk.expect("no error"));
                // This client leaves; every other one reads to the end.
                if prompt == "endless" {
                    break;
                }
            }
            let read = String::from_utf8(read).expect("UTF-8");
            let (asks_no_usage, states_usage) = (r#""posted":null"#, r#""completion_tokens":200"#);
            assert_eq!(read.contains(asks_no_usage), stream, "{prompt}: {read}");
            let stated = matches!(prompt, "answered" | "streamed");
            assert_eq!(read.contains(states_usage), stated, "{prompt}: {read}");
        }
        assert_refused(&send().await, prompt);
    }
}

#[tokio::test]
async fn every_provider_route_is_charged() {
    let limit = json!({ "tokens_per_minute": 3 });
    let served = Served::scripted(under(limited("*", limit))).await;
    let router = &served.router;
    for route in ["responses", "messages", "interactions"] {
        let caller = caller(route);
        let send = || async {
            let mut body = json!({ "model": MODEL, "input": "hi" });
            match route {
                "responses" => {
                    let body = serde_json::from_value(body).expect("a responses request");
                    router.route_responses(None, &caller, body, MODEL).await
                }
                "messages" => {
                    body["max_tokens"] = json!(1);
                    body["messages"] = json!([{ "role": "user", "content": "hi" }]);
                    let body = serde_json::from_value(body).expect("a messages request");
                    let body = Arc::new(body);
                    router.route_messages(None, &caller, body, MODEL).await
                }
                _ => {
                    let body = serde_json::from_value(body).expect("an interactions request");
                    let named = Some(MODEL);
                    router.route_interactions(None, &caller, body, named).await
                }
            }
        };
        assert_eq!(send().await.status(), StatusCode::OK, "{route}");
        assert_refused(&send().await, route);
    }
}

#[cfg(feature = "provider-gemini")]
#[tokio::test]
async fn a_request_that_the_providers_router_declines_is_charged() {
    let limit = json!({ "requests_per_minute": 1 });
    let gemini = spec_for_provider(Some(&ProviderType::Gemini)).expect("the Gemini spec");
    let config = under(limited("*", limit));
    let served = Box::pin(Served::by(gemini, config, "https://provider.example")).await;
    let streamed = || {
        // A stored interaction is declined ahead of the stream.
        let body = json!({ "model": MODEL, "stream": true, "store": false, "input": "hi" });
        serde_json::from_value(body).expect("an interactions request")
    };
    let caller = caller("alice");
    let send = || {
        let router = &served.router;
        router.route_interactions(None, &caller, streamed(), Some(MODEL))
    };
    let declined = send().await;
    assert_eq!(declined.status(), StatusCode::NOT_IMPLEMENTED);
    let why = axum::body::to_bytes(declined.into_body(), usize::MAX).await;
    let why = why.expect("a whole body");
    let why = String::from_utf8_lossy(&why);
    assert!(why.contains("streaming request execution"), "{why}");
    assert_refused(&send().await, "a declined stream");

    let declined = served.chat("bob", "hi", json!({})).await;
    assert_eq!(declined.status(), StatusCode::NOT_IMPLEMENTED);
    let next = served.chat("bob", "hi", json!({})).await;
    assert_refused(&next, "a route that this router does not serve");
}

#[tokio::test]
async fn a_binding_takes_a_provider_request_by_its_prompt_size_and_headers() {
    let mut spec = limited("*", json!({ "requests_per_minute": 1 }));
    spec.view = serde_json::from_value(json!({ "headers": ["x-tier"] })).expect("a view");
    let bindings = json!([
        { "match": { "model": "*", "prompt_tokens": { "min": 16 } }, "profile": "default", "admission": "limited" },
        { "match": { "model": "*", "header": { "name": "x-tier" } }, "profile": "default", "admission": "limited" },
        { "match": { "model": "*" }, "profile": "default" },
    ]);
    spec.bindings = serde_json::from_value(bindings).expect("bindings");
    let served = Served::scripted(under(spec)).await;
    let long = "word ".repeat(16);
    let headers = |name: &'static str, value: &str| {
        let value = value.parse().expect("a header value");
        HeaderMap::from_iter([(http::HeaderName::from_static(name), value)])
    };
    let tier = headers("x-tier", "gold");
    let hint = headers("x-smg-routing-tokens", &vec!["7"; 16].join(","));
    for (tenant, headers, prompt, limited) in [
        ("short", None, "hi", false),
        ("long", None, long.as_str(), true),
        ("tier", Some(&tier), "hi", true),
        ("hint", Some(&hint), "hi", true),
    ] {
        let caller = caller(tenant);
        let send = || served.chat_with(headers, &caller, prompt, json!({}));
        assert_eq!(send().await.status(), StatusCode::OK, "{tenant}");
        let refused = send().await.status() == StatusCode::TOO_MANY_REQUESTS;
        assert_eq!(refused, limited, "{tenant}");
    }
}

/// The road that streams a body unread charges its caller, then hands the request back.
#[tokio::test]
async fn provider_route_honors_handback_paid_admission_without_double_charging() {
    let limit = json!({ "requests_per_minute": 1 });
    let mut config = under(limited("*", limit));
    // A body goes unread only where no retry could send it again.
    config.retry.max_retries = 1;
    let served = Served::scripted(config).await;
    let router = HttpRouter::new(&served.ctx).await.expect("an HTTP router");
    let route = "/v1/chat/completions";
    let body = r#"{"model":"gpt-4o","messages":[]}"#;
    let mut request = Request::builder()
        .method("POST")
        .uri(route)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len())
        .body(Body::from(body))
        .expect("a request");
    request.extensions_mut().insert(caller("alice"));
    let handed = router.route_streaming_request(request, route, false).await;
    let handed = handed.expect_err("an external worker's request is handed back");
    let paid = handed.extensions().get::<TenantRequestMeta>();
    let paid = paid.expect("the caller").clone();
    let workers = &served.ctx.worker_registry;
    let provider = Some(served.router.as_ref());
    assert!(take_handback(workers, provider, &paid, MODEL, route, false).is_none());

    let next = served.chat("alice", "hi", json!({})).await;
    assert_refused(&next, "the unread road took the one request a minute");
    let handed = served.chat_of(&paid, "hi", json!({})).await;
    assert_eq!(handed.status(), StatusCode::OK, "it paid once already");
    let again = served.chat_of(&paid, "hi", json!({})).await;
    assert_refused(&again, "one payment passes one request");
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn a_providers_retry_is_charged_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::routing::post;

    let tries = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&tries);
    let answer = post(move || async move {
        match counted.fetch_add(1, Ordering::SeqCst) {
            0 => StatusCode::SERVICE_UNAVAILABLE.into_response(),
            _ => whole(),
        }
    });
    let app = axum::Router::new().route("/v1/chat/completions", answer);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a listener");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let upstream = tokio::spawn(async move { axum::serve(listener, app).await });

    let limit = json!({ "requests_per_minute": 2 });
    let mut config = under(limited("*", limit));
    config.retry.initial_backoff_ms = 1;
    let openai = spec_for_provider(Some(&ProviderType::OpenAI)).expect("the OpenAI spec");
    let served = Served::by(openai, config, &url).await;
    for within in 1..=2 {
        let passed = served.chat("alice", "hi", json!({})).await;
        assert_eq!(passed.status(), StatusCode::OK, "request {within}");
    }
    assert_eq!(tries.load(Ordering::SeqCst), 3);
    let over = served.chat("alice", "hi", json!({})).await;
    assert_refused(&over, "the third request of two a minute");
    upstream.abort();
}

#[tokio::test]
async fn the_tenant_limiter_is_asked_before_the_spec() {
    let mut file = tempfile::NamedTempFile::new().expect("a file");
    let limits = json!({
        "default_policy": { "tokens_per_minute": 1000, "requests_per_minute": 1 },
        "tenants": [{ "tenant_key": "auth:rich", "tokens_per_minute": 1000, "requests_per_minute": 9 }],
    });
    write!(file, "{limits}").expect("a written file");
    let limit = json!({ "by": "admission", "requests_per_minute": 2 });
    let config = RouterConfig {
        tenant_rate_limit_enabled: true,
        tenant_rate_limit_config: Some(file.path().display().to_string()),
        ..under(limited("*", limit))
    };
    let served = Served::scripted(config).await;
    for (tenant, code) in [
        ("auth:poor", ""),
        ("auth:poor", "tenant_rate_limit_exceeded"),
        ("auth:rich", ""),
        ("auth:rich", REFUSED),
    ] {
        let response = served.chat(tenant, "hi", json!({})).await;
        assert_eq!(
            extract_error_code_from_response(&response),
            code,
            "{tenant}"
        );
    }
}

#[tokio::test]
async fn an_admissions_hold_and_load_limits_are_not_asked_of_a_provider() {
    let admission = json!({
        "rate_limits": [{ "requests_per_minute": 3, "mode": "enforce" }],
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 1 },
            "queues": [{ "priority": 0, "size": 1, "timeout_ms": 50 }]
        }
    });
    let served = Served::scripted(under(spec_of("*", admission))).await;
    let mut open = Vec::new();
    for _ in 0..3 {
        let stream = json!({ "stream": true });
        let response = served.chat("alice", "endless", stream).await;
        assert_eq!(response.status(), StatusCode::OK, "beside {}", open.len());
        open.push(response);
    }
    let over = served.chat("alice", "hi", json!({})).await;
    assert_refused(&over, "the rate limit of the same admission");
}

#[tokio::test]
async fn a_provider_request_that_no_rate_limit_takes_is_not_charged() {
    let limit = || json!({ "requests_per_minute": 1, "tokens_per_minute": 1 });
    let off = RouterConfig {
        grand_central: false,
        ..RouterConfig::default()
    };
    assert!(!off.grand_central);
    for (why, config) in [
        ("Grand Central off", off),
        ("another model's binding", under(limited("local", limit()))),
    ] {
        let served = Served::scripted(config).await;
        for _ in 0..3 {
            let response = served.chat("alice", "hi", json!({})).await;
            assert_eq!(response.status(), StatusCode::OK, "{why}");
        }
    }
}

async fn text_of(response: Response) -> String {
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    String::from_utf8(body.expect("a whole body").to_vec()).expect("UTF-8")
}

#[tokio::test]
async fn a_provider_reads_usage_only_where_a_limit_counts_tokens() {
    let requests = json!({ "requests_per_minute": 9 });
    let tokens = json!({ "tokens_per_minute": 900 });
    for (why, config, counted) in [
        (
            "a limit of tokens",
            under(limited("*", tokens.clone())),
            true,
        ),
        ("a limit of requests", under(limited("*", requests)), false),
        (
            "another model's binding",
            under(limited("local", tokens)),
            false,
        ),
        ("Grand Central off", RouterConfig::default(), false),
    ] {
        let served = Served::scripted(config).await;
        let answer = served.responses("alice", "hi", false).await;
        let text = text_of(answer).await;
        assert_eq!(text, json!({ "counted": counted }).to_string(), "{why}");
    }
}

/// The prompt is charged about 1,300 tokens, and the call that is stated used 400. The refusal lies
/// 300 tokens over the budget: 8 seconds of refill.
#[tokio::test]
async fn a_panic_behind_the_charge_gives_nothing_back() {
    let limit = json!({ "tokens_per_minute": 2200 });
    let served = Served::scripted(under(limited("*", limit))).await;
    for (prompt, passes) in [("panicking", 1), ("stated panicking", 3), ("stated", 3)] {
        let long = format!("{prompt} {}", "word ".repeat(1000));
        for nth in 1..=passes {
            let asked = AssertUnwindSafe(served.responses(prompt, &long, false));
            let answer = asked.catch_unwind().await;
            assert_eq!(
                answer.is_err(),
                prompt.contains("panicking"),
                "{prompt} {nth}"
            );
            if let Ok(answer) = answer {
                assert_eq!(answer.status(), StatusCode::OK, "{prompt} {nth}");
            }
        }
        let over = served.responses(prompt, &long, false).await;
        assert_refused(&over, prompt);
    }
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn a_responses_answer_corrects_its_charge() {
    use axum::routing::post;

    let answer = post(|Json(body): Json<Value>| async move {
        let output = if body["input"] == "hi" { 2000 } else { 5 };
        let usage = json!({ "input_tokens": 10, "output_tokens": output, "total_tokens": 0 });
        let answer = json!({ "id": "resp_1", "object": "response", "output": [], "usage": usage });
        if body["stream"] != true {
            return Json(answer).into_response();
        }
        let end = json!({ "type": "response.completed", "response": answer });
        let end = format!("event: response.completed\ndata: {end}\n\n");
        ([(CONTENT_TYPE, "text/event-stream")], end).into_response()
    });
    let app = axum::Router::new().route("/v1/responses", answer);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a listener");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let upstream = tokio::spawn(async move { axum::serve(listener, app).await });

    let limit = json!({ "tokens_per_minute": 1000 });
    let openai = spec_for_provider(Some(&ProviderType::OpenAI)).expect("the OpenAI spec");
    let served = Box::pin(Served::by(openai, under(limited("*", limit)), &url)).await;
    let long = "word ".repeat(600);
    for stream in [false, true] {
        let tenant = format!("long answer {stream}");
        let text = text_of(served.responses(&tenant, "hi", stream).await).await;
        assert!(text.contains(r#""output_tokens":2000"#), "{text}");
        let next = served.responses(&tenant, "hi", stream).await;
        assert_refused(&next, "the answer's tokens are over the budget");

        // The prompt is charged about 800 tokens and used 15.
        let tenant = format!("long prompt {stream}");
        for nth in 1..=3 {
            let answer = served.responses(&tenant, &long, stream).await;
            assert_eq!(answer.status(), StatusCode::OK, "{tenant} {nth}");
            drop(text_of(answer).await);
        }
    }
    upstream.abort();
}
