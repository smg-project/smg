//! For requests subject to tenant limits, `route_typed_request` reserves once before dispatch.
//! Retries share that reservation. Failures and buffered successes without readable usage keep
//! the estimate. This router has no tokenizer, so it counts input IDs or uses `ceil(words * 1.3)`
//! for text. `PROMPT_TEXT` therefore reserves `ESTIMATED_INPUT_TOKENS`.
//! In the full app case, tenant limits force buffering for the typed route.

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helpers - panicking on failure is intentional"
)]

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    body::{to_bytes, Body, Bytes},
    extract::{Request, State},
    http::{
        header::{CONTENT_TYPE, RETRY_AFTER},
        StatusCode,
    },
    response::{IntoResponse, Response},
    routing::post,
    Json,
};
use common::test_app::create_test_app_with_context;
use llm_tokenizer::registry::TokenizerRegistry;
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    model_card::ModelCard,
    rerank::RerankRequest,
    responses::ResponsesRequest,
    worker::HealthCheckConfig,
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use smg::{
    app_context::AppContext,
    config::{PolicyConfig, RetryConfig, RouterConfig, RouterConfigBuilder},
    middleware::TenantRequestMeta,
    rate_limit::{
        RateLimitBackend, RateLimitManager, ReserveOutcome, ReserveRequest, UsageSettlement,
    },
    routers::{
        grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter, RouterTrait,
    },
    tenant::TenantKey,
};
use tokio::{net::TcpListener, task::JoinHandle};
use tower::ServiceExt;
use uuid::Uuid;

use crate::common;

pub(super) const PROMPT_TEXT: &str = "Hello world";
pub(super) const ESTIMATED_INPUT_TOKENS: u32 = 3;
const TEN_WORDS: &str = "one two three four five six seven eight nine ten";
pub(super) const MODEL: &str = "tenant-rl-http-test-model";

#[derive(Clone, Default)]
struct WorkerState {
    body: Arc<Mutex<Value>>,
    /// How many of the next requests are answered 503 instead.
    failures: Arc<AtomicUsize>,
    requests: Arc<AtomicUsize>,
}

pub(super) struct MockWorker {
    pub(super) url: String,
    state: WorkerState,
    task: JoinHandle<()>,
}

impl MockWorker {
    pub(super) fn answer(&self, body: Value) {
        *self.state.body.lock() = body;
    }

    pub(super) fn fail_next(&self, requests: usize) {
        self.state.failures.store(requests, Ordering::SeqCst);
    }

    pub(super) fn requests(&self) -> usize {
        self.state.requests.load(Ordering::SeqCst)
    }
}

impl Drop for MockWorker {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer(State(state): State<WorkerState>, body: Bytes) -> Response {
    state.requests.fetch_add(1, Ordering::SeqCst);
    if state
        .failures
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
    {
        return (StatusCode::SERVICE_UNAVAILABLE, "overloaded").into_response();
    }
    let streamed = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|request| request.get("stream")?.as_bool())
        .unwrap_or(false);
    let body = state.body.lock().clone();
    if streamed {
        (
            [(CONTENT_TYPE, "text/event-stream")],
            format!("data: {body}\n\ndata: [DONE]\n\n"),
        )
            .into_response()
    } else {
        Json(body).into_response()
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the mock worker's task is aborted by the owning MockWorker on drop"
)]
pub(super) async fn mock_worker() -> MockWorker {
    let state = WorkerState::default();
    let app = [
        "/generate",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/embeddings",
        "/v1/classify",
        "/v1/responses",
        "/v1/rerank",
    ]
    .into_iter()
    .fold(axum::Router::new(), |app, path| {
        app.route(path, post(answer))
    })
    .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    MockWorker { url, state, task }
}

/// Own the model ID because `ReserveRequest` borrows it.
struct Reserved {
    estimated_input_tokens: u32,
    model_id: Option<String>,
}

/// Admits every reservation so tests can inspect how the router resolves it.
#[derive(Default)]
pub(super) struct RecordingBackend {
    reserves: Mutex<Vec<Reserved>>,
    settlements: Mutex<Vec<UsageSettlement>>,
    closes: AtomicUsize,
    abandons: AtomicUsize,
}

impl RecordingBackend {
    pub(super) fn estimates(&self) -> Vec<u32> {
        self.reserves
            .lock()
            .iter()
            .map(|request| request.estimated_input_tokens)
            .collect()
    }

    pub(super) fn models(&self) -> Vec<Option<String>> {
        self.reserves
            .lock()
            .iter()
            .map(|request| request.model_id.clone())
            .collect()
    }

    pub(super) fn settlements(&self) -> Vec<UsageSettlement> {
        self.settlements.lock().clone()
    }

    pub(super) fn closes(&self) -> usize {
        self.closes.load(Ordering::SeqCst)
    }

    pub(super) fn abandons(&self) -> usize {
        self.abandons.load(Ordering::SeqCst)
    }

    /// Dropping a streamed body schedules abandonment of its open reservation on another task.
    pub(super) async fn await_abandons(&self, n: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while self.abandons() < n {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the dropped body abandons its reservation");
    }
}

#[async_trait]
impl RateLimitBackend for RecordingBackend {
    async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        self.reserves.lock().push(Reserved {
            estimated_input_tokens: request.estimated_input_tokens,
            model_id: request.model_id.map(str::to_owned),
        });
        ReserveOutcome::Admitted
    }

    async fn settle_success(&self, _request_charge_id: Uuid, usage: UsageSettlement) {
        self.settlements.lock().push(usage);
    }

    async fn close_reserved_only(&self, _request_charge_id: Uuid) {
        self.closes.fetch_add(1, Ordering::SeqCst);
    }

    async fn abandon(&self, _request_charge_id: Uuid) {
        self.abandons.fetch_add(1, Ordering::SeqCst);
    }
}

pub(super) enum Limiter {
    Off,
    /// In-memory tokens per minute. The request limit exceeds each test's request count.
    Tokens(u32),
    /// Tokens per minute for an exact model match. The in-memory default is 1,000.
    ModelRule(&'static str, u32),
    Recording(Arc<RecordingBackend>),
}

/// Random routing without workers. Enabled retries back off 1 ms.
/// Keep the returned directory alive for the test so the policy YAML stays available.
pub(super) async fn limited_context(
    limiter: Limiter,
    retries: bool,
) -> (Arc<AppContext>, Option<tempfile::TempDir>) {
    limited_context_with_policy(limiter, retries, PolicyConfig::Random).await
}

/// [`limited_context`] routing by `policy`.
pub(super) async fn limited_context_with_policy(
    limiter: Limiter,
    retries: bool,
    policy: PolicyConfig,
) -> (Arc<AppContext>, Option<tempfile::TempDir>) {
    let regular = RouterConfig::builder().regular_mode(vec![]).policy(policy);
    limited_context_over(regular, limiter, retries).await
}

/// Like [`limited_context`], with the gateway in pair mode and `policy` on both sides.
pub(super) async fn limited_pair_context_with_policy(
    limiter: Limiter,
    retries: bool,
    policy: PolicyConfig,
) -> (Arc<AppContext>, Option<tempfile::TempDir>) {
    let pair = RouterConfig::builder()
        .prefill_decode_mode(vec![], vec![])
        .policy(policy);
    limited_context_over(pair, limiter, retries).await
}

async fn limited_context_over(
    routing: RouterConfigBuilder,
    limiter: Limiter,
    retries: bool,
) -> (Arc<AppContext>, Option<tempfile::TempDir>) {
    let mut builder = routing
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(1024 * 1024)
        .request_timeout_secs(30)
        .retries(retries)
        .retry_config(RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            backoff_multiplier: 1.0,
            jitter_factor: 0.0,
        });
    let yaml = match &limiter {
        Limiter::Tokens(tokens_per_minute) => Some(format!(
            "default_policy:\n  tokens_per_minute: {tokens_per_minute}\n  \
             requests_per_minute: 1000\n"
        )),
        Limiter::ModelRule(model, tokens_per_minute) => Some(format!(
            "default_policy:\n  tokens_per_minute: 1000\n  requests_per_minute: 1000\n  \
             model_rules:\n    - rule_id: the-model\n      \
             matcher: {{type: exact, value: {model}}}\n      \
             tokens_per_minute: {tokens_per_minute}\n      requests_per_minute: 1000\n"
        )),
        Limiter::Off | Limiter::Recording(_) => None,
    };
    let dir = if let Some(yaml) = yaml {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rate_limit.yaml");
        std::fs::write(&path, yaml).unwrap();
        builder = builder
            .tenant_rate_limit_enabled(true)
            .tenant_rate_limit_config(Some(path.to_str().unwrap().to_string()));
        Some(dir)
    } else {
        None
    };
    let mut config = builder.build_unchecked();
    config.health_check.disable_health_check = true;

    let ctx = match limiter {
        Limiter::Recording(backend) => {
            common::create_test_context_with_rate_limiter(
                config,
                Arc::new(TokenizerRegistry::new()),
                Some(Arc::new(RateLimitManager::new(backend))),
            )
            .await
        }
        Limiter::Off | Limiter::Tokens(_) | Limiter::ModelRule(..) => {
            common::create_test_context(config).await
        }
    };
    (ctx, dir)
}

/// [`limited_context`] with `worker` registered as its one regular worker.
pub(super) async fn context(
    limiter: Limiter,
    worker: &MockWorker,
    retries: bool,
) -> (Arc<AppContext>, Option<tempfile::TempDir>) {
    let (ctx, dir) = limited_context(limiter, retries).await;
    ctx.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(&worker.url)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    (ctx, dir)
}

pub(super) async fn router(
    limiter: Limiter,
    worker: &MockWorker,
    retries: bool,
) -> (HttpRouter, Option<tempfile::TempDir>) {
    let (ctx, dir) = context(limiter, worker, retries).await;
    (HttpRouter::new(&ctx).await.unwrap(), dir)
}

pub(super) fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("integration-test-tenant"))
}

pub(super) async fn body_of(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// An endpoint the HTTP router reserves on.
#[derive(Clone, Copy, Debug)]
pub(super) enum Endpoint {
    Generate,
    Chat,
    Completion,
    Messages,
    Embeddings,
    Classify,
    Responses,
}

impl Endpoint {
    pub(super) const STREAMING: [Self; 5] = [
        Self::Generate,
        Self::Chat,
        Self::Completion,
        Self::Messages,
        Self::Responses,
    ];

    pub(super) async fn call(self, router: &dyn RouterTrait, stream: bool) -> Response {
        let tenant = tenant();
        match self {
            Self::Generate => {
                let body = request::<GenerateRequest>(json!({
                    "model": MODEL, "text": PROMPT_TEXT, "stream": stream,
                }));
                router.route_generate(None, &tenant, body, MODEL).await
            }
            Self::Chat => {
                let body = request::<ChatCompletionRequest>(json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": PROMPT_TEXT}],
                    "stream": stream,
                }));
                router
                    .route_chat(None, &tenant, Arc::new(body), MODEL)
                    .await
            }
            Self::Completion => {
                let body = request::<CompletionRequest>(json!({
                    "model": MODEL, "prompt": PROMPT_TEXT, "stream": stream,
                }));
                router.route_completion(None, &tenant, body, MODEL).await
            }
            Self::Messages => {
                let body = request::<CreateMessageRequest>(json!({
                    "model": MODEL,
                    "messages": [{"role": "user", "content": PROMPT_TEXT}],
                    "max_tokens": 32,
                    "stream": stream,
                }));
                router
                    .route_messages(None, &tenant, Arc::new(body), MODEL)
                    .await
            }
            Self::Embeddings => {
                let body = request::<EmbeddingRequest>(json!({
                    "model": MODEL, "input": PROMPT_TEXT,
                }));
                router.route_embeddings(None, &tenant, body, MODEL).await
            }
            Self::Classify => {
                let body = request::<ClassifyRequest>(json!({
                    "model": MODEL, "input": PROMPT_TEXT,
                }));
                router.route_classify(None, &tenant, body, MODEL).await
            }
            Self::Responses => {
                let body = request::<ResponsesRequest>(json!({
                    "model": MODEL, "input": PROMPT_TEXT, "stream": stream, "store": false,
                }));
                router.route_responses(None, &tenant, body, MODEL).await
            }
        }
    }

    /// Embeddings and classify generate no output. OpenAI embeddings omit `completion_tokens`.
    pub(super) fn usage_body(self, input: u32, output: u32) -> Value {
        match self {
            Self::Generate => json!({
                "text": "hi",
                "meta_info": {"prompt_tokens": input, "completion_tokens": output},
            }),
            Self::Chat | Self::Completion => json!({
                "usage": {
                    "prompt_tokens": input,
                    "completion_tokens": output,
                    "total_tokens": input + output,
                },
            }),
            Self::Embeddings | Self::Classify => json!({
                "usage": {"prompt_tokens": input, "total_tokens": input},
            }),
            Self::Messages | Self::Responses => json!({
                "usage": {"input_tokens": input, "output_tokens": output},
            }),
        }
    }

    /// What [`Self::usage_body`] settles.
    pub(super) fn settlement(self, input: u32, output: u32) -> UsageSettlement {
        match self {
            Self::Embeddings | Self::Classify => usage(input, 0),
            _ => usage(input, output),
        }
    }
}

pub(super) fn request<T: serde::de::DeserializeOwned>(body: Value) -> T {
    serde_json::from_value(body).unwrap()
}

pub(super) fn usage(input: u32, output: u32) -> UsageSettlement {
    UsageSettlement {
        actual_input_tokens: input,
        completion_tokens: output,
        ..UsageSettlement::default()
    }
}

/// A fresh bucket starts full. Settling 5 of 6 leaves just 1 for the next 3-token reservation.
#[tokio::test]
async fn a_denial_the_tenant_can_wait_out_carries_retry_after() {
    let worker = mock_worker().await;
    worker.answer(Endpoint::Generate.usage_body(1, 4));
    let (router, _dir) = router(Limiter::Tokens(6), &worker, true).await;

    let first = Endpoint::Generate.call(&router, false).await;
    assert_eq!(first.status(), StatusCode::OK);

    let second = Endpoint::Generate.call(&router, false).await;
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(
        second.headers().get(RETRY_AFTER).is_some(),
        "a finite-wait denial carries Retry-After"
    );
    assert_eq!(worker.requests(), 1, "a denied request is not dispatched");
}

/// Above the whole budget, the backend's "never" sentinel must stay out of `Retry-After`.
#[tokio::test]
async fn an_impossible_request_is_denied_without_retry_after() {
    for retries in [false, true] {
        let worker = mock_worker().await;
        let (router, _dir) = router(Limiter::Tokens(1), &worker, retries).await;

        let response = Endpoint::Chat.call(&router, false).await;
        assert_eq!(
            response.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "retries={retries}"
        );
        assert!(
            response.headers().get(RETRY_AFTER).is_none(),
            "retries={retries}: an impossible request's denial carries no Retry-After"
        );
        assert_eq!(worker.requests(), 0, "retries={retries}");
    }
}

/// The estimate includes inputs that routing skips.
#[tokio::test]
async fn every_input_the_request_carries_is_reserved() {
    let worker = mock_worker().await;
    let backend = Arc::new(RecordingBackend::default());
    let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;
    let tenant = tenant();

    worker.answer(Endpoint::Generate.usage_body(1, 1));
    let batch = request::<GenerateRequest>(json!({
        "model": MODEL, "input_ids": [[1, 2], [3, 4, 5, 6]],
    }));
    router.route_generate(None, &tenant, batch, MODEL).await;

    worker.answer(Endpoint::Embeddings.usage_body(1, 0));
    let ids = request::<EmbeddingRequest>(json!({"model": MODEL, "input": [1, 2, 3, 4]}));
    router.route_embeddings(None, &tenant, ids, MODEL).await;
    let sequences = request::<ClassifyRequest>(json!({"model": MODEL, "input": [[1, 2], [3]]}));
    router.route_classify(None, &tenant, sequences, MODEL).await;

    worker.answer(Endpoint::Responses.usage_body(1, 1));
    let instructed = request::<ResponsesRequest>(json!({
        "model": MODEL,
        "instructions": TEN_WORDS,
        "input": PROMPT_TEXT,
        "store": false,
    }));
    router
        .route_responses(None, &tenant, instructed, MODEL)
        .await;
    let custom = request::<ResponsesRequest>(json!({
        "model": MODEL,
        "input": [
            {"type": "message", "role": "user", "content": PROMPT_TEXT},
            {"type": "custom_tool_call", "call_id": "c1", "name": "grep", "input": TEN_WORDS},
            {"type": "custom_tool_call_output", "call_id": "c1", "output": TEN_WORDS},
        ],
        "store": false,
    }));
    router.route_responses(None, &tenant, custom, MODEL).await;

    worker.answer(Endpoint::Chat.usage_body(1, 1));
    let tool_call = request::<ChatCompletionRequest>(json!({
        "model": MODEL,
        "messages": [
            {"role": "user", "content": PROMPT_TEXT},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "grep", "arguments": TEN_WORDS},
            }]},
        ],
    }));
    router
        .route_chat(None, &tenant, Arc::new(tool_call), MODEL)
        .await;

    worker.answer(Endpoint::Messages.usage_body(1, 1));
    let tool_result = request::<CreateMessageRequest>(json!({
        "model": MODEL,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT_TEXT},
            {"type": "tool_result", "tool_use_id": "t1", "content": TEN_WORDS},
        ]}],
    }));
    router
        .route_messages(None, &tenant, Arc::new(tool_result), MODEL)
        .await;

    // The text cases count 12 words each except the custom tool's input and output case (22).
    assert_eq!(backend.estimates(), vec![6, 4, 3, 16, 29, 16, 16]);
}

#[tokio::test]
async fn a_buffered_success_settles_the_usage_its_body_reports() {
    for retries in [false, true] {
        for endpoint in [
            Endpoint::Generate,
            Endpoint::Chat,
            Endpoint::Completion,
            Endpoint::Messages,
            Endpoint::Embeddings,
            Endpoint::Classify,
            Endpoint::Responses,
        ] {
            let worker = mock_worker().await;
            let answer = endpoint.usage_body(11, 7);
            worker.answer(answer.clone());
            let backend = Arc::new(RecordingBackend::default());
            let (router, _dir) =
                router(Limiter::Recording(backend.clone()), &worker, retries).await;

            let response = endpoint.call(&router, false).await;
            let case = format!("{endpoint:?} retries={retries}");
            assert_eq!(response.status(), StatusCode::OK, "{case}");
            assert_eq!(
                serde_json::from_str::<Value>(&body_of(response).await).unwrap(),
                answer,
                "{case}: the client gets the worker's body"
            );
            assert_eq!(backend.estimates(), vec![ESTIMATED_INPUT_TOKENS], "{case}");
            assert_eq!(
                backend.settlements(),
                vec![endpoint.settlement(11, 7)],
                "{case}"
            );
            assert_eq!((backend.closes(), backend.abandons()), (0, 0), "{case}");
        }
    }
}

/// Sum prompt counts across a batch. The `n` samples of one prompt repeat its count.
#[tokio::test]
async fn a_generate_batch_settles_each_prompt_once_and_every_completion() {
    for (body, answer, settled) in [
        (
            json!({"model": MODEL, "input_ids": [[1, 2], [3, 4, 5, 6]]}),
            json!([
                {"text": "a", "meta_info": {"prompt_tokens": 2, "completion_tokens": 9}},
                {"text": "b", "meta_info": {"prompt_tokens": 4, "completion_tokens": 2}},
            ]),
            usage(6, 11),
        ),
        (
            json!({"model": MODEL, "text": PROMPT_TEXT, "sampling_params": {"n": 2}}),
            json!([
                {"text": "a", "meta_info": {"prompt_tokens": 4, "completion_tokens": 9}},
                {"text": "b", "meta_info": {"prompt_tokens": 4, "completion_tokens": 2}},
            ]),
            usage(4, 11),
        ),
    ] {
        let worker = mock_worker().await;
        worker.answer(answer);
        let backend = Arc::new(RecordingBackend::default());
        let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

        let request = request::<GenerateRequest>(body.clone());
        let response = router.route_generate(None, &tenant(), request, MODEL).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
        assert_eq!(backend.settlements(), vec![settled], "{body}");
    }
}

/// Messages `input_tokens` excludes both cache reads and cache writes.
#[tokio::test]
async fn a_cached_messages_prompt_settles_whole() {
    let worker = mock_worker().await;
    worker.answer(json!({"usage": {
        "input_tokens": 50,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 50,
        "output_tokens": 7,
    }}));
    let backend = Arc::new(RecordingBackend::default());
    let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

    let response = Endpoint::Messages.call(&router, false).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(backend.settlements(), vec![usage(1000, 7)]);
    assert_eq!((backend.closes(), backend.abandons()), (0, 0));
}

/// Closing at the estimate leaves no open reservation for the cell to abandon on drop.
#[tokio::test]
async fn usage_the_answer_does_not_report_whole_closes_at_the_estimate() {
    for (endpoint, answer) in [
        (Endpoint::Chat, json!({"choices": []})),
        (Endpoint::Chat, json!({"usage": {"prompt_tokens": 5}})),
        (Endpoint::Messages, json!({"usage": null})),
        (
            Endpoint::Generate,
            json!({"usage": {"prompt_tokens": 5, "completion_tokens": 1}}),
        ),
        (Endpoint::Completion, json!("not an object")),
    ] {
        let worker = mock_worker().await;
        worker.answer(answer.clone());
        let backend = Arc::new(RecordingBackend::default());
        let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

        let response = endpoint.call(&router, false).await;
        let case = format!("{endpoint:?} answering {answer}");
        assert_eq!(response.status(), StatusCode::OK, "{case}");
        assert_eq!(
            serde_json::from_str::<Value>(&body_of(response).await).unwrap(),
            answer,
            "{case}"
        );
        tokio::task::yield_now().await;
        assert!(backend.settlements().is_empty(), "{case}");
        assert_eq!((backend.closes(), backend.abandons()), (1, 0), "{case}");
    }
}

/// A full refund would admit the third request. Charging over 3 tokens would block the second.
#[tokio::test]
async fn an_answer_without_usage_keeps_exactly_its_estimate() {
    let worker = mock_worker().await;
    worker.answer(json!({"choices": []}));
    let (router, _dir) = router(Limiter::Tokens(2 * ESTIMATED_INPUT_TOKENS), &worker, true).await;

    for request in 1..=2 {
        let response = Endpoint::Chat.call(&router, false).await;
        assert_eq!(response.status(), StatusCode::OK, "request {request} fits");
    }
    let third = Endpoint::Chat.call(&router, false).await;
    assert_eq!(third.status(), StatusCode::TOO_MANY_REQUESTS);
}

/// The router relays SSE without parsing usage. Abandoning the open reservation keeps the debit.
#[tokio::test]
async fn a_streamed_answer_resolves_when_its_body_drops() {
    for endpoint in Endpoint::STREAMING {
        let worker = mock_worker().await;
        worker.answer(endpoint.usage_body(1000, 1000));
        let backend = Arc::new(RecordingBackend::default());
        let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

        let response = endpoint.call(&router, true).await;
        assert_eq!(response.status(), StatusCode::OK, "{endpoint:?}");
        assert_eq!(
            (backend.closes(), backend.abandons()),
            (0, 0),
            "{endpoint:?}: the body holds the reservation while it lives"
        );

        let body = body_of(response).await;
        assert!(
            body.contains("1000") && body.ends_with("data: [DONE]\n\n"),
            "{endpoint:?}: the stream is relayed whole: {body}"
        );
        backend.await_abandons(1).await;
        assert_eq!(
            backend.estimates(),
            vec![ESTIMATED_INPUT_TOKENS],
            "{endpoint:?}"
        );
        assert!(backend.settlements().is_empty(), "{endpoint:?}");
        assert_eq!(backend.closes(), 0, "{endpoint:?}");
    }
}

/// At most 2 tokens per stream would let four fit. Above 3 each, the third would fail.
#[tokio::test]
async fn a_streamed_answer_keeps_exactly_its_estimate() {
    let worker = mock_worker().await;
    worker.answer(Endpoint::Chat.usage_body(1000, 1000));
    let (router, _dir) = router(Limiter::Tokens(3 * ESTIMATED_INPUT_TOKENS), &worker, true).await;

    for request in 1..=3 {
        let response = Endpoint::Chat.call(&router, true).await;
        assert_eq!(response.status(), StatusCode::OK, "request {request} fits");
        body_of(response).await;
    }
    let fourth = Endpoint::Chat.call(&router, true).await;
    assert_eq!(fourth.status(), StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn a_retried_request_reserves_once_and_settles_its_final_answer() {
    let worker = mock_worker().await;
    worker.answer(Endpoint::Chat.usage_body(11, 7));
    worker.fail_next(1);
    let backend = Arc::new(RecordingBackend::default());
    let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

    let response = Endpoint::Chat.call(&router, false).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(worker.requests(), 2, "the 503 was retried");
    assert_eq!(backend.estimates(), vec![ESTIMATED_INPUT_TOKENS]);
    assert_eq!(backend.settlements(), vec![usage(11, 7)]);
    assert_eq!((backend.closes(), backend.abandons()), (0, 0));
}

#[tokio::test]
async fn a_failed_request_closes_its_reservation_at_the_estimate() {
    for retries in [false, true] {
        let worker = mock_worker().await;
        worker.fail_next(usize::MAX);
        let backend = Arc::new(RecordingBackend::default());
        let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, retries).await;

        let response = Endpoint::Generate.call(&router, false).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "retries={retries}"
        );
        tokio::task::yield_now().await;
        assert_eq!(
            backend.estimates(),
            vec![ESTIMATED_INPUT_TOKENS],
            "retries={retries}"
        );
        assert!(backend.settlements().is_empty(), "retries={retries}");
        assert_eq!(
            (backend.closes(), backend.abandons()),
            (1, 0),
            "retries={retries}"
        );
    }
}

#[tokio::test]
async fn without_a_tenant_policy_requests_are_served_as_before() {
    let worker = mock_worker().await;
    worker.answer(Endpoint::Chat.usage_body(1000, 1000));
    let (router, _dir) = router(Limiter::Off, &worker, true).await;

    for stream in [false, true] {
        for _ in 0..3 {
            let response = Endpoint::Chat.call(&router, stream).await;
            assert_eq!(response.status(), StatusCode::OK, "stream={stream}");
            body_of(response).await;
        }
    }
}

#[tokio::test]
async fn an_opted_out_endpoint_never_reserves() {
    let worker = mock_worker().await;
    worker.answer(json!([{"score": 0.5, "document": "d", "index": 0}]));
    let backend = Arc::new(RecordingBackend::default());
    let (router, _dir) = router(Limiter::Recording(backend.clone()), &worker, true).await;

    let rerank = request::<RerankRequest>(json!({
        "model": MODEL, "query": PROMPT_TEXT, "documents": ["d"],
    }));
    let response = router.route_rerank(None, &tenant(), rerank, MODEL).await;
    assert_eq!(response.status(), StatusCode::OK);

    worker.answer(json!({"input_tokens": 3}));
    let count = request::<CountMessageTokensRequest>(json!({
        "model": MODEL, "messages": [{"role": "user", "content": PROMPT_TEXT}],
    }));
    let response = router
        .route_messages_count_tokens(None, &tenant(), count, MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::OK);

    assert_eq!(worker.requests(), 2, "both were dispatched");
    assert!(backend.estimates().is_empty(), "neither reserved");
}

/// One model, known length, retries off and no need for text otherwise allow unread streaming.
#[tokio::test]
async fn the_app_does_not_stream_a_request_past_the_tenant_budget() {
    let worker = mock_worker().await;
    worker.answer(Endpoint::Chat.usage_body(1, 1));
    let (ctx, _dir) = context(Limiter::Tokens(1), &worker, false).await;
    let router = Arc::new(HttpRouter::new(&ctx).await.unwrap());
    let app = create_test_app_with_context(router, ctx);

    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
    })
    .to_string();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .header("content-length", body.len())
        .body(Body::from(body))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(worker.requests(), 0);
}
