//! Direct `RouterTrait` calls bypass HTTP middleware. Each call must supply its own
//! `TenantRequestMeta` for the same tenant via `fresh_tenant`.
//!
//! In the six-token cases, the gateway reserves two tokens. Settling the engine's five
//! leaves one, too little for a second reservation. The estimate alone would leave four.
//! Generate and transcription settle both prompt and completion tokens, as chat does.
//!
//! Generate, Completion, embeddings, classification and transcription each meet an impossible
//! budget at the `RateLimitReserveStage`, which Chat and Messages run too. PD dispatch uses the
//! same reservation and settlement rules but is not covered here: it needs separate prefill and
//! decode workers. `model_gateway/src/routers/grpc/pipeline/tests/rate_limit_reserve.rs` drives
//! the stage alone.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use common::{
    engine_answers::{TokenSpeedAnswers, VllmAnswers},
    grpc_harness::{
        grpc_router, grpc_router_config, grpc_test_context_with_rate_limiter,
        grpc_test_context_with_tokenizer, grpc_worker, serve_canned_worker, serve_engine, Canned,
    },
    mock_mcp_server::MockMCPServer,
    scripted_tokenizer::ScriptedTokenizer,
    scripted_worker::ScriptedWorker,
};
use llm_tokenizer::{
    traits::{MediaHandling, RendererCapabilities, Tokenizer},
    MockTokenizer,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    model_card::ModelCard,
    responses::ResponsesRequest,
    transcription::{AudioFile, TranscriptionRequest},
};
use parking_lot::Mutex;
use serde_json::{json, Value};
use smg::{
    config::RouterConfig,
    middleware::TenantRequestMeta,
    rate_limit::{
        RateLimitBackend, RateLimitManager, ReserveOutcome, ReserveRequest, UsageSettlement,
    },
    routers::RouterTrait,
    tenant::TenantKey,
};
use smg_grpc_client::vllm_proto as proto;
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};
use tokio::time::timeout;
use tonic::{Request, Response, Status};
use uuid::Uuid;

use crate::common;

/// `MockTokenizer` counts only known words. Both words here count toward the reserve.
const PROMPT_TEXT: &str = "Hello world";
const ESTIMATED_INPUT_TOKENS: u32 = 2;
const MODEL: &str = "tenant-rl-test-model";

/// The canned worker's final reply reports one prompt token regardless of input
/// and exactly `output_tokens` completion tokens.
async fn start_mock_grpc_worker(output_tokens: u32) -> u16 {
    serve_canned_worker(Canned {
        model: MODEL,
        gen_delay: Duration::ZERO,
        output_tokens,
    })
    .await
}

/// `Tokens` and `Requests` isolate one per-minute limit by keeping the other out of reach.
/// `KeptRequests` tests the request budget with [`KeepingBackend`] instead of the in-memory policy.
#[derive(Clone, Copy)]
enum Budget {
    Tokens(u32),
    Requests(u32),
    KeptRequests(u32),
}

impl Budget {
    fn policy_yaml(self) -> Option<String> {
        let (tokens_per_minute, requests_per_minute) = match self {
            Budget::Tokens(tokens) => (tokens, 1000),
            Budget::Requests(requests) => (1_000_000, requests),
            Budget::KeptRequests(_) => return None,
        };
        Some(format!(
            "default_policy:\n  tokens_per_minute: {tokens_per_minute}\n  \
             requests_per_minute: {requests_per_minute}\n"
        ))
    }

    fn rate_limit_manager(self) -> Option<Arc<RateLimitManager>> {
        match self {
            Budget::KeptRequests(requests) => Some(Arc::new(RateLimitManager::new(Arc::new(
                KeepingBackend::new(requests),
            )))),
            Budget::Tokens(_) | Budget::Requests(_) => None,
        }
    }
}

/// Model durable idempotency. Repeated charge IDs are admitted without another debit,
/// even after settlement, close or abandonment.
struct KeepingBackend {
    requests: u32,
    seen: Mutex<HashSet<Uuid>>,
    taken: Mutex<HashMap<String, u32>>,
}

impl KeepingBackend {
    fn new(requests: u32) -> Self {
        Self {
            requests,
            seen: Mutex::default(),
            taken: Mutex::default(),
        }
    }
}

#[async_trait]
impl RateLimitBackend for KeepingBackend {
    async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
        if !self.seen.lock().insert(request.request_charge_id) {
            return ReserveOutcome::Admitted;
        }
        let mut taken = self.taken.lock();
        let count = taken
            .entry(request.tenant_key.as_str().to_string())
            .or_insert(0);
        if *count >= self.requests {
            return ReserveOutcome::Denied {
                retry_after_secs: 60,
            };
        }
        *count += 1;
        ReserveOutcome::Admitted
    }

    async fn settle_success(&self, _request_charge_id: Uuid, _usage: UsageSettlement) {}

    async fn close_reserved_only(&self, _request_charge_id: Uuid) {}

    async fn abandon(&self, _request_charge_id: Uuid) {}
}

/// Keep the temporary directory alive through router construction, which reads the
/// in-memory policy YAML synchronously.
#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn router_config(budget: Option<Budget>) -> (RouterConfig, Option<tempfile::TempDir>) {
    let mut builder = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .request_timeout_secs(60)
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60);

    let dir = if let Some(yaml) = budget.and_then(Budget::policy_yaml) {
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
    (builder.build_unchecked(), dir)
}

async fn build_router_over(
    budget: Option<Budget>,
    worker: Arc<dyn Worker>,
    model: &str,
    tokenizer: Arc<dyn Tokenizer>,
) -> (Box<dyn RouterTrait>, Option<tempfile::TempDir>) {
    let (config, dir) = router_config(budget);
    let app_context = grpc_test_context_with_tokenizer(config, model, tokenizer).await;
    (grpc_router(&app_context, vec![worker]).await, dir)
}

async fn build_router(
    budget: Option<Budget>,
    grpc_port: u16,
) -> (Box<dyn RouterTrait>, Option<tempfile::TempDir>) {
    let worker = grpc_worker(
        grpc_port,
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        ModelCard::new(MODEL),
    )
    .build();
    build_router_over(
        budget,
        Arc::new(worker),
        MODEL,
        Arc::new(MockTokenizer::new()),
    )
    .await
}

fn generate_request() -> GenerateRequest {
    generate_request_for(MODEL, PROMPT_TEXT)
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn generate_request_for(model: &str, text: &str) -> GenerateRequest {
    serde_json::from_value(json!({
        "model": model,
        "text": text,
        "stream": false,
    }))
    .unwrap()
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn completion_request() -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "prompt": PROMPT_TEXT,
        "stream": false,
    }))
    .unwrap()
}

fn fresh_tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("integration-test-tenant"))
}

/// A fresh bucket starts full, so a denial with a finite wait requires a prior debit.
#[tokio::test]
async fn denial_returns_429_with_retry_after() {
    let grpc_port = start_mock_grpc_worker(4).await;
    let (router, _dir) = build_router(Some(Budget::Tokens(6)), grpc_port).await;
    let request = generate_request();

    let first = router
        .route_generate(None, &fresh_tenant(), request.clone(), MODEL)
        .await;
    assert_eq!(first.status(), http::StatusCode::OK);

    let second = router
        .route_generate(None, &fresh_tenant(), request, MODEL)
        .await;
    assert_eq!(second.status(), http::StatusCode::TOO_MANY_REQUESTS);
    assert!(
        second.headers().get(http::header::RETRY_AFTER).is_some(),
        "a finite-wait denial must carry Retry-After"
    );
}

/// If the estimate exceeds capacity, the backend's `u64::MAX` means no wait can help.
#[tokio::test]
async fn impossible_request_denies_without_retry_after() {
    let grpc_port = start_mock_grpc_worker(4).await;
    let (router, _dir) = build_router(Some(Budget::Tokens(1)), grpc_port).await;

    let request = generate_request();
    let response = router
        .route_generate(None, &fresh_tenant(), request, MODEL)
        .await;

    assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
    assert!(
        response.headers().get(http::header::RETRY_AFTER).is_none(),
        "an impossible request's 'never' sentinel must not leak into Retry-After"
    );
}

#[tokio::test]
async fn non_streaming_settle_uses_real_usage_not_just_the_estimate() {
    const OUTPUT_TOKENS: u32 = 4;
    let grpc_port = start_mock_grpc_worker(OUTPUT_TOKENS).await;
    let (router, _dir) = build_router(Some(Budget::Tokens(6)), grpc_port).await;

    let request = generate_request();

    let first = router
        .route_generate(None, &fresh_tenant(), request.clone(), MODEL)
        .await;
    assert_eq!(
        first.status(),
        http::StatusCode::OK,
        "first request should be admitted and dispatched successfully"
    );

    let second = router
        .route_generate(None, &fresh_tenant(), request, MODEL)
        .await;
    assert_eq!(
        second.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "second request should be denied -- only true if settle used real \
         usage (1 + {OUTPUT_TOKENS} completion) rather than leaving only the \
         {ESTIMATED_INPUT_TOKENS}-token reserve estimate debited"
    );
}

#[tokio::test]
async fn feature_disabled_is_a_no_op() {
    let grpc_port = start_mock_grpc_worker(4).await;
    let (router, _dir) = build_router(None, grpc_port).await;

    let request = generate_request();
    let response = router
        .route_generate(None, &fresh_tenant(), request, MODEL)
        .await;

    assert_eq!(response.status(), http::StatusCode::OK);
}

#[tokio::test]
async fn completion_denial_reaches_the_client() {
    let grpc_port = start_mock_grpc_worker(4).await;
    let (router, _dir) = build_router(Some(Budget::Tokens(1)), grpc_port).await;

    let request = completion_request();
    let response = router
        .route_completion(None, &fresh_tenant(), request, MODEL)
        .await;

    assert_eq!(
        response.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "RateLimitReserveStage must be reachable through route_completion, not just route_generate"
    );
}

// Successful embeddings and classification settle only the engine's reported prompt tokens.

#[derive(Clone)]
struct EmbedEngine {
    prompt_tokens: u32,
    fail: bool,
}

#[tonic::async_trait]
impl VllmAnswers for EmbedEngine {
    async fn embed(
        &self,
        _request: Request<proto::EmbedRequest>,
    ) -> Result<Response<proto::EmbedResponse>, Status> {
        if self.fail {
            return Err(Status::internal("embed-test induced engine failure"));
        }
        Ok(Response::new(proto::EmbedResponse {
            embedding: vec![0.25, 0.75],
            prompt_tokens: self.prompt_tokens,
            embedding_dim: 2,
        }))
    }
}

async fn build_embed_router(
    budget: Option<Budget>,
    engine: EmbedEngine,
) -> (Box<dyn RouterTrait>, Option<tempfile::TempDir>) {
    let port = serve_engine(engine.into_server()).await;
    let worker = grpc_worker(
        port,
        WorkerType::Regular,
        RuntimeType::Vllm,
        ModelCard::new(MODEL),
    )
    .build();
    build_router_over(
        budget,
        Arc::new(worker),
        MODEL,
        Arc::new(MockTokenizer::new()),
    )
    .await
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn embeddings_request() -> EmbeddingRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "input": PROMPT_TEXT,
    }))
    .unwrap()
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn classify_request() -> ClassifyRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "input": PROMPT_TEXT,
    }))
    .unwrap()
}

/// The name must select the transcription family, which sends a chat-shaped generation.
const ASR_MODEL: &str = "qwen3-asr-tenant-rl-test-model";

/// With `TemplateText`, the mock skips media processing and counts only the caller's prompt.
/// Map the canned token IDs (100 and up) to words so the transcript decodes to text.
async fn build_transcription_router(
    budget: Option<Budget>,
    output_tokens: u32,
) -> (Box<dyn RouterTrait>, Option<tempfile::TempDir>) {
    let port = serve_canned_worker(Canned {
        model: ASR_MODEL,
        gen_delay: Duration::ZERO,
        output_tokens,
    })
    .await;
    let worker = grpc_worker(
        port,
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        ModelCard::new(ASR_MODEL),
    )
    .build();
    let tokenizer = MockTokenizer::new()
        .with_renderer_capabilities(RendererCapabilities {
            media_handling: MediaHandling::TemplateText,
            ..RendererCapabilities::default()
        })
        .with_tokens(&[
            ("spoken", 100),
            ("words", 101),
            ("heard", 102),
            ("here", 103),
        ]);
    build_router_over(budget, Arc::new(worker), ASR_MODEL, Arc::new(tokenizer)).await
}

async fn status_and_body(response: axum::response::Response) -> (http::StatusCode, String) {
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap_or_default();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn transcribe(router: &dyn RouterTrait) -> axum::response::Response {
    let request = TranscriptionRequest {
        model: ASR_MODEL.to_string(),
        prompt: Some(PROMPT_TEXT.to_string()),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: bytes::Bytes::from_static(b"not real audio"),
        file_name: "clip.wav".to_string(),
        content_type: Some("audio/wav".to_string()),
    };
    router
        .route_audio_transcriptions(None, &fresh_tenant(), &request, audio, ASR_MODEL)
        .await
}

#[tokio::test]
async fn embeddings_denial_reaches_the_client() {
    let (router, _dir) = build_embed_router(
        Some(Budget::Tokens(1)),
        EmbedEngine {
            prompt_tokens: 1,
            fail: false,
        },
    )
    .await;

    let response = router
        .route_embeddings(None, &fresh_tenant(), embeddings_request(), MODEL)
        .await;
    assert_eq!(
        response.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "RateLimitReserveStage must be reachable through route_embeddings"
    );
}

#[tokio::test]
async fn classify_denial_reaches_the_client() {
    let (router, _dir) = build_embed_router(
        Some(Budget::Tokens(1)),
        EmbedEngine {
            prompt_tokens: 1,
            fail: false,
        },
    )
    .await;

    let response = router
        .route_classify(None, &fresh_tenant(), classify_request(), MODEL)
        .await;
    assert_eq!(
        response.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "RateLimitReserveStage must be reachable through route_classify"
    );
}

#[tokio::test]
async fn transcription_denial_reaches_the_client() {
    let (router, _dir) = build_transcription_router(Some(Budget::Tokens(1)), 4).await;

    let response = transcribe(router.as_ref()).await;
    assert_eq!(
        response.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "RateLimitReserveStage must be reachable through route_audio_transcriptions"
    );
}

#[tokio::test]
async fn embeddings_settle_the_engine_prompt_count() {
    let (router, _dir) = build_embed_router(
        Some(Budget::Tokens(6)),
        EmbedEngine {
            prompt_tokens: 5,
            fail: false,
        },
    )
    .await;

    let first = router
        .route_embeddings(None, &fresh_tenant(), embeddings_request(), MODEL)
        .await;
    assert_eq!(first.status(), http::StatusCode::OK);

    let second = router
        .route_embeddings(None, &fresh_tenant(), embeddings_request(), MODEL)
        .await;
    assert_eq!(
        second.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "the first answer's 5 prompt tokens must have been settled, not the 2-token estimate"
    );
}

#[tokio::test]
async fn classify_settles_the_engine_prompt_count() {
    let (router, _dir) = build_embed_router(
        Some(Budget::Tokens(6)),
        EmbedEngine {
            prompt_tokens: 5,
            fail: false,
        },
    )
    .await;

    let first = router
        .route_classify(None, &fresh_tenant(), classify_request(), MODEL)
        .await;
    assert_eq!(first.status(), http::StatusCode::OK);

    let second = router
        .route_classify(None, &fresh_tenant(), classify_request(), MODEL)
        .await;
    assert_eq!(
        second.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "the first answer's 5 prompt tokens must have been settled, not the 2-token estimate"
    );
}

#[tokio::test]
async fn transcription_settles_the_engine_counts() {
    let (router, _dir) = build_transcription_router(Some(Budget::Tokens(6)), 4).await;

    let (status, body) = status_and_body(transcribe(router.as_ref()).await).await;
    assert_eq!(status, http::StatusCode::OK, "{body}");

    let second = transcribe(router.as_ref()).await;
    assert_eq!(
        second.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "the transcript's 1 + 4 tokens must have been settled, not the 2-token estimate"
    );
}

/// As in chat, an engine error closes the reservation unsettled. A refund would admit request two.
#[tokio::test]
async fn a_failed_embeddings_request_keeps_its_reservation_debit() {
    let (router, _dir) = build_embed_router(
        Some(Budget::Tokens(3)),
        EmbedEngine {
            prompt_tokens: 1,
            fail: true,
        },
    )
    .await;

    let first = router
        .route_embeddings(None, &fresh_tenant(), embeddings_request(), MODEL)
        .await;
    assert!(
        first.status().is_server_error(),
        "the engine's failure reaches the client, got {}",
        first.status()
    );

    let second = router
        .route_embeddings(None, &fresh_tenant(), embeddings_request(), MODEL)
        .await;
    assert_eq!(
        second.status(),
        http::StatusCode::TOO_MANY_REQUESTS,
        "a failed request's reservation keeps its debit"
    );
}

// Each Responses iteration draws on the same tenant budget as chat, streamed or not.

/// The mock `role: content` template adds no known words to the two-token prompt.
#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn chat_request() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "stream": false,
    }))
    .unwrap()
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn responses_request(model: &str, stream: bool, tools: Value) -> ResponsesRequest {
    serde_json::from_value(json!({
        "model": model,
        "input": PROMPT_TEXT,
        "stream": stream,
        "store": false,
        "max_output_tokens": 16,
        "tools": tools,
    }))
    .unwrap()
}

/// For streamed replies, check the full SSE body for the final answer.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn responses(
    router: &dyn RouterTrait,
    request: ResponsesRequest,
    model: &str,
) -> (http::StatusCode, String) {
    let response = timeout(
        Duration::from_secs(30),
        router.route_responses(None, &fresh_tenant(), request, model),
    )
    .await
    .expect("the Responses request answers");
    status_and_body(response).await
}

const TOOL_LOOP_MODEL: &str = "tenant-rl-tool-loop-model";

const FINAL_ANSWER: &str = "Final answer after tools";

/// The probe must reserve 12 tokens under the mock vocabulary.
const PROBE_TEXT: &str = "Hello world Hello world Hello world Hello world Hello world Hello world";

/// With MCP tools, the scripted engine's tokens decode to one `brave_web_search` call,
/// then to [`FINAL_ANSWER`] once the result is in the prompt. Each generation reports
/// one prompt token and `output_tokens` completion tokens. The caller must stop the MCP server.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn build_tool_loop_router(
    budget: Option<Budget>,
    output_tokens: u32,
) -> (
    Box<dyn RouterTrait>,
    Option<tempfile::TempDir>,
    MockMCPServer,
) {
    let port = serve_engine(
        ScriptedWorker {
            output_tokens,
            finish_reasons: vec!["stop"],
            generation: Default::default(),
            requests: Default::default(),
        }
        .into_server(),
    )
    .await;
    let worker = grpc_worker(
        port,
        WorkerType::Regular,
        RuntimeType::TokenSpeed,
        ModelCard::new(TOOL_LOOP_MODEL),
    )
    .build();
    let tokenizer = ScriptedTokenizer::new(
        "<tool_call>\n{\"name\":\"brave_web_search\",\"arguments\":{\"query\":\"Hello world\"}}\n</tool_call>",
    )
    .with_final_answer(1, FINAL_ANSWER);
    let (mut config, dir) = router_config(budget);
    config.tool_call_parser = Some("qwen3".into());
    let app_context = match budget.and_then(Budget::rate_limit_manager) {
        Some(manager) => {
            grpc_test_context_with_rate_limiter(
                config,
                TOOL_LOOP_MODEL,
                Arc::new(tokenizer),
                manager,
            )
            .await
        }
        None => {
            grpc_test_context_with_tokenizer(config, TOOL_LOOP_MODEL, Arc::new(tokenizer)).await
        }
    };
    let router = grpc_router(&app_context, vec![Arc::new(worker)]).await;
    let mcp = MockMCPServer::start()
        .await
        .expect("the mock MCP server starts");
    (router, dir, mcp)
}

fn mcp_tools(mcp: &MockMCPServer) -> Value {
    json!([{
        "type": "mcp",
        "server_label": "test-tools",
        "server_url": mcp.url(),
        "require_approval": "never",
    }])
}

#[tokio::test]
async fn responses_take_the_tenant_request_budget_as_chat_does() {
    for stream in [false, true] {
        let grpc_port = start_mock_grpc_worker(4).await;
        let (router, _dir) = build_router(Some(Budget::Requests(2)), grpc_port).await;

        for _ in 0..2 {
            let response = router
                .route_chat(None, &fresh_tenant(), Arc::new(chat_request()), MODEL)
                .await;
            assert_eq!(response.status(), http::StatusCode::OK);
        }

        let request = responses_request(MODEL, stream, json!([]));
        let response = timeout(
            Duration::from_secs(30),
            router.route_responses(None, &fresh_tenant(), request, MODEL),
        )
        .await
        .unwrap_or_else(|_| panic!("stream={stream}: the Responses request answers"));
        assert_eq!(
            response.status(),
            http::StatusCode::TOO_MANY_REQUESTS,
            "stream={stream}: the third request of a budget of two is refused on the Responses path too"
        );
        assert!(
            response.headers().get(http::header::RETRY_AFTER).is_some(),
            "stream={stream}: a finite-wait denial carries Retry-After"
        );
    }
}

#[tokio::test]
async fn a_responses_tool_loop_reserves_once_per_iteration() {
    for stream in [false, true] {
        for (budget, probe_status) in [
            (2, http::StatusCode::TOO_MANY_REQUESTS),
            (3, http::StatusCode::OK),
        ] {
            let (router, _dir, mut mcp) =
                build_tool_loop_router(Some(Budget::Requests(budget)), 2).await;
            let (status, body) = responses(
                router.as_ref(),
                responses_request(TOOL_LOOP_MODEL, stream, mcp_tools(&mcp)),
                TOOL_LOOP_MODEL,
            )
            .await;
            mcp.stop().await;
            assert_eq!(
                status,
                http::StatusCode::OK,
                "stream={stream} budget={budget}: {body}"
            );
            assert!(
                body.contains(FINAL_ANSWER),
                "stream={stream} budget={budget}: the loop ran to its answer: {body}"
            );

            let probe = router
                .route_generate(
                    None,
                    &fresh_tenant(),
                    generate_request_for(TOOL_LOOP_MODEL, PROMPT_TEXT),
                    TOOL_LOOP_MODEL,
                )
                .await;
            assert_eq!(
                probe.status(),
                probe_status,
                "stream={stream} budget={budget}: the loop's two iterations took two of the budget's requests"
            );
        }
    }
}

/// With [`KeepingBackend`], reusing the ID would make iteration two free and let the probe fit.
#[tokio::test]
async fn a_responses_tool_loop_reserves_under_a_charge_id_per_iteration() {
    for stream in [false, true] {
        let (router, _dir, mut mcp) =
            build_tool_loop_router(Some(Budget::KeptRequests(2)), 2).await;
        let (status, body) = responses(
            router.as_ref(),
            responses_request(TOOL_LOOP_MODEL, stream, mcp_tools(&mcp)),
            TOOL_LOOP_MODEL,
        )
        .await;
        mcp.stop().await;
        assert_eq!(status, http::StatusCode::OK, "stream={stream}: {body}");
        assert!(
            body.contains(FINAL_ANSWER),
            "stream={stream}: the loop ran to its answer: {body}"
        );

        let probe = router
            .route_generate(
                None,
                &fresh_tenant(),
                generate_request_for(TOOL_LOOP_MODEL, PROMPT_TEXT),
                TOOL_LOOP_MODEL,
            )
            .await;
        assert_eq!(
            probe.status(),
            http::StatusCode::TOO_MANY_REQUESTS,
            "stream={stream}: the loop's two iterations took two of the budget's requests, each under its own charge id"
        );
    }
}

/// The probe would fit if either iteration skipped its debit or paid only its two-token estimate.
#[tokio::test]
async fn a_responses_tool_loop_settles_each_iteration_with_the_engine_counts() {
    for stream in [false, true] {
        let (router, _dir, mut mcp) = build_tool_loop_router(Some(Budget::Tokens(44)), 20).await;
        let (status, body) = responses(
            router.as_ref(),
            responses_request(TOOL_LOOP_MODEL, stream, mcp_tools(&mcp)),
            TOOL_LOOP_MODEL,
        )
        .await;
        mcp.stop().await;
        assert_eq!(status, http::StatusCode::OK, "stream={stream}: {body}");
        assert!(
            body.contains(FINAL_ANSWER),
            "stream={stream}: the loop ran to its answer: {body}"
        );

        let probe = router
            .route_generate(
                None,
                &fresh_tenant(),
                generate_request_for(TOOL_LOOP_MODEL, PROBE_TEXT),
                TOOL_LOOP_MODEL,
            )
            .await;
        assert_eq!(
            probe.status(),
            http::StatusCode::TOO_MANY_REQUESTS,
            "stream={stream}: 2 of 44 tokens are left once both iterations settled 1 + 20"
        );
    }

    let (router, _dir, mut mcp) = build_tool_loop_router(Some(Budget::Tokens(44)), 20).await;
    mcp.stop().await;
    let first = router
        .route_generate(
            None,
            &fresh_tenant(),
            generate_request_for(TOOL_LOOP_MODEL, PROMPT_TEXT),
            TOOL_LOOP_MODEL,
        )
        .await;
    assert_eq!(first.status(), http::StatusCode::OK);
    let probe = router
        .route_generate(
            None,
            &fresh_tenant(),
            generate_request_for(TOOL_LOOP_MODEL, PROBE_TEXT),
            TOOL_LOOP_MODEL,
        )
        .await;
    assert_eq!(
        probe.status(),
        http::StatusCode::OK,
        "23 of 44 tokens are left after one settled generation"
    );
}

#[tokio::test]
async fn responses_without_a_tenant_policy_are_unchanged() {
    for stream in [false, true] {
        let grpc_port = start_mock_grpc_worker(4).await;
        let (router, _dir) = build_router(None, grpc_port).await;
        let (status, body) = responses(
            router.as_ref(),
            responses_request(MODEL, stream, json!([])),
            MODEL,
        )
        .await;
        assert_eq!(status, http::StatusCode::OK, "stream={stream}: {body}");

        let (router, _dir, mut mcp) = build_tool_loop_router(None, 2).await;
        let (status, body) = responses(
            router.as_ref(),
            responses_request(TOOL_LOOP_MODEL, stream, mcp_tools(&mcp)),
            TOOL_LOOP_MODEL,
        )
        .await;
        mcp.stop().await;
        assert_eq!(status, http::StatusCode::OK, "stream={stream}: {body}");
        assert!(
            body.contains(FINAL_ANSWER),
            "stream={stream}: the loop ran to its answer: {body}"
        );
    }
}
