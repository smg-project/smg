use std::{
    fs,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
        Arc,
    },
    time::{Duration, Instant},
};

use axum::{http::StatusCode, response::IntoResponse};
use http::header::{HeaderValue, RETRY_AFTER};
use llm_tokenizer::factory;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::json;
use smg_grpc_client::{common_proto as common, tokenspeed_proto as ts};
use smg_worker::{
    identity::basic::{BasicWorker, ConnectionMode, RuntimeType},
    jobs::WorkerJobAsker,
    workflow::WorkerKind,
};
use tokio::sync::oneshot;
use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};
use ts::token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer};
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::*;
use crate::{
    config::{
        test_support::{epd_routing_mode, pd_routing_mode, regular_routing_mode},
        GroupedDpSticky, RoutingMode,
    },
    rate_limit::{
        RateLimitBackend, ReserveOutcome, ReserveRequest, SharedReservationHandle, UsageSettlement,
    },
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        common::stages::RateLimitOutcome,
        test_engine::serve_on_loopback,
        testing::{
            grpc_config, grpc_ctx, grpc_ctx_from, grpc_ctx_over_stores, grpc_ctx_with_tool_parser,
            mcp_orchestrator, unreadable_model_dir,
        },
    },
    tenant::TenantKey,
    workflow::{
        create_worker_workflow_data, steps::local::SubmitTokenizerJobStep, JobQueue,
        JobQueueConfig, TokenizerLoadFailure, WorkerRegistrationMode, WorkerSpec,
        WorkerWorkflowData, WorkflowEngines,
    },
};

/// A mode that does not serve an endpoint refuses it with the JSON error
/// object under the endpoint's code, as the router trait's default does.
#[tokio::test]
async fn a_mode_without_the_endpoint_refuses_it_with_the_json_error_object() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let audio = AudioFile {
        bytes: bytes::Bytes::new(),
        file_name: "a.wav".to_owned(),
        content_type: None,
    };
    fn body<T: serde::de::DeserializeOwned>(json: serde_json::Value) -> T {
        serde_json::from_value(json).expect("a request body")
    }
    let answers = [
        (
            router
                .route_embeddings(
                    None,
                    &tenant_meta,
                    body(serde_json::json!({"model": "m", "input": "hi"})),
                    "m",
                )
                .await,
            "embeddings_not_implemented",
        ),
        (
            router
                .route_classify(
                    None,
                    &tenant_meta,
                    body(serde_json::json!({"model": "m", "input": "hi"})),
                    "m",
                )
                .await,
            "classify_not_implemented",
        ),
        (
            router
                .route_audio_transcriptions(
                    None,
                    &tenant_meta,
                    &TranscriptionRequest::default(),
                    audio,
                    "m",
                )
                .await,
            "audio_transcriptions_not_implemented",
        ),
    ];
    for (answer, code) in answers {
        let status = answer.status();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("drain body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert_eq!(body["error"]["code"], code, "{body}");
    }
}

/// The bound on a request to a gRPC worker is opt-in: a router built from a
/// configuration that leaves `grpc_request_timeout_secs` at its default arms
/// no deadline on any of its pipelines, whatever the HTTP bound
/// `request_timeout_secs` says; one that sets it arms that bound on every
/// pipeline.
#[tokio::test]
async fn the_attempt_deadline_is_armed_only_by_grpc_request_timeout_secs() {
    let mcp_orchestrator = mcp_orchestrator().await;
    let config = grpc_config(regular_routing_mode()).build_unchecked();
    let ctx = grpc_ctx_from(&config, Arc::clone(&mcp_orchestrator));
    assert_eq!(ctx.router_config.request_timeout_secs, 60);
    assert_eq!(ctx.router_config.grpc_request_timeout_secs, 0);
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for pipeline in pipelines_of(&router) {
        assert_eq!(pipeline.request_timeout(), None);
    }

    let config = grpc_config(regular_routing_mode())
        .grpc_request_timeout_secs(30)
        .build_unchecked();
    let ctx = grpc_ctx_from(&config, mcp_orchestrator);
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    for pipeline in pipelines_of(&router) {
        assert_eq!(pipeline.request_timeout(), Some(Duration::from_secs(30)));
    }
}

/// `--grouped-dp-sticky` reaches every pipeline a regular or PD router
/// builds, so a sticky request is pinned alike on every endpoint (a PD one
/// through its bootstrap room): off by default, and the configured placement
/// when the configuration names one.
#[tokio::test]
async fn the_grouped_dp_pinning_reaches_every_pipeline() {
    let mcp_orchestrator = mcp_orchestrator().await;
    for mode in [Mode::Regular, Mode::PrefillDecode] {
        let config = grpc_config(routing_mode(mode)).build_unchecked();
        let ctx = grpc_ctx_from(&config, Arc::clone(&mcp_orchestrator));
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        for pipeline in pipelines_of(&router) {
            assert_eq!(
                pipeline.grouped_dp_sticky(),
                GroupedDpSticky::Off,
                "{mode:?}"
            );
        }

        let config = grpc_config(routing_mode(mode))
            .grouped_dp_sticky(GroupedDpSticky::Hash)
            .build_unchecked();
        let ctx = grpc_ctx_from(&config, Arc::clone(&mcp_orchestrator));
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        for pipeline in pipelines_of(&router) {
            assert_eq!(
                pipeline.grouped_dp_sticky(),
                GroupedDpSticky::Hash,
                "{mode:?}"
            );
        }
    }
}

/// Every pipeline `router` built: the three of every mode and the optional
/// ones its mode serves.
fn pipelines_of(router: &GrpcRouter) -> Vec<&RequestPipeline> {
    [
        Some(&router.pipeline),
        Some(&router.messages_pipeline),
        Some(&router.completion_pipeline),
        router.embedding_pipeline.as_ref(),
        router.classify_pipeline.as_ref(),
        router.decisions_pipeline.as_ref(),
        router.transcription_pipeline.as_ref(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn responses_request(model: &str) -> ResponsesRequest {
    serde_json::from_value(json!({"model": model, "input": "hi"})).expect("responses request")
}

fn count_request(model: &str) -> CountMessageTokensRequest {
    serde_json::from_value(json!({
        "model": model, "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("count request")
}

/// count_tokens is the router's own answer, from the registry's
/// tokenizer: the rendered prompt's token count for a served model (here
/// a renderer that encodes itself hands back three ids), the 404
/// model_not_found for a model nobody serves. No worker takes part.
#[tokio::test]
async fn count_tokens_is_answered_from_the_tokenizer() {
    let (_ctx, router) = regular_router_over_m(None, None).await;
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).expect("json"),
        json!({"input_tokens": 3})
    );

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("nope"), "nope")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "model_not_found"
    );
}

/// count_tokens shares the Messages preparation refusals: an image block
/// to a model whose only worker runs an engine without image input in the
/// capability matrix is refused with the sentence `/v1/messages` gives,
/// instead of counted, before any media is fetched; to an engine that
/// takes images the count goes on into media resolution (here, to the
/// config lookup the test's model directory cannot satisfy: the
/// deployment's fault, answered in the server's class).
#[tokio::test]
async fn count_tokens_refuses_media_no_worker_of_the_model_takes() {
    let model_dir = unreadable_model_dir();
    for (runtime, status, code, message) in [
        (
            RuntimeType::Mlx,
            StatusCode::BAD_REQUEST,
            "multimodal_not_supported",
            Some("backend mlx does not support image inputs"),
        ),
        (
            RuntimeType::Sglang,
            StatusCode::INTERNAL_SERVER_ERROR,
            "multimodal_processing_failed",
            None,
        ),
    ] {
        let (_ctx, router) = regular_router_over_m(Some(runtime), Some(model_dir.path())).await;
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What colour is this pixel?"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="
                }}
            ]}]
        }))
        .expect("count request");

        let response = router
            .route_messages_count_tokens(None, &tenant_meta, request, "m")
            .await;
        assert_eq!(response.status(), status, "{runtime}");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            code,
            "{runtime}"
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json error body");
        assert_eq!(body["error"]["code"], code, "{runtime}: {body}");
        if let Some(message) = message {
            assert_eq!(body["error"]["message"], message, "{runtime}: {body}");
        }
    }
}

/// The rule that refuses images for a model without a vision encoder judges
/// the workers the router's mode sends a request's pixels to, and the router
/// tells it its mode. One fleet, a prefill and a decode worker of `m` that
/// both run without the encoder, under two routers: the prefill/decode
/// router refuses an image block, since its prefill side would take the
/// pixels; the encode/prefill/decode router does not, since its encode
/// workers would and none is registered, so the count goes on past the rule.
#[tokio::test]
async fn count_tokens_judges_the_workers_the_routers_mode_sends_the_pixels_to() {
    let model_dir = unreadable_model_dir();
    for (mode, refused) in [
        (Mode::PrefillDecode, true),
        (Mode::EncodePrefillDecode, false),
    ] {
        let ctx = grpc_ctx(routing_mode(mode)).await;
        let source = model_dir.path().to_str().expect("utf-8 path");
        let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
            llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![11, 12, 13]),
        );
        ctx.tokenizer_registry
            .load("m", "m", source, || async move { Ok(tokenizer) })
            .await
            .expect("register the tokenizer");
        for (url, worker_type) in [
            ("grpc://127.0.0.1:30001", WorkerType::Prefill),
            ("grpc://127.0.0.1:30002", WorkerType::Decode),
        ] {
            let worker = BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("m"))
                .label(smg_worker::labels::SUPPORTS_VISION_LABEL, "false")
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            ctx.worker_registry
                .register(Arc::new(worker))
                .expect("register worker");
        }
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What colour is this pixel?"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="
                }}
            ]}]
        }))
        .expect("count request");

        let response = router
            .route_messages_count_tokens(None, &tenant_meta, request, "m")
            .await;
        let status = response.status();
        let code = error::extract_error_code_from_response(&response).to_string();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body = String::from_utf8_lossy(&bytes);
        if refused {
            assert_eq!(status, StatusCode::BAD_REQUEST, "{mode:?}: {body}");
            assert_eq!(code, "multimodal_not_supported", "{mode:?}: {body}");
            assert!(
                body.contains("none of its prefill workers accept vision input"),
                "{mode:?}: {body}"
            );
        } else {
            assert_ne!(code, "multimodal_not_supported", "{mode:?}: {body}");
            assert!(
                !body.contains("accept vision input"),
                "{mode:?}: the rule did not refuse: {body}"
            );
        }
    }
}

/// count_tokens judges media of a model without a media spec by the template
/// the count renders through, as `/v1/messages` does: the one for requests
/// with tools when the request declares tools, the default one otherwise.
#[tokio::test]
async fn count_tokens_media_without_a_spec_is_judged_by_the_template_the_count_renders_through() {
    use llm_tokenizer::{chat_template::ChatTemplateContentFormat, mock::MockTokenizer};

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for (default, with_tools) in [
        (
            ChatTemplateContentFormat::String,
            ChatTemplateContentFormat::OpenAI,
        ),
        (
            ChatTemplateContentFormat::OpenAI,
            ChatTemplateContentFormat::String,
        ),
    ] {
        let tokenizer = MockTokenizer::new()
            .with_deferred_chat_ids(vec![11, 12, 13])
            .with_content_format(default)
            .with_tool_content_format(with_tools);
        let ctx = grpc_ctx(regular_routing_mode()).await;
        ctx.worker_registry
            .register(grpc_worker_for_m_on(None))
            .expect("register worker");
        let mut router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let (_dir, components) = components_forwarding_media_of("m", Arc::new(tokenizer)).await;
        router.shared_components = components;
        for (declares_tools, format) in [(true, with_tools), (false, default)] {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What colour is this pixel?"},
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="
                    }}
                ]}]
            });
            if declares_tools {
                body["tools"] = json!([{
                    "name": "lookup", "description": "Look a thing up",
                    "input_schema": {"type": "object", "properties": {}}
                }]);
            }
            let request: CountMessageTokensRequest =
                serde_json::from_value(body).expect("count request");
            let response = router
                .route_messages_count_tokens(None, &tenant_meta, request, "m")
                .await;
            if format == ChatTemplateContentFormat::String {
                assert_eq!(
                    error::extract_error_code_from_response(&response),
                    "multimodal_not_supported",
                    "declares tools: {declares_tools}"
                );
            } else {
                assert_eq!(
                    response.status(),
                    StatusCode::OK,
                    "declares tools: {declares_tools}"
                );
            }
        }
    }
}

/// A tokenizer a removed worker left in the registry does not make its
/// model served: the count is refused as an unknown model, like every
/// other route refuses it.
#[tokio::test]
async fn count_tokens_refuses_a_model_no_worker_serves_whatever_the_tokenizer_registry_holds() {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![11, 12, 13]),
    );
    ctx.tokenizer_registry
        .load("gone", "gone", "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("gone"), "gone")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "model_not_found"
    );
}

/// A served model whose tokenizer the gateway has not registered yet
/// (the window after its worker turned healthy) is not ready: a
/// retryable 503 with a `Retry-After`, not a 500.
#[tokio::test]
async fn count_tokens_answers_not_ready_while_a_served_models_tokenizer_loads() {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    ctx.worker_registry
        .register(grpc_worker_for_m())
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_not_ready"
    );
    assert_eq!(
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );
}

/// A local gRPC worker of model `m`, as the pipeline tests register it.
fn grpc_worker_for_m() -> Arc<BasicWorker> {
    grpc_worker_for_m_on(None)
}

/// The same worker, naming its engine when a test's claim depends on it.
fn grpc_worker_for_m_on(runtime: Option<RuntimeType>) -> Arc<BasicWorker> {
    let mut builder = BasicWorkerBuilder::new("grpc://worker:30000")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some(runtime) = runtime {
        builder = builder.runtime_type(runtime);
    }
    Arc::new(builder.build())
}

/// A regular gRPC router over one local worker of model `m`, whose
/// tokenizer is the mock that answers three ids: the context the count and
/// Messages tests share. `runtime` names the worker's engine when a test's
/// claim depends on it; `model_dir` is the tokenizer's source for a test
/// whose request carries media, so the model's config lookup stays on this
/// disk.
async fn regular_router_over_m(
    runtime: Option<RuntimeType>,
    model_dir: Option<&Path>,
) -> (Arc<AppContext>, GrpcRouter) {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let source = model_dir.map_or("mock", |dir| dir.to_str().expect("utf-8 path"));
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![11, 12, 13]),
    );
    ctx.tokenizer_registry
        .load("m", "m", source, || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    ctx.worker_registry
        .register(grpc_worker_for_m_on(runtime))
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    (ctx, router)
}

/// The tokenizer-registration step's input for a local gRPC worker with
/// these labels, as the worker registration workflow hands it over.
fn tokenizer_step_input(
    ctx: &Arc<AppContext>,
    worker: &Arc<BasicWorker>,
    labels: &[(&str, &str)],
) -> WorkflowContext<WorkerWorkflowData> {
    let mut data = create_worker_workflow_data(
        WorkerSpec::new("grpc://worker:30000"),
        WorkerRegistrationMode::Upsert,
        ctx.clone(),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.actual_workers = Some(vec![worker.clone()]);
    data.final_labels = labels
        .iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

/// A served model whose worker registered without a tokenizer path (and
/// none in the router configuration) gets no tokenizer from the autoload,
/// ever: its requests are answered a 503 of its own code without a
/// `Retry-After`, not the not-ready 503 of a load in flight.
#[tokio::test]
async fn count_tokens_answers_load_failed_without_retry_after_for_a_worker_without_a_tokenizer_path(
) {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    ctx.worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&ctx),
        ))
        .ok();
    let worker = grpc_worker_for_m();
    ctx.worker_registry
        .register(worker.clone())
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let mut step = tokenizer_step_input(&ctx, &worker, &[]);
    SubmitTokenizerJobStep
        .execute(&mut step)
        .await
        .expect("the step runs");

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_load_failed"
    );
    assert!(
        response.headers().get(RETRY_AFTER).is_none(),
        "a retry changes nothing until a tokenizer registers"
    );
}

/// A one-token tokenizer (`hello`), enough for a count.
const MINIMAL_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"BPE","vocab":{"hello":0},"merges":[]}}"#;

/// A regular router over the worker of `m` under a context with a job queue
/// and workflow engines, what a tokenizer job needs, and a tenant for its
/// requests.
async fn router_with_a_job_queue() -> (
    Arc<AppContext>,
    Arc<BasicWorker>,
    GrpcRouter,
    TenantRequestMeta,
) {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    ctx.worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&ctx),
        ))
        .ok();
    ctx.workflow_engines
        .set(WorkflowEngines::new(&ctx.router_config))
        .ok();
    let worker = grpc_worker_for_m();
    ctx.worker_registry
        .register(worker.clone())
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    (ctx, worker, router, tenant_meta)
}

/// A directory holding the one-token tokenizer and a chat template, as a
/// worker's `tokenizer_path` would.
fn hello_tokenizer_dir() -> tempfile::TempDir {
    let tokenizer_dir = tempfile::tempdir().expect("tempdir");
    fs::write(
        tokenizer_dir.path().join("tokenizer.json"),
        MINIMAL_TOKENIZER_JSON,
    )
    .expect("tokenizer.json");
    fs::write(
        tokenizer_dir.path().join("tokenizer_config.json"),
        r#"{"chat_template": "hello"}"#,
    )
    .expect("tokenizer_config.json");
    tokenizer_dir
}

/// A tokenizer registered after a failed load clears the failure: here a
/// worker re-registering with a usable path (an operator's
/// `POST /v1/tokenizers` takes the same job), after which the model
/// answers again.
#[tokio::test]
async fn a_tokenizer_registered_after_a_failed_load_clears_the_failure() {
    let (ctx, worker, router, tenant_meta) = router_with_a_job_queue().await;
    assert!(ctx.tokenizer_load_failures.record(
        "m",
        TokenizerLoadFailure::Failed("Workflow failed at step load_tokenizer: boom".to_string())
    ));

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_load_failed"
    );
    assert!(response.headers().get(RETRY_AFTER).is_none());

    // The worker registers again, this time with a tokenizer to load.
    let tokenizer_dir = hello_tokenizer_dir();
    let path = tokenizer_dir.path().to_str().expect("utf-8 path");
    let mut step = tokenizer_step_input(&ctx, &worker, &[("tokenizer_path", path)]);
    SubmitTokenizerJobStep
        .execute(&mut step)
        .await
        .expect("the step runs");
    // Submitted: the model is pending again, not failed.
    assert_eq!(ctx.tokenizer_load_failures.get("m"), None);
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ctx.tokenizer_registry.contains("m") {
        assert!(Instant::now() < deadline, "the tokenizer did not register");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    // The entry the step's load registered is the worker's: the release
    // step takes it with the model's last worker.
    let id = ctx
        .tokenizer_registry
        .get_by_name("m")
        .expect("registered")
        .id;
    assert!(
        ctx.worker_loaded_tokenizers.contains(&id),
        "the entry a worker's registration loaded is the worker's"
    );

    let response = router
        .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(ctx.tokenizer_load_failures.get("m"), None);
}

/// Two registrations of one model: while worker A's tokenizer load is in
/// flight (held here on the registry's per-name lock), worker B
/// registering without a path does not turn the model's answer into a
/// final failure; the model stays not ready with its retry hint, and
/// answers once A's load ends.
#[tokio::test]
async fn a_registration_without_a_path_defers_to_the_models_load_in_flight() {
    let (ctx, worker, router, tenant_meta) = router_with_a_job_queue().await;
    let tokenizer_dir = hello_tokenizer_dir();
    let path = tokenizer_dir
        .path()
        .to_str()
        .expect("utf-8 path")
        .to_string();

    // A load of `m` held on the registry's per-name lock until the model has
    // answered: worker A's job, submitted next, waits behind it; worker B
    // registers without a path meanwhile.
    let (locked, lock_taken) = oneshot::channel();
    let (release, released) = oneshot::channel::<()>();
    let held_path = path.clone();
    let held = ctx
        .tokenizer_registry
        .load("held", "m", &path, move || async move {
            let _ = locked.send(());
            let _ = released.await;
            factory::create_tokenizer_with_chat_template(&held_path, None)
                .map_err(|e| e.to_string())
        });
    let registrations = async {
        lock_taken.await.expect("the held load takes the lock");
        let mut step = tokenizer_step_input(&ctx, &worker, &[("tokenizer_path", &path)]);
        SubmitTokenizerJobStep
            .execute(&mut step)
            .await
            .expect("the step runs");
        let mut step = tokenizer_step_input(&ctx, &worker, &[]);
        SubmitTokenizerJobStep
            .execute(&mut step)
            .await
            .expect("the step runs");
        let response = router
            .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
            .await;
        release.send(()).expect("the held load waits");
        response
    };
    let (held, response) = tokio::join!(held, registrations);
    held.expect("the held load succeeds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_not_ready",
        "a load in flight keeps the retry hint"
    );
    assert_eq!(
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let response = router
            .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
            .await;
        if response.status() == StatusCode::OK {
            break;
        }
        assert!(Instant::now() < deadline, "the model did not answer");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

fn message_request(body: serde_json::Value) -> CreateMessageRequest {
    serde_json::from_value(body).expect("message request")
}

fn sse_event(frame: &str, name: &str) -> serde_json::Value {
    let prefix = format!("event: {name}\ndata: ");
    let data = frame
        .strip_prefix(prefix.as_str())
        .unwrap_or_else(|| panic!("expected a {name} frame, got {frame:?}"));
    serde_json::from_str(data).expect("event json")
}

/// `max_tokens: 0` is the router's own answer, as the public API's: a
/// message with no content, `stop_reason: max_tokens` and the prompt's
/// token count in `usage` (the renderer hands back three ids), under the
/// id the pipeline would have given it (the client's `rid` when it sends
/// one); streamed, that message as `message_start`, then `message_delta`
/// with the stop reason and `message_stop`. No worker takes part; a
/// model nobody serves is a 404, and a prompt longer than the smallest
/// context window the model's workers advertise is the pipeline's 400.
#[tokio::test]
async fn max_tokens_zero_is_answered_with_an_empty_message() {
    let (ctx, router) = regular_router_over_m(None, None).await;
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = json!({
        "model": "m", "max_tokens": 0,
        "messages": [{"role": "user", "content": "hi"}]
    });

    let response = router
        .route_messages(
            None,
            &tenant_meta,
            Arc::new(message_request(body.clone())),
            "m",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let message: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(message["type"], "message");
    assert_eq!(message["role"], "assistant");
    assert_eq!(message["content"], json!([]));
    assert_eq!(message["stop_reason"], "max_tokens");
    assert_eq!(message["usage"]["input_tokens"], 3);
    assert_eq!(message["usage"]["output_tokens"], 0);
    assert_eq!(message["usage"]["cache_read_input_tokens"], 0);
    assert!(message["id"]
        .as_str()
        .is_some_and(|id| id.starts_with("msg_")));

    let mut with_rid = body.clone();
    with_rid["rid"] = json!("req-7");
    let response = router
        .route_messages(None, &tenant_meta, Arc::new(message_request(with_rid)), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let message: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
    assert_eq!(message["id"], "req-7");

    let mut streamed = body.clone();
    streamed["stream"] = json!(true);
    let response = router
        .route_messages(None, &tenant_meta, Arc::new(message_request(streamed)), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8");
    let frames: Vec<&str> = text.split("\n\n").filter(|f| !f.is_empty()).collect();
    assert_eq!(frames.len(), 3, "{text}");
    let start = sse_event(frames[0], "message_start");
    assert_eq!(start["message"]["content"], json!([]));
    assert_eq!(start["message"]["stop_reason"], serde_json::Value::Null);
    assert_eq!(start["message"]["usage"]["input_tokens"], 3);
    let delta = sse_event(frames[1], "message_delta");
    assert_eq!(delta["delta"]["stop_reason"], "max_tokens");
    assert_eq!(delta["usage"]["output_tokens"], 0);
    assert_eq!(delta["usage"]["input_tokens"], 3);
    assert_eq!(
        sse_event(frames[2], "message_stop"),
        json!({"type": "message_stop"})
    );

    let response = router
        .route_messages(
            None,
            &tenant_meta,
            Arc::new(message_request(json!({
                "model": "nope", "max_tokens": 0,
                "messages": [{"role": "user", "content": "hi"}]
            }))),
            "nope",
        )
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "model_not_found"
    );

    // The window check the pipeline makes after worker selection, here on
    // the smallest window the model's workers advertise: a worker whose
    // card holds the three-token prompt exactly changes nothing; one with
    // a two-token window refuses it as the pipeline would.
    let window_worker = |url: &str, context_length: u32| {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m").with_context_length(context_length))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    ctx.worker_registry
        .register(window_worker("grpc://worker-window-3:30000", 3))
        .expect("register worker");
    let response = router
        .route_messages(
            None,
            &tenant_meta,
            Arc::new(message_request(body.clone())),
            "m",
        )
        .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "a three-token prompt fits a three-token window"
    );
    ctx.worker_registry
        .register(window_worker("grpc://worker-window-2:30000", 2))
        .expect("register worker");
    let response = router
        .route_messages(None, &tenant_meta, Arc::new(message_request(body)), "m")
        .await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "context_length_exceeded"
    );
}

/// count_tokens answers a conversation that does not render as `/v1/messages`
/// answers it, under the render failure's text. The 400
/// `process_messages_failed`: where the model's template refuses the
/// conversation through its own `raise_exception`, and where the render
/// stops on a value (a second message the conversation does not have; a
/// number the template iterates over on every conversation, its own bug of a
/// kind the render cannot tell from a request's value; a macro the template
/// declares only for a conversation that opens with `hello`). A 500
/// `chat_template_render_failed`: where the failure is the template's own
/// whatever the request holds (it asks for another template).
#[tokio::test]
async fn count_tokens_tells_a_templates_own_failure_from_a_render_a_value_stops() {
    use llm_tokenizer::traits::Tokenizer as _;

    for (template, status, code, cause) in [
        (
            "{{ raise_exception('the roles must alternate') }}",
            StatusCode::BAD_REQUEST,
            "process_messages_failed",
            "the roles must alternate",
        ),
        (
            "{{ messages[1]['content'] }}",
            StatusCode::BAD_REQUEST,
            "process_messages_failed",
            "Failed to apply chat template: Failed to render template: undefined value",
        ),
        (
            "{% for part in 42 %}{{ part }}{% endfor %}",
            StatusCode::BAD_REQUEST,
            "process_messages_failed",
            "Failed to apply chat template: Failed to render template: invalid operation: ",
        ),
        (
            "{% if messages[0].content == 'hello' %}{% macro greet() %}hi there{% endmacro %}\
             {% endif %}{{ greet() }}",
            StatusCode::BAD_REQUEST,
            "process_messages_failed",
            "Failed to apply chat template: Failed to render template: unknown function: ",
        ),
        (
            "{% include 'tools.jinja' %}",
            StatusCode::INTERNAL_SERVER_ERROR,
            "chat_template_render_failed",
            "Failed to apply chat template: Failed to render template: template not found: ",
        ),
    ] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        let mut tokenizer =
            llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase)
                .expect("tokenizer");
        tokenizer
            .set_chat_template(template.to_string())
            .expect("template");
        let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(tokenizer);
        ctx.tokenizer_registry
            .load("m", "m", "mock", || async move { Ok(tokenizer) })
            .await
            .expect("register the tokenizer");
        ctx.worker_registry
            .register(grpc_worker_for_m())
            .expect("register worker");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = router
            .route_messages_count_tokens(None, &tenant_meta, count_request("m"), "m")
            .await;

        assert_eq!(response.status(), status, "{template}");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            code,
            "{template}"
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body = String::from_utf8_lossy(&bytes);
        assert!(body.contains(cause), "{template}: {body}");
    }
}

/// count_tokens and `max_tokens: 0` render `output_config.effort` as
/// `/v1/messages` renders it, as the `reasoning_effort` template kwarg:
/// the count is that of the prompt with the effort, and an effort of
/// another type is a 400 `invalid_type`.
#[tokio::test]
async fn counts_render_the_output_config_effort() {
    use llm_tokenizer::traits::Tokenizer as _;

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase)
            .expect("tokenizer");
    tokenizer
        .set_chat_template(
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }} {% endfor -%}\
             effort={{ reasoning_effort | default('') }}"
                .to_string(),
        )
        .expect("template");
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(tokenizer);
    let tokens = |text: &str| {
        tokenizer
            .encode(text, false)
            .expect("encode")
            .token_ids()
            .len()
    };
    let (unset, high) = (tokens("user: hi effort="), tokens("user: hi effort=high"));
    assert_ne!(unset, high);
    let registered = Arc::clone(&tokenizer);
    ctx.tokenizer_registry
        .load("m", "m", "mock", || async move { Ok(registered) })
        .await
        .expect("register the tokenizer");
    ctx.worker_registry
        .register(grpc_worker_for_m())
        .expect("register worker");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    for (output_config, input_tokens) in [
        (json!({"effort": "high"}), high),
        (json!({"effort": null}), unset),
    ] {
        let body = json!({
            "model": "m", "output_config": output_config,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let count = router
            .route_messages_count_tokens(
                None,
                &tenant_meta,
                serde_json::from_value(body.clone()).expect("count request"),
                "m",
            )
            .await;
        let mut message = body;
        message["max_tokens"] = json!(0);
        let empty = router
            .route_messages(None, &tenant_meta, Arc::new(message_request(message)), "m")
            .await;
        for (response, field) in [(count, "/input_tokens"), (empty, "/usage/input_tokens")] {
            assert_eq!(response.status(), StatusCode::OK, "{output_config}");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body");
            let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
            assert_eq!(
                json.pointer(field),
                Some(&json!(input_tokens)),
                "{output_config}"
            );
        }
    }
}

/// count_tokens and `max_tokens: 0` count the prompt `/v1/messages` renders,
/// tools included as it lists them: under `tool_choice: none` a DeepSeek V4
/// model's prompt lists no tool, as DeepSeek's API does
/// (`ProviderProfile::prompt_tools`), so it counts as the request without
/// tools; another model lists the tool under `none` as under `auto`.
#[tokio::test]
async fn counts_follow_the_tools_the_prompt_lists() {
    use llm_tokenizer::traits::Tokenizer as _;

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let template = "{%- if tools %}tools:{% for t in tools %} {{ t.function.name }}{% endfor %} \
                    {% endif -%}{%- for m in messages -%}{{ m.role }}: {{ m.content }} {% endfor -%}";
    for (model, url) in [
        ("deepseek-v4-pro", "grpc://deepseek:30000"),
        ("m", "grpc://m:30000"),
    ] {
        let mut tokenizer =
            llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase)
                .expect("tokenizer");
        tokenizer
            .set_chat_template(template.to_string())
            .expect("template");
        let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(tokenizer);
        ctx.tokenizer_registry
            .load(model, model, "mock", || async move { Ok(tokenizer) })
            .await
            .expect("register the tokenizer");
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        ctx.worker_registry
            .register(Arc::new(worker))
            .expect("register worker");
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let counts = |model: &'static str, tool_choice: Option<serde_json::Value>| {
        let router = &router;
        let tenant_meta = &tenant_meta;
        async move {
            let mut body = json!({
                "model": model,
                "messages": [{"role": "user", "content": "What is the weather in Paris?"}]
            });
            if let Some(tool_choice) = tool_choice {
                body["tools"] = json!([{
                    "name": "get_weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
                }]);
                body["tool_choice"] = tool_choice;
            }
            let count = router
                .route_messages_count_tokens(
                    None,
                    tenant_meta,
                    serde_json::from_value(body.clone()).expect("count request"),
                    model,
                )
                .await;
            let mut message = body;
            message["max_tokens"] = json!(0);
            let empty = router
                .route_messages(None, tenant_meta, Arc::new(message_request(message)), model)
                .await;
            let mut tokens = Vec::new();
            for (response, field) in [(count, "/input_tokens"), (empty, "/usage/input_tokens")] {
                assert_eq!(response.status(), StatusCode::OK, "{model}");
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body");
                let json: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
                tokens.push(json.pointer(field).and_then(serde_json::Value::as_u64));
            }
            assert_eq!(
                tokens[0], tokens[1],
                "{model}: count_tokens and max_tokens 0"
            );
            tokens[0].expect("a count")
        }
    };

    let (bare, none, auto) = (
        counts("deepseek-v4-pro", None).await,
        counts("deepseek-v4-pro", Some(json!({"type": "none"}))).await,
        counts("deepseek-v4-pro", Some(json!({"type": "auto"}))).await,
    );
    assert_eq!(none, bare, "DeepSeek lists no tool under none");
    assert!(auto > bare, "DeepSeek lists the tool under auto");
    let (bare, none, auto) = (
        counts("m", None).await,
        counts("m", Some(json!({"type": "none"}))).await,
        counts("m", Some(json!({"type": "auto"}))).await,
    );
    assert_eq!(
        none, auto,
        "another model lists the tool under none as under auto"
    );
    assert!(none > bare, "{none} {bare}");
}

/// A rate-limit backend that counts the reservations closed unsettled.
#[derive(Default)]
struct ClosingBackend {
    closed: AtomicUsize,
}

#[async_trait]
impl RateLimitBackend for ClosingBackend {
    async fn reserve(&self, _request: ReserveRequest<'_>) -> ReserveOutcome {
        ReserveOutcome::Admitted
    }
    async fn settle_success(&self, _request_charge_id: Uuid, _usage: UsageSettlement) {}
    async fn close_reserved_only(&self, _request_charge_id: Uuid) {
        self.closed.fetch_add(1, AtomicOrdering::SeqCst);
    }
    async fn abandon(&self, _request_charge_id: Uuid) {}
}

/// The reserved execution hands the run the canonical id, a fresh cell
/// and the model's retry config; the reservation the run made is closed
/// when the answer is not a 2xx and left to its own settlement when it is.
#[tokio::test]
async fn execute_reserved_closes_the_reservation_of_a_failed_answer() {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let override_retries = router.retry_config.max_retries + 3;
    ctx.worker_registry.set_model_retry_config(
        "canonical-model",
        RetryConfig {
            max_retries: override_retries,
            ..RetryConfig::default()
        },
        true,
    );

    for (status, closed) in [(StatusCode::INTERNAL_SERVER_ERROR, 1), (StatusCode::OK, 0)] {
        let backend = Arc::new(ClosingBackend::default());
        let handle = Arc::new(SharedReservationHandle::new(
            backend.clone() as Arc<dyn RateLimitBackend>,
            Uuid::now_v7(),
        ));
        let response = router
            .execute_reserved(
                "canonical-model".to_string(),
                |model_id, cell, retry_config| async move {
                    assert_eq!(model_id, "canonical-model");
                    assert_eq!(retry_config.max_retries, override_retries);
                    assert!(cell.peek().is_none(), "the cell starts empty");
                    cell.set_for_test(RateLimitOutcome::Admitted(handle));
                    status.into_response()
                },
            )
            .await;
        assert_eq!(response.status(), status);
        assert_eq!(
            backend.closed.load(AtomicOrdering::SeqCst),
            closed,
            "reservation closed after a {status} answer"
        );
    }
}

/// PD-mode completion must honor a per-model retry override, not the router
/// default.
#[tokio::test]
async fn pd_completion_honors_per_model_retry_override() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");

    // Router default differs from the override so the assertion is meaningful.
    let default_retries = router.retry_config.max_retries;
    let override_retries = default_retries + 7;
    let override_config = RetryConfig {
        max_retries: override_retries,
        ..RetryConfig::default()
    };
    ctx.worker_registry
        .set_model_retry_config("model-a", override_config, true);

    let resolved = router.resolve_retry_config_for_canonical("model-a");
    assert_eq!(
        resolved.max_retries, override_retries,
        "PD completion must use the per-model override, not the router default"
    );

    let fallback = router.resolve_retry_config_for_canonical("model-without-override");
    assert_eq!(fallback.max_retries, default_retries);
}

/// PD serves /v1/responses: an unknown model is rejected per-request (404),
/// not gated behind a blanket 501, and cancel reaches storage.
#[tokio::test]
async fn pd_debug_counts_include_zmq_workers() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    for (url, worker_type, mode) in [
        (
            "grpc://prefill:30000",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
        ),
        (
            "ipc:///tmp/smg-test-prefill",
            WorkerType::Prefill,
            ConnectionMode::Zmq,
        ),
        (
            "ipc:///tmp/smg-test-decode",
            WorkerType::Decode,
            ConnectionMode::Zmq,
        ),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(mode)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        ctx.worker_registry
            .register(Arc::new(worker))
            .expect("register worker");
    }

    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");
    let debug = format!("{router:?}");
    assert!(
        debug.contains("prefill_workers_count: 2"),
        "ZMQ prefill worker missing from debug counts: {debug}"
    );
    assert!(
        debug.contains("decode_workers_count: 1"),
        "ZMQ decode worker missing from debug counts: {debug}"
    );
}

#[tokio::test]
async fn pd_router_serves_responses_and_cancel() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let request = responses_request("missing-model");
    let response = router
        .route_responses(None, &tenant_meta, request.clone(), "missing-model")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);

    let cancel = router
        .cancel_response(None, &tenant_meta, "resp_missing")
        .await;
    assert_eq!(cancel.status(), StatusCode::NOT_FOUND);
}

/// EPD still 501s /v1/responses and cancel.
#[tokio::test]
async fn epd_router_501s_responses_and_cancel() {
    let ctx = grpc_ctx(epd_routing_mode()).await;
    let router = GrpcRouter::new(&ctx, Mode::EncodePrefillDecode).expect("epd router");
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let request = responses_request("missing-model");
    let response = router
        .route_responses(None, &tenant_meta, request.clone(), "missing-model")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);

    let cancel = router
        .cancel_response(None, &tenant_meta, "resp_missing")
        .await;
    assert_eq!(cancel.status(), StatusCode::NOT_IMPLEMENTED);
}

/// A Responses request addressed to an alias must reach the Responses
/// layer under the canonical model ID. That layer builds its SSE events
/// and tool-call responses from this request rather than from the pipeline
/// context, so leaving the alias here is what made the streaming and
/// tool-call paths disagree with the plain-answer path about which model
/// ran.
#[tokio::test]
async fn responses_request_is_canonical_before_the_responses_layer_sees_it() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    register_aliased_pd_workers(&ctx.worker_registry);

    let mut request = responses_request("model-alias");
    let model_id =
        canonicalize_responses_request(&ctx.worker_registry, &mut request, "model-alias");
    assert_eq!(
        request.model, "canonical-model",
        "the Responses layer must see the canonical model ID"
    );
    assert_eq!(
        model_id, "canonical-model",
        "worker selection must use the canonical model ID"
    );

    // The canonical ID is left alone, and costs no copy.
    let mut already_canonical = responses_request("canonical-model");
    let model_id = canonicalize_responses_request(
        &ctx.worker_registry,
        &mut already_canonical,
        "canonical-model",
    );
    assert_eq!(already_canonical.model, "canonical-model");
    assert!(matches!(model_id, Cow::Borrowed(_)));
}

/// A prefill and a decode worker serving `canonical-model` under the alias
/// `model-alias`.
fn register_aliased_pd_workers(registry: &WorkerRegistry) {
    for (url, worker_type) in [
        ("grpc://prefill:30000", WorkerType::Prefill),
        ("grpc://decode:30000", WorkerType::Decode),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("canonical-model").with_alias("model-alias"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        registry
            .register(Arc::new(worker))
            .expect("register worker");
    }
}

/// The helper rewrites the model id on the request it is given: the request's
/// instructions buffer keeps its address across the call, under an alias and
/// under the canonical id alike. This pins the helper alone; the caller's copy
/// of the previous tree (an `into_owned` of a borrowed body) is gone with the
/// body `Cow` itself, which the signature no longer returns.
#[tokio::test]
async fn canonicalisation_rewrites_the_owned_request_in_place() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    register_aliased_pd_workers(&ctx.worker_registry);
    for model in ["model-alias", "canonical-model"] {
        let mut request = responses_request(model);
        request.instructions = Some("the buffer whose address the pin follows".to_string());
        let before = request
            .instructions
            .as_deref()
            .expect("instructions")
            .as_ptr();
        canonicalize_responses_request(&ctx.worker_registry, &mut request, model);
        let after = request
            .instructions
            .as_deref()
            .expect("instructions")
            .as_ptr();
        assert!(
            std::ptr::eq(before, after),
            "the request sent as {model} was copied to rewrite its model id"
        );
    }
}

/// No engine behind this router applies the reasoning config's `mode`,
/// `context` or `generate_summary`, so the router clears them before the
/// Responses layer reads the request. That layer echoes the config into
/// every Response object: the non-streamed body and the stored object
/// through the response builder, the streamed terminal event as the
/// request's config is. Each then says `effort` and `summary`, what ran,
/// and a `pro` request does not read back as run in `pro` mode.
#[test]
fn the_responses_layer_sees_no_reasoning_mode_context_or_generate_summary() {
    let mut request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "think it through",
        "reasoning": {
            "effort": "high",
            "summary": "concise",
            "mode": "pro",
            "context": "all_turns",
            "generate_summary": "detailed"
        }
    }))
    .expect("responses request");
    clear_unapplied_reasoning_keys(&mut request);

    let applied = json!({"effort": "high", "summary": "concise"});
    let built = openai_protocol::responses::ResponsesResponse::builder("resp_1", "m")
        .copy_from_request(&request)
        .build();
    assert_eq!(
        serde_json::to_value(&built).expect("serialize the response")["reasoning"],
        applied,
        "the non-streamed and stored objects"
    );
    assert_eq!(
        serde_json::to_value(&request.reasoning).expect("serialize the config"),
        applied,
        "the streamed terminal event"
    );

    // A request without a reasoning config is left without one.
    let mut bare = responses_request("m");
    clear_unapplied_reasoning_keys(&mut bare);
    assert!(bare.reasoning.is_none());
}

/// A per-model retry override must survive an alias. The override is keyed
/// by canonical model ID and is read before the pipeline canonicalizes, so
/// without its own resolution an alias silently falls back to the router
/// default.
#[tokio::test]
async fn retry_override_survives_a_model_alias() {
    let ctx = grpc_ctx(pd_routing_mode()).await;
    let worker = BasicWorkerBuilder::new("grpc://decode:30000")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("canonical-model").with_alias("model-alias"))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("register worker");

    let router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");
    let default_retries = router.retry_config.max_retries;
    let override_retries = default_retries + 7;
    ctx.worker_registry.set_model_retry_config(
        "canonical-model",
        RetryConfig {
            max_retries: override_retries,
            ..RetryConfig::default()
        },
        true,
    );

    // Mirrors the real call sequence every route_*_impl uses: resolve the
    // canonical model once, then look up the retry config for it.
    let retry_config_for = |model_id: &str| {
        router.resolve_retry_config_for_canonical(&router.resolve_canonical_model_id(model_id))
    };

    assert_eq!(
        retry_config_for("canonical-model").max_retries,
        override_retries
    );
    assert_eq!(
        retry_config_for("model-alias").max_retries,
        override_retries,
        "an aliased request must get the same retry override as the canonical ID"
    );
    assert_eq!(
        retry_config_for("unrelated-model").max_retries,
        default_retries
    );
}

type OnGenerateHook = Arc<std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>>;

/// A gRPC engine on loopback that answers every generate call with
/// `output_ids`: one chunk carrying them, then the complete frame. With
/// `seen` it keeps the request it decoded; with `fail` it answers every call
/// with that status instead (a trailers-only response).
#[derive(Clone)]
struct ScriptedEngine {
    output_ids: Vec<u32>,
    seen: Option<Arc<std::sync::Mutex<Option<ts::GenerateRequest>>>>,
    fail: Option<tonic::Code>,
    on_generate: Option<OnGenerateHook>,
}

type ScriptedStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = Result<T, Status>> + Send>>;

#[tonic::async_trait]
impl TokenSpeedScheduler for ScriptedEngine {
    type GenerateStream = ScriptedStream<ts::GenerateResponse>;
    type SubscribeKvEventsStream = ScriptedStream<common::KvEventBatch>;
    type GetTokenizerStream = ScriptedStream<common::GetTokenizerChunk>;

    async fn generate(
        &self,
        request: TonicRequest<ts::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        use ts::generate_response::Response as GenResp;
        if let Some(hook) = &self.on_generate {
            if let Some(run) = hook.lock().expect("on_generate hook").take() {
                run();
            }
        }
        if let Some(code) = self.fail {
            return Err(Status::new(code, "scripted engine"));
        }
        let request = request.into_inner();
        let request_id = request.request_id.clone();
        if let Some(seen) = &self.seen {
            *seen.lock().expect("the recorded request") = Some(request);
        }
        let completion_tokens = self.output_ids.len() as u32;
        let frames = vec![
            Ok(ts::GenerateResponse {
                request_id: request_id.clone(),
                response: Some(GenResp::Chunk(ts::GenerateStreamChunk {
                    token_ids: self.output_ids.clone(),
                    prompt_tokens: 3,
                    completion_tokens,
                    index: 0,
                    ..Default::default()
                })),
            }),
            Ok(ts::GenerateResponse {
                request_id,
                response: Some(GenResp::Complete(ts::GenerateComplete {
                    output_ids: self.output_ids.clone(),
                    finish_reason: "stop".to_string(),
                    prompt_tokens: 3,
                    completion_tokens,
                    index: 0,
                    ..Default::default()
                })),
            }),
        ];
        Ok(TonicResponse::new(Box::pin(futures::stream::iter(frames))))
    }

    async fn health_check(
        &self,
        _request: TonicRequest<ts::HealthCheckRequest>,
    ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
        Ok(TonicResponse::new(ts::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: TonicRequest<ts::AbortRequest>,
    ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
        Ok(TonicResponse::new(ts::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<ts::GetModelInfoRequest>,
    ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<ts::GetServerInfoRequest>,
    ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<ts::GetLoadsRequest>,
    ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("scripted engine"))
    }
}

/// Serves a [`ScriptedEngine`] on a loopback port bound before it is handed
/// out and returns the port.
async fn spawn_engine(output_ids: Vec<u32>) -> u16 {
    let router = Server::builder().add_service(TokenSpeedSchedulerServer::new(ScriptedEngine {
        output_ids,
        seen: None,
        fail: None,
        on_generate: None,
    }));
    serve_on_loopback(router).await.0.port()
}

/// Serves a [`ScriptedEngine`] that records what it decodes (or fails every
/// call with `fail`) and returns the port.
async fn spawn_recording_engine(
    seen: Arc<std::sync::Mutex<Option<ts::GenerateRequest>>>,
    fail: Option<tonic::Code>,
) -> u16 {
    // The 1080p-class request is 25 MB; tonic's 4 MiB default would refuse it
    // at the length prefix, before the handler runs (the engine servicers and
    // the mock worker raise the same limit).
    let router = Server::builder().add_service(
        TokenSpeedSchedulerServer::new(ScriptedEngine {
            output_ids: vec![11],
            seen: Some(seen),
            fail,
            on_generate: None,
        })
        .max_decoding_message_size(64 << 20),
    );
    serve_on_loopback(router).await.0.port()
}

/// A grouped scheduler with no selected rank receives the plain client's
/// pin; a rank-expanded worker retains its existing dispatch authority.
#[tokio::test]
async fn plain_generate_forwards_dp_rank_unless_the_selected_worker_has_one() {
    for selected_rank in [None, Some(2)] {
        let ctx = grpc_ctx(regular_routing_mode()).await;
        register_tokenizer_for(&ctx, "plain-rank-model", CHAT_TEMPLATE, ("Hello", 11)).await;
        let seen = Arc::new(std::sync::Mutex::new(None));
        let port = spawn_recording_engine(Arc::clone(&seen), None).await;
        let builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("plain-rank-model"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        let builder = match selected_rank {
            Some(rank) => builder.dp_config(rank, 8),
            None => builder.zmq_engine_group(8),
        };
        ctx.worker_registry
            .register(Arc::new(builder.build()))
            .expect("register scheduler");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for stream in [false, true] {
            for rank in [None, Some(0), Some(7)] {
                let request = serde_json::from_value(json!({
                    "model": "plain-rank-model", "input_ids": [1, 2, 3],
                    "stream": stream, "data_parallel_rank": rank
                }))
                .expect("plain generate body");
                let response = router
                    .route_generate(None, &tenant, request, "plain-rank-model")
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("consume the response");
                let received = seen
                    .lock()
                    .expect("recorded request")
                    .take()
                    .expect("the scheduler received a request");
                assert_eq!(received.stream, stream);
                assert_eq!(
                    received.data_parallel_rank,
                    selected_rank.map(|rank| rank as i32).or(rank),
                    "selected={selected_rank:?}, body={rank:?}, stream={stream}"
                );
            }
        }
    }
}

/// A multimodal item with an inline tensor of `len` bytes.
fn inline_tensor_item(fill: u8, len: usize) -> ts::MultimodalItem {
    ts::MultimodalItem {
        content_hash: vec![fill; 4],
        encoder_input: Some(ts::TensorData {
            shape: vec![1, (len / 4) as u32],
            dtype: "float32".into(),
            payload: Some(ts::tensor_data::Payload::Inline(bytes::Bytes::from(
                vec![fill; len],
            ))),
        }),
        placeholder_token_id: Some(7),
        ..Default::default()
    }
}

/// A request with a 1080p-class inline tensor and a small part behind it goes
/// through the client's channel as body frames and reaches the engine as the
/// request it was; an engine that answers with a trailers-only status hands
/// the framed call that status.
#[tokio::test]
async fn a_framed_request_reaches_the_engine_as_the_request_it_was() {
    let request = ts::GenerateRequest {
        request_id: "framed-1".to_string(),
        mm_inputs: Some(ts::MultimodalInputs {
            items: vec![
                inline_tensor_item(1, 1920 * 1080 * 3 * 4),
                inline_tensor_item(2, 16),
            ],
        }),
        ..Default::default()
    };
    let seen = Arc::new(std::sync::Mutex::new(None));
    let port = spawn_recording_engine(seen.clone(), None).await;
    let client =
        smg_grpc_client::TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
            .await
            .expect("the client connects");
    let mut stream = client
        .generate_framed(request.clone())
        .await
        .expect("the framed call is accepted");
    while let Some(frame) = futures::StreamExt::next(&mut stream).await {
        frame.expect("a response frame");
    }
    assert_eq!(
        seen.lock().expect("the recorded request").as_ref(),
        Some(&request),
        "the engine decoded the request the client framed"
    );

    let port = spawn_recording_engine(
        Arc::new(std::sync::Mutex::new(None)),
        Some(tonic::Code::Unavailable),
    )
    .await;
    let client =
        smg_grpc_client::TokenSpeedSchedulerClient::connect(&format!("http://127.0.0.1:{port}"))
            .await
            .expect("the client connects");
    let error = client
        .generate_framed(request)
        .await
        .err()
        .expect("the trailers-only status");
    assert_eq!(error.code(), tonic::Code::Unavailable);
}

/// A gRPC worker of `worker_type` serving `card`'s model at `url`.
fn register_worker(ctx: &AppContext, url: &str, worker_type: WorkerType, card: ModelCard) {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(card)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("register worker");
}

/// The worker types of a mode's roles.
fn roles(mode: Mode) -> &'static [WorkerType] {
    match mode {
        Mode::Regular => &[WorkerType::Regular],
        Mode::PrefillDecode => &[WorkerType::Prefill, WorkerType::Decode],
        Mode::EncodePrefillDecode => &[WorkerType::Encode, WorkerType::Prefill, WorkerType::Decode],
    }
}

fn routing_mode(mode: Mode) -> RoutingMode {
    match mode {
        Mode::Regular => regular_routing_mode(),
        Mode::PrefillDecode => pd_routing_mode(),
        Mode::EncodePrefillDecode => epd_routing_mode(),
    }
}

/// The output the `qwen3` table reads: a thought, content and
/// one call of the declared `lookup` tool, which the engine answers as the
/// one token the tokenizer decodes into it.
const TABLE_OUTPUT: &str = "<think>plan</think>Hello <tool_call>\n\
                            {\"name\": \"lookup\", \"arguments\": {\"q\": 1}}\n</tool_call>";
const TABLE_OUTPUT_ID: u32 = 100;
/// A chat template whose generation prompt ends at the turn opener the
/// `qwen3` table replays from.
const CHAT_TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n\
                             {{ message.content }}<|im_end|>\n{% endfor %}\
                             {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

/// A tokenizer for `model`: renders `chat_template`, encodes the prompt as
/// three ids, and decodes the one id of `output` into its text.
async fn register_tokenizer_for(
    ctx: &AppContext,
    model: &str,
    chat_template: &str,
    output: (&str, u32),
) {
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new()
            .with_chat_template(chat_template)
            .expect("chat template")
            .with_deferred_chat_ids(vec![11, 12, 13])
            .with_tokens(&[output]),
    );
    ctx.tokenizer_registry
        .load(model, model, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
}

/// One chat completion for `model` through `router` under `headers`, with
/// the thought asked apart and one `lookup` tool declared: the status, the
/// `x-smg-parser` response header, and the body.
async fn chat(
    router: &GrpcRouter,
    model: &str,
    headers: &HeaderMap,
) -> (StatusCode, Option<String>, serde_json::Value) {
    chat_bearing(router, model, headers, "x-smg-parser").await
}

/// [`chat`], with the response header `named` in the parser header's place.
async fn chat_bearing(
    router: &GrpcRouter,
    model: &str,
    headers: &HeaderMap,
    named: &str,
) -> (StatusCode, Option<String>, serde_json::Value) {
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let response = router
        .route_chat(
            Some(headers),
            &tenant_meta,
            Arc::new(chat_request(model, false)),
            model,
        )
        .await;
    let status = response.status();
    let parser = response
        .headers()
        .get(named)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}));
    (status, parser, body)
}

/// The request of [`chat`] for `model`, streamed or not.
fn chat_request(model: &str, stream: bool) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model, "separate_reasoning": true, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "integer"}}}
        }}]
    }))
    .expect("chat request")
}

/// [`chat`] streamed: the status, the `x-smg-parser` response header, and
/// the stream's chunks folded into the plain answer's shape (the deltas of
/// the message joined in order, each call's name and arguments joined under
/// its index, the last finish reason), so one set of checks reads both.
async fn chat_streamed(
    router: &GrpcRouter,
    model: &str,
    headers: &HeaderMap,
) -> (StatusCode, Option<String>, serde_json::Value) {
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let response = router
        .route_chat(
            Some(headers),
            &tenant_meta,
            Arc::new(chat_request(model, true)),
            model,
        )
        .await;
    let status = response.status();
    let parser = response
        .headers()
        .get("x-smg-parser")
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let (mut thought, mut content, mut finish) = (String::new(), String::new(), json!(null));
    let mut calls: Vec<(String, String)> = Vec::new();
    for data in String::from_utf8_lossy(&bytes)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
    {
        let chunk: serde_json::Value = serde_json::from_str(data).expect("chunk json");
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        let delta = &choice["delta"];
        thought.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
        content.push_str(delta["content"].as_str().unwrap_or_default());
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().unwrap_or_default() as usize;
            if calls.len() <= index {
                calls.resize_with(index + 1, Default::default);
            }
            let function = &call["function"];
            calls[index]
                .0
                .push_str(function["name"].as_str().unwrap_or_default());
            calls[index]
                .1
                .push_str(function["arguments"].as_str().unwrap_or_default());
        }
        if !choice["finish_reason"].is_null() {
            finish = choice["finish_reason"].clone();
        }
    }
    let tool_calls: Vec<serde_json::Value> = calls
        .into_iter()
        .map(|(name, arguments)| json!({"function": {"name": name, "arguments": arguments}}))
        .collect();
    let answer = json!({"choices": [{
        "message": {"reasoning_content": thought, "content": content, "tool_calls": tool_calls},
        "finish_reason": finish,
    }]});
    (status, parser, answer)
}

/// One Responses turn for `model` through `router` under `headers`, with
/// one `lookup` tool declared, streamed or not: the status, the
/// `x-smg-parser` response header, and the body (a stream's frames as one
/// text).
async fn responses(
    router: &GrpcRouter,
    model: &str,
    headers: &HeaderMap,
    stream: bool,
) -> (StatusCode, Option<String>, String) {
    responses_bearing(router, model, headers, stream, "x-smg-parser").await
}

/// [`responses`], with the response header `named` in the parser header's
/// place.
async fn responses_bearing(
    router: &GrpcRouter,
    model: &str,
    headers: &HeaderMap,
    stream: bool,
    named: &str,
) -> (StatusCode, Option<String>, String) {
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ResponsesRequest = serde_json::from_value(json!({
        "model": model, "input": "hi", "stream": stream,
        "tools": [{"type": "function", "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "integer"}}}}]
    }))
    .expect("responses request");
    let response = router
        .route_responses(Some(headers), &tenant_meta, body, model)
        .await;
    let status = response.status();
    let parser = response
        .headers()
        .get(named)
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    (status, parser, String::from_utf8_lossy(&bytes).into_owned())
}

/// The served models of the mixed-fleet test: one the registry knows, whose
/// workers label no parser, and one it does not know, of the family whose
/// table the gateway's tool-call parser name selects.
const KNOWN_MODEL: &str = "Qwen/Qwen3-8B";
const UNKNOWN_MODEL: &str = "acme/ministral-3-14b-instruct-w4a16";
/// The unknown model's output in its family's syntax: the thought, content
/// and call of [`TABLE_OUTPUT`], as the `mistral_v13` table writes them.
const V13_OUTPUT: &str = "[THINK]plan[/THINK]Hello [TOOL_CALLS]lookup[ARGS]{\"q\": 1}";
const V13_OUTPUT_ID: u32 = 101;
/// A chat template whose generation prompt ends at the `mistral_v13`
/// table's turn opener.
const V13_CHAT_TEMPLATE: &str =
    "{% for message in messages %}[INST]{{ message.content }}[/INST]{% endfor %}";

/// One gateway serving two families under `--tool-call-parser mistral_v13`, in both modes: the fleet-wide name's
/// table reads the model the registry knows, whose workers label no parser,
/// ahead of the registry's own table, as it reads the model the registry
/// does not know; both answers carry the thought, content and call.
#[tokio::test]
async fn the_fleet_wide_names_read_a_model_the_registry_knows_ahead_of_its_table() {
    assert_eq!(
        ::symphony::formats::table_for(KNOWN_MODEL).map(|table| table.name()),
        Some("qwen3")
    );
    assert_eq!(::symphony::formats::table_for(UNKNOWN_MODEL), None);
    for mode in [Mode::Regular, Mode::PrefillDecode] {
        let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), Some("mistral_v13")).await;
        for model in [KNOWN_MODEL, UNKNOWN_MODEL] {
            register_tokenizer_for(&ctx, model, V13_CHAT_TEMPLATE, (V13_OUTPUT, V13_OUTPUT_ID))
                .await;
        }
        for worker_type in roles(mode) {
            for model in [KNOWN_MODEL, UNKNOWN_MODEL] {
                let port = spawn_engine(vec![V13_OUTPUT_ID]).await;
                register_worker(
                    &ctx,
                    &format!("grpc://127.0.0.1:{port}"),
                    *worker_type,
                    ModelCard::new(model),
                );
            }
        }
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        for model in [KNOWN_MODEL, UNKNOWN_MODEL] {
            let (status, parser, answer) = chat(&router, model, &HeaderMap::new()).await;
            assert_eq!(status, StatusCode::OK, "{mode:?} {model}: {answer}");
            assert_eq!(parser.as_deref(), None, "{mode:?} {model}: {answer}");
            let message = &answer["choices"][0]["message"];
            assert_eq!(
                message["reasoning_content"], "plan",
                "{mode:?} {model}: {answer}"
            );
            assert_eq!(
                message["content"].as_str().map(str::trim),
                Some("Hello"),
                "{mode:?} {model}: {answer}"
            );
            let call = &message["tool_calls"][0]["function"];
            assert_eq!(call["name"], "lookup", "{mode:?} {model}: {answer}");
            let arguments: serde_json::Value =
                serde_json::from_str(call["arguments"].as_str().unwrap_or_default())
                    .unwrap_or_else(|_| json!({}));
            assert_eq!(arguments["q"], 1, "{mode:?} {model}: {answer}");
            assert_eq!(
                answer["choices"][0]["finish_reason"], "tool_calls",
                "{mode:?} {model}: {answer}"
            );
        }
    }
}

/// A worker's message above the client's receive bound ends the request as
/// an upstream fault: the route answers `502`, not the `400` of a request
/// the caller got wrong.
#[tokio::test]
async fn an_answer_above_the_receive_bound_reads_502_through_the_router() {
    let ctx = grpc_ctx_with_tool_parser(routing_mode(Mode::Regular), Some("mistral_v13")).await;
    register_tokenizer_for(
        &ctx,
        KNOWN_MODEL,
        V13_CHAT_TEMPLATE,
        (V13_OUTPUT, V13_OUTPUT_ID),
    )
    .await;
    // 1.5 million ids of three bytes each: one message of 4.5 MB, above the
    // 4 MiB a client reads by default.
    let port = spawn_engine(vec![20_000; 1_500_000]).await;
    register_worker(
        &ctx,
        &format!("grpc://127.0.0.1:{port}"),
        WorkerType::Regular,
        ModelCard::new(KNOWN_MODEL),
    );
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let (status, _, answer) = chat(&router, KNOWN_MODEL, &HeaderMap::new()).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{answer}");
}

/// A served name absent from the table registry preserves ordinary content.
#[tokio::test]
async fn an_unknown_model_returns_its_content_under_symphony() {
    let unknown = "acme/unlisted-checkpoint";
    let ctx = grpc_ctx_with_tool_parser(routing_mode(Mode::Regular), None).await;
    register_tokenizer_for(
        &ctx,
        KNOWN_MODEL,
        CHAT_TEMPLATE,
        (TABLE_OUTPUT, TABLE_OUTPUT_ID),
    )
    .await;
    register_tokenizer_for(
        &ctx,
        unknown,
        V13_CHAT_TEMPLATE,
        (V13_OUTPUT, V13_OUTPUT_ID),
    )
    .await;
    for (model, output_id) in [(KNOWN_MODEL, TABLE_OUTPUT_ID), (unknown, V13_OUTPUT_ID)] {
        let port = spawn_engine(vec![output_id]).await;
        register_worker(
            &ctx,
            &format!("grpc://127.0.0.1:{port}"),
            WorkerType::Regular,
            ModelCard::new(model),
        );
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let (status, parser, answer) = chat(&router, unknown, &HeaderMap::new()).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(parser.as_deref(), None, "{answer}");
    assert_eq!(answer["choices"][0]["message"]["content"], V13_OUTPUT);
    let (status, parser, answer) = chat(&router, KNOWN_MODEL, &HeaderMap::new()).await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    assert_eq!(parser.as_deref(), None, "{answer}");
}

/// Chat and Responses omit parser-selection metadata on buffered and streamed responses.
#[tokio::test]
async fn chat_and_responses_omit_the_parser_header() {
    for mode in [Mode::Regular, Mode::PrefillDecode] {
        let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), None).await;
        register_tokenizer_for(
            &ctx,
            KNOWN_MODEL,
            CHAT_TEMPLATE,
            (TABLE_OUTPUT, TABLE_OUTPUT_ID),
        )
        .await;
        for worker_type in roles(mode) {
            let port = spawn_engine(vec![TABLE_OUTPUT_ID]).await;
            register_worker(
                &ctx,
                &format!("grpc://127.0.0.1:{port}"),
                *worker_type,
                ModelCard::new(KNOWN_MODEL),
            );
        }
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        let (status, header, answer) = chat(&router, KNOWN_MODEL, &HeaderMap::new()).await;
        assert_eq!(status, StatusCode::OK, "{answer}");
        assert!(header.is_none());
        for stream in [false, true] {
            let (status, header, answer) =
                responses(&router, KNOWN_MODEL, &HeaderMap::new(), stream).await;
            assert_eq!(status, StatusCode::OK, "{answer}");
            assert!(header.is_none());
        }
    }
}

/// The marked card selects the Responses format for buffered and streamed requests,
/// including requests with a different gateway default or the retired parser header.
#[tokio::test]
async fn a_responses_turn_of_the_model_the_cards_mark_is_read_by_its_table() {
    let mut legacy = HeaderMap::new();
    legacy.insert("x-smg-parser", HeaderValue::from_static("legacy"));
    for (tool_parser, headers) in [
        (None, HeaderMap::new()),
        (Some("plain"), HeaderMap::new()),
        (None, legacy),
    ] {
        for mode in [Mode::Regular, Mode::PrefillDecode] {
            let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), tool_parser).await;
            register_tokenizer_for(
                &ctx,
                MARKED_MODEL,
                MARKED_CHAT_TEMPLATE,
                (MARKED_OUTPUT, MARKED_OUTPUT_ID),
            )
            .await;
            for worker_type in roles(mode) {
                let port = spawn_engine(vec![MARKED_OUTPUT_ID]).await;
                register_worker(
                    &ctx,
                    &format!("grpc://127.0.0.1:{port}"),
                    *worker_type,
                    ModelCard::new(MARKED_MODEL),
                );
            }
            let router = GrpcRouter::new(&ctx, mode).expect("router");
            for stream in [false, true] {
                let (status, parser, body) =
                    responses(&router, MARKED_MODEL, &headers, stream).await;
                let case = format!("{tool_parser:?} {headers:?} {mode:?} stream={stream}: {body}");
                assert_eq!(status, StatusCode::OK, "{case}");
                assert_eq!(parser, None, "{case}");
                let response: serde_json::Value = if stream {
                    let frame = body
                        .split("\n\n")
                        .find(|frame| frame.starts_with("event: response.completed\n"))
                        .unwrap_or_else(|| panic!("no completed event: {case}"));
                    sse_event(frame, "response.completed")["response"].clone()
                } else {
                    serde_json::from_str(&body).expect("response json")
                };
                let output = response["output"].as_array().cloned().unwrap_or_default();
                let kinds: Vec<&str> = output
                    .iter()
                    .map(|item| item["type"].as_str().unwrap_or_default())
                    .collect();
                assert_eq!(kinds, ["reasoning", "function_call"], "{case}");
                assert_eq!(output[0]["content"][0]["text"], "plan", "{case}");
                assert_eq!(output[1]["name"], "lookup", "{case}");
                let arguments: serde_json::Value =
                    serde_json::from_str(output[1]["arguments"].as_str().unwrap_or_default())
                        .unwrap_or_else(|_| json!({}));
                assert_eq!(arguments, json!({"q": 1}), "{case}");
            }
        }
    }
}

/// A Responses turn bears the session id its request was issued, under the
/// header the chat route writes it under, on its JSON answer and on its SSE
/// answer. The gateway's engine runs a spec whose sessions rule issues ids
/// under `x-talk`. A request states the gateway's own id of it and brings no
/// key: its chat answer says the id, and each Responses answer of the same
/// own id says the same one. A request that brings the id back is issued
/// none, and its answers bear no such header.
#[tokio::test]
async fn a_responses_answer_bears_the_session_id_the_chat_route_bears() {
    use smg_grand_central::document::PolicySpec;

    use crate::{
        config::RouterConfig, middleware::request_id::OWN_REQUEST_ID,
        routers::common::placement::tests::engine_on,
    };

    let mode = Mode::Regular;
    let ctx = grpc_ctx(routing_mode(mode)).await;
    register_tokenizer_for(
        &ctx,
        KNOWN_MODEL,
        CHAT_TEMPLATE,
        (TABLE_OUTPUT, TABLE_OUTPUT_ID),
    )
    .await;
    let port = spawn_engine(vec![TABLE_OUTPUT_ID]).await;
    let url = format!("grpc://127.0.0.1:{port}");
    register_worker(&ctx, &url, WorkerType::Regular, ModelCard::new(KNOWN_MODEL));
    let mut document = PolicySpec::preset("round_robin").expect("a preset");
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = json!({"sticky_header": "x-talk", "issue_session_id": true});
    let rule = serde_json::from_value(rule).expect("a rule");
    document.sessions.insert("sticky".to_owned(), rule);
    document.bindings[0].sessions = Some("sticky".to_owned());
    let settings = RouterConfig::default();
    let spec = settings.hosted_policy(&document, &settings.stage_table(None));
    engine_on(
        &ctx.policy_registry,
        spec.expect("the gateway's check takes the word"),
    );
    let router = GrpcRouter::new(&ctx, mode).expect("router");

    let mut keyless = HeaderMap::new();
    keyless.insert(&OWN_REQUEST_ID, HeaderValue::from_static("req-1"));
    let (status, id, answer) = chat_bearing(&router, KNOWN_MODEL, &keyless, "x-talk").await;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let id = id.expect("the chat answer bears the issued id");
    assert_eq!(id.len(), 32, "{id}");
    let mut keyed = keyless.clone();
    keyed.insert("x-talk", HeaderValue::from_str(&id).expect("a value"));
    for stream in [false, true] {
        let (status, issued, answer) =
            responses_bearing(&router, KNOWN_MODEL, &keyless, stream, "x-talk").await;
        assert_eq!(status, StatusCode::OK, "stream {stream}: {answer}");
        assert_eq!(issued.as_deref(), Some(id.as_str()), "stream {stream}");
        let (status, issued, answer) =
            responses_bearing(&router, KNOWN_MODEL, &keyed, stream, "x-talk").await;
        assert_eq!(status, StatusCode::OK, "stream {stream}, keyed: {answer}");
        assert_eq!(issued, None, "stream {stream}, keyed");
    }
}

/// A served name whose id holds the part a table's row is marked by
/// (`symphony::formats::table_for_card`).
const MARKED_MODEL: &str = "acme/gpt-oss-test";
/// The output the marked table reads: a thought and one call of the declared
/// `lookup` tool.
const MARKED_OUTPUT: &str = "<|channel|>analysis<|message|>plan<|end|><|start|>assistant\
                             <|channel|>commentary to=functions.lookup <|constrain|>json\
                             <|message|>{\"q\": 1}<|call|>";
const MARKED_OUTPUT_ID: u32 = 102;
/// A chat template whose generation prompt ends at the turn opener the marked
/// table replays from.
const MARKED_CHAT_TEMPLATE: &str = "{% for message in messages %}<|start|>{{ message.role }}\
                                    <|message|>{{ message.content }}<|end|>{% endfor %}\
                                    {% if add_generation_prompt %}<|start|>assistant{% endif %}";

/// The marked table separates the thought and tool call on regular and PD workers.
#[tokio::test]
async fn a_model_with_a_marked_card_uses_its_table() {
    assert_eq!(
        ::symphony::formats::table_for_card::<&str>(&[], None, MARKED_MODEL)
            .map(|table| table.name()),
        Some("gpt_oss")
    );
    for mode in [Mode::Regular, Mode::PrefillDecode] {
        let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), None).await;
        register_tokenizer_for(
            &ctx,
            MARKED_MODEL,
            MARKED_CHAT_TEMPLATE,
            (MARKED_OUTPUT, MARKED_OUTPUT_ID),
        )
        .await;
        for worker_type in roles(mode) {
            let port = spawn_engine(vec![MARKED_OUTPUT_ID]).await;
            register_worker(
                &ctx,
                &format!("grpc://127.0.0.1:{port}"),
                *worker_type,
                ModelCard::new(MARKED_MODEL),
            );
        }
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        for stream in [false, true] {
            let (status, parser, answer) = if stream {
                chat_streamed(&router, MARKED_MODEL, &HeaderMap::new()).await
            } else {
                chat(&router, MARKED_MODEL, &HeaderMap::new()).await
            };
            let at = format!("{mode:?}, stream {stream}: {answer}");
            assert_eq!(status, StatusCode::OK, "{at}");
            assert_eq!(parser.as_deref(), None, "{at}");
            let message = &answer["choices"][0]["message"];
            assert_eq!(message["reasoning_content"], "plan", "{at}");
            assert_eq!(
                message["tool_calls"].as_array().map(Vec::len),
                Some(1),
                "{at}"
            );
            let call = &message["tool_calls"][0]["function"];
            assert_eq!(call["name"], "lookup", "{at}");
            let arguments: serde_json::Value =
                serde_json::from_str(call["arguments"].as_str().unwrap_or_default())
                    .unwrap_or_else(|_| json!({}));
            assert_eq!(arguments["q"], 1, "{at}");
            assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls", "{at}");
        }
    }
}

/// One Messages request for the marked model through `router`, streamed or
/// not, with the `lookup` tool declared: the status, the `x-smg-parser`
/// response header, and the message. A stream's events are folded into the
/// whole message's shape (each block as its start event opens it, its
/// thinking and text deltas joined into it, a `tool_use` block's input read
/// from its joined `input_json_delta` parts, the stop reason of the
/// `message_delta`), so one set of checks reads both.
async fn marked_message(
    router: &GrpcRouter,
    stream: bool,
) -> (StatusCode, Option<String>, serde_json::Value) {
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body = json!({
        "model": MARKED_MODEL, "max_tokens": 64, "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "name": "lookup",
            "input_schema": {"type": "object", "properties": {"q": {"type": "integer"}}}
        }]
    });
    let response = router
        .route_messages(
            None,
            &tenant_meta,
            Arc::new(message_request(body)),
            MARKED_MODEL,
        )
        .await;
    let status = response.status();
    let parser = response
        .headers()
        .get("x-smg-parser")
        .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let text = String::from_utf8_lossy(&bytes);
    if !stream {
        let message: serde_json::Value =
            serde_json::from_str(&text).unwrap_or_else(|_| json!(text));
        return (status, parser, message);
    }
    let (mut content, mut inputs, mut stop_reason) = (Vec::new(), Vec::new(), json!(null));
    for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
        let event: serde_json::Value = serde_json::from_str(data).expect("event json");
        let delta = &event["delta"];
        match event["type"].as_str() {
            Some("content_block_start") => {
                content.push(event["content_block"].clone());
                inputs.push(String::new());
            }
            Some("content_block_delta") => {
                let index = event["index"].as_u64().unwrap_or_default() as usize;
                let (Some(block), Some(input)) = (content.get_mut(index), inputs.get_mut(index))
                else {
                    continue;
                };
                match delta["type"].as_str() {
                    Some("thinking_delta") => {
                        let joined = format!(
                            "{}{}",
                            block["thinking"].as_str().unwrap_or_default(),
                            delta["thinking"].as_str().unwrap_or_default()
                        );
                        block["thinking"] = json!(joined);
                    }
                    Some("text_delta") => {
                        let joined = format!(
                            "{}{}",
                            block["text"].as_str().unwrap_or_default(),
                            delta["text"].as_str().unwrap_or_default()
                        );
                        block["text"] = json!(joined);
                    }
                    Some("input_json_delta") => {
                        input.push_str(delta["partial_json"].as_str().unwrap_or_default());
                    }
                    _ => {}
                }
            }
            Some("message_delta") => stop_reason = delta["stop_reason"].clone(),
            _ => {}
        }
    }
    for (block, input) in content.iter_mut().zip(&inputs) {
        if !input.is_empty() {
            block["input"] = serde_json::from_str(input).unwrap_or_else(|_| json!(input));
        }
    }
    let message = json!({"content": content, "stop_reason": stop_reason});
    (status, parser, message)
}

/// The marked model's table reads both buffered and streamed Messages responses,
/// including when the gateway has a different default format.
#[tokio::test]
async fn a_message_of_the_model_the_cards_mark_is_read_by_its_table() {
    for tool_parser in [None, Some("plain")] {
        for mode in [Mode::Regular, Mode::PrefillDecode] {
            for stream in [false, true] {
                let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), tool_parser).await;
                register_tokenizer_for(
                    &ctx,
                    MARKED_MODEL,
                    MARKED_CHAT_TEMPLATE,
                    (MARKED_OUTPUT, MARKED_OUTPUT_ID),
                )
                .await;
                for worker_type in roles(mode) {
                    let port = spawn_engine(vec![MARKED_OUTPUT_ID]).await;
                    register_worker(
                        &ctx,
                        &format!("grpc://127.0.0.1:{port}"),
                        *worker_type,
                        ModelCard::new(MARKED_MODEL),
                    );
                }
                let router = GrpcRouter::new(&ctx, mode).expect("router");
                let (status, parser, message) = marked_message(&router, stream).await;
                let case = format!("{tool_parser:?} {mode:?} stream={stream}: {message}");
                assert_eq!(status, StatusCode::OK, "{case}");
                assert_eq!(parser, None, "{case}");
                let content = &message["content"];
                assert_eq!(content.as_array().map(Vec::len), Some(2), "{case}");
                assert_eq!(content[0]["type"], "thinking", "{case}");
                assert_eq!(content[0]["thinking"], "plan", "{case}");
                assert_eq!(content[1]["type"], "tool_use", "{case}");
                assert_eq!(content[1]["name"], "lookup", "{case}");
                assert_eq!(content[1]["input"], json!({"q": 1}), "{case}");
                assert_eq!(message["stop_reason"], "tool_use", "{case}");
            }
        }
    }
}

/// The marked table's two stop tokens as one token each of a tokenizer, under
/// ids that are not the ones the table names for the format's own encoding.
const MARKED_STOPS: [(&str, u32); 2] = [("<|call|>", 7_012), ("<|return|>", 7_002)];

/// A chat of the marked model through the router in the
/// encode/prefill/decode mode asks its prefill and its decode worker with
/// the stop tokens the marked table names (`Format::engine_stops`): a text
/// turn takes the pair by the stages every model takes, and the table's stops
/// ride on the request both sides get. Each is sent as the id the model's
/// tokenizer holds its text under; a tokenizer that holds the texts as no
/// single token sends the ids the table names, those of the format's own
/// encoding. Each stop falls back by itself: a tokenizer that holds one of
/// the two texts sends its own id for that one and the table's id for the
/// other.
#[tokio::test]
async fn a_chat_of_the_marked_model_asks_its_pair_with_the_tables_stops_in_the_epd_mode() {
    let no_stops: [(&str, u32); 0] = [];
    for (held, sent) in [
        (MARKED_STOPS.as_slice(), [7_012, 7_002]),
        (no_stops.as_slice(), [200_012, 200_002]),
        (&MARKED_STOPS[..1], [7_012, 200_002]),
    ] {
        the_pair_is_asked_with_the_stops(MARKED_MODEL, None, held, &sent).await;
    }
}

/// A model no card marks and the registry does not know, which the marked
/// table reads where the gateway's `--tool-call-parser` names the table.
const NAMED_MODEL: &str = "acme/plain-test";

/// A chat of a model the marked table reads by the gateway's
/// `--tool-call-parser` alone asks its pair with the ids the model's tokenizer
/// holds the table's stop texts under and with no other: the ids the table
/// names are those of the format's own encoding, some other token of this
/// model's vocabulary, so a tokenizer that holds neither text sends no stop
/// token id and one that holds one of the two sends that one.
#[tokio::test]
async fn a_chat_of_a_model_a_flag_names_the_table_for_asks_its_pair_with_its_own_ids_alone() {
    assert_eq!(
        ::symphony::formats::table_for_card::<&str>(&[], None, NAMED_MODEL),
        None
    );
    assert_eq!(::symphony::formats::table_for(NAMED_MODEL), None);
    let no_stops: [(&str, u32); 0] = [];
    let none: &[u32] = &[];
    for (held, sent) in [
        (MARKED_STOPS.as_slice(), &[7_012, 7_002][..]),
        (no_stops.as_slice(), none),
        (&MARKED_STOPS[..1], &[7_012][..]),
    ] {
        the_pair_is_asked_with_the_stops(NAMED_MODEL, Some("gpt_oss"), held, sent).await;
    }
}

/// A chat of `model` through the router in the encode/prefill/decode mode,
/// the gateway started with `flag` as its `--tool-call-parser` and the model's
/// tokenizer holding the texts of `held` as one token each: the marked table
/// reads the answer, and the prefill and the decode worker are asked with the
/// stop token ids `sent`.
async fn the_pair_is_asked_with_the_stops(
    model: &str,
    flag: Option<&str>,
    held: &[(&str, u32)],
    sent: &[u32],
) {
    let mode = Mode::EncodePrefillDecode;
    let ctx = grpc_ctx_with_tool_parser(routing_mode(mode), flag).await;
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new()
            .with_chat_template(MARKED_CHAT_TEMPLATE)
            .expect("chat template")
            .with_deferred_chat_ids(vec![11, 12, 13])
            .with_tokens(&[(MARKED_OUTPUT, MARKED_OUTPUT_ID)])
            .with_tokens(held),
    );
    ctx.tokenizer_registry
        .load(model, model, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    let mut asked = Vec::new();
    for worker_type in roles(mode) {
        let seen = Arc::new(std::sync::Mutex::new(None));
        let engine = ScriptedEngine {
            output_ids: vec![MARKED_OUTPUT_ID],
            seen: Some(seen.clone()),
            fail: None,
            on_generate: None,
        };
        let service = Server::builder().add_service(TokenSpeedSchedulerServer::new(engine));
        let port = serve_on_loopback(service).await.0.port();
        register_worker(
            &ctx,
            &format!("grpc://127.0.0.1:{port}"),
            *worker_type,
            ModelCard::new(model),
        );
        asked.push((*worker_type, seen));
    }
    let router = GrpcRouter::new(&ctx, mode).expect("router");
    let (status, parser, answer) = chat(&router, model, &HeaderMap::new()).await;
    assert_eq!(status, StatusCode::OK, "{model} under {held:?}: {answer}");
    assert_eq!(parser.as_deref(), None, "{model} under {held:?}: {answer}");
    assert_eq!(
        answer["choices"][0]["finish_reason"], "tool_calls",
        "{model} under {held:?}: {answer}"
    );
    for (worker_type, seen) in asked {
        if matches!(worker_type, WorkerType::Encode) {
            continue;
        }
        let stops = seen
            .lock()
            .expect("the recorded request")
            .take()
            .and_then(|request| request.sampling_params)
            .map(|params| params.stop_token_ids);
        assert_eq!(
            stops.as_deref(),
            Some(sent),
            "{worker_type:?} of {model} under {held:?}: {answer}"
        );
    }
}

/// The per-request media series count a `max_tokens: 0` request as the
/// route counts it, as a Messages request; a count_tokens call of the same
/// prompt is not a request and leaves the series as they were.
#[test]
fn max_tokens_zero_records_the_requests_media_and_count_tokens_does_not() {
    fn items_total(body: &str) -> f64 {
        body.lines()
            .find(|line| {
                line.starts_with("smg_mm_media_items_total")
                    && line.contains("model=\"m\"")
                    && line.contains("modality=\"image\"")
                    && line.contains("source=\"data_url\"")
            })
            .and_then(|line| line.rsplit(' ').next()?.parse().ok())
            .unwrap_or(0.0)
    }

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let messages = json!([{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGk="}}
    ]}]);
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let model_dir = unreadable_model_dir();
            let (_ctx, router) = regular_router_over_m(None, Some(model_dir.path())).await;
            let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

            let count: CountMessageTokensRequest =
                serde_json::from_value(json!({"model": "m", "messages": messages.clone()}))
                    .expect("count request");
            let _ = router
                .route_messages_count_tokens(None, &tenant_meta, count, "m")
                .await;
            assert_eq!(
                items_total(&handle.render()),
                0.0,
                "a token count is not a request"
            );

            let body = json!({"model": "m", "max_tokens": 0, "messages": messages});
            let _ = router
                .route_messages(None, &tenant_meta, Arc::new(message_request(body)), "m")
                .await;
            assert_eq!(
                items_total(&handle.render()),
                1.0,
                "the max_tokens: 0 answer is a Messages request"
            );
        });
    });
}

/// A streamed regular Responses request persists from a task of its own (the
/// stream's transform), where the middleware's storage-context task-local is
/// gone: the route hands this request's context on in the `ResponsesContext`,
/// as the background route does, and every write of the
/// persist reaches the store under it. A hook on the stores reads the context
/// each operation ran under.
#[tokio::test]
async fn a_streamed_regular_response_persists_under_the_request_s_storage_context() {
    use smg_data_connector::{
        create_storage, with_request_context, BeforeHookResult, ExtraColumns, HistoryBackend,
        HookError, RequestContext as StorageRequestContext, StorageFactoryConfig, StorageHook,
        StorageOperation,
    };

    /// Records the `tenant_id` of the storage context every operation ran
    /// under.
    struct ContextRecordingHook {
        seen: std::sync::Mutex<Vec<(StorageOperation, Option<String>)>>,
    }

    #[async_trait]
    impl StorageHook for ContextRecordingHook {
        async fn before(
            &self,
            operation: StorageOperation,
            context: Option<&StorageRequestContext>,
            _payload: &serde_json::Value,
        ) -> Result<BeforeHookResult, HookError> {
            let tenant = context
                .and_then(|ctx| ctx.get("tenant_id"))
                .map(str::to_owned);
            self.seen
                .lock()
                .expect("the recorded operations")
                .push((operation, tenant));
            Ok(BeforeHookResult::Continue(ExtraColumns::new()))
        }

        async fn after(
            &self,
            _operation: StorageOperation,
            _context: Option<&StorageRequestContext>,
            _payload: &serde_json::Value,
            _result: &serde_json::Value,
            extra: &ExtraColumns,
        ) -> Result<ExtraColumns, HookError> {
            Ok(extra.clone())
        }
    }

    let hook = Arc::new(ContextRecordingHook {
        seen: std::sync::Mutex::new(Vec::new()),
    });
    let stores = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: None,
        hook: Some(hook.clone()),
    })
    .await
    .expect("the hooked in-memory stores");
    let ctx = grpc_ctx_over_stores(
        &grpc_config(regular_routing_mode()).build_unchecked(),
        mcp_orchestrator().await,
        stores.response_storage,
        stores.conversation_storage,
        stores.conversation_item_storage,
    );
    register_tokenizer_for(&ctx, "m", CHAT_TEMPLATE, ("Hello", 100)).await;
    let port = spawn_engine(vec![100]).await;
    register_worker(
        &ctx,
        &format!("grpc://127.0.0.1:{port}"),
        WorkerType::Regular,
        ModelCard::new("m"),
    );
    // Built at start-up, outside any request, as the gateway builds it.
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");

    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("responses request");
    let mut request_context = StorageRequestContext::new();
    request_context.set("tenant_id", "tenant-1");
    // The middleware's scope: the request task carries the context; the
    // stream's transform, spawned from it, does not.
    let response = with_request_context(
        request_context,
        router.route_responses(None, &tenant_meta, body, "m"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream");
    let frames = String::from_utf8_lossy(&bytes);
    assert!(
        frames.contains("response.completed"),
        "the stream did not complete: {frames}"
    );

    let seen = hook.seen.lock().expect("the recorded operations").clone();
    assert!(
        seen.iter().any(|(operation, _)| matches!(
            operation,
            StorageOperation::StoreResponse | StorageOperation::CreateItem
        )),
        "the stream persisted nothing: {seen:?}"
    );
    assert!(
        seen.iter()
            .all(|(_, tenant)| tenant.as_deref() == Some("tenant-1")),
        "a store operation ran without the request's storage context: {seen:?}"
    );
}

/// The router is built at start-up, outside any request: the storage context
/// its Responses contexts store is `None` by construction, not a read of
/// whatever task-local happens to cover the constructor. Every Responses
/// branch derives this request's context in the request task, and the inline
/// paths run under the middleware's live task-local; a router built inside a
/// storage-context scope stores none all the same.
#[tokio::test]
async fn a_router_built_inside_a_storage_context_scope_stores_no_request_context() {
    use smg_data_connector::{with_request_context, RequestContext as StorageRequestContext};

    let ctx = grpc_ctx_from(
        &grpc_config(regular_routing_mode()).build_unchecked(),
        mcp_orchestrator().await,
    );
    let mut scope = StorageRequestContext::new();
    scope.set("tenant_id", "tenant-1");
    let router = with_request_context(scope, async { GrpcRouter::new(&ctx, Mode::Regular) })
        .await
        .expect("regular router");
    let context = router
        .responses_context
        .as_ref()
        .expect("a responses context");
    assert!(
        context.request_context.is_none(),
        "the router stored a construction-time storage context: {:?}",
        context.request_context
    );
}

/// The gRPC pipeline holds each request's selection tag from the cache-aware
/// pick to the stream that answers from it: a streamed chat answer over two
/// workers files its first token under its pick's class, the first request
/// of a prompt a miss, under the model `smg_router_ttft_seconds` names.
#[tokio::test]
async fn a_streamed_answer_files_its_first_token_under_its_cache_aware_pick() {
    let config = grpc_config(regular_routing_mode())
        .policy(crate::config::PolicyConfig::cache_aware(
            0.5, 32, 1.1, 0, 4096,
        ))
        .build_unchecked();
    let ctx = grpc_ctx_from(&config, mcp_orchestrator().await);
    register_tokenizer_for(
        &ctx,
        KNOWN_MODEL,
        CHAT_TEMPLATE,
        (TABLE_OUTPUT, TABLE_OUTPUT_ID),
    )
    .await;
    for _ in 0..2 {
        let port = spawn_engine(vec![TABLE_OUTPUT_ID]).await;
        register_worker(
            &ctx,
            &format!("grpc://127.0.0.1:{port}"),
            WorkerType::Regular,
            ModelCard::new(KNOWN_MODEL),
        );
    }
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    // A recorder of this test's own: the runtime is single-threaded, so it
    // sees every record of the request below, the stream's included.
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let guard = metrics::set_default_local_recorder(&recorder);
    let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: ChatCompletionRequest = serde_json::from_value(json!({
        "model": KNOWN_MODEL, "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");
    let response = router
        .route_chat(None, &tenant_meta, Arc::new(body), KNOWN_MODEL)
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let rendered = handle.render();
    drop(guard);
    let filed: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_selection_time_to_first_token_seconds_count"))
        .collect();
    assert_eq!(
        filed,
        [format!(
            "smg_selection_time_to_first_token_seconds_count{{model=\"{KNOWN_MODEL}\",\
             selection=\"cache-aware-default\",outcome=\"miss\"}} 1"
        )],
        "{rendered}"
    );
    assert!(
        rendered.lines().any(|line| {
            line
            == "smg_selection_decisions_total{selection=\"cache-aware-default\",outcome=\"miss\"} 1"
        }),
        "{rendered}"
    );
}

/// The gRPC routers of one context fetch media under the one resolved
/// setting, so they hold one media connector between them, not one each.
#[tokio::test]
async fn the_grpc_routers_of_one_context_hold_one_media_connector() {
    let ctx = grpc_ctx(regular_routing_mode()).await;
    let connector = |mode| {
        let router = GrpcRouter::new(&ctx, mode).expect("router");
        let multimodal = router
            .shared_components
            .multimodal
            .as_ref()
            .expect("multimodal components");
        Arc::clone(&multimodal.media_connector)
    };
    let regular = connector(Mode::Regular);
    for mode in [Mode::PrefillDecode, Mode::EncodePrefillDecode] {
        assert!(Arc::ptr_eq(&regular, &connector(mode)), "{mode:?}");
    }
}

/// Where the multimodal components of a router fail, the context holds no
/// media connector: each router builds its own and fails as the first did.
#[tokio::test]
async fn a_failed_components_build_leaves_no_media_connector_behind() {
    let mut config = grpc_config(regular_routing_mode()).build_unchecked();
    config.multimodal_max_inflight_bytes = Some(0);
    let ctx = grpc_ctx_from(&config, mcp_orchestrator().await);
    let error = |mode| match GrpcRouter::new(&ctx, mode) {
        Ok(_) => panic!("the {mode:?} router came up"),
        Err(error) => error,
    };
    let first = error(Mode::Regular);
    assert!(first.starts_with("multimodal components: "), "{first}");
    for mode in [Mode::PrefillDecode, Mode::EncodePrefillDecode] {
        assert_eq!(error(mode), first, "{mode:?}");
    }
    assert!(ctx.media_connector.get().is_none());
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn inference_pool_scope_enforced_on_count_tokens_and_max_tokens_zero() {
    use smg_worker::{
        connection::backend_tls::BackendTlsPolicyConfig,
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        test_support::no_health_check,
    };

    use crate::routers::inference_pool::{InferencePoolScope, PoolTlsContext};

    let ctx = grpc_ctx(regular_routing_mode()).await;
    let tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![11, 12, 13]),
    );
    ctx.tokenizer_registry
        .load("m", "m", "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register tokenizer");
    let pool_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9111")
        .model(ModelCard::new("m"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .health_config(no_health_check())
        .label(INFERENCE_POOL_LABEL, "ml/pool-a")
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build();
    ctx.worker_registry
        .register(Arc::new(pool_worker))
        .expect("register pool worker");

    let regular_router = GrpcRouter::new(&ctx, Mode::Regular).expect("regular router");
    let pd_router = GrpcRouter::new(&ctx, Mode::PrefillDecode).expect("pd router");

    let meta_with = |scope: Arc<InferencePoolScope>| {
        TenantRequestMeta::new(TenantKey::new("tenant-a")).with_extension(scope)
    };
    let max_tokens_zero = || -> Arc<CreateMessageRequest> {
        Arc::new(
            serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 0,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .expect("messages request"),
        )
    };

    let valid_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").expect("pool key"),
        None,
    ));
    let empty_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-empty").expect("pool key"),
        None,
    ));
    let tls_ctx = Arc::new(
        PoolTlsContext::new(BackendTlsPolicyConfig {
            ca_certificates: vec![],
            use_well_known_roots: true,
            sni_hostname: Some("backend.internal".to_string()),
            subject_alt_names: vec![],
            client_identity: None,
        })
        .expect("pool tls context"),
    );
    let tls_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").expect("pool key"),
        Some(tls_ctx),
    ));

    // Valid pool succeeds on both `/v1/messages/count_tokens` and `max_tokens: 0`.
    let resp = regular_router
        .route_messages_count_tokens(
            None,
            &meta_with(Arc::clone(&valid_scope)),
            count_request("m"),
            "m",
        )
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let resp = regular_router
        .route_messages(
            None,
            &meta_with(Arc::clone(&valid_scope)),
            max_tokens_zero(),
            "m",
        )
        .await;
    assert_eq!(resp.status(), StatusCode::OK);

    // Empty pool fails closed with 503 inference_pool_unavailable on both paths.
    for resp in [
        regular_router
            .route_messages_count_tokens(
                None,
                &meta_with(Arc::clone(&empty_scope)),
                count_request("m"),
                "m",
            )
            .await,
        regular_router
            .route_messages(
                None,
                &meta_with(Arc::clone(&empty_scope)),
                max_tokens_zero(),
                "m",
            )
            .await,
    ] {
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&resp),
            "inference_pool_unavailable"
        );
    }

    // BackendTLSPolicy on gRPC InferencePool fails closed with 502 backend_tls_unsupported.
    for resp in [
        regular_router
            .route_messages_count_tokens(
                None,
                &meta_with(Arc::clone(&tls_scope)),
                count_request("m"),
                "m",
            )
            .await,
        regular_router
            .route_messages(
                None,
                &meta_with(Arc::clone(&tls_scope)),
                max_tokens_zero(),
                "m",
            )
            .await,
    ] {
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            error::extract_error_code_from_response(&resp),
            "backend_tls_unsupported"
        );
    }

    // Disaggregated gRPC fails closed with 503 inference_pool_unsupported_mode.
    for resp in [
        pd_router
            .route_messages_count_tokens(
                None,
                &meta_with(Arc::clone(&valid_scope)),
                count_request("m"),
                "m",
            )
            .await,
        pd_router
            .route_messages(
                None,
                &meta_with(Arc::clone(&valid_scope)),
                max_tokens_zero(),
                "m",
            )
            .await,
    ] {
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&resp),
            "inference_pool_unsupported_mode"
        );
    }
}

#[tokio::test]
async fn route_chat_and_responses_resolve_aliases_and_reject_unknown_or_removed_alias() {
    const CANONICAL: &str = "canonical-model";
    const ALIAS: &str = "served-alias";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    register_tokenizer_for(&ctx, CANONICAL, CHAT_TEMPLATE, ("Hello", 100)).await;
    let port = spawn_engine(vec![100]).await;
    let url = format!("grpc://127.0.0.1:{port}");
    register_worker(
        &ctx,
        &url,
        WorkerType::Regular,
        ModelCard::new(CANONICAL).with_alias(ALIAS),
    );
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let headers = HeaderMap::new();

    let (chat_status, _, chat_body) = chat(&router, ALIAS, &headers).await;
    assert_eq!(chat_status, StatusCode::OK, "{chat_body}");
    assert_eq!(chat_body["model"], CANONICAL, "{chat_body}");

    let (resp_status, _, resp_text) = responses(&router, ALIAS, &headers, false).await;
    assert_eq!(resp_status, StatusCode::OK, "{resp_text}");
    let resp_body: serde_json::Value = serde_json::from_str(&resp_text).expect("json body");
    assert_eq!(resp_body["model"], CANONICAL, "{resp_body}");

    let (unknown_status, _, unknown_text) =
        responses(&router, UNKNOWN_MODEL_ID, &headers, false).await;
    assert_eq!(unknown_status, StatusCode::NOT_FOUND, "{unknown_text}");

    let worker_id = ctx
        .worker_registry
        .get_id_by_url(&url)
        .expect("worker registered");
    assert!(ctx.worker_registry.remove(&worker_id).is_some());

    let (gone_resp_status, _, gone_resp_text) = responses(&router, ALIAS, &headers, false).await;
    assert_eq!(gone_resp_status, StatusCode::NOT_FOUND, "{gone_resp_text}");
    let (gone_chat_status, _, gone_chat_body) = chat(&router, ALIAS, &headers).await;
    assert_eq!(gone_chat_status, StatusCode::NOT_FOUND, "{gone_chat_body}");
}

#[tokio::test]
async fn retry_reselection_refuses_repointed_alias_after_attempt_one_fails() {
    const PROD: &str = "retry-prod";
    const BACKUP: &str = "retry-backup";

    let ctx = grpc_ctx(regular_routing_mode()).await;
    register_tokenizer_for(&ctx, PROD, CHAT_TEMPLATE, ("Hello", 100)).await;
    register_tokenizer_for(&ctx, BACKUP, CHAT_TEMPLATE, ("Backup", 101)).await;

    let backup_seen = Arc::new(std::sync::Mutex::new(None));
    let backup_port = spawn_recording_engine(Arc::clone(&backup_seen), None).await;
    let backup_url = format!("grpc://127.0.0.1:{backup_port}");
    let backup_worker = Arc::new(
        BasicWorkerBuilder::new(&backup_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(BACKUP).with_alias(PROD))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );

    let prod_url_slot: Arc<std::sync::Mutex<Option<String>>> =
        Arc::new(std::sync::Mutex::new(None));
    let prod_url_for_hook = Arc::clone(&prod_url_slot);
    let registry_for_hook = Arc::clone(&ctx.worker_registry);
    let backup_for_hook = Arc::clone(&backup_worker);
    let prod_engine = ScriptedEngine {
        output_ids: vec![100],
        seen: None,
        fail: Some(tonic::Code::Unavailable),
        on_generate: Some(Arc::new(std::sync::Mutex::new(Some(Box::new(move || {
            let prod_url = prod_url_for_hook
                .lock()
                .expect("prod url")
                .clone()
                .expect("prod url set");
            let _ = registry_for_hook.remove_by_url(&prod_url);
            registry_for_hook
                .register(backup_for_hook)
                .expect("register backup");
        }))))),
    };
    let prod_service = Server::builder().add_service(TokenSpeedSchedulerServer::new(prod_engine));
    let prod_port = serve_on_loopback(prod_service).await.0.port();
    let prod_url = format!("grpc://127.0.0.1:{prod_port}");
    *prod_url_slot.lock().expect("prod url") = Some(prod_url.clone());
    register_worker(&ctx, &prod_url, WorkerType::Regular, ModelCard::new(PROD));
    ctx.worker_registry.set_model_retry_config(
        PROD,
        RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..RetryConfig::default()
        },
        true,
    );

    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let (status, _, body) = chat(&router, PROD, &HeaderMap::new()).await;
    assert!(
        backup_seen.lock().expect("backup seen").is_none(),
        "retry re-selection must not route prod's token IDs to a repointed alias (status={status}, body={body})"
    );
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(
        ctx.worker_registry.get_id_by_url(&prod_url).is_none()
            && ctx.worker_registry.contains_canonical_model(BACKUP),
        "attempt 1 must reach prod, whose generate hook swaps the registry"
    );
}
