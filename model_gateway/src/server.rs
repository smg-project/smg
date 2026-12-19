use std::{
    convert::Infallible,
    future::Future,
    num::NonZeroU32,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::Duration,
};

use axum::{
    extract::{Extension, RawQuery, Request, State},
    http::{header::InvalidHeaderName, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{delete, get, post, Route},
    Json, Router,
};
use llm_tokenizer::TokenizerRegistry;
use metrics_exporter_prometheus::PrometheusHandle;
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    interactions::InteractionsRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    multipart::AudioTranscriptionMultipart,
    parser::{ParseFunctionCallRequest, SeparateReasoningRequest},
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    rerank::{RerankRequest, V1RerankReqInput},
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    tokenize::{AddTokenizerRequest, DetokenizeRequest, TokenizeRequest},
    validated::{ValidatedJson, ValidatedPath, ValidatedQuery, ValueBody},
    worker::{
        ListWorkersQuery, StartProfileRequest, StopProfileRequest, WorkerErrorResponse,
        WorkerListFormat, WorkerSpec, WorkerUpdateRequest,
    },
};
use serde::Deserialize;
use smg_grand_central::stages::StageRegistry;
use smg_mesh::{
    ClusterState, MemberTable, MeshServer, MeshServerBuilder, MeshServerConfig, MeshServerHandler,
    PreparedMeshServer,
};
use smg_peer_tls::PeerTrust;
use smg_worker::metrics::series as worker_series;
use tokio::{signal, spawn, sync::watch};
use tracing::{debug, error, info, warn, Level};
use wfaas::LoggingSubscriber;

mod responses_ws;

pub mod connection_limit;
pub mod connection_timeouts;
mod gateway_count;
pub mod health;
mod policy_explain;
pub mod posture;
mod rate_limit_document;
pub(crate) mod tls;

#[cfg(feature = "gateway-api")]
use smg_service_discovery::DiscoveryHost;
use smg_service_discovery::{export_manifest, start_service_discovery, RuntimeDiscoveryConfig};
// The HTTP client constructors and the process crypto provider they install
// first live in the worker tree, which builds the worker-directed clients
// with them; callers read them as `server::http_client()` and its siblings.
pub use smg_worker::connection::client_factory::{
    blocking_http_client, http_client, http_client_builder, install_crypto_provider,
    worker_client_builder,
};
use smg_worker::{
    connection::engine::EngineConnector,
    health::manager::{WorkerManager, WorkerManagerConfig},
    identity::{basic::ConnectionMode, endpoint::Endpoint},
    jobs::WorkerJobs,
    registry::WorkerId,
};
pub use tls::ClientCertIdentity;

#[cfg(feature = "gateway-api")]
use crate::gateway_api::runtime::{GatewayApiRuntime, InferencePoolIntegration};
use crate::{
    admin::{
        json::AdminJson,
        params::{AdminPath, AdminQuery},
    },
    app_context::{effective_max_concurrent_requests, AppContext, AppContextBuilder},
    config::{
        available_cpus, bind_socket_addr, dp_aware_deprecation_warning,
        dp_minimum_tokens_scheduler_scope_warning, redacted,
        runtime_worker_threads_oversubscription, unused_credentials_warnings,
        validate_mesh_listener_port, validation::ConfigValidator, ConfigError, RouterConfig,
    },
    endpoints::{
        conversations, messages::MessagesHeaders, models, parse, responses as response_handlers,
        tokenize,
    },
    mesh::{
        discovery::{start_mesh_discovery, MeshDiscoveryConfig},
        MeshAdapters,
    },
    middleware::{
        self, inert::InertLayer, tenant_resolution::TakenRouteRequestMeta, AdmissionQueue,
        AuthConfig,
    },
    observability::{
        heap_profile, history_metrics, inflight_tracker::InFlightRequestTracker, logging,
        logging::LoggingConfig, metrics, metrics::PrometheusConfig, metrics_server, otel_trace,
        runtime_metrics,
    },
    routers::{
        common::{placement, realtime::ws::RealtimeQueryParams, worker_selection::WorkerSelector},
        error as route_error,
        gateway::Gateway,
        grpc::common::responses::spawn_unstored_sweeper,
        http::router::StreamBodyState,
        RouterTrait,
    },
    secrets::{reload_logged, start_auto_reload, BadFile, KeySets, SecretFiles, SecretReloader},
    server::{
        connection_limit::{BoundedListener, ConnectionLimitAcceptor},
        connection_timeouts::{ConnectionTimeoutAcceptor, ConnectionTimeouts},
        gateway_count::{count_by_mesh, count_source, CountSource, GatewayCount},
        health::{
            liveness_response, spawn_readiness_maintainer, start_probe_listener_with_handle,
            ProbeState,
        },
    },
    tenant,
    wasm::route::{add_wasm_module, list_wasm_modules, remove_wasm_module},
    worker_peer_tls::WorkerPeerRules,
    worker_tls_reload::{start_worker_tls_auto_reload, WorkerTlsReloader},
    workflow::{
        job_queue::{JobQueue, JobQueueConfig},
        worker_events::spawn_worker_event_reactions,
        Job, TokenizerConfigRequest, WorkflowEngines,
    },
};
#[derive(Clone)]
pub struct AppState {
    pub router: Arc<dyn RouterTrait>,
    pub context: Arc<AppContext>,
    pub admission_queue: Option<Arc<AdmissionQueue>>,
    pub gateway: Option<Arc<Gateway>>,
    pub mesh_handler: Option<Arc<MeshServerHandler>>,
    pub mesh_adapters: Option<Arc<MeshAdapters>>,
    /// Cached O(1) readiness state shared with the optional dedicated
    /// probe listener. Maintained event-driven by
    /// [`crate::server::health::spawn_readiness_maintainer`].
    pub probe_state: Arc<ProbeState>,
    /// Where this start read its secrets (the command line, the environment
    /// or a file), for the configuration view; the values are not here.
    pub secret_sources: posture::SecretSources,
    /// The reload of the keys from their files, when a key came from one;
    /// without it `POST /secrets/reload` answers 409.
    pub secrets: Option<Arc<SecretReloader>>,
}

async fn parse_function_call(AdminJson(req): AdminJson<ParseFunctionCallRequest>) -> Response {
    parse::parse_function_call(&req)
}

async fn parse_reasoning(AdminJson(req): AdminJson<SeparateReasoningRequest>) -> Response {
    parse::parse_reasoning(&req)
}

/// An unknown URL: a JSON envelope, never an empty body.
async fn sink_handler(request: Request) -> Response {
    unknown_route(StatusCode::NOT_FOUND, "unknown_url", request).await
}

/// A known URL with the wrong method (axum adds the `Allow` header).
async fn method_not_allowed_handler(request: Request) -> Response {
    unknown_route(
        StatusCode::METHOD_NOT_ALLOWED,
        "method_not_allowed",
        request,
    )
    .await
}

/// The envelope of the API the request speaks: the Messages API's on a
/// Messages route or when the request carries `anthropic-version` (a model
/// lookup by an Anthropic SDK), the OpenAI-shaped one otherwise.
async fn unknown_route(status: StatusCode, code: &str, request: Request) -> Response {
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let response =
        route_error::create_error(status, code, format!("Invalid URL ({method} {path})"));
    if middleware::wants_messages_envelope(request.headers(), &path) {
        middleware::into_messages_envelope(response, middleware::request_id_of(&request)).await
    } else {
        response
    }
}

async fn liveness() -> Response {
    liveness_response()
}

/// O(1) readiness: reads the event-maintained snapshot (see
/// [`crate::server::health::spawn_readiness_maintainer`]) and the drain flag — no registry
/// scan per probe. The decision logic lives in
/// [`crate::server::health::ProbeState::recompute`] and is unchanged from the previous
/// inline implementation, plus the drain gate (not-ready while draining). A
/// gateway under a controller is not ready either before its follower has
/// taken the controller's first worker list.
async fn readiness(State(state): State<Arc<AppState>>) -> Response {
    state.probe_state.readiness_response()
}

async fn health(_state: State<Arc<AppState>>) -> Response {
    liveness().await
}

async fn health_generate(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.health_generate(req).await
}

async fn engine_metrics(State(state): State<Arc<AppState>>) -> Response {
    WorkerManager::get_engine_metrics(&state.context.worker_registry)
        .await
        .into_response()
}

async fn get_server_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_server_info(req).await
}

async fn v1_models(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let request_id = middleware::request_id_of(&req);
    models::list_models(&state.context, req.headers(), req.uri().query(), request_id).await
}

async fn v1_model(
    State(state): State<Arc<AppState>>,
    ValidatedPath(model_id): ValidatedPath<String>,
    req: Request,
) -> Response {
    let request_id = middleware::request_id_of(&req);
    models::retrieve_model(&state.context, req.headers(), &model_id, request_id).await
}

async fn get_model_info(State(state): State<Arc<AppState>>, req: Request) -> Response {
    state.router.get_model_info(req).await
}

fn generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<GenerateRequest>,
) -> impl Future<Output = Response> {
    // A plain fn, not an async fn: an async fn would keep the request
    // argument and its binding both in the future axum boxes for every call.
    let model = body.model.clone();
    async move {
        let route = state
            .router
            .route_generate(Some(&headers), &tenant_meta, body, &model);
        let watched = placement::watched(&state.context.policy_registry, route);
        cancel.guard(watched).await
    }
}

fn v1_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<ChatCompletionRequest>,
) -> impl Future<Output = Response> {
    let model = body.model.clone();
    // One allocation holds the parsed request from here on: the router
    // layers below move its pointer, not the 1 KiB request. It is made
    // before the future is: an async fn would keep the request and its
    // binding in the future axum boxes for every call.
    let body = Arc::new(body);
    async move {
        let route = state
            .router
            .route_chat(Some(&headers), &tenant_meta, body, &model);
        let watched = placement::watched(&state.context.policy_registry, route);
        cancel.guard(watched).await
    }
}

fn v1_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<CompletionRequest>,
) -> impl Future<Output = Response> {
    // A plain fn, not an async fn, as in generate.
    let model = body.model.clone();
    async move {
        let route = state
            .router
            .route_completion(Some(&headers), &tenant_meta, body, &model);
        let watched = placement::watched(&state.context.policy_registry, route);
        cancel.guard(watched).await
    }
}

/// The native rerank route: `RerankRequest`, its `model` required and the
/// body validated before dispatch. A regular HTTP worker serves it at its own
/// `/v1/rerank`; the gateway reads the worker's answer in the bare-list and
/// the `results`-object shapes of the rerank contracts and answers in its own
/// shape (`results` of `score`, `document` and `index`, `top_k` and
/// `return_documents` applied here). A router kind without a rerank path
/// answers 501.
async fn rerank(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<RerankRequest>,
) -> Response {
    let model = body.model.clone();
    let route = state
        .router
        .route_rerank(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

/// The OpenAI-compatible rerank route: `V1RerankReqInput` (`query`,
/// `documents`, an optional `model`, `top_n` and `return_documents`), routed
/// by `model` as `/v1/embeddings` is; a body without one goes to any worker,
/// as a single-model server's client expects. The rest is the native route's.
async fn v1_rerank(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<V1RerankReqInput>,
) -> Response {
    let rerank_body: RerankRequest = body.into();
    let model = rerank_body.model.clone();
    let route = state
        .router
        .route_rerank(Some(&headers), &tenant_meta, rerank_body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

fn v1_responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    socket_turn: Option<Extension<responses_ws::SocketTurn>>,
    ValidatedJson(body): ValidatedJson<ResponsesRequest>,
) -> impl Future<Output = Response> {
    // A plain fn, not an async fn, as in generate.
    let model = body.model.clone();
    let turn = socket_turn.map(|Extension(turn)| turn);
    async move {
        // Validate the final body after any WASM rewrite, before storage or routing.
        if turn.is_some()
            && (body.store != Some(false)
                || body.stream != Some(true)
                || body.background == Some(true)
                || body.conversation.is_some()
                || body.previous_response_id.is_some())
        {
            return route_error::bad_request(
                "websocket_request_mode",
                "Responses WebSockets require a streamed, non-stored request with connection-local history",
            );
        }
        // This future holds the request once: each road takes it into a box
        // of its own. A socket's prewarm is rare, so its road and the
        // discovery's future lie in that box, and a plain request pays for
        // neither: its routing's future goes under the guard as it is.
        if let Some(refresh) = turn.and_then(|turn| turn.prewarm) {
            let prewarm = Box::pin(async move {
                if let Err(unavailable) = WorkerSelector::new(&state.context.worker_registry)
                    .discover_openai_model(&model, &refresh)
                    .await
                {
                    return unavailable;
                }
                responses_ws::prewarm_response(body)
            });
            return cancel.guard(prewarm).await;
        }
        let route = state
            .router
            .route_responses(Some(&headers), &tenant_meta, body, &model);
        let watched = placement::watched(&state.context.policy_registry, route);
        cancel.guard(watched).await
    }
}

fn v1_interactions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<InteractionsRequest>,
) -> impl Future<Output = Response> {
    // A plain fn, not an async fn, as in generate.
    let model_id = body.model.clone().or_else(|| body.agent.clone());
    async move {
        let route = state.router.route_interactions(
            Some(&headers),
            &tenant_meta,
            body,
            model_id.as_deref(),
        );
        let watched = placement::watched(&state.context.policy_registry, route);
        cancel.guard(watched).await
    }
}

async fn v1_decisions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<DecisionsRequest>,
) -> Response {
    let model = body.model.clone();
    let route = state
        .router
        .route_decisions(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

async fn v1_systemone(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<SystemOneRequest>,
) -> Response {
    let model = body.model.clone();
    let route = state
        .router
        .route_systemone(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

async fn v1_embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<EmbeddingRequest>,
) -> Response {
    let model = body.model.clone();
    let route = state
        .router
        .route_embeddings(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

/// The Messages route: its typed headers ([`MessagesHeaders`]) are read
/// before the body, so a malformed `anthropic-version` is refused before the
/// body is buffered; the rules that read a beta beside the body run once the
/// body is parsed. The raw headers are forwarded as they came.
async fn v1_messages(
    State(state): State<Arc<AppState>>,
    parsed: MessagesHeaders,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<CreateMessageRequest>,
) -> Response {
    if let Err(refused) = parsed.validate(&body) {
        return refused;
    }
    let model = body.model.clone();
    // As for chat: the router layers below move this pointer, not the
    // parsed request.
    let body = Arc::new(body);
    let route = state
        .router
        .route_messages(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

/// The count-tokens route reads the typed headers for the version refusal
/// alone: no rule of its body reads a beta.
async fn v1_messages_count_tokens(
    State(state): State<Arc<AppState>>,
    _parsed: MessagesHeaders,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<CountMessageTokensRequest>,
) -> Response {
    let model = body.model.clone();
    let route =
        state
            .router
            .route_messages_count_tokens(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

async fn v1_classify(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    ValidatedJson(body): ValidatedJson<ClassifyRequest>,
) -> Response {
    let model = body.model.clone();
    let route = state
        .router
        .route_classify(Some(&headers), &tenant_meta, body, &model);
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

async fn v1_audio_transcriptions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    cancel: middleware::scheduler::PreemptionGuard,
    AudioTranscriptionMultipart { request, audio }: AudioTranscriptionMultipart,
) -> Response {
    let route = state.router.route_audio_transcriptions(
        Some(&headers),
        &tenant_meta,
        &request,
        audio,
        &request.model,
    );
    let watched = placement::watched(&state.context.policy_registry, route);
    cancel.guard(watched).await
}

// The stored-state routes act for the caller's tenant (`storage_tenant` of
// the request's route meta): a stored response or conversation of another
// tenant answers as an unknown id does.

async fn v1_responses_get(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(response_id): ValidatedPath<String>,
    RawQuery(query): RawQuery,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    response_handlers::get_response(
        &state.context.response_storage,
        tenant.as_deref(),
        &response_id,
        query.as_deref(),
    )
    .await
}

async fn v1_responses_cancel(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(response_id): ValidatedPath<String>,
    headers: HeaderMap,
) -> Response {
    state
        .router
        .cancel_response(Some(&headers), &tenant_meta, &response_id)
        .await
}

async fn v1_responses_delete(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(response_id): ValidatedPath<String>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    response_handlers::delete_response(
        &state.context.response_storage,
        tenant.as_deref(),
        &response_id,
    )
    .await
}

async fn v1_responses_list_input_items(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(response_id): ValidatedPath<String>,
    RawQuery(query): RawQuery,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    response_handlers::list_response_input_items(
        &state.context.response_storage,
        tenant.as_deref(),
        &response_id,
        query.as_deref(),
    )
    .await
}

async fn v1_conversations_create(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedJson(ValueBody(body)): ValidatedJson<ValueBody>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::create_conversation(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        tenant.as_deref(),
        body,
    )
    .await
}

async fn v1_conversations_get(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(conversation_id): ValidatedPath<String>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::get_conversation(
        &state.context.conversation_storage,
        tenant.as_deref(),
        &conversation_id,
    )
    .await
}

async fn v1_conversations_update(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(conversation_id): ValidatedPath<String>,
    ValidatedJson(ValueBody(body)): ValidatedJson<ValueBody>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::update_conversation(
        &state.context.conversation_storage,
        tenant.as_deref(),
        &conversation_id,
        body,
    )
    .await
}

async fn v1_conversations_delete(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(conversation_id): ValidatedPath<String>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::delete_conversation(
        &state.context.conversation_storage,
        tenant.as_deref(),
        &conversation_id,
    )
    .await
}

#[derive(Deserialize, Default)]
struct ListItemsQuery {
    limit: Option<usize>,
    order: Option<String>,
    after: Option<String>,
}

async fn v1_conversations_list_items(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(conversation_id): ValidatedPath<String>,
    ValidatedQuery(ListItemsQuery {
        limit,
        order,
        after,
    }): ValidatedQuery<ListItemsQuery>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::list_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        tenant.as_deref(),
        &conversation_id,
        limit,
        order.as_deref(),
        after.as_deref(),
    )
    .await
}

async fn v1_conversations_create_items(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath(conversation_id): ValidatedPath<String>,
    ValidatedJson(ValueBody(body)): ValidatedJson<ValueBody>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::create_conversation_items(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        tenant.as_deref(),
        &conversation_id,
        body,
    )
    .await
}

async fn v1_conversations_get_item(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath((conversation_id, item_id)): ValidatedPath<(String, String)>,
    RawQuery(query): RawQuery,
) -> Response {
    // `include` arrives as repeated `include[]=` / `include=` pairs; each value
    // must name an includable field, as the public API requires.
    let include = match conversations::parse_item_include_query(query.as_deref()) {
        Ok(include) => include,
        Err(response) => return response,
    };
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::get_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        tenant.as_deref(),
        &conversation_id,
        &item_id,
        include,
    )
    .await
}

async fn v1_conversations_delete_item(
    State(state): State<Arc<AppState>>,
    Extension(tenant_meta): Extension<middleware::TenantRequestMeta>,
    ValidatedPath((conversation_id, item_id)): ValidatedPath<(String, String)>,
) -> Response {
    let tenant = tenant::storage_tenant(&tenant_meta);
    conversations::delete_conversation_item(
        &state.context.conversation_storage,
        &state.context.conversation_item_storage,
        tenant.as_deref(),
        &conversation_id,
        &item_id,
    )
    .await
}

async fn v1_realtime_webrtc(
    State(state): State<Arc<AppState>>,
    ValidatedQuery(params): ValidatedQuery<RealtimeQueryParams>,
    req: Request,
) -> Response {
    // Model may come from query param (application/sdp) or session body
    // (multipart/form-data). Let the handler validate per content type.
    let model = params.model.unwrap_or_default();
    state.router.route_realtime_webrtc(req, &model).await
}

async fn v1_realtime_ws(
    State(state): State<Arc<AppState>>,
    ValidatedQuery(params): ValidatedQuery<RealtimeQueryParams>,
    req: Request,
) -> Response {
    let model = match params.model {
        Some(m) if !m.trim().is_empty() => m,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "Missing required 'model' query parameter",
            )
                .into_response();
        }
    };
    state.router.route_realtime_ws(req, &model).await
}

// A realtime set-up's handler takes the caller's meta off the request and
// lends it to its route: the set-up charges no tenant, and Grand Central
// alone reads its caller.
async fn v1_realtime_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    TakenRouteRequestMeta(caller): TakenRouteRequestMeta,
    ValidatedJson(body): ValidatedJson<RealtimeSessionCreateRequest>,
) -> Response {
    state
        .router
        .route_realtime_session(Some(&headers), caller.as_ref(), &body)
        .await
}

async fn v1_realtime_client_secret(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    TakenRouteRequestMeta(caller): TakenRouteRequestMeta,
    ValidatedJson(body): ValidatedJson<RealtimeClientSecretCreateRequest>,
) -> Response {
    state
        .router
        .route_realtime_client_secret(Some(&headers), caller.as_ref(), &body)
        .await
}

async fn v1_realtime_transcription_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    TakenRouteRequestMeta(caller): TakenRouteRequestMeta,
    ValidatedJson(body): ValidatedJson<RealtimeTranscriptionSessionCreateRequest>,
) -> Response {
    state
        .router
        .route_realtime_transcription_session(Some(&headers), caller.as_ref(), &body)
        .await
}

async fn flush_cache(State(state): State<Arc<AppState>>, _req: Request) -> Response {
    let (result, flushed) =
        WorkerManager::flush_cache_all_with_keys(&state.context.worker_registry).await;
    let cleanup = (!flushed.is_empty()).then(|| {
        let policies = Arc::clone(&state.context.policy_registry);
        tokio::task::spawn_blocking(move || policies.clear_cache_for_workers(&flushed))
    });
    finish_flush_cache(result, cleanup).await
}

async fn finish_flush_cache(
    result: smg_worker::worker::FlushCacheResult,
    cleanup: Option<tokio::task::JoinHandle<()>>,
) -> Response {
    if let Some(handle) = cleanup {
        if let Err(error) = handle.await {
            error!(%error, "Failed to clear policy caches after flush_cache");
            let body = serde_json::json!({
                "status": "error",
                "message": format!("{}; gateway cache cleanup failed: {error}", result.message),
                "cache_cleanup_error": error.to_string(),
                "workers_flushed": result.successful.len(),
                "total_http_workers": result.http_workers,
                "total_grpc_workers": result.grpc_workers,
                "total_zmq_workers_skipped": result.zmq_workers,
                "total_workers": result.total_workers,
                "successful": result.successful,
                "failed": result
                    .failed
                    .into_iter()
                    .map(|(worker, err)| serde_json::json!({"worker": worker, "error": err}))
                    .collect::<Vec<_>>(),
            });
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response();
        }
    }
    result.into_response()
}

async fn start_profile(
    State(state): State<Arc<AppState>>,
    body: Option<AdminJson<StartProfileRequest>>,
) -> Response {
    let body = body.map_or_else(StartProfileRequest::default, |AdminJson(body)| body);
    WorkerManager::start_profile_all(
        &state.context.worker_registry,
        &body.options,
        body.url.as_deref(),
    )
    .await
    .into_response()
}

async fn stop_profile(
    State(state): State<Arc<AppState>>,
    body: Option<AdminJson<StopProfileRequest>>,
) -> Response {
    let body = body.map_or_else(StopProfileRequest::default, |AdminJson(body)| body);
    WorkerManager::stop_profile_all(&state.context.worker_registry, body.url.as_deref())
        .await
        .into_response()
}

/// `POST /heap_profile`: a heap profile of this gateway process, written
/// under `--jemalloc-prof-dir` by a `jemalloc-profiling` build (see
/// [`heap_profile`]).
async fn dump_heap_profile(State(state): State<Arc<AppState>>) -> Response {
    heap_profile::dump_blocking(state.context.router_config.jemalloc_prof_dir.clone())
        .await
        .into_response()
}

async fn get_loads(
    State(state): State<Arc<AppState>>,
    AdminQuery(query): AdminQuery<ListWorkersQuery>,
) -> Response {
    let snapshot = state
        .context
        .worker_monitor
        .as_ref()
        .map(|monitor| monitor.load_snapshot())
        .unwrap_or_default();
    Json(WorkerManager::fleet_loads(
        &state.context.worker_registry,
        &snapshot,
        query.model.as_deref(),
        concat!("smg-", env!("CARGO_PKG_VERSION")),
    ))
    .into_response()
}

async fn create_worker(
    State(state): State<Arc<AppState>>,
    AdminJson(config): AdminJson<WorkerSpec>,
) -> Response {
    match state.context.worker_service.create_worker(config).await {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn inflight_requests(State(state): State<Arc<AppState>>) -> Response {
    Json(state.context.inflight_tracker.snapshot()).into_response()
}

/// The control-plane reads the `admin` role alone may make: the gate
/// refuses the `user` role there before any handler and writes the denial
/// line, as for a mutation ([`smg_auth::ControlPlaneAuthState::with_admin_only_reads`]).
pub const ADMIN_ONLY_READS: &[&str] = &["/config", "/rate-limits/tenants"];

/// `GET /config`: the effective configuration with every secret
/// redacted and the keys in force named by fingerprint. The `admin` role
/// alone reads it ([`ADMIN_ONLY_READS`]): the view names the store
/// addresses, which the `user` role's reads do not.
async fn admin_config(State(state): State<Arc<AppState>>) -> Response {
    let config = &state.context.router_config;
    // The keys the view names: the sets in force, which a reload of the key
    // files moves; without a reloader nothing moves them after the start.
    let keys = match &state.secrets {
        Some(secrets) => secrets.keys_in_force(),
        None => redacted::KeysInForce::of(config.api_key.as_deref(), &config.tenant_api_keys, None),
    };
    match redacted::effective(config, &state.secret_sources, &keys) {
        Ok(view) => Json(view).into_response(),
        Err(error) => {
            error!("the configuration view did not serialize: {error}");
            StatusCode::INTERNAL_SERVER_ERROR.into_response()
        }
    }
}

/// `POST /secrets/reload`: the keys read again from their files and put in
/// force. The `admin` role alone. 409 when no key came from a file; 422
/// when a file cannot be used, every set standing as it was; 200 with the
/// files read and whether each set changed. The keys the gateway accepts
/// alone: the shared key it sends upstream to its workers keeps the start's
/// value until a restart.
async fn reload_secrets(State(state): State<Arc<AppState>>) -> Response {
    // The role is the control-plane gate's: it admits `admin` alone to a
    // POST before any handler, and the role matrix test pins this route.
    let Some(reloader) = state.secrets.clone() else {
        return (
            StatusCode::CONFLICT,
            "No key was read from a file at start; nothing to reload",
        )
            .into_response();
    };
    match reload_logged(reloader, "route").await {
        Some(Ok(report)) => smg_auth::AuditResource::name(Json(report).into_response(), "secrets"),
        Some(Err(BadFile(error))) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(serde_json::json!({ "error": error.to_string() })),
        )
            .into_response(),
        None => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// The control-plane routes that exist only behind control-plane
/// authentication, mounted by `build_apps` when it is configured: the
/// routes that expose addresses or change the configuration. A route
/// that joins this group is listed in [`GATED_ROUTES`] too, which the
/// start-up record prints and the role matrix test reads.
fn gated_control_plane_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/config", get(admin_config))
        .route("/secrets/reload", post(reload_secrets))
        .route(
            "/rate-limits/tenants",
            get(rate_limit_document::get).put(rate_limit_document::put),
        )
}

/// The gated routes by name, in the order of `gated_control_plane_routes`.
pub const GATED_ROUTES: &[(&str, &str)] = &[
    ("GET", "/config"),
    ("POST", "/secrets/reload"),
    ("GET", "/rate-limits/tenants"),
    ("PUT", "/rate-limits/tenants"),
];

async fn list_workers_rest(
    State(state): State<Arc<AppState>>,
    AdminQuery(query): AdminQuery<ListWorkersQuery>,
) -> Response {
    let mut result = state
        .context
        .worker_service
        .list_workers(query.model.as_deref(), query.origin);
    if query.format == Some(WorkerListFormat::Manifest) {
        return Json(export_manifest(&result.workers)).into_response();
    }
    if let Some(monitor) = state.context.worker_monitor.as_ref() {
        let snapshot = monitor.load_snapshot();
        for info in &mut result.workers {
            info.engine_load = snapshot.get(&info.spec.url).cloned();
        }
    }
    result.into_response()
}

async fn get_worker(
    State(state): State<Arc<AppState>>,
    AdminPath(worker_id_raw): AdminPath<String>,
) -> Response {
    match state.context.worker_service.get_worker(&worker_id_raw) {
        Ok(mut result) => {
            // Only a worker in the registry has a load of its own: the
            // address of a pending view can be another worker's.
            let id = WorkerId::from_string(result.0.id.clone());
            let registered = state.context.worker_registry.get(&id).is_some();
            if let Some(monitor) = state.context.worker_monitor.as_ref().filter(|_| registered) {
                let snapshot = monitor.load_snapshot();
                result.0.engine_load = snapshot.get(&result.0.spec.url).cloned();
            }
            result.into_response()
        }
        Err(err) => err.into_response(),
    }
}

async fn delete_worker(
    State(state): State<Arc<AppState>>,
    AdminPath(worker_id_raw): AdminPath<String>,
) -> Response {
    match state
        .context
        .worker_service
        .delete_worker(&worker_id_raw)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn update_worker(
    State(state): State<Arc<AppState>>,
    AdminPath(worker_id_raw): AdminPath<String>,
    AdminJson(update): AdminJson<WorkerUpdateRequest>,
) -> Response {
    match state
        .context
        .worker_service
        .update_worker(&worker_id_raw, update)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

async fn replace_worker(
    State(state): State<Arc<AppState>>,
    AdminPath(worker_id_raw): AdminPath<String>,
    AdminJson(config): AdminJson<WorkerSpec>,
) -> Response {
    match state
        .context
        .worker_service
        .replace_worker(&worker_id_raw, config)
        .await
    {
        Ok(result) => result.into_response(),
        Err(err) => err.into_response(),
    }
}

/// What a worker write is told on a gateway under a controller
/// (`--grand-central-address`).
pub(crate) const WORKER_WRITE_UNDER_A_CONTROLLER: &str =
    "This gateway is under a Grand Central controller (--grand-central-address): \
     the controller owns the worker list. Add, change and remove workers at the controller.";

/// The code of that refusal. It stands beside the worker service's
/// `WORKER_DISCOVERY_OWNED`, the refusal of a write to a worker its
/// discovery source owns.
pub(crate) const WORKER_CONTROLLER_OWNED: &str = "WORKER_CONTROLLER_OWNED";

/// The layer of the worker routes on a gateway under a controller. The
/// controller owns the worker list, and the follower alone writes it into
/// the registry. So a write (`POST`, `PUT`, `PATCH`, `DELETE`) is refused
/// 409 in the routes' own error body, behind the routes' authentication and
/// ahead of the request's body. Any other method passes to its standing
/// answer.
async fn refuse_worker_writes(request: Request, next: axum::middleware::Next) -> Response {
    if !matches!(
        *request.method(),
        http::Method::POST | http::Method::PUT | http::Method::PATCH | http::Method::DELETE
    ) {
        return next.run(request).await;
    }
    let refusal = WorkerErrorResponse {
        error: WORKER_WRITE_UNDER_A_CONTROLLER.to_owned(),
        code: WORKER_CONTROLLER_OWNED.to_owned(),
    };
    (StatusCode::CONFLICT, Json(refusal)).into_response()
}

/// What a read of the loads is told on a gateway under a controller
/// (`--grand-central-address`).
pub(crate) const LOADS_UNDER_A_CONTROLLER: &str =
    "This gateway is under a Grand Central controller (--grand-central-address): \
     it polls no worker's load.";

/// The code of that refusal. It stands beside [`WORKER_CONTROLLER_OWNED`].
pub(crate) const LOADS_CONTROLLER_OWNED: &str = "LOADS_CONTROLLER_OWNED";

/// `GET /loads` and its alias `GET /get_loads` on a gateway under a
/// controller: 409 in the worker routes' own error body. Such a gateway
/// follows the controller's worker list and polls no worker's load, so the
/// routes' usual object would hold no load, for good. The two routes take
/// this handler where they are built, under a controller's address alone.
/// Any other gateway serves [`get_loads`] as it is. The alias answers behind
/// its routes' authentication, as it always did.
async fn refuse_loads() -> Response {
    let refusal = WorkerErrorResponse {
        error: LOADS_UNDER_A_CONTROLLER.to_owned(),
        code: LOADS_CONTROLLER_OWNED.to_owned(),
    };
    (StatusCode::CONFLICT, Json(refusal)).into_response()
}

// ============================================================================
// Tokenize / Detokenize Handlers
// ============================================================================

async fn v1_tokenize(
    State(state): State<Arc<AppState>>,
    ValidatedJson(request): ValidatedJson<TokenizeRequest>,
) -> Response {
    tokenize::tokenize(&state.context, request).await
}

async fn v1_detokenize(
    State(state): State<Arc<AppState>>,
    ValidatedJson(request): ValidatedJson<DetokenizeRequest>,
) -> Response {
    tokenize::detokenize(&state.context, request).await
}

async fn v1_tokenizers_add(
    State(state): State<Arc<AppState>>,
    AdminJson(request): AdminJson<AddTokenizerRequest>,
) -> Response {
    tokenize::add_tokenizer(&state.context, request).await
}

async fn v1_tokenizers_list(State(state): State<Arc<AppState>>) -> Response {
    tokenize::list_tokenizers(&state.context.tokenizer_registry).await
}

async fn v1_tokenizers_get(
    State(state): State<Arc<AppState>>,
    AdminPath(tokenizer_id): AdminPath<String>,
) -> Response {
    tokenize::get_tokenizer_info(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_status(
    State(state): State<Arc<AppState>>,
    AdminPath(tokenizer_id): AdminPath<String>,
) -> Response {
    tokenize::get_tokenizer_status(&state.context, &tokenizer_id).await
}

async fn v1_tokenizers_remove(
    State(state): State<Arc<AppState>>,
    AdminPath(tokenizer_id): AdminPath<String>,
) -> Response {
    tokenize::remove_tokenizer(&state.context, &tokenizer_id).await
}

/// The shutdown grace in seconds a start takes when none is configured: the
/// CLI flag's default and [`ServerConfig::minimal`]'s.
pub const DEFAULT_SHUTDOWN_GRACE_SECS: u64 = 180;

pub struct ServerConfig {
    /// The router configuration, which carries the listener settings too:
    /// the bind host and port, the probe listener's port, the runtime's
    /// worker-thread count, the body limit, the request timeout and the
    /// request-id header names. The listeners read them from here, the
    /// value the validator checks, so there is no second copy to drift
    /// (a caller that set one copy and left the other at its default was
    /// validated for one port and bound to the other).
    pub router_config: RouterConfig,
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    pub log_json: bool,
    pub service_discovery_config: Option<RuntimeDiscoveryConfig>,
    /// Kubernetes discovery of SMG mesh router peers. Independent of the
    /// worker discovery provider: either may run without the other.
    pub mesh_discovery_config: Option<MeshDiscoveryConfig>,
    pub prometheus_config: Option<PrometheusConfig>,
    pub shutdown_grace_period_secs: u64,
    /// Listener propagation window; defaults to 5 seconds, capped at half the grace period.
    pub shutdown_settle_secs: Option<u64>,
    /// Control plane authentication configuration
    pub control_plane_auth: Option<smg_auth::ControlPlaneAuthConfig>,
    pub mesh_server_config: Option<MeshServerConfig>,
    /// Bind address for WebRTC UDP sockets.
    /// `None` means use the default (0.0.0.0, auto-detect candidate IP).
    pub webrtc_bind_addr: Option<std::net::IpAddr>,
    /// STUN server for ICE candidate gathering (host:port).
    /// Defaults to `stun.l.google.com:19302`; `"none"` to disable.
    pub webrtc_stun_server: Option<String>,
    /// Where the serving keys and the store URLs were read from (the
    /// command line, the environment or a file), for the start-up record;
    /// a caller that did not track them leaves the default, which logs
    /// nothing.
    pub secret_sources: posture::SecretSources,
    /// The files the keys were read from, where a file was the source: the
    /// targets of `POST /secrets/reload`; a caller that did not track them
    /// leaves the default, and the route answers 409.
    pub secret_files: SecretFiles,
    /// `--secrets-auto-reload`: the key files watched, a change reloading
    /// them as the route does. Nothing to watch without a file source; the
    /// start says so.
    pub secrets_auto_reload: bool,
}

impl ServerConfig {
    /// Who states this gateway's count of gateways ([`count_source`]).
    pub(crate) fn count_source(&self) -> CountSource {
        let controller = self.router_config.grand_central_address.is_some();
        let mesh = self.mesh_server_config.is_some();
        count_source(controller, self.count_watch().as_ref(), mesh)
    }

    /// The watch of router pods this gateway would start ([`watch_handed`]).
    fn count_watch(&self) -> Option<MeshDiscoveryConfig> {
        let told = self.router_config.router_watch();
        let handed = watch_handed::<()>(self.mesh_discovery_config.clone(), told, None);
        handed.map(|(watch, _)| watch)
    }

    /// A server with the listener `router_config` names and nothing else: no
    /// log file, no discovery, no mesh, no metrics endpoint, no control-plane
    /// authentication, no secret source, the CLI's default shutdown grace. A
    /// library caller or a test starts from it and sets what it needs by a
    /// struct update, so a field added here with its default breaks no
    /// hand-built literal.
    pub fn minimal(router_config: RouterConfig) -> Self {
        Self {
            router_config,
            log_dir: None,
            log_level: None,
            log_json: false,
            service_discovery_config: None,
            mesh_discovery_config: None,
            prometheus_config: None,
            shutdown_grace_period_secs: DEFAULT_SHUTDOWN_GRACE_SECS,
            shutdown_settle_secs: None,
            control_plane_auth: None,
            mesh_server_config: None,
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            secret_sources: Default::default(),
            secret_files: Default::default(),
            secrets_auto_reload: false,
        }
    }
}

/// What a host binary adds to the gateway at startup.
#[non_exhaustive]
pub struct Extensions {
    connector: Option<Arc<dyn EngineConnector>>,
    policy_stages: Option<StageRegistry>,
}

impl Extensions {
    /// Use the stock connector and the stock policy stages.
    pub fn new() -> Self {
        Self {
            connector: None,
            policy_stages: None,
        }
    }

    /// Set the connector workers of this gateway use to probe and connect
    /// to their engines. Delegate to [`BackendConnector::shared`] for engines
    /// you want the gateway to connect to as usual.
    ///
    /// A gRPC connection of your own carries a worker's health, loads and
    /// events. The gateway puts it behind a front ([`Fronted`]) and sends
    /// requests through its own client, which it connects to the worker's
    /// address and runtime at the first request. So an engine the gateway's
    /// client speaks to must listen there. The worker's connection is the
    /// front: read your own type back through [`Fronted::front`]. If you
    /// hold the gateway's client already, return [`Fronted::over`] of yours
    /// and it, and the two share one channel.
    ///
    /// For ZMQ inference, and for a ZMQ worker's label refresh, the gateway
    /// requires a [`BackendClient`] as the worker's connection. It refuses
    /// another with `its engine connection is not the gateway's backend
    /// client`.
    /// If the connection supplies load reports, let the worker runtime be
    /// the only poller of that engine's load.
    ///
    /// An HTTP worker connects no engine, and its load is polled over HTTP.
    /// A connector that keeps such a worker's load on a service of its own
    /// answers [`EngineConnector::http_load_source`]: the worker runtime
    /// then polls that source alone and sends the worker no load request.
    ///
    /// [`BackendConnector::shared`]: crate::routers::grpc::backend_client::BackendConnector::shared
    /// [`BackendClient`]: crate::routers::grpc::backend_client::BackendClient
    /// [`Fronted`]: crate::routers::grpc::backend_client::Fronted
    /// [`Fronted::front`]: crate::routers::grpc::backend_client::Fronted::front
    /// [`Fronted::over`]: crate::routers::grpc::backend_client::Fronted::over
    #[must_use]
    pub fn connector(mut self, connector: Arc<dyn EngineConnector>) -> Self {
        self.connector = Some(connector);
        self
    }

    /// Set the table of stages a policy document of this gateway may name,
    /// where the gateway runs Grand Central (`grand_central`
    /// on). Start from the stock table ([`StageRegistry::builtin`]) and add
    /// each stage of your own under a new name, with
    /// [`StageRegistry::filter`], [`StageRegistry::scorer`] or
    /// [`StageRegistry::picker`]. A supplied document (`policy_spec`) then
    /// names your stage as it names a stock one, and the engine that places
    /// this gateway's requests runs it.
    ///
    /// The gateway validates its document against this table first, before
    /// it opens a store or listens. A document that names a stage the table
    /// does not hold ends the start by the stage's name. Without this call
    /// the document is validated against the stock table.
    ///
    /// With Grand Central off the table is not read.
    #[must_use]
    pub fn policy_stages(mut self, stages: StageRegistry) -> Self {
        self.policy_stages = Some(stages);
        self
    }
}

impl Default for Extensions {
    fn default() -> Self {
        Self::new()
    }
}

/// `Router::layer` for an application-wide layer a configuration may leave
/// out.
///
/// axum wraps every route in a fresh boxed service for whatever layer it is
/// given, an identity layer included, and each wrapper costs a clone of the
/// service and a boxed future per request; an application-wide layer with
/// nothing to do is left uninstalled rather than installed empty (a route
/// layer with nothing to do is an inert member of its routes' one stack:
/// `middleware::inert`).
trait LayerIfSome<L> {
    /// `Router::layer` with `layer` when there is one; the router unchanged
    /// otherwise.
    fn layer_if_some(self, layer: Option<L>) -> Self;
}

impl<S, L> LayerIfSome<L> for Router<S>
where
    S: Clone + Send + Sync + 'static,
    L: tower::Layer<Route> + Clone + Send + Sync + 'static,
    L::Service: tower::Service<Request> + Clone + Send + Sync + 'static,
    <L::Service as tower::Service<Request>>::Response: IntoResponse + 'static,
    <L::Service as tower::Service<Request>>::Error: Into<Infallible> + 'static,
    <L::Service as tower::Service<Request>>::Future: Send + 'static,
{
    fn layer_if_some(self, layer: Option<L>) -> Self {
        match layer {
            Some(layer) => self.layer(layer),
            None => self,
        }
    }
}

/// A listener's serve future, boxed so the plain and the TLS stacks share a
/// type.
type Serving = Pin<Box<dyn Future<Output = std::io::Result<()>> + Send>>;

/// The routers of one start: the data plane's and, with an admin listener,
/// the control plane's.
pub struct GatewayApps {
    /// The serving routes; the control-plane routes too without an admin
    /// listener.
    pub data: Router,
    /// The control-plane routes (admin, worker registry, RL) with the probe
    /// routes, for the admin listener; `None` without one.
    pub admin: Option<Router>,
}

/// One router with every route: the layout without an admin listener. See
/// [`build_apps`] for the arguments.
pub fn build_app(
    app_state: Arc<AppState>,
    serving_auth_config: AuthConfig,
    admin_auth_config: AuthConfig,
    control_plane_auth_state: Option<smg_auth::ControlPlaneAuthState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
) -> Result<Router, InvalidHeaderName> {
    build_apps(
        app_state,
        serving_auth_config,
        admin_auth_config,
        control_plane_auth_state,
        max_payload_size,
        request_id_headers,
        cors_allowed_origins,
        false,
    )
    .map(|apps| apps.data)
}

/// The control-plane auth state as the gateway attaches it: the admin-only
/// reads named, and the in-flight tracker handed out as the hold a recorded
/// mutation's task keeps until its outcome line is written. The shutdown's
/// drain waits on that count and the exit waits for the drain before its
/// teardown (see [`drain_before_teardown`]), so a mutation whose client left
/// is waited for as one whose client is still connected.
fn control_plane_state(
    state: smg_auth::ControlPlaneAuthState,
    tracker: &Arc<InFlightRequestTracker>,
) -> smg_auth::ControlPlaneAuthState {
    let tracker = Arc::clone(tracker);
    state
        .with_admin_only_reads(ADMIN_ONLY_READS)
        .with_mutation_hold(move || Box::new(tracker.track()))
}

/// `serving_auth_config` covers inference-serving routes and may include
/// per-tenant keys; later specs check their queues against its tenants.
/// `admin_auth_config` is the admin/worker-management
/// fallback (used when `control_plane_auth_state` is `None`) and must
/// contain only the shared gateway-wide key, never per-tenant keys.
/// `admin_listener` puts the control-plane routes on a router of their own,
/// for the admin listener, and leaves them off the data router, which then
/// answers 404 for them.
#[expect(
    clippy::too_many_arguments,
    reason = "the inputs of the route groups, named one by one as `build_app` names them"
)]
pub fn build_apps(
    app_state: Arc<AppState>,
    serving_auth_config: AuthConfig,
    admin_auth_config: AuthConfig,
    control_plane_auth_state: Option<smg_auth::ControlPlaneAuthState>,
    max_payload_size: usize,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    admin_listener: bool,
) -> Result<GatewayApps, InvalidHeaderName> {
    // The admin-only reads and the in-flight hold join the state once, for
    // every attachment of the control-plane layer below: the shared groups
    // and the gated group.
    let control_plane_auth_state = control_plane_auth_state
        .map(|state| control_plane_state(state, &app_state.context.inflight_tracker));
    // Pending (upgrade not completed): 30s TTL
    // Disconnected: 60 min TTL
    app_state.context.realtime_registry.start_reaper(
        Duration::from_secs(3600),
        Duration::from_secs(30),
        Duration::from_secs(60),
    );

    app_state
        .context
        .policy_registry
        .callers()
        .follow_serving_keys(serving_auth_config.clone());
    let tenant_resolution_state =
        middleware::TenantResolutionState::new(&app_state.context.router_config)?;
    // The serving auth layer, built once for every route group that takes
    // it: with no serving key configured it would pass every request through,
    // so it is an inert member of those groups' stacks then (a from_fn layer
    // clones its state and boxes its future per request whatever it does; an
    // inert member is one match). Whether a serving key is configured is
    // fixed at start-up (a reload swaps the keys, never their presence), so
    // the decision at build time is the one the layer made per request.
    let serving_auth_layer = serving_auth_config.is_enabled().then(|| {
        axum::middleware::from_fn_with_state(
            serving_auth_config.clone(),
            middleware::auth_middleware,
        )
    });

    // Choose the admission path once at startup: priority scheduler when
    // enabled (and it starts cleanly), otherwise the legacy concurrency limit.
    let admission_mode = middleware::scheduler::AdmissionMode::from_config(
        &app_state.context.router_config,
        app_state.context.worker_registry.clone(),
        app_state.context.rate_limiter.clone(),
    );

    // The admission members of the protected stacks, from the mode chosen
    // above: the priority scheduler's middleware (carrying its own
    // `Arc<SchedulerState>`), or the legacy concurrency limit when a rate
    // limiter is configured (without one it would pass every request
    // through), or neither. Either runs innermost of the protective layers
    // (closest to the handler), after tenant resolution has populated
    // `RouteRequestMeta`. Invariant: a request parked at admission keeps its
    // body unread; bodies are collected only at handler extraction, after a
    // permit is granted.
    let (priority_admission, legacy_limit) = match &admission_mode {
        middleware::scheduler::AdmissionMode::Priority(scheduler_state) => (
            Some(axum::middleware::from_fn_with_state(
                scheduler_state.clone(),
                middleware::scheduler::priority_admission_middleware,
            )),
            None,
        ),
        middleware::scheduler::AdmissionMode::Legacy
            if app_state.context.rate_limiter.is_some() =>
        {
            (
                None,
                Some(middleware::ConcurrencyLimitLayer::new(app_state.clone())),
            )
        }
        middleware::scheduler::AdmissionMode::Legacy => (None, None),
    };
    // The wasm hooks run only with wasm enabled and a module manager.
    let wasm_layer = (app_state.context.router_config.enable_wasm
        && app_state.context.wasm_manager.is_some())
    .then(|| axum::middleware::from_fn_with_state(app_state.clone(), middleware::wasm_middleware));

    // The protection of the typed routes as ONE stack: axum boxes the routes
    // once per `route_layer` call and a request clones the boxed stack at
    // every level, so one call costs one level where six cost six (and their
    // clones); a layer that is not configured is an inert member of the
    // stack (`middleware::inert`), not a level of its own. Outermost first,
    // as the builder reads: the Messages envelope (a refusal by any layer
    // inside, authentication, admission, the body timeout, leaves in the
    // envelope as well); the wasm hooks; the serving auth; the tenant
    // resolution; the admission; then the keep-alive every SSE stream of
    // these routes carries through an upstream silence (a comment; the
    // Messages API's ping event), written between frames, nothing while
    // frames flow; the per-request buffer-vs-stream decision for typed-JSON
    // bodies (declined requests pass to the handlers untouched); innermost,
    // the bound on the buffered body read (inside admission, so a stalled
    // upload releases its permit, and inside the stream-vs-buffer decision,
    // since the streamed relay has its own watchdog).
    let typed_protection = tower::ServiceBuilder::new()
        .layer(middleware::MessagesErrorEnvelopeLayer)
        .layer(InertLayer(wasm_layer.clone()))
        .layer(InertLayer(serving_auth_layer.clone()))
        .layer(tenant_resolution_state.clone().layer());
    let access_log_fields = middleware::AccessLogFields::from_fields(
        &app_state.context.router_config.access_log_fields,
    );
    // Under a policy spec that keeps a sample, each router also gets the
    // write of a request's own id, directly inside the edge layers
    // ([`own_request_id_layer`]). A gateway under a controller gets the
    // write that follows the spec in force in its place
    // ([`pushed_request_id_layer`]): a pushed spec can start a sample, and
    // end one. Every other gateway installs nothing.
    let policies = &app_state.context.policy_registry;
    let pushed = app_state
        .context
        .router_config
        .grand_central_address
        .is_some();
    let own_request_id = own_request_id_layer(policies.engine(), pushed);
    let pushed_request_id = pushed_request_id_layer(policies.engine(), pushed);
    let websocket_enabled = app_state.context.router_config.enable_responses_websocket;
    let typed_protection =
        typed_protection
            .layer(InertLayer(websocket_enabled.then(|| {
                axum::middleware::from_fn(responses_ws::tenant_binding_guard)
            })));
    let typed_routes = Router::new()
        .route("/v1/responses", post(v1_responses))
        .route("/v1/responses/{response_id}", get(v1_responses_get))
        .route(
            "/v1/responses/{response_id}/cancel",
            post(v1_responses_cancel),
        )
        .route("/v1/responses/{response_id}", delete(v1_responses_delete))
        .route(
            "/v1/responses/{response_id}/input_items",
            get(v1_responses_list_input_items),
        )
        .route("/v1/conversations", post(v1_conversations_create))
        .route(
            "/v1/conversations/{conversation_id}",
            get(v1_conversations_get)
                .post(v1_conversations_update)
                .delete(v1_conversations_delete),
        )
        .route(
            "/v1/conversations/{conversation_id}/items",
            get(v1_conversations_list_items).post(v1_conversations_create_items),
        )
        .route(
            "/v1/conversations/{conversation_id}/items/{item_id}",
            get(v1_conversations_get_item).delete(v1_conversations_delete_item),
        )
        .route_layer(axum::middleware::from_fn_with_state(
            app_state.clone(),
            middleware::storage_context_middleware,
        ))
        .route("/generate", post(generate))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/rerank", post(rerank))
        .route("/v1/rerank", post(v1_rerank))
        .route("/v1/embeddings", post(v1_embeddings))
        .route("/v1/messages", post(v1_messages))
        .route("/v1/messages/count_tokens", post(v1_messages_count_tokens))
        .route("/v1/interactions", post(v1_interactions))
        .route("/v1/classify", post(v1_classify))
        .route("/v1/decisions", post(v1_decisions))
        .route("/v1/systemone", post(v1_systemone))
        .route_layer(
            typed_protection
                .layer(InertLayer(priority_admission.clone()))
                .layer(InertLayer(legacy_limit.clone()))
                .layer(
                    middleware::SseKeepAlive::from_config(&app_state.context.router_config).layer(),
                )
                .layer(
                    StreamBodyState::new(app_state.router.clone(), app_state.context.clone())
                        .layer(),
                )
                .layer(
                    middleware::RequestBodyTimeouts::from_config(&app_state.context.router_config)
                        .layer(),
                ),
        );
    // Tokenize / Detokenize and the Realtime REST endpoints: the same
    // protection and the same body clocks, without the two stream layers of
    // the typed routes (none of these routes answers an SSE stream). Each
    // handler reads its whole body, so a body that stops is ended as it is
    // on the typed routes instead of holding its admission.
    let plain_protected_routes = Router::new()
        .route("/v1/tokenize", post(v1_tokenize))
        .route("/v1/detokenize", post(v1_detokenize))
        .route("/v1/realtime/sessions", post(v1_realtime_session))
        .route(
            "/v1/realtime/client_secrets",
            post(v1_realtime_client_secret),
        )
        .route(
            "/v1/realtime/transcription_sessions",
            post(v1_realtime_transcription_session),
        )
        .route_layer(
            tower::ServiceBuilder::new()
                .layer(middleware::MessagesErrorEnvelopeLayer)
                .layer(InertLayer(wasm_layer))
                .layer(InertLayer(serving_auth_layer.clone()))
                .layer(tenant_resolution_state.clone().layer())
                .layer(InertLayer(priority_admission.clone()))
                .layer(InertLayer(legacy_limit.clone()))
                .layer(
                    middleware::RequestBodyTimeouts::from_config(&app_state.context.router_config)
                        .layer(),
                ),
        );
    let protected_routes = typed_routes.merge(plain_protected_routes);

    // WebSocket and WebRTC routes: auth + admission but no WASM middleware.
    // The hooks filter HTTP requests and responses; a realtime session is
    // upgraded away from HTTP and its frames are not run through modules.
    // The WebRTC set-up reads its whole body, so it reads it under the body
    // clocks of the other data routes; the WebSocket upgrade reads no body
    // and arms no clock.
    let realtime_routes = Router::new()
        .route("/v1/realtime", get(v1_realtime_ws))
        .route("/v1/realtime/calls", post(v1_realtime_webrtc))
        .route_layer(
            tower::ServiceBuilder::new()
                .layer(InertLayer(serving_auth_layer.clone()))
                .layer(tenant_resolution_state.clone().layer())
                .layer(InertLayer(priority_admission.clone()))
                .layer(InertLayer(legacy_limit.clone()))
                .layer(
                    middleware::RequestBodyTimeouts::from_config(&app_state.context.router_config)
                        .layer(),
                ),
        );
    let realtime_routes = if websocket_enabled {
        let max_payload_bytes = max_payload_size.min(responses_ws::MAX_PAYLOAD_BYTES);
        let dispatch = responses_ws::Dispatch {
            // The edge takes ownership of admission and keep-alive duties
            // from the protected service and holds them on the response body.
            service: attach_edge_layers(
                protected_routes
                    .clone()
                    .layer(axum::middleware::from_fn_with_state(
                        serving_auth_config.clone(),
                        responses_ws::before_request_hooks,
                    ))
                    .layer_if_some(own_request_id.clone())
                    .layer_if_some(pushed_request_id.clone()),
                max_payload_bytes,
                app_state.context.inflight_tracker.clone(),
                request_id_headers.clone(),
                Vec::new(),
                access_log_fields,
                app_state.context.router_config.debug_headers,
            )
            .with_state(app_state.clone()),
            auth: serving_auth_config.clone(),
            inventory: Arc::default(),
            tracker: app_state.context.inflight_tracker.clone(),
            max_payload_bytes,
            origins: cors_allowed_origins.clone().into(),
            connections: Arc::default(),
        };
        let websocket = Router::new().route(
            "/v1/responses",
            get(responses_ws::upgrade)
                .layer(Extension(dispatch))
                .layer(InertLayer(serving_auth_layer.clone()))
                .layer(axum::middleware::from_fn(responses_ws::capture_credential)),
        );
        realtime_routes.merge(websocket)
    } else {
        realtime_routes
    };

    // Multipart upload routes: auth + admission but NO WASM middleware.
    // The WASM OnRequest phase buffers the full body into a `Vec<u8>` subject
    // to the WASM manager's `max_body_size` (10MB default). Audio uploads
    // routinely exceed that, so WASM middleware would reject them with 400
    // before reaching the handler. The innermost layer holds the read of the
    // upload to the stall clock alone, with no bound on the read overall (an
    // upload may be long and still live), and measures how long it waited
    // for the client, for the dispatch wait counted without the upload.
    let multipart_upload_routes = Router::new()
        .route("/v1/audio/transcriptions", post(v1_audio_transcriptions))
        .route_layer(
            tower::ServiceBuilder::new()
                .layer(InertLayer(serving_auth_layer.clone()))
                .layer(tenant_resolution_state.layer())
                .layer(InertLayer(priority_admission))
                .layer(InertLayer(legacy_limit))
                .layer(
                    middleware::RequestBodyTimeouts::from_config(&app_state.context.router_config)
                        .stall_only()
                        .layer(),
                ),
        );

    // A gateway under a controller polls no worker's load, and its two loads
    // routes answer the refusal. The handler is chosen here, under a
    // controller's address alone, so any other gateway serves both routes
    // as they were. Each route names its builder at its own call: the
    // control plane's route list is checked against those calls.
    let loads_refused = app_state.context.follows_controller();

    let public_routes = Router::new()
        .route("/liveness", get(liveness))
        .route("/readiness", get(readiness))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/engine_metrics", get(engine_metrics))
        .route(
            "/loads",
            if loads_refused {
                get(refuse_loads)
            } else {
                get(get_loads)
            },
        )
        .route("/v1/models", get(v1_models))
        // The rest of the path: a self-hosted id usually carries a slash
        // (an organisation and a name), raw or percent-encoded.
        .route("/v1/models/{*id}", get(v1_model))
        .route("/get_model_info", get(get_model_info))
        .route("/get_server_info", get(get_server_info));

    // Build admin routes with control plane auth if configured, otherwise use simple API key auth
    let admin_routes = Router::new()
        .route("/inflight", get(inflight_requests))
        .route("/flush_cache", post(flush_cache))
        .route("/start_profile", post(start_profile))
        .route("/stop_profile", post(stop_profile))
        .route("/heap_profile", post(dump_heap_profile))
        // Deprecated alias of the public `/loads`.
        .route(
            "/get_loads",
            if loads_refused {
                get(refuse_loads)
            } else {
                get(get_loads)
            },
        )
        .route("/parse/function_call", post(parse_function_call))
        .route("/parse/reasoning", post(parse_reasoning))
        .route("/policy/explain/{request_id}", get(policy_explain::get))
        .route("/wasm", post(add_wasm_module))
        .route("/wasm/{module_uuid}", delete(remove_wasm_module))
        .route("/wasm", get(list_wasm_modules))
        // Tokenizer management endpoints
        .route(
            "/v1/tokenizers",
            post(v1_tokenizers_add).get(v1_tokenizers_list),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}",
            get(v1_tokenizers_get).delete(v1_tokenizers_remove),
        )
        .route(
            "/v1/tokenizers/{tokenizer_id}/status",
            get(v1_tokenizers_status),
        );

    // Build worker routes
    let worker_routes = Router::new()
        .route("/workers", post(create_worker).get(list_workers_rest))
        .route(
            "/workers/{worker_id}",
            get(get_worker)
                .put(replace_worker)
                .patch(update_worker)
                .delete(delete_worker),
        );
    // A gateway under a controller refuses a worker write: the controller
    // owns the list. The layer exists under a controller's address alone, so
    // any other gateway serves the routes above as they are.
    let worker_routes = if app_state.context.follows_controller() {
        worker_routes.route_layer(axum::middleware::from_fn(refuse_worker_writes))
    } else {
        worker_routes
    };

    // Fallback (no control-plane auth) normally uses `admin_auth_config`.
    // If only tenant keys are configured (no shared `--api-key`), there's no
    // credential that should reach these routes — deny outright instead of
    // falling back to `auth_middleware`, which would treat the empty config
    // as "open". Neither config having any key at all is a fully open
    // dev/test deployment, which keeps its legacy pass-through behavior.
    let apply_control_plane_auth = |routes: Router<Arc<AppState>>| {
        if let Some(ref cp_state) = control_plane_auth_state {
            routes.route_layer(axum::middleware::from_fn_with_state(
                cp_state.clone(),
                smg_auth::control_plane_auth_middleware,
            ))
        } else if !admin_auth_config.is_enabled() && serving_auth_config.is_enabled() {
            routes.route_layer(axum::middleware::from_fn(middleware::deny_all_middleware))
        } else {
            routes.route_layer(axum::middleware::from_fn_with_state(
                admin_auth_config.clone(),
                middleware::auth_middleware,
            ))
        }
    };
    let admin_routes = apply_control_plane_auth(admin_routes);
    let worker_routes = apply_control_plane_auth(worker_routes);

    // The gated routes exist only behind control-plane authentication:
    // their layer is the control-plane check alone, never the shared-key
    // fallback or the open pass-through above, and a start without
    // control-plane authentication does not mount them, so the path is
    // unknown and answers 404 on both listeners.
    let gated_routes = control_plane_auth_state.as_ref().map(|cp_state| {
        gated_control_plane_routes().route_layer(axum::middleware::from_fn_with_state(
            cp_state.clone(),
            smg_auth::control_plane_auth_middleware,
        ))
    });

    // RL control plane: mounted only when the flag built an `RlState`, so
    // with `--enable-rl` off nothing under /v1/rl exists and the sink 404s.
    let rl_routes = app_state.context.rl.as_ref().map(|rl| {
        apply_control_plane_auth(Router::new().nest("/v1/rl", smg_rl::router(Arc::clone(rl))))
    });

    // `/ha/*` management routes (routers/mesh handlers) are removed
    // in this PR — they all read/write through the v1
    // `MeshSyncManager` and don't map cleanly onto the v2 adapters.
    // A v2-aware admin surface will return in a follow-up PR once
    // adapters are production-wired.

    let data = Router::new()
        .merge(protected_routes)
        .merge(realtime_routes)
        .merge(multipart_upload_routes)
        .merge(public_routes);
    let mut control_plane = Router::new().merge(admin_routes).merge(worker_routes);
    if let Some(gated_routes) = gated_routes {
        control_plane = control_plane.merge(gated_routes);
    }
    if let Some(rl_routes) = rl_routes {
        control_plane = control_plane.merge(rl_routes);
    }

    // Each listener's router gets the edge layers; their not-found fallback
    // is what answers 404 for a route that lives on the other listener.
    let finish = |app: Router<Arc<AppState>>| {
        attach_edge_layers(
            app.layer_if_some(own_request_id.clone())
                .layer_if_some(pushed_request_id.clone()),
            max_payload_size,
            app_state.context.inflight_tracker.clone(),
            request_id_headers.clone(),
            cors_allowed_origins.clone(),
            access_log_fields,
            app_state.context.router_config.debug_headers,
        )
        .with_state(Arc::clone(&app_state))
    };
    if admin_listener {
        // The public `/loads` stays with the data routes: a gateway registered
        // as a worker is polled there by its parent's monitor.
        // The probe routes answer on the admin listener too, so it can be
        // checked on its own, by an orchestrator or through a network policy.
        let probes = Router::new()
            .route("/liveness", get(liveness))
            .route("/readiness", get(readiness))
            .route("/health", get(health));
        Ok(GatewayApps {
            admin: Some(finish(control_plane.merge(probes))),
            data: finish(data),
        })
    } else {
        Ok(GatewayApps {
            data: finish(data.merge(control_plane)),
            admin: None,
        })
    }
}

/// The layer that restates each request's chosen id on the request
/// (`middleware::request_id::restate`), for a gateway with no controller
/// whose Grand Central keeps a sample of its decisions or issues session
/// ids: `engine` runs under a policy spec whose `explain.sample` is not
/// zero, or one of whose sessions rules says `issue_session_id`
/// (`InProcess::issues_session_ids`). `None` for every other gateway, a
/// classic one among them: it installs nothing and its requests pay
/// nothing for it (see [`LayerIfSome`]).
///
/// The engine reads a host's id of a request only where it keeps a
/// decision or derives a session id of it, so the id is stated only
/// there. The engine starts with the
/// context, ahead of the applications' build, and the answer is taken once,
/// at that build. A policy spec a worker's label puts in force later on the
/// running engine does not move it. A gateway under a controller (`pushed`)
/// gets the layer that follows the spec in force in this one's place
/// ([`pushed_request_id_layer`]): behind a push that ends a sample, this
/// one would still write.
fn own_request_id_layer(
    engine: Option<&smg_grand_central::engine::InProcess>,
    pushed: bool,
) -> Option<tower::util::MapRequestLayer<impl Fn(Request) -> Request + Clone + Send + Sync + 'static>>
{
    let reads = engine.is_some_and(|engine| {
        engine.spec().engine().explain_sample() != 0 || engine.issues_session_ids()
    });
    (reads && !pushed).then(|| tower::util::MapRequestLayer::new(middleware::request_id::restate))
}

/// The layer of a gateway under a controller (`pushed`) that restates each
/// request's chosen id on the request (`middleware::request_id::restate`)
/// while the policy spec in force keeps a sample of its decisions or
/// issues session ids. While that spec does neither the layer hands the
/// request on untouched: a client's own value under the private name stays
/// as it came, as on a gateway that installs no layer. `None` with no
/// controller, and where no engine stands.
///
/// A controller's pushed spec can start a sample and end one, so the answer
/// [`own_request_id_layer`] takes once is read here at each request's
/// crossing. It is `engine`'s own two words of its spec in force
/// (`InProcess::keeps_sample`, `InProcess::issues_session_ids`), which
/// turn where a spec is put in force: a load each, and no request writes a
/// word that requests share. A request that crossed ahead of a push is
/// decided under the pushed spec, with what stood under the name at its
/// crossing.
fn pushed_request_id_layer(
    engine: Option<&'static smg_grand_central::engine::InProcess>,
    pushed: bool,
) -> Option<tower::util::MapRequestLayer<impl Fn(Request) -> Request + Clone + Send + Sync + 'static>>
{
    // The layer's function is cloned with its service for each request: it
    // borrows the engine, which stands for the life of the process.
    let engine = engine.filter(|_| pushed)?;
    Some(tower::util::MapRequestLayer::new(
        move |request: Request| {
            if engine.keeps_sample() || engine.issues_session_ids() {
                middleware::request_id::restate(request)
            } else {
                request
            }
        },
    ))
}

/// The middleware every request crosses, matched or not: body limits, the
/// trace-context echo, access logging, HTTP metrics, request ids and CORS.
/// The metrics layer wraps the response body, once, with everything the
/// layers inside hold until the body ends (the request span, an admission
/// permit, an SSE keep-alive): see `middleware::edge_body`.
///
/// `Router::layer` wraps only what the router holds when it is called, so the
/// not-found fallback goes in first. Registered after the layers, unknown
/// routes ran outside all of them: no log line, no metric (the metrics layer
/// already labels them `other`), no `x-request-id`, no CORS headers.
///
/// `debug_headers` exposes the routed worker ID on responses.
fn attach_edge_layers<S>(
    app: Router<S>,
    max_payload_size: usize,
    inflight_tracker: Arc<InFlightRequestTracker>,
    request_id_headers: Vec<String>,
    cors_allowed_origins: Vec<String>,
    access_log_fields: middleware::AccessLogFields,
    debug_headers: bool,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    app.fallback(sink_handler)
        .method_not_allowed_fallback(method_not_allowed_handler)
        // The application-wide layers as ONE stack: axum boxes every route
        // once per layer call and a request clones the boxed stack at every
        // level, so one call costs one level where seven cost seven (and
        // their clones). Outermost first: the request id; the HTTP metrics;
        // the routed worker ID, removed unless
        // `debug_headers` (outside the access log, which reads the worker
        // first); the access log; the trace
        // context on the response; the Messages
        // envelope outside the body-size limit (a declared over-limit length
        // is refused by the limit layer before any route layer runs, and
        // still leaves in the envelope); the shutdown's answer to a request
        // its drain gave up on (inside the envelope and the log, so it is
        // shaped, logged and counted); the payload limit on the request
        // body (a declared over-limit length is refused there, in the
        // gateway's envelope, before any layer inside runs; a chunked upload
        // is capped on its way in); innermost, the default body limit.
        .layer(
            tower::ServiceBuilder::new()
                .layer(middleware::RequestIdLayer::new(request_id_headers))
                .layer(middleware::HttpMetricsLayer::new(Arc::clone(
                    &inflight_tracker,
                )))
                .layer(tower::util::MapResponseLayer::new(
                    middleware::debug_headers(debug_headers),
                ))
                .layer(middleware::create_logging_layer(access_log_fields))
                .layer(tower::util::MapResponseLayer::new(
                    middleware::trace_context_on_response,
                ))
                .layer(middleware::MessagesErrorEnvelopeLayer)
                .layer(middleware::shutdown_notice::ShutdownNoticeLayer::new(
                    inflight_tracker,
                ))
                .layer(middleware::RequestBodyLimitLayer::new(max_payload_size))
                .layer(axum::extract::DefaultBodyLimit::max(max_payload_size)),
        )
        // CORS runs only with allowed origins configured; the layer is not
        // installed otherwise.
        .layer_if_some(create_cors_layer(cors_allowed_origins))
}

/// Discovery tasks owned by `startup`, aborted when this guard drops.
///
/// Discovery starts before `build_app`, address parsing, and TLS setup, so an
/// error on any of those paths returns from `startup` early. Dropping a bare
/// `AbortHandle` does not stop its task, so the guard makes cancellation
/// unconditional rather than relying on reaching the cleanup block.
#[derive(Default)]
struct DiscoveryTasks(Vec<tokio::task::AbortHandle>);

impl DiscoveryTasks {
    fn push(&mut self, handle: tokio::task::AbortHandle) {
        self.0.push(handle);
    }

    fn extend(&mut self, mut other: Self) {
        self.0.append(&mut other.0);
    }
}

impl Drop for DiscoveryTasks {
    fn drop(&mut self) {
        for task in self.0.drain(..) {
            task.abort();
        }
    }
}

/// Keep a discovery task's abort handle for shutdown while a supervisor logs if
/// the task ever stops on its own. A watcher that panics or whose stream ends
/// permanently disables that discovery, so it must not fail silently.
fn supervise_discovery(
    name: &'static str,
    handle: tokio::task::JoinHandle<()>,
) -> tokio::task::AbortHandle {
    let abort = handle.abort_handle();
    #[expect(
        clippy::disallowed_methods,
        reason = "supervisor outlives the task it watches; it ends when that task ends"
    )]
    spawn(async move {
        match handle.await {
            Ok(()) => error!("{name} task exited; it no longer receives updates"),
            Err(e) if e.is_cancelled() => debug!("{name} task cancelled at shutdown"),
            Err(e) => error!("{name} task panicked and is no longer running: {e}"),
        }
    });
    abort
}

/// Releases the dedicated probe listener, metrics server, and readiness
/// maintainer if `startup_with` fails after [`start_observability_guarded`]
/// binds them; disarmed once all listeners are bound so probes stay answerable
/// through normal shutdown drain.
pub(crate) struct ObservabilityGuard {
    probe: Option<health::ProbeListenerHandle>,
    metrics: Option<tokio::task::JoinHandle<()>>,
    readiness_maintainer: Option<tokio::task::JoinHandle<()>>,
}

impl ObservabilityGuard {
    fn disarm(&mut self) {
        self.probe = None;
        self.metrics = None;
        self.readiness_maintainer = None;
    }

    /// Shut down observability listeners and wait until their tasks/threads
    /// exit so their bound sockets are closed before returning a startup error
    /// (even on a `current_thread` Tokio runtime).
    pub(crate) async fn shutdown(&mut self) {
        if let Some(handle) = self.readiness_maintainer.take() {
            handle.abort();
            let _ = handle.await;
        }
        if let Some(handle) = self.metrics.take() {
            handle.abort();
            let _ = handle.await;
        }
        if let Some(mut probe) = self.probe.take() {
            probe.shutdown().await;
        }
    }
}

impl Drop for ObservabilityGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.readiness_maintainer.take() {
            handle.abort();
        }
        if let Some(handle) = self.metrics.take() {
            handle.abort();
        }
        if let Some(probe) = self.probe.take() {
            probe.request_shutdown();
        }
    }
}

#[cfg(test)]
async fn start_observability(
    config: &ServerConfig,
    app_context: &Arc<AppContext>,
    metrics_handle: Option<PrometheusHandle>,
) -> Result<Arc<ProbeState>, Box<dyn std::error::Error>> {
    let (probe_state, mut guard) =
        start_observability_guarded(config, app_context, metrics_handle).await?;
    guard.disarm();
    Ok(probe_state)
}

/// The observability the gateway serves beside its routes, started once the
/// router and the app context are built (the storage hooks, policy files and
/// store connections are behind us) and before `ControlPlaneAuthState::try_init`
/// and the admin/HTTP listeners: the O(1) readiness state the probes read
/// (maintained from `WorkerRegistry` events plus a short checkpoint for what
/// no event carries, served by `/readiness` on the main listener and on the
/// optional probe listener); the metrics listener (the recorder exists since
/// the top of start-up, the port binds only now, eagerly, so a conflict or a
/// bad address fails the start before the HTTP listener) with the Tokio
/// runtime observer on it (event-loop canary and sampler; `startup` runs on
/// the main runtime, so the observer lands on, and measures, the runtime that
/// serves requests); and the optional isolated probe listener
/// (`--health-check-port`: `/liveness`, `/readiness`, `/health` on a dedicated
/// single-worker runtime on its own OS thread, so probes cannot be starved by
/// the request runtime; the same routes stay on the main listener). Returns
/// the probe state together with an [`ObservabilityGuard`] that shuts down and
/// awaits listener termination if a later startup step fails (the
/// unstored-response sweeper is spawned only after startup completes so a
/// failed start cannot leak it).
pub(crate) async fn start_observability_guarded(
    config: &ServerConfig,
    app_context: &Arc<AppContext>,
    metrics_handle: Option<PrometheusHandle>,
) -> Result<(Arc<ProbeState>, ObservabilityGuard), Box<dyn std::error::Error>> {
    // Under a controller the state holds the follower of its worker list:
    // readiness waits for the first snapshot. It holds the policy registry
    // too, for the pairing mode in force and the wait for a first count of
    // gateways.
    let probe_state = ProbeState::following(
        app_context.inflight_tracker.clone(),
        app_context.worker_follower.as_ref(),
        Some(&app_context.policy_registry),
    );
    let readiness_maintainer = spawn_readiness_maintainer(
        probe_state.clone(),
        app_context.worker_registry.clone(),
        app_context.tokenizer_registry.clone(),
        config.router_config.clone(),
    );

    // The metrics and probe listeners take the bounds the data listener holds
    // on a connection that carries no request (see `serve_listeners`).
    let side_timeouts = ConnectionTimeouts::from_secs(
        config.router_config.header_read_timeout_secs,
        config.router_config.idle_connection_timeout_secs,
    );

    let mut guard = ObservabilityGuard {
        probe: None,
        metrics: None,
        readiness_maintainer: Some(readiness_maintainer),
    };

    if let (Some(handle), Some(prometheus_config)) = (metrics_handle, &config.prometheus_config) {
        match metrics_server::start_metrics_server(
            handle,
            prometheus_config.host.clone(),
            prometheus_config.port,
            app_context.policy_registry.engine(),
            side_timeouts,
        )
        .await
        {
            Ok((_metrics_addr, server_handle)) => {
                guard.metrics = Some(server_handle);
                runtime_metrics::spawn_observer();
            }
            Err(err) => {
                guard.shutdown().await;
                return Err(err.into());
            }
        }
    }

    if let Some(probe_port) = config.router_config.health_check_port {
        match start_probe_listener_with_handle(
            &config.router_config.host,
            probe_port,
            probe_state.clone(),
            side_timeouts,
        ) {
            Ok((probe_addr, probe_handle)) => {
                guard.probe = Some(probe_handle);
                info!("Probe listener started on {probe_addr} (--health-check-port {probe_port})");
            }
            Err(err) => {
                guard.shutdown().await;
                return Err(err.into());
            }
        }
    }
    Ok((probe_state, guard))
}

struct MeshFeed {
    self_name: String,
    sought: Box<dyn Fn() -> bool + Send>,
    changes: watch::Receiver<u64>,
    members: MemberTable,
}

/// Worker discovery and mesh-router discovery, two independent lifetimes:
/// either may run without the other, each is supervised for an unexpected exit
/// (see [`supervise_discovery`]) and its abort handle sits in the returned
/// [`DiscoveryTasks`] so shutdown cancels it. A discovery that fails to start
/// is logged and the gateway goes on without it.
///
/// Where the engine runs, the task of `source` alone feeds its count of
/// gateways ([`GatewayCount`]): the watch of router pods, or the mesh
/// (`mesh_feed` in it). Settings that name no router selector fall back to the
/// router settings' watch, which writes no member of a caller's mesh
/// ([`watch_handed`]).
async fn start_discovery(
    service_discovery_config: Option<RuntimeDiscoveryConfig>,
    mesh_discovery_config: Option<MeshDiscoveryConfig>,
    app_context: &Arc<AppContext>,
    mesh_cluster_state: Option<ClusterState>,
    mesh_feed: Option<MeshFeed>,
    mesh_port: Option<u16>,
    source: CountSource,
) -> DiscoveryTasks {
    let mut discovery_tasks = DiscoveryTasks::default();

    if let Some(service_discovery_config) = service_discovery_config {
        let app_context_arc = Arc::clone(app_context);
        match start_service_discovery(service_discovery_config, app_context_arc).await {
            Ok(handle) => {
                info!("Service discovery started");
                discovery_tasks
                    .0
                    .push(supervise_discovery("Worker discovery", handle));
            }
            Err(e) => {
                error!("Failed to start service discovery: {e}");
                warn!("Continuing without service discovery");
            }
        }
    }

    let engine = app_context.policy_registry.engine();
    let watch = engine.and_then(|_| app_context.router_config.router_watch());
    let members = mesh_feed.as_ref().map(|feed| feed.members.clone());
    let handed = watch_handed(mesh_discovery_config, watch, members);
    let mesh = mesh_cluster_state.zip(mesh_feed);
    let mesh = mesh.filter(|_| source == CountSource::Mesh);
    if let Some(((state, feed), engine)) = mesh.zip(engine) {
        let count = GatewayCount::new("the mesh", move |hosts| engine.set_hosts(hosts));
        let handle = count_by_mesh(count, state, feed.self_name, feed.sought, feed.changes);
        let name = "The mesh's count of gateways";
        discovery_tasks.0.push(supervise_discovery(name, handle));
    }
    if let Some((mesh_discovery_config, members)) = handed {
        let pods = engine.filter(|_| source == CountSource::Pods);
        let hosts = pods.map(|engine| -> Box<dyn Fn(NonZeroU32) + Send> {
            let count = GatewayCount::new("Kubernetes", move |hosts| engine.set_hosts(hosts));
            Box::new(move |hosts| count.counted(hosts))
        });
        match (mesh_discovery_config.is_enabled(), members, mesh_port) {
            (true, members @ Some(_), Some(port)) => {
                match start_mesh_discovery(mesh_discovery_config, members, port, hosts).await {
                    Ok(handle) => {
                        info!("Mesh router discovery started");
                        discovery_tasks
                            .0
                            .push(supervise_discovery("Mesh router discovery", handle));
                    }
                    Err(e) => {
                        error!("Failed to start mesh router discovery: {e}");
                        warn!("Continuing without mesh router discovery");
                    }
                }
            }
            (true, _, _) if hosts.is_some() => {
                match start_mesh_discovery(mesh_discovery_config, None, 0, hosts).await {
                    Ok(handle) => {
                        info!("Router discovery for the count of gateways started");
                        let name = "Router discovery for the count of gateways";
                        discovery_tasks.0.push(supervise_discovery(name, handle));
                    }
                    Err(e) => {
                        error!("Failed to start router discovery for the count of gateways: {e}");
                        warn!("Continuing without router discovery for the count of gateways");
                    }
                }
            }
            (true, _, _) => warn!(
                "Router selector configured but mesh is not enabled (mesh cluster state or \
                 mesh port not provided). Skipping router discovery."
            ),
            (false, _, _) => {}
        }
    }
    discovery_tasks
}

/// The watch's settings and the mesh state it writes: the router settings'
/// watch, with no mesh state, where the server's settings name no selector.
fn watch_handed<Mesh>(
    own: Option<MeshDiscoveryConfig>,
    told: Option<MeshDiscoveryConfig>,
    mesh: Option<Mesh>,
) -> Option<(MeshDiscoveryConfig, Option<Mesh>)> {
    let selects = own.as_ref().is_some_and(MeshDiscoveryConfig::is_enabled);
    match told {
        Some(told) if !selects => Some((told, None)),
        _ => Some((own?, mesh)),
    }
}

/// The job queue and the typed workflow engines, then the start-up jobs on
/// them, in this order: the tokenizer (when a tokenizer or model path is
/// configured and autoload is on; before the workers, so the tokenizer is
/// there when they arrive), the workers from the configuration, and the MCP
/// servers when an MCP configuration is given (the orchestrator then refreshes
/// its inventory on its own channel, by `inventory.refresh_interval`). Each
/// job completes in the background; a job the queue refuses fails the start.
async fn start_workflow_engines(
    app_context: &Arc<AppContext>,
    config: &ServerConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let weak_context = Arc::downgrade(app_context);
    let worker_job_queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: config.router_config.job_queue_capacity,
            max_concurrent_jobs: config.router_config.job_queue_concurrency,
        },
        weak_context,
    );
    #[expect(
        clippy::expect_used,
        reason = "OnceLock initialization during startup; double-init is a fatal bug"
    )]
    app_context
        .worker_job_queue
        .set(worker_job_queue)
        .expect("JobQueue should only be initialized once");

    // Initialize typed workflow engines
    let engines = WorkflowEngines::new(&config.router_config);

    // Subscribe logging to all workflow engines
    engines.subscribe_all(Arc::new(LoggingSubscriber)).await;

    #[expect(
        clippy::expect_used,
        reason = "OnceLock initialization during startup; double-init is a fatal bug"
    )]
    app_context
        .workflow_engines
        .set(engines)
        .expect("WorkflowEngines should only be initialized once");
    debug!(
        "Workflow engines initialized (health check timeout: {}s)",
        config.router_config.health_check.timeout_secs
    );

    // Submit startup tokenizer job if tokenizer path is configured
    // This runs before worker initialization to ensure tokenizer is available
    if config.router_config.disable_tokenizer_autoload {
        info!("Tokenizer autoload disabled via config; skipping startup tokenizer load");
    } else if let Some(tokenizer_source) = config
        .router_config
        .tokenizer_path
        .as_ref()
        .or(config.router_config.model_path.as_ref())
    {
        info!("Loading startup tokenizer from: {}", tokenizer_source);

        #[expect(
            clippy::expect_used,
            reason = "JobQueue was just initialized above; absence is unreachable"
        )]
        let job_queue = app_context
            .worker_job_queue
            .get()
            .expect("JobQueue should be initialized");

        let tokenizer_config = TokenizerConfigRequest {
            id: TokenizerRegistry::generate_id(),
            name: tokenizer_source.clone(),
            source: tokenizer_source.clone(),
            chat_template_path: config.router_config.chat_template.clone(),
            cache_config: config.router_config.tokenizer_cache.to_option(),
            fail_on_duplicate: false,
            for_worker: false,
        };

        let job = Job::AddTokenizer {
            config: Box::new(tokenizer_config),
        };

        job_queue
            .submit(job)
            .await
            .map_err(|e| format!("Failed to submit startup tokenizer job: {e}"))?;

        info!("Startup tokenizer job submitted (will complete in background)");
    }

    // A worker that no workflow registers or removes here (a mesh peer's,
    // or one a controller's worker list told) gets its model's tokenizer
    // job and the close of its pooled encode connections from the
    // registry's events.
    spawn_worker_event_reactions(app_context);

    info!(
        "Initializing workers for routing mode: {:?}",
        config.router_config.mode
    );

    // Submit worker initialization job to queue
    #[expect(
        clippy::expect_used,
        reason = "JobQueue was initialized above; absence is unreachable"
    )]
    let job_queue = app_context
        .worker_job_queue
        .get()
        .expect("JobQueue should be initialized");
    let job = Job::InitializeWorkersFromConfig {
        router_config: Box::new(config.router_config.clone()),
    };
    job_queue
        .submit(job)
        .await
        .map_err(|e| format!("Failed to submit worker initialization job: {e}"))?;

    info!("Worker initialization job submitted (will complete in background)");

    if let Some(mcp_config) = &config.router_config.mcp_config {
        info!("Found {} MCP server(s) in config", mcp_config.servers.len());
        let mcp_job = Job::InitializeMcpServers {
            mcp_config: Box::new(mcp_config.clone()),
        };
        job_queue
            .submit(mcp_job)
            .await
            .map_err(|e| format!("Failed to submit MCP initialization job: {e}"))?;
    } else {
        info!("No MCP config provided, skipping MCP server initialization");
    }
    Ok(())
}

/// The mesh server bound and prepared, before the admin and HTTP listeners
/// bind; `None` without a mesh: the listener against the configured address,
/// the TLS configuration from the mesh TLS material (the mesh TLS flags check
/// only that their files exist), the gossip service and its controller. It
/// runs before the other listeners bind because a failure here, a held port
/// or bad material, used to be one error line from the mesh server's task a
/// second after the gateway was already serving (`Mesh server failed: ...`
/// once, `/readiness` ready), as a node outside the mesh with its rate limits
/// and worker state shared with nobody; now it fails the start. The prepared
/// server serves once every listener is bound.
async fn prepare_mesh_server(
    mesh_server: Option<MeshServer>,
    mesh_server_config: Option<&MeshServerConfig>,
) -> Result<Option<PreparedMeshServer>, String> {
    let Some((mesh_server, mesh_server_config)) = mesh_server.zip(mesh_server_config) else {
        return Ok(None);
    };
    let mesh_addr = mesh_server_config.bind_addr;
    let mesh_listener = tokio::net::TcpListener::bind(mesh_addr)
        .await
        .map_err(|e| {
            format!("Failed to bind the mesh listener on {mesh_addr} (--mesh-port): {e}")
        })?;
    let flags = if mesh_server_config.mtls_config.is_some() {
        "--enable-mesh with --mesh-tls-ca-cert, --mesh-tls-cert and --mesh-tls-key"
    } else {
        "--enable-mesh"
    };
    let prepared = mesh_server
        .prepare_with_listener(mesh_listener)
        .await
        .map_err(|e| format!("Failed to start the mesh server ({flags}): {e:#}"))?;
    Ok(Some(prepared))
}

/// Run the gateway on `runtime` with no extension of a host. See
/// [`run_with`] for shutdown behavior.
pub fn run(
    runtime: &tokio::runtime::Runtime,
    config: ServerConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    run_with(runtime, config, Extensions::default())
}

/// [`startup_with`] on `runtime` to its end, then the process-wide observability
/// closed behind it, on every exit alike: the log writers are flushed and
/// stopped, then the tracer is flushed and shut down (a bounded wait, see
/// [`otel_trace::shutdown_otel`]), and only then is the result read. A
/// failed start-up used to return before the tracer's shutdown, and the
/// spans the batch exporter still held were lost with the process. The
/// result is `startup_with`'s own: the error line and the exit code are the
/// caller's, as before. The runtime stays up throughout: the exporter's
/// connection lives on it, and the shutdown is driven from it, so a
/// current-thread runtime serves as well as a multi-thread one.
///
/// For a caller whose process goes on after the server (a language
/// binding), [`startup_with`] alone is the entry point.
pub fn run_with(
    runtime: &tokio::runtime::Runtime,
    config: ServerConfig,
    extensions: Extensions,
) -> Result<(), Box<dyn std::error::Error>> {
    let served = runtime.block_on(Box::pin(startup_with(config, extensions)));
    // The writer threads outlive `startup` (a process may start more than one
    // router); flush and stop them now that this process is done logging.
    logging::close_logging();
    // Driven from the runtime: on a current-thread runtime nothing else polls
    // the exporter's connection while the shutdown waits for the export.
    if let Err(e) = runtime.block_on(runtime.spawn_blocking(otel_trace::shutdown_otel)) {
        #[expect(
            clippy::print_stderr,
            reason = "close_logging above stopped the writers; stderr is the one channel left"
        )]
        {
            eprintln!("[tracing] OpenTelemetry shutdown task failed: {e}");
        }
    }
    served
}

/// The listeners `bind_listeners` bound, for `serve_listeners`.
struct BoundListeners {
    /// The HTTP listener's address, as configured.
    addr: std::net::SocketAddr,
    /// The HTTP (data) listener.
    data: std::net::TcpListener,
    /// The admin listener (`--admin-port`); `None` without one.
    admin: Option<std::net::TcpListener>,
}

/// The accept queue a client-facing listener asks for: more than a host
/// allows, so the kernel caps it at the host's own maximum
/// (`net.core.somaxconn` on Linux).
const LISTEN_QUEUE: u32 = i32::MAX.unsigned_abs();

/// A listener on `addr` with [`LISTEN_QUEUE`] asked for. The runtime's own
/// bind takes no queue length and its socket queued 128 connections on a
/// host that allows 4096: a burst of new connections overflowed it. Runs
/// inside the runtime: the socket registers with its reactor before
/// `into_std` hands it back.
fn listen_on(addr: std::net::SocketAddr) -> std::io::Result<std::net::TcpListener> {
    let socket = match addr {
        std::net::SocketAddr::V4(_) => tokio::net::TcpSocket::new_v4()?,
        std::net::SocketAddr::V6(_) => tokio::net::TcpSocket::new_v6()?,
    };
    // As the runtime's bind sets it: a restart takes its port back at once.
    #[cfg(not(windows))]
    socket.set_reuseaddr(true)?;
    socket.bind(addr)?;
    socket.listen(LISTEN_QUEUE)?.into_std()
}

/// The admin and HTTP listeners, bound in that order after the mesh
/// listener, eagerly: a port another process holds fails the start here,
/// before anything serves (the comments inside say why each binds where it
/// does and how).
fn bind_listeners(
    addr: std::net::SocketAddr,
    admin_addr: Option<std::net::SocketAddr>,
) -> Result<BoundListeners, String> {
    // The admin listener binds now, before the HTTP listener, as the mesh
    // listener did in `startup` before this call: a port another process
    // holds fails the start here, before anything serves.
    let admin_listener = match admin_addr {
        Some(admin_addr) => Some(listen_on(admin_addr).map_err(|e| {
            format!("Failed to bind the admin listener on {admin_addr} (--admin-port): {e}")
        })?),
        None => None,
    };
    // The HTTP listener binds now, eagerly, the last of the listeners: a port
    // another process holds fails the start here, before `startup` lets the
    // mesh server join the cluster. Served from the socket in
    // `serve_listeners`.
    let listener =
        listen_on(addr).map_err(|e| format!("Failed to bind the HTTP listener on {addr}: {e}"))?;
    info!("Starting server on {addr}");
    Ok(BoundListeners {
        addr,
        data: listener,
        admin: admin_listener,
    })
}

#[derive(Clone)]
enum ListenerHandle {
    Http(axum_server::Handle<std::net::SocketAddr>),
    Https(tls::HttpsListenerHandle),
}

impl ListenerHandle {
    fn graceful_shutdown(&self, timeout: Option<Duration>) {
        match self {
            Self::Http(handle) => handle.graceful_shutdown(timeout),
            Self::Https(handle) => handle.graceful_shutdown(timeout),
        }
    }
}

enum ListenerServeMode {
    Http(axum_server::Handle<std::net::SocketAddr>),
    Https {
        tls_state: tls::ListenerTlsState,
        handle: tls::HttpsListenerHandle,
    },
}

/// What each listener serves, as the two futures `serve_together` runs: the
/// admin listener the control plane, with the data listener's TLS material
/// and connection timeouts but outside its connection limit; the data
/// listener the data plane behind the limit. The connection bounds are read
/// from the router configuration and logged here; both servings drain
/// through their handles.
fn serve_listeners(
    listeners: BoundListeners,
    apps: GatewayApps,
    data_mode: ListenerServeMode,
    admin_mode: ListenerServeMode,
    router_config: &RouterConfig,
) -> Result<(Serving, Serving), Box<dyn std::error::Error>> {
    let BoundListeners {
        addr,
        data: listener,
        admin: admin_listener,
    } = listeners;
    let GatewayApps {
        data: app,
        admin: admin_app,
    } = apps;
    // Bounds on connections that carry no request (a head that never
    // arrives or stalls, an idle keep-alive connection); a request in flight,
    // an open streaming response included, is never cut here.
    let connection_timeouts = ConnectionTimeouts::from_secs(
        router_config.header_read_timeout_secs,
        router_config.idle_connection_timeout_secs,
    );
    info!(
        header_read_timeout_secs = router_config.header_read_timeout_secs,
        idle_connection_timeout_secs = router_config.idle_connection_timeout_secs,
        "HTTP connection timeouts (0 = disabled)"
    );
    // The bound on the connections open at once (see [`connection_limit`]):
    // a connection beyond it is closed at accept, unanswered. 0 is no bound.
    let max_connections = router_config.max_connections;
    info!(
        max_connections,
        "HTTP connection limit on the data listener (0 = unlimited; the admin listener has a bound \
         of its own, the probe listener none)"
    );
    // The admission limit the bound is compared with is the effective one
    // (the one resolution of `max_concurrent_requests`, shared with the
    // admission bucket).
    let admission_limit = effective_max_concurrent_requests(router_config.max_concurrent_requests);
    if let Some(admission_limit) =
        admission_limit.filter(|limit| max_connections > 0 && max_connections < *limit)
    {
        warn!(
            max_connections,
            admission_limit,
            "The connection limit is below the admission limit: clients on HTTP/1, one request \
             per connection, are refused at the listener (a closed connection, no response) \
             before admission can queue or answer them"
        );
    }

    // The admin listener serves the control plane with the data listener's
    // TLS material and connection timeouts, but outside its connection limit
    // (`--max-connections`), so the control plane and the probes it serves
    // stay reachable while the data plane is saturated; it drains with it
    // (`startup`'s shutdown handler closes both handles together). Its own
    // bound (`--admin-max-connections`) is the same acceptor over its own
    // permits, counted in the same series.
    let admin_max_connections = router_config.admin_max_connections;
    let admin_serving: Serving = match (admin_listener, admin_app) {
        (Some(admin_listener), Some(admin_app)) => {
            let admin_addr = admin_listener.local_addr()?;
            info!(
                admin_max_connections,
                "HTTP connection limit on the admin listener (0 = unlimited)"
            );
            info!(
                "Admin listener serving the control plane on {admin_addr} (--admin-port): the \
                 admin, worker-registry and RL routes answer there, and 404 on {addr}"
            );
            match admin_mode {
                ListenerServeMode::Https {
                    tls_state,
                    handle: admin_handle,
                } => Box::pin(tls::prepare_https_listener(tls::HttpsListenerParams {
                    tcp_listener: admin_listener,
                    local_addr: admin_addr,
                    router: admin_app,
                    tls_state,
                    timeouts: connection_timeouts,
                    listener: BoundedListener::Admin,
                    max_connections: admin_max_connections,
                    handle: admin_handle,
                })?),
                ListenerServeMode::Http(admin_handle) => {
                    let admin_app =
                        admin_app.into_make_service_with_connect_info::<std::net::SocketAddr>();
                    Box::pin(
                        axum_server::from_tcp(admin_listener)?
                            .acceptor(ConnectionLimitAcceptor::new(
                                http_acceptor(connection_timeouts),
                                BoundedListener::Admin,
                                admin_max_connections,
                            ))
                            .handle(admin_handle)
                            .serve(admin_app),
                    )
                }
            }
        }
        _ => Box::pin(std::future::ready(Ok(()))),
    };
    let data_serving: Serving = match data_mode {
        ListenerServeMode::Https { tls_state, handle } => {
            if let Some(client_auth) = router_config.effective_server_client_auth() {
                info!(
                    client_auth = client_auth.as_str(),
                    client_cas = router_config.server_client_ca_certs().len(),
                    "TLS enabled with inbound client certificate authentication (mTLS)"
                );
            } else {
                info!("TLS enabled");
            }
            let local_addr = listener.local_addr()?;
            Box::pin(tls::prepare_https_listener(tls::HttpsListenerParams {
                tcp_listener: listener,
                local_addr,
                router: app,
                tls_state,
                timeouts: connection_timeouts,
                listener: BoundedListener::Data,
                max_connections,
                handle,
            })?)
        }
        ListenerServeMode::Http(handle) => {
            let app = app.into_make_service_with_connect_info::<std::net::SocketAddr>();
            Box::pin(
                axum_server::from_tcp(listener)?
                    .acceptor(ConnectionLimitAcceptor::new(
                        http_acceptor(connection_timeouts),
                        BoundedListener::Data,
                        max_connections,
                    ))
                    .handle(handle)
                    .serve(app),
            )
        }
    };
    Ok((data_serving, admin_serving))
}

/// The context of this process, built over what the host added: its
/// worker connector and its table of policy stages.
async fn build_app_context(
    config: &ServerConfig,
    extensions: Extensions,
) -> Result<Arc<AppContext>, String> {
    Ok(Arc::new(
        AppContext::from_config_with_extensions(
            config.router_config.clone(),
            config.router_config.request_timeout_secs,
            config.webrtc_bind_addr,
            config.webrtc_stun_server.clone(),
            extensions.connector,
            stages_of_the_count(config, extensions.policy_stages),
        )
        .await?,
    ))
}

/// The host's table, promising the engine a count of gateways
/// ([`StageRegistry::stating_hosts`]) where the gateway counts them itself.
fn stages_of_the_count(config: &ServerConfig, own: Option<StageRegistry>) -> Option<StageRegistry> {
    if !config.count_source().is_own() {
        return own;
    }
    Some(own.unwrap_or_else(StageRegistry::builtin).stating_hosts())
}

/// What `--check-policy-spec` asks: the policy spec of `config` checked as
/// a start checks it first ([`AppContextBuilder::spec_checked`]), over the
/// table of policy stages the host added. Nothing is built or started, and
/// a refusal reads as a start's own. A spec that passes is warned of as a
/// start's engine warns of the spec it takes: the check starts no engine
/// to say so.
pub(crate) fn policy_spec_checked(
    config: &ServerConfig,
    extensions: Extensions,
) -> Result<(), String> {
    let (policy, _, _) = AppContextBuilder::spec_checked(
        &config.router_config,
        stages_of_the_count(config, extensions.policy_stages),
    )?;
    if let Some((_, spec)) = &policy {
        smg_grand_central::engine::InProcess::warn_of_start(spec);
    }
    Ok(())
}

/// What the start line says places this process's requests: the policy
/// spec Grand Central runs in place of the one the routing settings
/// mean, by its path where it was read from one, and the routing
/// settings' policy everywhere else.
fn start_line_policy(config: &RouterConfig) -> String {
    match (&config.policy_spec, &config.policy_spec_path) {
        (None, _) => format!("{:?}", config.policy),
        (Some(_), Some(path)) => format!("spec {path}"),
        (Some(_), None) => "a supplied spec".to_owned(),
    }
}

/// What the start says once, behind the spec's taking, where Grand
/// Central decides this process's requests
/// ([`RouterConfig::engine_decides`]): in which mode, and by which policy
/// spec. The controller's address reads as the configuration states it:
/// the validator refuses one that holds a userinfo. `None` where the
/// classic policies decide.
fn start_line_engine(config: &RouterConfig) -> Option<String> {
    if !config.engine_decides() {
        return None;
    }
    let spec = match (&config.policy_spec, &config.policy_spec_path) {
        (None, _) => "the policy spec that the routing settings mean".to_owned(),
        (Some(_), Some(path)) => format!("the policy spec {path}"),
        (Some(_), None) => "a supplied policy spec".to_owned(),
    };
    Some(match &config.grand_central_address {
        None => format!("Grand Central decides in process, by {spec}"),
        Some(address) => format!(
            "Grand Central decides in remote mode: this gateway asks the controller at {address}, and runs {spec} until that controller sends its own"
        ),
    })
}

/// The refusal of what stands beside a controller's address and writes the
/// worker registry or the count of gateways too: the discovery's runtime
/// settings, the mesh, or a watch of router pods. It reads as the
/// validator's refusals of the address do: the field, its value and the
/// reason, which names the flags to remove. `None` for a gateway under no
/// controller, and for one that brings none of them.
fn beside_a_controller(config: &ServerConfig) -> Option<ConfigError> {
    let address = config.router_config.grand_central_address.as_ref()?;
    let workers = "the controller supplies the workers: remove";
    let reason = if config.service_discovery_config.is_some() {
        format!("{workers} --service-discovery and --discovery-provider")
    } else if config.mesh_server_config.is_some() {
        format!("{workers} --enable-mesh")
    } else if count_source(false, config.count_watch().as_ref(), false).is_own() {
        "the controller counts the gateways: remove --router-selector".to_owned()
    } else {
        return None;
    };
    Some(ConfigError::invalid_value(
        "grand_central_address",
        address,
        reason,
    ))
}

/// Start the gateway listeners and drain them within the configured shutdown budget.
pub async fn startup(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    Box::pin(startup_with(config, Extensions::default())).await
}

/// [`startup`] with the host's extensions.
pub async fn startup_with(
    config: ServerConfig,
    extensions: Extensions,
) -> Result<(), Box<dyn std::error::Error>> {
    Box::pin(startup_with_inner(config, extensions, None, true)).await
}

/// Test entry point for [`startup_with`] that accepts a pre-built local
/// `PrometheusHandle` and skips installing the process-global tracing
/// subscriber so unit tests can exercise the full startup error path
/// (including metrics + probe port cleanup) without mutating global metrics
/// or poisoning `#[traced_test]` tests.
#[cfg(test)]
pub(crate) async fn startup_with_metrics_handle(
    config: ServerConfig,
    extensions: Extensions,
    metrics_handle: Option<PrometheusHandle>,
) -> Result<(), Box<dyn std::error::Error>> {
    Box::pin(startup_with_inner(
        config,
        extensions,
        metrics_handle,
        false,
    ))
    .await
}

/// Why a gateway that requires peer TLS does not start with the mesh.
const MESH_BESIDE_PEER_TLS: &str = "Incompatible configuration: --require-peer-tls: the gateway \
     cannot start with the mesh (--enable-mesh), which carries request text outside the \
     connections under the peer rules";

async fn startup_with_inner(
    config: ServerConfig,
    extensions: Extensions,
    prebuilt_metrics_handle: Option<PrometheusHandle>,
    init_logging: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    install_crypto_provider();

    // Defense in depth: the CLI and Python bindings both validate via
    // `RouterConfigBuilder::build()` before reaching here, but `RouterConfig`
    // is public and `Deserialize`, so a Rust library caller can construct
    // `ServerConfig` directly (or deserialize it) and call `startup` without
    // ever going through the builder. Validate here too so `tenant_api_keys`
    // (and everything else `ConfigValidator` checks) is enforced regardless
    // of construction path — a bypassed empty/duplicate tenant key would
    // otherwise silently reach `AuthConfig`.
    config.router_config.validate()?;
    // Validate file-backed worker CA source digests before initializing
    // process-global logging/Prometheus recorders or binding any listeners.
    if config.secrets_auto_reload {
        WorkerTlsReloader::validate_router_config(&config.router_config)?;
    }
    // A gateway that requires peer TLS does not start with the mesh, which
    // replicates between gateways outside the peer rules. The mesh
    // configuration is not part of `RouterConfig`, out of the validator's
    // sight, so it is refused here, the one place every caller passes.
    if config.router_config.require_peer_tls && config.mesh_server_config.is_some() {
        return Err(MESH_BESIDE_PEER_TLS.into());
    }
    // The dial of `grpcs://` workers, where the configuration holds one:
    // files that do not read refuse the start here, before any listener is
    // bound. The rules are held, and their files watched, until the server
    // stops.
    let worker_peer_rules = WorkerPeerRules::start(&config.router_config)?;
    // A gateway under a controller follows the controller's worker list, and
    // nothing else writes its registry. The discovery's runtime settings and
    // the mesh, which shares each gateway's workers with its peers, stand
    // beside the router configuration, out of the validator's sight: refused
    // here, the one place the CLI, the Python binding and a library caller
    // all pass.
    if let Some(refused) = beside_a_controller(&config) {
        return Err(refused.into());
    }
    let count_source = config.count_source();
    // The mesh listener's port against the others: the mesh configuration is
    // not part of `RouterConfig`, so the validator cannot see it, and this is
    // the one place the CLI, the Python binding and a library caller all pass.
    if let Some(mesh_server_config) = &config.mesh_server_config {
        validate_mesh_listener_port(
            mesh_server_config.bind_addr.port(),
            config.router_config.port,
            config
                .prometheus_config
                .as_ref()
                .map(|prometheus_config| prometheus_config.port),
            config.router_config.health_check_port,
            config.router_config.admin_port,
        )?;
    }

    // The TLS material (and optional inbound client CA bundle) is parsed
    // before anything binds: a certificate, key, or client CA file the gateway
    // could read but not use fails here, before any listener comes up.
    let (tls_state, tls_reloader, listener_peer_trust) =
        match tls::build_rustls_config_from_router(&config.router_config)
            .map_err(|e| format!("Failed to create TLS config: {e}"))?
        {
            Some(prepared) => (
                Some(prepared.listener),
                prepared.reloader,
                prepared.peer_trust,
            ),
            None => (None, None, None),
        };
    // The files of the listener's peer rules are watched until the server
    // stops.
    let _listener_peer_watch = listener_peer_trust.as_ref().map(PeerTrust::watch);

    static LOGGING_INITIALIZED: AtomicBool = AtomicBool::new(false);

    if let Some(trace_config) = &config.router_config.trace_config {
        otel_trace::otel_tracing_init(
            trace_config.enable_trace,
            Some(&trace_config.otlp_traces_endpoint),
        )?;
    }

    let _log_guard = if !init_logging || LOGGING_INITIALIZED.swap(true, Ordering::SeqCst) {
        None
    } else {
        Some(logging::init_logging(
            LoggingConfig {
                level: config
                    .log_level
                    .as_deref()
                    .and_then(|s| match s.to_uppercase().parse::<Level>() {
                        Ok(l) => Some(l),
                        Err(_) => {
                            warn!("Invalid log level string: '{s}'. Defaulting to INFO.");
                            None
                        }
                    })
                    .unwrap_or(Level::INFO),
                json_format: config.log_json,
                log_dir: config.log_dir.clone(),
                colorize: logging::color_for_stdout(),
                log_file_name: "smg".to_string(),
                log_targets: None,
            },
            config.router_config.trace_config.clone(),
        ))
    };

    // The runtime was built by the caller (the CLI's `main`, the Python
    // binding, a library caller) before the subscriber existed: its size is
    // logged here, where the line reaches the log. `pinned` is the
    // configuration's say; only the CLI's `main` sizes its runtime from it.
    info!(
        worker_threads = tokio::runtime::Handle::current().metrics().num_workers(),
        pinned = config.router_config.runtime_worker_threads.is_some(),
        "Tokio runtime sized"
    );
    // A pinned count well above the CPUs available to the process is the
    // operator's choice, served with a warning: a worker thread beyond the
    // CPUs only waits for one. The ceiling on the count is the validator's,
    // and reads nothing of the host.
    if let Some(warning) = config
        .router_config
        .runtime_worker_threads
        .and_then(|threads| runtime_worker_threads_oversubscription(threads, available_cpus()))
    {
        tracing::warn!("{warning}");
    }
    // A credential written into a gRPC worker URL is never sent: said here,
    // once per listed URL, where the line reaches the log (the validator runs
    // before the subscriber exists); the add-worker route says it at
    // registration.
    for warning in unused_credentials_warnings(&config.router_config.mode) {
        tracing::warn!("{warning}");
    }
    // Two settings the operator's configuration still carries and that
    // choose nothing where an engine's ranks are registered as workers: the
    // configuration runs, with the word that the setting does nothing. And
    // the settings stated beside a controller's address that reach no
    // followed worker.
    for warning in [
        dp_aware_deprecation_warning(config.router_config.dp_aware),
        dp_minimum_tokens_scheduler_scope_warning(config.router_config.dp_minimum_tokens_scheduler),
        ConfigValidator::grand_central_address_scope_warning(&config.router_config),
    ]
    .into_iter()
    .flatten()
    {
        tracing::warn!("{warning}");
    }

    // Who else can read the private key files: checked here, once the
    // subscriber exists, so the line reaches the log (the configuration is
    // validated before logging starts).
    if let Some(path) = &config.router_config.server_key_path {
        tls::warn_if_private_key_is_shared(std::path::Path::new(path), "--tls-key-path");
    }
    if let Some(path) = config.router_config.client_key_path() {
        tls::warn_if_private_key_is_shared(std::path::Path::new(path), "--client-key-path");
    }
    if let Some(mtls) = config
        .mesh_server_config
        .as_ref()
        .and_then(|mesh| mesh.mtls_config.as_ref())
    {
        tls::warn_if_private_key_is_shared(&mtls.server_key_path, "--mesh-tls-key");
    }

    // Seed the process-wide multimodal tensor transport defaults from the
    // resolved router config; per-worker specs still override at request time.
    use crate::routers::grpc::multimodal::{
        enforce_jpeg_decoder_policy, init_mm_settings, init_mm_transport_defaults,
        report_jpeg_decoder, spawn_buffer_pool_trim, MultimodalSettings,
    };
    // A gateway that requires peer TLS keeps every tensor on its gRPC
    // connections: a worker's own spec moves none to shared memory.
    init_mm_transport_defaults(
        config.router_config.multimodal_tensor_transport,
        config.router_config.multimodal_shm_min_bytes,
        config.router_config.require_peer_tls,
    );
    // Flag > env > default, resolved once; an unreadable env value stops
    // startup here rather than at router creation.
    let mm_settings = MultimodalSettings::resolve(&config.router_config)
        .map_err(|error| format!("multimodal settings: {error:#}"))?;
    llm_multimodal::init_log_video_decode_timing(mm_settings.log_mm_timing.value);
    let turbojpeg = mm_settings.turbojpeg.value;
    init_mm_settings(mm_settings);

    // The metrics recorder is installed now so start-up records land in it;
    // its listener binds further down, once every configuration read that
    // can still fail (storage hooks, policy files, store connections) has
    // happened, right before the probe and HTTP listeners: nothing binds
    // before a fatal configuration error.
    let metrics_handle = match prebuilt_metrics_handle {
        Some(handle) => Some(handle),
        None => config.prometheus_config.as_ref().map(|prometheus_config| {
            let handle = metrics::start_prometheus(prometheus_config.clone());
            // This start hands the handle to its own metrics listener and to
            // nothing else, and that listener's scrape appends the per-worker
            // store's text to the exporter's: the histogram families record in
            // the store's fixed cells, from the first series on.
            if worker_series::keep_histograms() {
                debug!("Histogram families record in the per-worker series store's cells");
            } else {
                warn!("Histogram families stay with the exporter: one registered there first");
            }
            metrics::init_startup_series();
            handle
        }),
    };

    // The JPEG decoder report and the TurboJPEG policy come after the
    // recorder: the report sets its gauges (`smg_mm_turbojpeg_available`,
    // `smg_mm_webp_available`) on every call, on the recorder in force (the
    // log lines alone are said once per process); the gauges must land in the
    // recorder /metrics serves, not the no-op one before it. The policy is
    // still enforced once, in every routing mode and before anything binds:
    // under `require` a host without the library stops the process here,
    // where a refusal at router creation would be turned into a warning by
    // the gateway's try-register (--enable-igw) and the process would start
    // with no gRPC router behind its routes.
    report_jpeg_decoder();
    enforce_jpeg_decoder_policy(turbojpeg)
        .map_err(|error| format!("TurboJPEG policy: {error:#}"))?;

    // Build the mesh server if configured. Starting gossip is deferred until
    // MeshAdapters has registered the `worker:`/`rl:` CRDT namespaces below —
    // a remote op arriving for an unregistered prefix would merge through the
    // default last-writer-wins engine with the wrong semantics.
    let (mesh_server, mesh_handler) = match &config.mesh_server_config {
        Some(mesh_server_config) => {
            let (server, handler) = MeshServerBuilder::from(mesh_server_config).build();
            (Some(server), Some(Arc::new(handler)))
        }
        None => (None, None),
    };

    info!(
        "Starting router on {}:{} | mode: {:?} | policy: {} | max_payload: {}MB",
        config.router_config.host,
        config.router_config.port,
        config.router_config.mode,
        start_line_policy(&config.router_config),
        config.router_config.max_payload_size / (1024 * 1024)
    );

    let app_context = build_app_context(&config, extensions).await?;
    // A worker the rules of grpcs:// workers come to refuse leaves service
    // at the read of the files that refuses it.
    if let Some(rules) = &worker_peer_rules {
        rules.follow(&app_context.worker_registry);
    }
    // Said behind the spec's taking: a start that refuses its spec ended
    // above, and says none of it.
    if let Some(line) = start_line_engine(&config.router_config) {
        info!("{line}");
    }
    // The history store's size on /metrics, from the stores that can count.
    if config.prometheus_config.is_some() {
        history_metrics::spawn_sampler(Arc::clone(&app_context));
    }
    // The media crate's buffer pool gives its idle buffers back at rest.
    spawn_buffer_pool_trim();

    // Register the CRDT namespaces and start the inbound sync adapters now;
    // gossip starts further down, after the metrics and probe listeners are
    // bound. Order matters: see the note at the mesh build above.
    let mesh_adapters = mesh_handler.as_ref().map(|handler| {
        MeshAdapters::start(
            handler.mesh_kv(),
            handler.self_name.clone(),
            app_context.worker_registry.clone(),
            handler.state.clone(),
            app_context.policy_registry.clone(),
        )
    });

    if config.prometheus_config.is_some() {
        app_context.inflight_tracker.start_sampler(20);
    }

    // The job queue, the typed workflow engines and the start-up jobs on
    // them: the tokenizer, the workers from the configuration, the MCP
    // servers; the jobs complete in the background.
    start_workflow_engines(&app_context, &config).await?;

    // Note: MCP orchestrator handles background refresh internally via refresh channel
    // configured by inventory.refresh_interval in mcp.yaml

    let worker_stats = app_context.worker_registry.stats();
    info!(
        "Workers initialized: {} total, {} healthy",
        worker_stats.total_workers, worker_stats.healthy_workers
    );

    let gateway = Gateway::from_config(&config, &app_context).await?;

    // WorkerManager owns the background health check loop. Its handle must
    // outlive the server to keep the task alive — bind it here so its Drop
    // (which aborts the task) runs at server shutdown. `maybe_start` decides
    // whether the loop has any work to do (health polling and/or promoting
    // workers that wait on the connect signal) and skips it otherwise. ZMQ
    // workers are promoted only by the connect signal, so pass the configured
    // transport up front: config workers register in the background after this
    // point, so the registry cannot yet reveal them. A gateway under a
    // controller starts no loop: the controller probes the workers, and its
    // worker list tells each worker's status.
    let under_controller = app_context.follows_controller();
    let _worker_manager = (!under_controller)
        .then(|| {
            WorkerManager::maybe_start(
                app_context.worker_registry.clone(),
                WorkerManagerConfig {
                    default_check_interval_secs: config
                        .router_config
                        .health_check
                        .check_interval_secs,
                    remove_unhealthy: config.router_config.unhealthy_removal_scope(),
                },
                app_context
                    .worker_job_queue
                    .get()
                    .map(|queue| Arc::clone(queue) as Arc<dyn WorkerJobs>),
                !config.router_config.health_check.disable_health_check,
                config.router_config.connection_mode == ConnectionMode::Zmq,
            )
        })
        .flatten();

    // WorkerMonitor subscribes to registry events. Starting its event
    // loop here (after the synchronous worker population in
    // Gateway::from_config above) means the bootstrap reconcile
    // captures every worker that exists at this point and the event
    // task picks up everything registered afterwards. A gateway under a
    // controller polls no load: the workers' reports go to the controller
    // alone, and its own engine decides without them.
    let worker_monitor = app_context.worker_monitor.as_ref();
    if let Some(worker_monitor) = worker_monitor.filter(|_| !under_controller) {
        worker_monitor.start_event_loop();
        debug!("Started WorkerMonitor event loop");
    }

    let admission_queue =
        if app_context.rate_limiter.is_some() && config.router_config.queue_size > 0 {
            debug!(
                "Admission queue enabled (size: {}, timeout: {}s)",
                config.router_config.queue_size, config.router_config.queue_timeout_secs
            );
            Some(Arc::new(AdmissionQueue::new(
                config.router_config.queue_size,
                Duration::from_secs(config.router_config.queue_timeout_secs),
            )))
        } else {
            None
        };

    if app_context.rate_limiter.is_none() {
        info!("Admission control is disabled (max_concurrent_requests = 0)");
    } else if admission_queue.is_none() {
        debug!(
            "Admission queue disabled (queue_size = 0): requests past the in-flight bound are rejected at once"
        );
    }

    // Get mesh cluster state and port before moving mesh_handler into app_state
    let mesh_cluster_state = mesh_handler.as_ref().map(|h| h.state.clone());
    let mesh_port = config
        .mesh_server_config
        .as_ref()
        .map(|c| c.advertise_addr.port());

    // The readiness state, the metrics listener, the sweeper and the probe
    // listener: the router and the app context are built (the storage hooks,
    // policy files and store connections are behind us), so the listeners
    // among them bind now, before `ControlPlaneAuthState::try_init` (which may
    // wait on OIDC/JWKS network fetches) and before the admin and HTTP
    // listeners. `observability_guard` releases the metrics and probe sockets
    // if any later startup step (such as `--secrets-auto-reload` watcher setup
    // or listener bind) fails, and is disarmed once all listeners are bound.
    let (probe_state, mut observability_guard) =
        start_observability_guarded(&config, &app_context, metrics_handle).await?;

    // Every fallible step until `bind_listeners` awaits `observability_guard.shutdown()`
    // before returning so metrics and probe ports are closed before `startup_with`
    // returns `Err` (including on a `current_thread` runtime). All guarded calls
    // return concrete `Send` errors so `err` stays concrete across `.await`
    // (preserving downcasting / `Error::source` chains and `startup_with: Send`).
    macro_rules! try_guarded {
        ($expr:expr) => {
            match $expr {
                Ok(val) => val,
                Err(err) => {
                    observability_guard.shutdown().await;
                    return Err(err.into());
                }
            }
        };
    }

    // Initialize control plane authentication if configured
    let control_plane_auth_state =
        smg_auth::ControlPlaneAuthState::try_init(config.control_plane_auth.as_ref()).await;

    // Serving routes accept both the shared key and per-tenant keys, so the
    // rate limiter (and anything else keyed on tenant identity) can tell
    // tenants apart. Admin/worker-management routes must NOT accept tenant
    // keys when falling back to simple API-key auth (no control-plane auth
    // configured) — a tenant credential must not be able to reach
    // `/workers`, `/flush_cache`, etc. Only the shared gateway-wide key does.
    let serving_auth_config = app_context.gateway_auth.clone();
    let admin_auth_config = AuthConfig::new(config.router_config.api_key.clone());

    // The reload of the keys a file gave, sharing the sets the layers read:
    // the serving set, the control-plane set, and the admin routes' fallback
    // when no control-plane keys are configured, so a rotated shared key
    // leaves the admin routes too.
    let secrets = SecretReloader::new(
        config.secret_files.clone(),
        &config.secret_sources,
        config.router_config.api_key.as_deref(),
        &config.router_config.tenant_api_keys,
        KeySets {
            serving: app_context.gateway_auth.clone(),
            control_plane: control_plane_auth_state
                .as_ref()
                .map(|state| state.keys.clone()),
            admin_fallback: control_plane_auth_state
                .is_none()
                .then(|| admin_auth_config.clone()),
        },
    )
    .map(Arc::new);
    // Background watchers and discovery tasks cancelled automatically when
    // `startup_with` returns (normal shutdown or any early startup error).
    let mut discovery_tasks = DiscoveryTasks::default();
    // `--secrets-auto-reload`: the key files, server TLS files, and worker TLS
    // files watched, a change reloading them without a restart; a directory
    // that cannot be watched refuses the start (shutting down
    // `observability_guard` and releasing the metrics/probe sockets before
    // returning).
    let secrets_auto_reload = if config.secrets_auto_reload {
        let worker_tls_reloader = try_guarded!(WorkerTlsReloader::from_router_config(
            &config.router_config,
            Arc::clone(&app_context.worker_client_cache),
            app_context.followed_worker_client_cache(),
        ))
        .map(Arc::new);
        let mut watched_names: Vec<&str> = Vec::new();
        if let Some(reloader) = &secrets {
            discovery_tasks
                .push(try_guarded!(start_auto_reload(Arc::clone(reloader))).abort_handle());
            watched_names.extend(reloader.files().names());
        }
        if let Some(reloader) = &tls_reloader {
            discovery_tasks
                .push(try_guarded!(tls::start_auto_reload(Arc::clone(reloader))).abort_handle());
            watched_names.extend(reloader.files().names());
        }
        if let Some(reloader) = &worker_tls_reloader {
            discovery_tasks.push(
                try_guarded!(start_worker_tls_auto_reload(Arc::clone(reloader))).abort_handle(),
            );
            watched_names.extend(reloader.files().names());
        }
        if watched_names.is_empty() {
            warn!(
                "--secrets-auto-reload is set and no key or TLS file is configured: nothing to watch"
            );
            "on (no file to watch)".to_string()
        } else {
            format!("on ({})", watched_names.join(", "))
        }
    } else {
        "off".to_string()
    };

    let app_state = Arc::new(AppState {
        router: gateway.clone(),
        context: app_context.clone(),
        admission_queue,
        gateway: Some(gateway),
        mesh_handler,
        mesh_adapters,
        probe_state,
        secret_sources: config.secret_sources,
        secrets,
    });
    // For the shutdown task below: the mesh is told of the stop before the
    // listeners drain (`app_state` moves into the route groups first).
    let mesh_handler = app_state.mesh_handler.clone();
    // Worker discovery and mesh-router discovery are independent lifetimes:
    // either may run without the other. Each is supervised for unexpected exit
    // and its abort handle held so shutdown cancels it.
    discovery_tasks.extend(
        start_discovery(
            config.service_discovery_config,
            config.mesh_discovery_config,
            &app_state.context,
            mesh_cluster_state,
            mesh_handler.clone().map(|handler| MeshFeed {
                self_name: handler.self_name.clone(),
                changes: handler.watch_membership(),
                members: handler.member_table(),
                sought: Box::new(move || handler.peers_sought()),
            }),
            mesh_port,
            count_source,
        )
        .await,
    );

    info!(
        "Router ready | workers: {:?}",
        WorkerManager::get_worker_urls(&app_state.context.worker_registry)
            .iter()
            .map(|url| Endpoint::redacted_str(url))
            .collect::<Vec<_>>()
    );

    let request_id_headers = config
        .router_config
        .request_id_headers
        .clone()
        .unwrap_or_else(|| {
            vec![
                "x-request-id".to_string(),
                "x-correlation-id".to_string(),
                "x-trace-id".to_string(),
                "request-id".to_string(),
            ]
        });

    // The admin listener's address, when the control plane has a listener of
    // its own (`--admin-port`); its bind host defaults to the data listener's.
    // Read from the router configuration, the copy `validate` above checked
    // (port, host, distinct ports), whichever way the caller built it.
    let admin_addr = match config.router_config.admin_port {
        Some(admin_port) => Some(try_guarded!(bind_socket_addr(
            config
                .router_config
                .admin_host
                .as_deref()
                .unwrap_or(&config.router_config.host),
            admin_port,
        )
        .map_err(|e| {
            format!("Invalid admin listener address (--admin-host, --admin-port): {e}")
        }))),
        None => None,
    };

    // Name what this start leaves open, once, before the listener opens:
    // an unauthenticated gateway is a decision, not an omission.
    posture::log_open_posture(
        &serving_auth_config,
        &admin_auth_config,
        control_plane_auth_state.is_some(),
        config.prometheus_config.as_ref(),
        config.mesh_server_config.as_ref(),
        admin_addr,
    );
    // And where a keyed start's secrets came from, sources alone.
    posture::log_secret_sources(&config.secret_sources, &secrets_auto_reload);
    // And whether the gated routes are mounted: they need control-plane
    // authentication, so a start without it says they are off.
    posture::log_gated_routes(control_plane_auth_state.is_some(), GATED_ROUTES);

    let apps = try_guarded!(build_apps(
        app_state,
        serving_auth_config,
        admin_auth_config,
        control_plane_auth_state,
        config.router_config.max_payload_size,
        request_id_headers,
        config.router_config.cors_allowed_origins.clone(),
        admin_addr.is_some(),
    ));

    // One bind-host rule for every listener: IPv6 with or without brackets.
    let addr = try_guarded!(bind_socket_addr(
        &config.router_config.host,
        config.router_config.port
    )
    .map_err(|e| format!("Invalid address: {e}")));
    let budget = ShutdownBudget::from_grace_secs(
        config.shutdown_grace_period_secs,
        config.shutdown_settle_secs,
    );
    let drain_timeout = budget.drain;
    // The Gateway API runtime starts before the mesh server prepares so a
    // failed start (no Kubernetes client, bad Lease config) never leaves a
    // member that joined the mesh. Its listeners bind asynchronously, and
    // `InferencePool` backends route through the allow-listed data-plane view
    // while `InferencePool` Pod discovery reconciles pool-scoped workers.
    #[cfg(feature = "gateway-api")]
    let (gateway_api_shutdown, gateway_api_runtime) = try_guarded!(
        GatewayApiRuntime::start_if_enabled(
            &config.router_config,
            addr.ip(),
            drain_timeout,
            [
                config.prometheus_config.as_ref().map(|p| p.port),
                config
                    .mesh_server_config
                    .as_ref()
                    .map(|m| m.bind_addr.port()),
            ]
            .into_iter()
            .flatten(),
            Some(InferencePoolIntegration {
                data: apps.data.clone(),
                host: (!under_controller)
                    .then(|| Arc::clone(&app_context) as Arc<dyn DiscoveryHost>),
                pool_backend_tls: Arc::clone(&app_context.pool_backend_tls),
            }),
        )
        .await
    );
    // The mesh listener binds and the mesh server prepares now, eagerly,
    // before the admin and HTTP listeners bind (see `prepare_mesh_server`).
    let mesh_server =
        try_guarded!(prepare_mesh_server(mesh_server, config.mesh_server_config.as_ref()).await);
    let listeners = try_guarded!(bind_listeners(addr, admin_addr));
    // Every fallible startup step is behind us; disarm the guard so the
    // dedicated probe and metrics listeners stay alive through shutdown drain,
    // and start the unstored-response sweeper now that startup cannot fail.
    observability_guard.disarm();
    let _unstored_sweeper = spawn_unstored_sweeper(
        app_context.response_storage.clone(),
        config.router_config.max_background_responses > 0,
    );

    // The mesh server serves once every listener is bound: a member that
    // joined the cluster and vanished with a failed bind is the partial start
    // the checks above exist to prevent. The adapters registered their
    // namespaces earlier, so gossip is safe to start. It serves from the
    // socket bound and prepared above.
    if let Some(mesh_server) = mesh_server {
        #[expect(
            clippy::disallowed_methods,
            reason = "mesh server runs for the lifetime of the process; shutdown is handled by the mesh handler"
        )]
        spawn(async move {
            if let Err(e) = mesh_server.serve().await {
                tracing::error!("Mesh server failed: {e:#}");
            }
        });
    }

    // Set up graceful shutdown (common to both TLS and non-TLS)

    let (handle, admin_handle, data_mode, admin_mode) = match tls_state {
        Some(tls_state) => {
            let data_h = tls::HttpsListenerHandle::new();
            let admin_h = tls::HttpsListenerHandle::new();
            (
                ListenerHandle::Https(data_h.clone()),
                ListenerHandle::Https(admin_h.clone()),
                ListenerServeMode::Https {
                    tls_state: tls_state.clone(),
                    handle: data_h,
                },
                ListenerServeMode::Https {
                    tls_state,
                    handle: admin_h,
                },
            )
        }
        None => {
            let data_h = axum_server::Handle::new();
            let admin_h = axum_server::Handle::new();
            (
                ListenerHandle::Http(data_h.clone()),
                ListenerHandle::Http(admin_h.clone()),
                ListenerServeMode::Http(data_h),
                ListenerServeMode::Http(admin_h),
            )
        }
    };
    let handle_clone = handle.clone();
    let data_stop = handle;
    // The admin listener's handle: it drains with the data listener's.
    let admin_handle_clone = admin_handle.clone();
    let admin_stop = admin_handle;
    let inflight_tracker = app_context.inflight_tracker.clone();
    // The gateway's own engine, whose admission step the shutdown closes.
    let engine = app_context.policy_registry.engine();
    // A listener's failure leaves the mesh too (see `serve_until_drained`).
    let failure_mesh = mesh_handler.clone();
    #[expect(
        clippy::disallowed_methods,
        reason = "shutdown signal handler must outlive the server to trigger graceful shutdown"
    )]
    let shutdown = spawn(async move {
        shutdown_signal().await;
        // The shutdown's first act: the engine closes the admission step of
        // its policy spec. A request that waits on a ticket is answered the
        // shutdown's 503 now, and none is held from here on, so no held
        // request stands in the drain's way. With no engine nothing is
        // closed, and the shutdown below runs as it did.
        if let Some(engine) = engine {
            engine.close_admission();
        }
        // The mesh hears of the stop first: `Leaving` goes to the live
        // members during the settle window (the broadcast is bounded by 3 s,
        // then a second for propagation, then the gossip loop stops), so
        // they know as soon as this member stops serving, instead of finding
        // out from failed probes once it is gone. The leave gets the window
        // and no more (with no window, what the grace allows); cut short, the
        // pings it still had pending are dropped with it (no dial outlives
        // the call) and the gossip loop is stopped by `stop_mesh`.
        let leave_mesh = leave_the_mesh(mesh_handler.as_deref());
        let stop_mesh = || stop_the_mesh(mesh_handler.as_deref());
        graceful_shutdown(
            &inflight_tracker,
            budget,
            leave_mesh,
            stop_mesh,
            |drain_timeout| {
                handle_clone.graceful_shutdown(Some(drain_timeout));
                admin_handle_clone.graceful_shutdown(Some(drain_timeout));
                #[cfg(feature = "gateway-api")]
                if let Some(token) = &gateway_api_shutdown {
                    token.cancel();
                }
            },
        )
        .await
    });

    let (data_serving, admin_serving) = serve_listeners(
        listeners,
        apps,
        data_mode,
        admin_mode,
        &config.router_config,
    )?;
    // Until both listeners have stopped; one that fails stops the other
    // (see `serve_together`), so the gateway is never half-served. The
    // listeners end with their connections; work that holds none is still in
    // flight, and the teardown waits for it within the shutdown's time.
    let (server_result, admin_result) = serve_until_drained(
        data_serving,
        admin_serving,
        OnFailure {
            stop_data: move || data_stop.graceful_shutdown(Some(drain_timeout)),
            stop_admin: move || admin_stop.graceful_shutdown(Some(drain_timeout)),
            leave_mesh: leave_the_mesh(failure_mesh.as_deref()),
            stop_mesh: || stop_the_mesh(failure_mesh.as_deref()),
        },
        &app_context.inflight_tracker,
        shutdown,
        drain_timeout,
    )
    .await;

    // Graceful Shutdown

    info!("HTTP server stopped. Starting component cleanup...");

    // A gateway under a controller leaves it first: behind the drain, so
    // the worker list was followed while the requests in flight ended, and
    // ahead of the rest of the cleanup. Its session has ended on its own
    // side before this call returns to a library host.
    leave_the_controller(&app_context).await;

    drop(discovery_tasks);

    #[cfg(feature = "gateway-api")]
    if let Some(runtime) = gateway_api_runtime {
        runtime.shutdown().await;
    }

    // This triggers background task cancellation, waits for tools, and denies approvals
    if let Some(orchestrator) = app_context.mcp_orchestrator.get() {
        orchestrator.shutdown().await;
    }

    info!("Cleanup complete. Process exiting.");

    // The data listener's error if any, else the admin listener's, else Ok.
    match (server_result, admin_result) {
        (Err(e), _) | (Ok(()), Err(e)) => Err(Box::new(e) as Box<dyn std::error::Error>),
        (Ok(()), Ok(())) => Ok(()),
    }
}

/// The graceful shutdown's time: the grace the process has
/// (`shutdown_grace_period_secs`), the settle window carved out of it, and
/// the drain that is left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShutdownBudget {
    grace: Duration,
    /// Accepting goes on for a short settle window before gating, so
    /// requests still routed here during load-balancer / EndpointSlice
    /// propagation lag are served instead of connection-refused; readiness
    /// already reports 503 by then (#1694), so the orchestrator is removing
    /// this endpoint meanwhile.
    settle: Duration,
    /// What the settle window leaves of the grace for the in-flight requests.
    drain: Duration,
}

impl ShutdownBudget {
    /// The settle window is carved out of the grace budget (never more than
    /// half, with a configurable window defaulting to 5 seconds) so
    /// total shutdown stays within `shutdown_grace_period_secs` and never
    /// overruns terminationGracePeriod.
    fn from_grace_secs(grace_secs: u64, settle_secs: Option<u64>) -> Self {
        let grace = Duration::from_secs(grace_secs);
        let settle = (grace / 2).min(Duration::from_secs(settle_secs.unwrap_or(5)));
        Self {
            grace,
            settle,
            drain: grace.saturating_sub(settle),
        }
    }
}

/// Leaving the controller: a gateway under one ends its side of it and
/// waits for that ([`crate::app_context::ListFollower::stop`]). The
/// keeper of the link empties the cell the gateway's requests ask through
/// first ([`PolicyRegistry::controller`](crate::policies::PolicyRegistry::controller)),
/// so a request behind this step is decided by the gateway's own engine.
/// Then the reader of the pushed specs ends, and the keeper's task. The
/// link's last clone goes with them, or with the last request that still
/// reports over it.
/// The controller then reads the session's end at the shutdown, not at a
/// context's last drop some time behind the start's return. With no
/// controller there is nothing to leave.
///
/// The wait is for what the reader holds: one push at most, with its check
/// and its apply. The keeper's task ends at its word. Neither waits for
/// the controller.
pub(crate) async fn leave_the_controller(app_context: &AppContext) {
    if let Some(follower) = &app_context.worker_follower {
        follower.stop().await;
    }
}

/// Leaving the mesh: `Leaving` goes to the live members (see
/// `MeshServerHandler::graceful_shutdown`). A second leave finds the member
/// `Leaving`, sends nothing and stops the gossip loop at once. With no mesh
/// there is nothing to leave.
async fn leave_the_mesh(mesh_handler: Option<&MeshServerHandler>) {
    if let Some(mesh) = mesh_handler {
        if let Err(e) = mesh.graceful_shutdown().await {
            warn!("Leaving the mesh failed: {e:#}");
        }
    }
}

/// A leave that was cut short did not get to its own stop of the gossip
/// loop: this stops it as a finished leave would have, so both end the same
/// way. The pings the leave still had pending went with it.
fn stop_the_mesh(mesh_handler: Option<&MeshServerHandler>) {
    if let Some(mesh) = mesh_handler {
        mesh.shutdown();
    }
}

/// How long before the end of the grace the drain gives up on what is still
/// in flight: the time the `503` of a request still waiting for its handler
/// has to leave (see `middleware::shutdown_notice`) before the listeners
/// close the connections that still stand. It is taken out of the drain,
/// never more than half of it, so the shutdown ends within the grace.
const SHUTDOWN_NOTICE: Duration = Duration::from_millis(250);

/// The graceful shutdown after the signal, in its phases. Phase 1: readiness
/// flips to 503 and the listeners stay open through the settle window, during
/// which `leave_mesh` runs (with no window, it gets what the grace allows;
/// one that does not finish in time is cut short and `stop_mesh` is called),
/// then `stop_listeners` gates new connections with what is left of the
/// grace. Phase 2: the in-flight requests drain within that, or the drain
/// gives up one [`SHUTDOWN_NOTICE`] ahead of its end and says so, and a
/// request still waiting for its handler is woken to answer `503` (see
/// `middleware::shutdown_notice`) while the grace lasts. Phase 3,
/// the teardown, is the caller's once the
/// listeners have stopped and this drain has ended (see
/// [`drain_before_teardown`]). Returns the end of the grace, the deadline
/// the phases share, for the caller's own wait to end by; `None` when this
/// drain gave up, which it said, and ran to that deadline with work still
/// in flight: the caller has nothing left to wait for or to say.
async fn graceful_shutdown(
    inflight_tracker: &InFlightRequestTracker,
    budget: ShutdownBudget,
    leave_mesh: impl Future<Output = ()>,
    stop_mesh: impl FnOnce(),
    stop_listeners: impl FnOnce(Duration),
) -> Option<tokio::time::Instant> {
    // Phase 1: Flip readiness to 503, hold the listener open through the
    // settle window so propagation-lagged requests still land, then gate
    // new connections.
    info!(
        in_flight = inflight_tracker.len(),
        "Beginning graceful shutdown: readiness draining"
    );
    // Everything below shares the grace: the drain takes what the settle
    // window and the leave of the mesh leave of it. A grace the clock cannot
    // hold ends at the far future: the plain sum would panic here, in the
    // signal's task, before readiness drains.
    let deadline = middleware::body_timeout::deadline_from_now(budget.grace);
    inflight_tracker.begin_drain();
    let left_in_time = if budget.settle.is_zero() {
        tokio::time::timeout(budget.grace, leave_mesh).await.is_ok()
    } else {
        info!(
            settle_secs = budget.settle.as_secs(),
            "Keeping listener open during load-balancer propagation window"
        );
        let (left, ()) = tokio::join!(
            tokio::time::timeout(budget.settle, leave_mesh),
            tokio::time::sleep(budget.settle)
        );
        left.is_ok()
    };
    if !left_in_time {
        stop_mesh();
        if !budget.grace.is_zero() {
            info!(
                "Leaving the mesh was cut short by the settle window; its pending pings were \
                 dropped and the gossip loop is stopped now"
            );
        }
    }
    let drain_timeout = deadline.saturating_duration_since(tokio::time::Instant::now());
    stop_listeners(drain_timeout);

    // Phase 2: Drain — wait for in-flight requests to complete
    // Re-check after gating to catch requests that arrived between the
    // snapshot and graceful_shutdown stopping the accept loop.
    if inflight_tracker.shutdown_pending() {
        // The last of the drain is the notice: the listeners close what
        // stands at the end of the grace, as they did, and a `503` written
        // at that instant would not leave.
        let notice = SHUTDOWN_NOTICE.min(drain_timeout / 2);
        let waited = drain_timeout.saturating_sub(notice);
        let drained = inflight_tracker.wait_for_shutdown(waited).await;
        if drained {
            info!("All in-flight requests drained");
        } else {
            warn!(
                remaining_requests = inflight_tracker.len(),
                remaining_upgraded_sessions = inflight_tracker.upgraded_sessions(),
                timeout_secs = drain_timeout.as_secs(),
                "Drain timed out, forcing shutdown with work still in flight"
            );
            // Who still waits for a handler answers now, a 503 that names
            // the shutdown, and has the notice to leave in. Where all of it
            // left inside the notice, this drain ended ahead of the deadline
            // after all, and what is admitted since gets what is left.
            inflight_tracker.give_up_drain();
            // The notice ends with the grace: where the wait above woke
            // late, it is that much shorter.
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            if !inflight_tracker.wait_for_shutdown(left).await {
                return None;
            }
        }
    }
    // Phase 3: the teardown is the main task's, once the listeners have
    // stopped and this drain has ended (`drain_before_teardown`).
    Some(deadline)
}

/// What a listener's failure does about the rest of the gateway. Every
/// caller writes every hook: a way out with nothing to stop or to leave says
/// so.
struct OnFailure<D, A, L, M> {
    /// Stops the data listener: called when the admin listener failed.
    stop_data: D,
    /// Stops the admin listener: called when the data listener failed.
    stop_admin: A,
    /// Leaves the mesh: begun at the failure, when no shutdown is under way.
    leave_mesh: L,
    /// Stops the mesh's gossip loop: called when the drain's end cut the
    /// leave short.
    stop_mesh: M,
}

/// Serving to its end, the part of `startup` between its listeners and its
/// teardown: both listeners until they have stopped (see
/// [`serve_together`]), the admin listener's error reported, then the wait
/// for the work that is still in flight (see [`drain_before_teardown`]). A
/// listener's failure stops the other with `drain`, when another is still
/// serving; that work shares the same `drain`, counted from the failure,
/// and from the failure the probes read draining, whether or not another
/// listener was there to stop: the gateway is on its way out. Both results
/// come back for the caller to return.
///
/// A failure with no shutdown under way leaves the mesh too. The leave
/// begins at the failure and runs beside the listeners' close and the wait
/// for the work in flight. It gets what is left of `drain`, and the exit
/// waits for it. One the drain's end cuts short has its gossip loop stopped,
/// as a shutdown's has. A failure during a shutdown starts no leave here:
/// the shutdown task leaves.
async fn serve_until_drained(
    data: Serving,
    admin: Serving,
    on_failure: OnFailure<impl FnOnce(), impl FnOnce(), impl Future<Output = ()>, impl FnOnce()>,
    inflight_tracker: &InFlightRequestTracker,
    shutdown: tokio::task::JoinHandle<Option<tokio::time::Instant>>,
    drain: Duration,
) -> (std::io::Result<()>, std::io::Result<()>) {
    let OnFailure {
        stop_data,
        stop_admin,
        leave_mesh,
        stop_mesh,
    } = on_failure;
    // What a listener's failure found: the instant, and whether a shutdown
    // was under way. The drain flag is read before it is set, so the
    // failure's own mark never passes for a shutdown's. The note is taken
    // at the failure whether or not another listener is there to stop: in
    // the stop closures, or below when none ran. The first note stands.
    let failure = OnceLock::new();
    // Wakes the leave: at a failure's note, and at the end of the exit's own
    // wait when no listener failed.
    let noted = tokio::sync::Notify::new();
    // The first note says which listener failed: from here the probes read
    // draining, and no other line says why until the listeners have ended.
    let note_failure = |listener: &str| {
        let found = (tokio::time::Instant::now(), inflight_tracker.is_draining());
        if failure.set(found).is_ok() {
            error!(
                listener,
                in_flight = inflight_tracker.len(),
                "A listener failed: stopping the gateway, readiness draining"
            );
        }
        inflight_tracker.begin_drain();
        noted.notify_one();
    };
    let served = async {
        let (data_result, admin_result) = serve_together(
            data,
            admin,
            || {
                note_failure("admin");
                stop_data();
            },
            || {
                note_failure("data");
                stop_admin();
            },
        )
        .await;
        // A failure that found the other serving ended had nothing to stop,
        // so no stop closure ran: with no admin listener, the default, the
        // admin serving ends at once. That failure ended the listeners, now.
        if data_result.is_err() {
            note_failure("data");
        } else if admin_result.is_err() {
            note_failure("admin");
        }
        if let Err(e) = &admin_result {
            error!("Admin listener stopped with an error: {e}");
        }
        drain_before_teardown(inflight_tracker, shutdown, failure.get().copied(), drain).await;
        noted.notify_one();
        (data_result, admin_result)
    };
    // The members hear of a failure's stop as they hear of a signal's: from
    // the member itself, not from failed probes once the process is gone.
    let leave = async {
        noted.notified().await;
        if let Some(&(stopped, false)) = failure.get() {
            let left = drain.saturating_sub(stopped.elapsed());
            if tokio::time::timeout(left, leave_mesh).await.is_err() {
                stop_mesh();
                info!(
                    "Leaving the mesh was cut short by the end of the drain; its pending pings \
                     were dropped and the gossip loop is stopped now"
                );
            }
        }
    };
    let (results, ()) = tokio::join!(served, leave);
    results
}

/// The wait between the listeners' end and the teardown, for work that is in
/// flight and holds no connection. A request holds its connection, so the
/// listeners' own end waited for it; a recorded control-plane mutation whose
/// client left holds none and is in the in-flight count alone (see
/// [`control_plane_state`]). With nothing in flight there is nothing to wait
/// for. Otherwise the count is waited for to the deadline the listeners'
/// connections had, and no longer. With a shutdown under way that is the end
/// of the grace: the `shutdown` task hands it back once its own drain has
/// ended (the settle window first, when a listener failed inside it), and
/// what was admitted after that drain, while the listeners still closed
/// their connections, gets what is left of the grace. What is still in
/// flight at its end is said, with no time left too; a task whose own drain
/// ran to the deadline hands nothing back, having said what it gave up on.
/// With none (a listener failed, and no shutdown was under way by then) it
/// is one `drain` after the failure, the end of the `drain` a listener it
/// stopped was given; a signal that comes after the failure does not move
/// it. `failure` is what the failure found: its instant, and whether a
/// shutdown was under way.
async fn drain_before_teardown(
    inflight_tracker: &InFlightRequestTracker,
    shutdown: tokio::task::JoinHandle<Option<tokio::time::Instant>>,
    failure: Option<(tokio::time::Instant, bool)>,
    drain: Duration,
) {
    if !inflight_tracker.shutdown_pending() {
        return;
    }
    // With no failure the listeners ended on their own, now, and the drain
    // flag is a shutdown's alone.
    let (stopped, shutdown_under_way) =
        failure.unwrap_or_else(|| (tokio::time::Instant::now(), inflight_tracker.is_draining()));
    if shutdown_under_way {
        match shutdown.await {
            // The task's drain ended before the deadline and said nothing
            // of what was admitted since: that work gets what is left, and
            // with no time left it is given up on here, and said.
            Ok(Some(deadline)) => {
                let left = deadline.saturating_duration_since(tokio::time::Instant::now());
                if !inflight_tracker.wait_for_shutdown(left).await {
                    warn!(
                        remaining_requests = inflight_tracker.len(),
                        remaining_upgraded_sessions = inflight_tracker.upgraded_sessions(),
                        "Drain timed out, forcing shutdown with work still in flight"
                    );
                }
            }
            // The task's own drain ran to the deadline and said so.
            Ok(None) => {}
            Err(e) => error!("The shutdown task ended abnormally: {e}"),
        }
    } else {
        // What is left of the drain since the failure; a listener it stopped
        // closed its connections inside the same drain.
        let left = drain.saturating_sub(stopped.elapsed());
        if !inflight_tracker.wait_for_shutdown(left).await {
            warn!(
                remaining_requests = inflight_tracker.len(),
                remaining_upgraded_sessions = inflight_tracker.upgraded_sessions(),
                "Drain timed out after a listener failed, tearing down with work still in flight"
            );
        }
    }
}

#[cfg(test)]
mod graceful_shutdown_tests {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex,
        },
        time::Duration,
    };

    use super::{graceful_shutdown, InFlightRequestTracker, ShutdownBudget};

    /// The default settle window is half the grace, capped at 5 s; the drain is the
    /// rest; a zero grace has neither.
    #[test]
    fn the_budget_splits_the_grace() {
        let secs = |s| Duration::from_secs(s);
        assert_eq!(
            ShutdownBudget::from_grace_secs(30, None),
            ShutdownBudget {
                grace: secs(30),
                settle: secs(5),
                drain: secs(25)
            }
        );
        assert_eq!(
            ShutdownBudget::from_grace_secs(6, None),
            ShutdownBudget {
                grace: secs(6),
                settle: secs(3),
                drain: secs(3)
            }
        );
        assert_eq!(
            ShutdownBudget::from_grace_secs(0, None),
            ShutdownBudget {
                grace: secs(0),
                settle: secs(0),
                drain: secs(0)
            }
        );
    }

    /// Explicit windows preserve at least half the grace for draining, including zero and odd budgets.
    #[test]
    fn configured_settle_is_capped_at_half_the_grace() {
        for (grace, configured, expected) in [
            (180, None, 5),
            (180, Some(30), 30),
            (180, Some(120), 90),
            (180, Some(0), 0),
            (0, Some(30), 0),
        ] {
            let budget = ShutdownBudget::from_grace_secs(grace, configured);
            assert_eq!(budget.settle, Duration::from_secs(expected));
            assert_eq!(budget.settle + budget.drain, budget.grace);
        }
        assert_eq!(
            ShutdownBudget::from_grace_secs(3, None).settle,
            Duration::from_millis(1500)
        );
    }

    /// Readiness fails immediately; listener gating uses the default or configured window.
    #[tokio::test(start_paused = true)]
    async fn listener_gating_respects_default_and_configured_windows() {
        for (configured, expected) in [(None, 5), (Some(30), 30), (Some(120), 90)] {
            let tracker = InFlightRequestTracker::new();
            let start = tokio::time::Instant::now();
            graceful_shutdown(
                &tracker,
                ShutdownBudget::from_grace_secs(180, configured),
                async {},
                || panic!("a completed mesh leave must not be stopped again"),
                |remaining| {
                    assert!(tracker.is_draining());
                    assert_eq!(start.elapsed(), Duration::from_secs(expected));
                    assert_eq!(remaining, Duration::from_secs(180 - expected));
                },
            )
            .await;
        }
    }

    /// The phases in order, on a paused clock: readiness drains at once;
    /// the leave finishes inside the settle window and the listeners stay
    /// open through the whole of it; they are then gated with what the
    /// settle left of the grace; the drain ends when the last request does,
    /// well before the deadline.
    #[tokio::test(start_paused = true)]
    async fn the_phases_run_in_order_within_the_grace() {
        let tracker = InFlightRequestTracker::new();
        let request = tracker.track();
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let start = tokio::time::Instant::now();
        let left = Arc::new(AtomicBool::new(false));
        let leave_mesh = {
            let left = Arc::clone(&left);
            async move {
                tokio::time::sleep(Duration::from_secs(1)).await;
                left.store(true, Ordering::SeqCst);
            }
        };
        let gated = Arc::new(Mutex::new(None));
        let stop_listeners = {
            let gated = Arc::clone(&gated);
            let tracker = Arc::clone(&tracker);
            move |drain_timeout| {
                *gated.lock().expect("no poison") =
                    Some((start.elapsed(), drain_timeout, tracker.is_draining()));
            }
        };
        // The request ends 8 s in, during the drain.
        let release = async {
            tokio::time::sleep(Duration::from_secs(8)).await;
            drop(request);
        };
        let shutdown = graceful_shutdown(
            &tracker,
            budget,
            leave_mesh,
            || panic!("the leave finished inside the settle window"),
            stop_listeners,
        );
        tokio::join!(shutdown, release);
        assert!(left.load(Ordering::SeqCst), "the leave ran");
        assert_eq!(
            gated.lock().expect("no poison").take(),
            Some((Duration::from_secs(5), Duration::from_secs(25), true)),
            "the listeners are gated after the settle window, with the rest of the grace, while \
             draining"
        );
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(8),
            "the drain ended with the request"
        );
        assert!(tracker.is_empty());
    }

    /// A leave that outlasts the settle window is cut short and the mesh is
    /// stopped outright; the listeners are still gated on time; a request
    /// that never ends does not hold the shutdown past the deadline.
    #[tokio::test(start_paused = true)]
    async fn a_slow_leave_is_cut_short_and_a_stuck_request_holds_nothing_past_the_deadline() {
        let tracker = InFlightRequestTracker::new();
        let _stuck = tracker.track();
        let budget = ShutdownBudget::from_grace_secs(10, None);
        let start = tokio::time::Instant::now();
        let mesh_stopped = Arc::new(AtomicBool::new(false));
        let gated = Arc::new(Mutex::new(None));
        graceful_shutdown(
            &tracker,
            budget,
            std::future::pending::<()>(),
            {
                let mesh_stopped = Arc::clone(&mesh_stopped);
                move || mesh_stopped.store(true, Ordering::SeqCst)
            },
            {
                let gated = Arc::clone(&gated);
                move |drain_timeout| {
                    *gated.lock().expect("no poison") = Some((start.elapsed(), drain_timeout));
                }
            },
        )
        .await;
        assert!(
            mesh_stopped.load(Ordering::SeqCst),
            "the leave was cut short"
        );
        assert_eq!(
            gated.lock().expect("no poison").take(),
            Some((Duration::from_secs(5), Duration::from_secs(5)))
        );
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(10),
            "the deadline held"
        );
        assert_eq!(
            tracker.len(),
            1,
            "the stuck request is reported, not waited for"
        );
    }

    /// A grace the clock cannot hold (an operator's "never", written as the
    /// largest number) still drains: its end is the far future, thirty years
    /// on. Readiness drains at once, the listeners are gated after the settle
    /// window with what is left to that end, and a request in flight is
    /// waited for. The plain sum of such a grace and the clock panics before
    /// readiness drains. A grace the clock holds ends where it always did,
    /// one past the far future too.
    #[tokio::test(start_paused = true)]
    async fn a_grace_past_the_clocks_range_still_drains() {
        const YEAR: u64 = 86400 * 365;
        let far_future = Duration::from_secs(30 * YEAR);
        for (grace_secs, end) in [
            (u64::MAX, far_future),
            // The clock counts seconds in a signed 64-bit number: 2^63 does
            // not fit, and neither does one second less once added to now.
            (1 << 63, far_future),
            ((1 << 63) - 1, far_future),
            (10 * YEAR, Duration::from_secs(10 * YEAR)),
            (40 * YEAR, Duration::from_secs(40 * YEAR)),
        ] {
            let tracker = InFlightRequestTracker::new();
            let request = tracker.track();
            let start = tokio::time::Instant::now();
            let gated = Arc::new(Mutex::new(None));
            let stop_listeners = {
                let gated = Arc::clone(&gated);
                let tracker = Arc::clone(&tracker);
                move |drain_timeout| {
                    *gated.lock().expect("no poison") =
                        Some((start.elapsed(), drain_timeout, tracker.is_draining()));
                }
            };
            // The request ends an hour in, during the drain.
            let release = async {
                tokio::time::sleep(Duration::from_secs(3600)).await;
                drop(request);
            };
            let shutdown = graceful_shutdown(
                &tracker,
                ShutdownBudget::from_grace_secs(grace_secs, None),
                async {},
                || panic!("a completed mesh leave must not be stopped again"),
                stop_listeners,
            );
            let (deadline, ()) = tokio::join!(shutdown, release);
            assert_eq!(
                gated.lock().expect("no poison").take(),
                Some((Duration::from_secs(5), end - Duration::from_secs(5), true)),
                "{grace_secs}: gated after the settle window, with what is left of the grace, \
                 while draining"
            );
            assert_eq!(
                start.elapsed(),
                Duration::from_secs(3600),
                "{grace_secs}: the drain ended with the request"
            );
            assert_eq!(
                deadline,
                Some(start + end),
                "{grace_secs}: the end of the grace the caller waits to"
            );
            assert!(tracker.is_empty());
        }
    }

    /// With no grace there is no settle window: the leave gets no time (a
    /// pending one is cut short and the mesh is stopped outright), the
    /// listeners are gated at once with nothing left, and with nothing in
    /// flight the drain is skipped.
    #[tokio::test(start_paused = true)]
    async fn a_zero_grace_gates_at_once() {
        let tracker = InFlightRequestTracker::new();
        let start = tokio::time::Instant::now();
        let mesh_stopped = Arc::new(AtomicBool::new(false));
        let gated = Arc::new(Mutex::new(None));
        graceful_shutdown(
            &tracker,
            ShutdownBudget::from_grace_secs(0, None),
            std::future::pending::<()>(),
            {
                let mesh_stopped = Arc::clone(&mesh_stopped);
                move || mesh_stopped.store(true, Ordering::SeqCst)
            },
            {
                let gated = Arc::clone(&gated);
                move |drain_timeout| {
                    *gated.lock().expect("no poison") = Some((start.elapsed(), drain_timeout));
                }
            },
        )
        .await;
        assert!(
            mesh_stopped.load(Ordering::SeqCst),
            "a zero grace cuts the leave short"
        );
        assert_eq!(
            gated.lock().expect("no poison").take(),
            Some((Duration::ZERO, Duration::ZERO))
        );
        assert!(tracker.is_draining());
    }

    /// A request still waiting for its handler when the drain gives up is
    /// answered through the edge's layers: `503` in the gateway's envelope
    /// with the code that names the shutdown, and it leaves the in-flight
    /// count. (Its future was dropped with its connection before, and its
    /// client read nothing.) The answer is made one notice ahead of the end
    /// of the grace, where the listeners close what stands, as they did, and
    /// the shutdown itself ends on that deadline, as it did.
    #[tokio::test(start_paused = true)]
    async fn a_request_still_waiting_when_the_drain_gives_up_is_answered_503() {
        use axum::{body::Body, http::StatusCode, routing::get, Router};
        use tower::ServiceExt;

        use crate::middleware::{self, shutdown_notice::SERVER_SHUTTING_DOWN_CODE};

        let tracker = InFlightRequestTracker::new();
        let app = super::attach_edge_layers(
            Router::new().route("/never", get(std::future::pending::<StatusCode>)),
            1024,
            Arc::clone(&tracker),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        let start = tokio::time::Instant::now();
        #[expect(
            clippy::disallowed_methods,
            reason = "the request waits in a task of its own while the shutdown runs"
        )]
        let waiting = tokio::spawn(async move {
            let request = http::Request::builder()
                .uri("/never")
                .body(Body::empty())
                .unwrap();
            (app.oneshot(request).await, start.elapsed())
        });
        while tracker.is_empty() {
            tokio::task::yield_now().await;
        }
        let gated = Arc::new(Mutex::new(None));
        let ended = graceful_shutdown(
            &tracker,
            ShutdownBudget::from_grace_secs(10, None),
            async {},
            || panic!("a completed mesh leave must not be stopped again"),
            {
                let gated = Arc::clone(&gated);
                move |drain_timeout| {
                    *gated.lock().expect("no poison") = Some((start.elapsed(), drain_timeout));
                }
            },
        )
        .await;
        assert_eq!(ended, None, "the drain gave up");
        assert_eq!(
            gated.lock().expect("no poison").take(),
            Some((Duration::from_secs(5), Duration::from_secs(5))),
            "the listeners close what stands at the end of the grace"
        );
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(10),
            "the deadline held"
        );
        let (response, answered_at) = waiting.await.expect("the request's task ended");
        assert_eq!(
            answered_at,
            Duration::from_secs(10) - super::SHUTDOWN_NOTICE,
            "the answer is made one notice ahead of the end of the grace"
        );
        let response = response.unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], SERVER_SHUTTING_DOWN_CODE, "{body}");
        assert!(tracker.is_empty(), "the answered request left the count");
    }

    /// On the Messages route that answer leaves in the route's own error
    /// shape, which carries no `code`: the notice sits inside the Messages
    /// envelope.
    #[tokio::test(start_paused = true)]
    async fn the_shutdowns_503_leaves_the_messages_route_in_its_error_shape() {
        use axum::{body::Body, http::StatusCode, routing::post, Router};
        use tower::ServiceExt;

        use crate::middleware::{self, shutdown_notice::SERVER_SHUTTING_DOWN_CODE};

        let tracker = InFlightRequestTracker::new();
        let app = super::attach_edge_layers(
            Router::new().route("/v1/messages", post(std::future::pending::<StatusCode>)),
            1024,
            Arc::clone(&tracker),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        tracker.give_up_drain();
        let request = http::Request::builder()
            .method(http::Method::POST)
            .uri("/v1/messages")
            .body(Body::empty())
            .unwrap();
        let response = tokio::time::timeout(Duration::from_secs(1), app.oneshot(request))
            .await
            .expect("a request that parks after the giving up is answered at once")
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get("x-smg-error-code")
                .map(http::HeaderValue::as_bytes),
            Some(SERVER_SHUTTING_DOWN_CODE.as_bytes()),
            "a Messages client reads the code in the header"
        );
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "overloaded_error", "{body}");
        assert!(body["error"].get("code").is_none(), "{body}");
    }

    /// The notice ends with the grace also where the wait before it woke
    /// late: it takes what is left to the deadline, not its whole length.
    #[tokio::test(start_paused = true)]
    async fn the_notice_ends_with_the_grace_after_a_late_wake() {
        let tracker = InFlightRequestTracker::new();
        // Never answered: the drain gives up on it.
        let _request = tracker.track();
        let start = tokio::time::Instant::now();
        let shutdown = graceful_shutdown(
            &tracker,
            ShutdownBudget::from_grace_secs(10, None),
            async {},
            || panic!("a completed mesh leave must not be stopped again"),
            |_| {},
        );
        // The drain's wait runs from 5 s in to one notice ahead of the end
        // of the grace. At 6 s the clock passes the end of that wait by
        // 100 ms in one step, as where the task is woken late.
        let late = Duration::from_millis(100);
        let late_wake = async {
            tokio::time::sleep(Duration::from_secs(6)).await;
            tokio::time::advance(Duration::from_secs(4) - super::SHUTDOWN_NOTICE + late).await;
        };
        let (ended, ()) = tokio::join!(shutdown, late_wake);
        assert_eq!(ended, None, "the drain gave up");
        assert_eq!(
            start.elapsed(),
            Duration::from_secs(10),
            "the notice ended with the grace"
        );
    }
}

/// Both listeners, until both have stopped. The normal end is the shutdown
/// signal, which closes both handles together, so each ends by itself. A
/// listener that stops on its own with an error (its accept loop failed)
/// must not leave the gateway half-served, the data routes up with the
/// control plane gone or the other way round: `stop_data` / `stop_admin`
/// (a graceful shutdown of the other handle) is called, the other listener
/// is awaited, and both results come back for the caller to report.
async fn serve_together(
    data: Serving,
    admin: Serving,
    stop_data: impl FnOnce(),
    stop_admin: impl FnOnce(),
) -> (std::io::Result<()>, std::io::Result<()>) {
    tokio::pin!(data);
    tokio::pin!(admin);
    tokio::select! {
        data_result = &mut data => {
            if data_result.is_err() {
                stop_admin();
            }
            (data_result, admin.await)
        }
        admin_result = &mut admin => {
            if admin_result.is_err() {
                stop_data();
            }
            (data.await, admin_result)
        }
    }
}

#[cfg(test)]
mod serve_together_tests {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        time::Duration,
    };

    use tokio::sync::oneshot;

    use super::{serve_together, Serving};

    /// A listener that fails at once, one that ends when told to, and one
    /// that ends by itself a moment later.
    fn failing() -> Serving {
        Box::pin(async { Err(std::io::Error::other("accept failed")) })
    }
    fn until_stopped() -> (Serving, oneshot::Sender<()>) {
        let (tx, rx) = oneshot::channel::<()>();
        let serving: Serving = Box::pin(async move {
            let _ = rx.await;
            Ok(())
        });
        (serving, tx)
    }
    fn ending_by_itself() -> Serving {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok(())
        })
    }

    /// The failing listener's error comes back with the other's clean end,
    /// after the other was told to stop.
    #[tokio::test]
    async fn a_listener_that_fails_stops_the_other() {
        for data_fails in [true, false] {
            let (other, stop) = until_stopped();
            let stopped = Arc::new(AtomicBool::new(false));
            let told = {
                let stopped = Arc::clone(&stopped);
                move || {
                    stopped.store(true, Ordering::SeqCst);
                    let _ = stop.send(());
                }
            };
            let not_told = || panic!("the failing listener is not the one to stop");
            let (data, admin) = if data_fails {
                serve_together(failing(), other, not_told, told).await
            } else {
                serve_together(other, failing(), told, not_told).await
            };
            let (failed, clean) = if data_fails {
                (data, admin)
            } else {
                (admin, data)
            };
            assert_eq!(
                failed.expect_err("the failure").to_string(),
                "accept failed",
                "data_fails = {data_fails}"
            );
            clean.expect("the other listener ended cleanly once told");
            assert!(stopped.load(Ordering::SeqCst), "data_fails = {data_fails}");
        }
    }

    /// A listener that ends cleanly (the shutdown signal's doing) tells the
    /// other nothing; the other ends by itself, as the signal closes both.
    #[tokio::test]
    async fn a_clean_end_leaves_the_other_to_end_by_itself() {
        let ready: Serving = Box::pin(async { Ok(()) });
        let (data, admin) = serve_together(
            ready,
            ending_by_itself(),
            || panic!("nothing to stop"),
            || panic!("nothing to stop"),
        )
        .await;
        data.expect("clean");
        admin.expect("ended by itself");
    }
}

/// The plain-HTTP acceptor: Nagle buffering disabled on accepted sockets so
/// small streaming writes need not wait for outstanding data to be
/// acknowledged, and the connections that carry no request bounded (see
/// [`connection_timeouts`]). This changes no HTTP payload; the separately
/// configured TLS listener gets the same through [`tls_acceptor`], and the
/// metrics and probe listeners serve through this one.
pub(crate) fn http_acceptor(
    timeouts: ConnectionTimeouts,
) -> ConnectionTimeoutAcceptor<axum_server::accept::NoDelayAcceptor> {
    ConnectionTimeoutAcceptor::new(axum_server::accept::NoDelayAcceptor::new(), timeouts)
}

/// The TLS acceptor: Nagle buffering disabled on the accepted TCP socket
/// before the handshake, as [`http_acceptor`] does for plain HTTP, so small
/// streaming records need not wait for the client's delayed ACK; and
/// connections that carry no request are bounded around the handshake.
pub(crate) fn tls_acceptor(
    acceptor: axum_server::tls_rustls::RustlsAcceptor,
    timeouts: ConnectionTimeouts,
) -> ConnectionTimeoutAcceptor<
    axum_server::tls_rustls::RustlsAcceptor<axum_server::accept::NoDelayAcceptor>,
> {
    ConnectionTimeoutAcceptor::new(
        acceptor.acceptor(axum_server::accept::NoDelayAcceptor::new()),
        timeouts,
    )
}

/// A plain-HTTP server bound on `addr` with [`http_acceptor`]. Start-up
/// serves a listener it bound earlier (see `startup`); the tests bind here.
#[cfg(test)]
fn bind_http_server(
    addr: std::net::SocketAddr,
    timeouts: ConnectionTimeouts,
) -> axum_server::Server<
    std::net::SocketAddr,
    ConnectionTimeoutAcceptor<axum_server::accept::NoDelayAcceptor>,
> {
    axum_server::bind(addr).acceptor(http_acceptor(timeouts))
}

#[expect(
    clippy::expect_used,
    reason = "signal handler installation is infallible on supported platforms; failure is fatal"
)]
async fn shutdown_signal() {
    let ctrl_c = async {
        signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        signal::unix::signal(signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {
            info!("Received Ctrl+C, starting graceful shutdown");
        },
        () = terminate => {
            info!("Received terminate signal, starting graceful shutdown");
        },
    }
}

/// The CORS policy for `--cors-allowed-origins`. Without the flag there is
/// no layer: the gateway makes no cross-origin allowance, so a browser's
/// preflight gets no `access-control-allow-*` headers and the browser
/// refuses the cross-origin call (every other client is unaffected). A lone
/// `*` is the open policy: any origin, method and header. A list allows
/// exactly those origins with a fixed method and header set.
fn create_cors_layer(allowed_origins: Vec<String>) -> Option<tower_http::cors::CorsLayer> {
    use tower_http::cors::Any;

    let cors = if allowed_origins.is_empty() {
        return None;
    } else if allowed_origins.iter().any(|origin| origin == "*") {
        tower_http::cors::CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
            .expose_headers(Any)
    } else {
        let origins: Vec<http::HeaderValue> = allowed_origins
            .into_iter()
            .filter_map(|origin| origin.parse().ok())
            .collect();

        tower_http::cors::CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([
                http::Method::GET,
                http::Method::POST,
                http::Method::PUT,
                http::Method::PATCH,
                http::Method::DELETE,
                http::Method::OPTIONS,
            ])
            .allow_headers([
                http::header::CONTENT_TYPE,
                http::header::AUTHORIZATION,
                http::header::IF_MATCH,
                http::header::HeaderName::from_static("anthropic-version"),
                http::header::HeaderName::from_static("anthropic-beta"),
                http::header::HeaderName::from_static("traceparent"),
                http::header::HeaderName::from_static("tracestate"),
            ])
            // The request id under both of its names, the echoed trace
            // context, the document routes' ETag and revision, the code of
            // a gateway error and the back-off of a shed answer, readable by
            // browser clients.
            .expose_headers([
                http::header::HeaderName::from_static("x-request-id"),
                http::header::HeaderName::from_static("request-id"),
                http::header::HeaderName::from_static("traceparent"),
                http::header::HeaderName::from_static("tracestate"),
                http::header::ETAG,
                rate_limit_document::REVISION_HEADER,
                http::header::HeaderName::from_static("x-smg-error-code"),
                http::header::RETRY_AFTER,
            ])
    };

    Some(cors.max_age(Duration::from_secs(3600)))
}

#[cfg(test)]
#[path = "../tests/unit/server/beside_a_controller_tests.rs"]
mod beside_a_controller_tests;

#[cfg(test)]
#[path = "../tests/unit/server/body_clock_tests.rs"]
mod body_clock_tests;

#[cfg(test)]
#[path = "../tests/unit/server/flush_cache_tests.rs"]
mod flush_cache_tests;

#[cfg(test)]
mod tests {
    mod connector;
    mod load_source;
    mod policy_stages;
    mod worker_data;

    use std::convert::Infallible;

    use axum::response::sse::{Event, Sse};
    use axum_server::accept::Accept;
    use serde_json::Value;
    use tokio::net::{TcpListener, TcpStream};

    use super::*;
    use crate::config::TenantApiKeyEntry;

    /// The bytes of the future a handler returns, read from its type: axum
    /// keeps that future in the box it makes of every call. A handler that
    /// is a plain fn returning its async block holds its request there once;
    /// an async fn holds the request argument and its binding.
    fn future_size<F, A, B, C, D, E, R>(_: &F) -> usize
    where
        F: FnOnce(A, B, C, D, E) -> R,
    {
        size_of::<R>()
    }

    /// [`future_size`] of a handler of six arguments: the responses handler
    /// takes a socket's turn beside its request.
    fn future_size_of_six<F, A, B, C, D, E, G, R>(_: &F) -> usize
    where
        F: FnOnce(A, B, C, D, E, G) -> R,
    {
        size_of::<R>()
    }

    /// The chat handler puts its request in the request's one allocation
    /// before it builds its future, so the future, which axum keeps in the
    /// box it makes of every call, holds the pointer and not the request.
    #[test]
    fn the_chat_handler_future_is_smaller_than_one_request() {
        let future = future_size(&v1_chat_completions);
        let request = size_of::<ChatCompletionRequest>();
        assert!(
            future < request,
            "the chat handler future takes {future} bytes, one request {request}"
        );
    }

    #[test]
    fn the_generate_handler_future_holds_its_request_once() {
        let future = future_size(&generate);
        let request = size_of::<GenerateRequest>();
        assert!(
            future < 2 * request,
            "the generate handler future takes {future} bytes, one request {request}"
        );
    }

    #[test]
    fn the_completions_handler_future_holds_its_request_once() {
        let future = future_size(&v1_completions);
        let request = size_of::<CompletionRequest>();
        assert!(
            future < 2 * request,
            "the completions handler future takes {future} bytes, one request {request}"
        );
    }

    #[test]
    fn the_responses_handler_future_holds_its_request_once() {
        let future = future_size_of_six(&v1_responses);
        let request = size_of::<ResponsesRequest>();
        assert!(
            future < 2 * request,
            "the responses handler future takes {future} bytes, one request {request}"
        );
    }

    #[test]
    fn the_interactions_handler_future_holds_its_request_once() {
        let future = future_size(&v1_interactions);
        let request = size_of::<InteractionsRequest>();
        assert!(
            future < 2 * request,
            "the interactions handler future takes {future} bytes, one request {request}"
        );
    }

    /// The gateway's start hands its metrics endpoint the Grand Central it
    /// started. A scrape of a gateway whose policy document names a shadow
    /// holds that binding's shadow series, at zero before any request.
    #[tokio::test]
    async fn the_started_metrics_endpoint_publishes_the_engines_shadow_counts() {
        use crate::observability::metrics::test_support::{shadow_kinds, shadowing_document};

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _guard = ::metrics::set_default_local_recorder(&recorder);
        let router_config = RouterConfig {
            grand_central: true,
            policy_spec: Some(shadowing_document()),
            ..RouterConfig::default()
        };
        // The start binds the port its configuration names. A port read as
        // free is held by nobody until then, so another case may take it: a
        // start that fails is tried again on another port.
        let mut tries = 0;
        let (port, _probes) = loop {
            let free = TcpListener::bind("127.0.0.1:0").await.expect("a free port");
            let port = free.local_addr().expect("the port's address").port();
            drop(free);
            let prometheus = PrometheusConfig {
                port,
                host: "127.0.0.1".to_string(),
                duration_buckets: None,
            };
            let config = ServerConfig {
                prometheus_config: Some(prometheus),
                ..ServerConfig::minimal(router_config.clone())
            };
            let app = build_app_context(&config, Extensions::new())
                .await
                .expect("the gateway starts");
            match start_observability(&config, &app, Some(recorder.handle())).await {
                Ok(probes) => break (port, probes),
                Err(error) => {
                    tries += 1;
                    assert!(tries < 8, "the metrics endpoint starts: {error}");
                }
            }
        };

        let url = format!("http://127.0.0.1:{port}/metrics");
        let scrape = http_client().get(url).send().await.expect("a scrape");
        let body = scrape.text().await.expect("the scrape's text");
        assert_eq!(shadow_kinds(&body), [Some(0); 4], "{body}");
    }

    /// A gRPC worker imported from a mesh peer runs no registration workflow
    /// here; without its model's tokenizer, readiness answers 503.
    #[tokio::test]
    async fn an_imported_grpc_workers_model_gets_its_tokenizer() {
        use openai_protocol::model_card::ModelCard;
        use smg_worker::{
            identity::basic::ConnectionMode,
            registry::RemoteWorkerState,
            worker::{WorkerModels, WorkerSpec},
        };

        use crate::{
            routers::grpc::backend_client::BasicWorkerBuilder,
            workflow::tokenizer_registration::test_support::tokenizer_dir,
        };

        let tokenizer = tokenizer_dir();
        let config = ServerConfig::minimal(RouterConfig::default());
        let context = Arc::new(
            AppContext::from_config(config.router_config.clone(), 10, None, None)
                .await
                .unwrap(),
        );
        let import = |model: &str, url: &str| {
            let mut spec = WorkerSpec::new(url);
            spec.connection_mode = ConnectionMode::Grpc;
            spec.models = WorkerModels::Single(Box::new(ModelCard::new(model)));
            spec.labels.insert(
                "tokenizer_path".to_string(),
                tokenizer.path().to_str().unwrap().to_string(),
            );
            context
                .worker_registry
                .on_remote_worker_state(&RemoteWorkerState {
                    worker_id: model.to_string(),
                    model_id: model.to_string(),
                    url: url.to_string(),
                    health: true,
                    version: 1,
                    spec: serde_json::to_vec(&spec).unwrap(),
                });
        };
        import("imported-early", "grpc://127.0.0.1:1");
        start_workflow_engines(&context, &config).await.unwrap();
        // A worker registered here is its own workflow's: no job from the task.
        context.worker_registry.register(Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:3")
                .model(ModelCard::new("registered-here"))
                .label("tokenizer_path", tokenizer.path().to_str().unwrap())
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ));
        import("imported-late", "grpc://127.0.0.1:2");
        for model in ["imported-early", "imported-late"] {
            tokio::time::timeout(Duration::from_secs(10), async {
                while !context.tokenizer_registry.contains(model) {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("no tokenizer for the model of the import {model}"));
        }
        // A peer's tombstone takes an import and runs no removal workflow.
        let late = context.worker_registry.get_id_by_url("grpc://127.0.0.1:2");
        context.worker_registry.remove_remote(&late.unwrap());
        tokio::time::timeout(Duration::from_secs(10), async {
            while context.tokenizer_registry.contains("imported-late") {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("the tokenizer of the import that left is still loaded");
        assert!(!context.tokenizer_registry.contains("registered-here"));
    }

    /// The not-found fallback sits inside the edge layers: an unknown route
    /// gets a request id (and a log line and a metric) like a known one.
    #[tokio::test]
    async fn unknown_routes_cross_the_edge_middleware() {
        use axum::body::Body;
        use tower::ServiceExt;

        let app = attach_edge_layers(
            Router::new().route("/known", get(|| async { StatusCode::OK })),
            1024,
            InFlightRequestTracker::new(),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        for (path, status) in [("/known", StatusCode::OK), ("/nope", StatusCode::NOT_FOUND)] {
            let response = app
                .clone()
                .oneshot(
                    http::Request::builder()
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), status, "{path}");
            assert!(
                response.headers().contains_key("x-request-id"),
                "{path} skipped the edge middleware"
            );
        }
    }

    /// Even a proxied parser identity is stripped. The routed worker ID follows the debug flag.
    #[tokio::test]
    async fn the_debug_headers_leave_only_under_debug_headers() {
        use axum::{body::Body, response::IntoResponse};
        use tower::ServiceExt;

        const WORKER: &str = "grpc://10.0.0.7:8080@3";
        for debug_headers in [false, true] {
            let app = attach_edge_layers(
                Router::new().route(
                    "/v1/chat/completions",
                    post(|| async {
                        (
                            [
                                ("x-smg-routed-worker-id", WORKER),
                                ("x-smg-parser", "upstream"),
                            ],
                            "ok",
                        )
                            .into_response()
                    }),
                ),
                1024,
                InFlightRequestTracker::new(),
                vec![],
                vec![],
                middleware::AccessLogFields::NONE,
                debug_headers,
            );
            let response = app
                .oneshot(
                    http::Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let header = |name: &str| {
                response
                    .headers()
                    .get(name)
                    .map(|value| value.to_str().unwrap().to_owned())
            };
            assert_eq!(
                header("x-smg-routed-worker-id"),
                debug_headers.then(|| WORKER.to_owned()),
                "debug_headers {debug_headers}"
            );
            assert!(header("x-smg-parser").is_none());
        }
    }

    /// The write of a request's own id stands under a policy spec that
    /// keeps a sample or issues session ids, and under no other. A gateway
    /// with no engine and one whose policy spec does neither get no layer:
    /// a client's value under the private name reaches the route as it
    /// came. Under a spec that does either the route sees the id the
    /// response's `x-request-id` shows, whatever the client sent under the
    /// name. A gateway under a controller gets no such layer either,
    /// whatever its start's spec says: its write follows the spec in force,
    /// in the next case. Each router is built as `build_apps` finishes one:
    /// the write, then the edge layers around it.
    #[tokio::test]
    async fn the_own_request_id_is_written_under_a_spec_that_samples_or_issues_ids() {
        use axum::body::Body;
        use http_body_util::BodyExt;
        use smg_grand_central::{
            document::{AppliedSpec, PolicySpec},
            engine::InProcess,
        };
        use tower::ServiceExt;

        /// Every value the route received under the private name, joined
        /// by `,`.
        async fn seen(request: Request) -> String {
            let values: Vec<_> = request
                .headers()
                .get_all(&middleware::request_id::OWN_REQUEST_ID)
                .iter()
                .map(|value| value.to_str().unwrap_or("?"))
                .collect();
            values.join(",")
        }

        let engine = |sample: u32| {
            let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
            document.explain.sample = sample;
            InProcess::new(AppliedSpec::validate(&document).expect("a valid policy spec"))
        };
        let (keeps_none, keeps_all) = (engine(0), engine(1));
        // A spec that keeps no sample and issues session ids, as the
        // gateway's own check takes the word.
        let issues = {
            let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
            document.view.headers = vec!["x-talk".to_owned()];
            let rule = serde_json::json!({"sticky_header": "x-talk", "issue_session_id": true});
            let rule = serde_json::from_value(rule).expect("a rule");
            document.sessions.insert("sticky".to_owned(), rule);
            document.bindings[0].sessions = Some("sticky".to_owned());
            let settings = RouterConfig::default();
            let spec = settings.hosted_policy(&document, &settings.stage_table(None));
            InProcess::new(spec.expect("the gateway's check takes the word"))
        };
        let own = middleware::request_id::OWN_REQUEST_ID.as_str();
        for (engine, pushed, written) in [
            (None, false, false),
            (Some(&keeps_none), false, false),
            (Some(&keeps_all), false, true),
            (Some(&keeps_all), true, false),
            (Some(&issues), false, true),
            (Some(&issues), true, false),
        ] {
            let own_request_id = own_request_id_layer(engine, pushed);
            assert_eq!(own_request_id.is_some(), written);
            let app = attach_edge_layers(
                Router::new()
                    .route("/seen", get(seen))
                    .layer_if_some(own_request_id),
                1024,
                InFlightRequestTracker::new(),
                vec![],
                vec![],
                middleware::AccessLogFields::NONE,
                false,
            );
            let response = app
                .oneshot(
                    http::Request::builder()
                        .uri("/seen")
                        .header(own, "a-clients")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let echoed = response.headers()["x-request-id"]
                .to_str()
                .unwrap()
                .to_owned();
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let body = String::from_utf8(body.to_vec()).unwrap();
            let expected = if written {
                echoed.as_str()
            } else {
                "a-clients"
            };
            assert_eq!(body, expected, "written: {written}");
        }
    }

    /// Under a controller the write of a request's own id follows the
    /// policy spec in force ([`pushed_request_id_layer`]), and with no
    /// controller that layer is not made. Under a spec that keeps no sample
    /// a client's value under the private name reaches the route as it
    /// came. A push that starts a sample starts the write: the route sees
    /// the id the response's `x-request-id` shows. A push that ends the
    /// sample ends the write, and the client's value reaches the route
    /// again. A push whose rule issues session ids starts the write as
    /// well, and the push that ends the rule ends it. The router is built
    /// as `build_apps` finishes one.
    #[tokio::test]
    async fn under_a_controller_the_own_request_id_is_written_while_the_spec_in_force_samples() {
        use axum::body::Body;
        use http_body_util::BodyExt;
        use smg_grand_central::{document::PolicySpec, engine::InProcess};
        use tower::ServiceExt;

        use crate::{
            config::types::{PolicyConfig, RoutingKeyOverrideConfig},
            policies::PolicyRegistry,
            routers::common::snapshot::WorkerRegistry,
        };

        /// Every value the route received under the private name, joined
        /// by `,`.
        async fn seen(request: Request) -> String {
            let values: Vec<_> = request
                .headers()
                .get_all(&middleware::request_id::OWN_REQUEST_ID)
                .iter()
                .map(|value| value.to_str().unwrap_or("?"))
                .collect();
            values.join(",")
        }

        // What a push hands: a document numbered `generation` that keeps
        // every `sample`th decision, and its checked form. It issues
        // session ids where `issues`, as the gateway's own check takes the
        // word.
        let pushed = |generation: u64, sample: u32, issues: bool| {
            let mut document = PolicySpec::preset("round_robin").expect("a stock preset");
            document.generation = generation;
            document.explain.sample = sample;
            if issues {
                document.view.headers = vec!["x-talk".to_owned()];
                let rule = serde_json::json!({"sticky_header": "x-talk", "issue_session_id": true});
                let rule = serde_json::from_value(rule).expect("a rule");
                document.sessions.insert("sticky".to_owned(), rule);
                document.bindings[0].sessions = Some("sticky".to_owned());
            }
            let settings = RouterConfig::default();
            let spec = settings.hosted_policy(&document, &settings.stage_table(None));
            (document, spec.expect("a valid policy spec"))
        };
        let keys = RoutingKeyOverrideConfig::default();
        let policies = Arc::new(PolicyRegistry::for_engine(PolicyConfig::RoundRobin, keys));
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(pushed(1, 0, false).1)));
        policies.set_engine(engine);
        let with_no_controller = pushed_request_id_layer(policies.engine(), false);
        assert!(with_no_controller.is_none());

        let app = attach_edge_layers(
            Router::new()
                .route("/seen", get(seen))
                .layer_if_some(pushed_request_id_layer(policies.engine(), true)),
            1024,
            InFlightRequestTracker::new(),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        let own = middleware::request_id::OWN_REQUEST_ID.as_str();
        let workers = WorkerRegistry::new();
        // The start's spec, then four pushes: a sample starts, and ends, and
        // a rule that issues session ids starts, and ends.
        let pushes = [
            (1, 0, false),
            (2, 1, false),
            (3, 0, false),
            (4, 0, true),
            (5, 0, false),
        ];
        for (generation, sample, issues) in pushes {
            if generation > 1 {
                let (document, spec) = pushed(generation, sample, issues);
                let put = policies.put_pushed(engine, &workers, document, spec);
                assert!(put.is_ok(), "the engine's next number");
            }
            let response = app
                .clone()
                .oneshot(
                    http::Request::builder()
                        .uri("/seen")
                        .header(own, "a-clients")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let echoed = response.headers()["x-request-id"]
                .to_str()
                .unwrap()
                .to_owned();
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let body = String::from_utf8(body.to_vec()).unwrap();
            let expected = if sample == 0 && !issues {
                "a-clients"
            } else {
                echoed.as_str()
            };
            assert_eq!(body, expected, "a sample of {sample}, issues {issues}");
        }
    }

    /// A client's call into the edge stack; dropping it is the client
    /// leaving.
    type ClientCall = Pin<Box<dyn Future<Output = Result<Response, Infallible>>>>;

    /// A recorded control-plane mutation whose handler waits at a gate, sent
    /// through the real edge stack over the control-plane layer with the
    /// state the gateway attaches. Returns the call, not polled yet, and the
    /// gate that lets the handler answer.
    fn a_mutation(tracker: &Arc<InFlightRequestTracker>) -> (ClientCall, Arc<tokio::sync::Notify>) {
        use axum::{body::Body, extract::State, middleware::from_fn_with_state};
        use smg_auth::{ApiKeyEntry, ControlPlaneAuthConfig, ControlPlaneAuthState, Role};
        use tokio::sync::Notify;
        use tower::ServiceExt;

        async fn wait_at_the_gate(State(gate): State<Arc<Notify>>) -> StatusCode {
            gate.notified().await;
            StatusCode::ACCEPTED
        }

        let gate = Arc::new(Notify::new());
        let state = control_plane_state(
            ControlPlaneAuthState::new(
                ControlPlaneAuthConfig {
                    jwt: None,
                    api_keys: vec![ApiKeyEntry::new("admin", "Admin", "admin-key", Role::Admin)],
                    audit_enabled: true,
                },
                None,
            ),
            tracker,
        );
        let admin_routes = Router::new()
            .route("/workers", post(wait_at_the_gate))
            .route_layer(from_fn_with_state(
                state,
                smg_auth::control_plane_auth_middleware,
            ))
            .with_state(Arc::clone(&gate));
        let app = attach_edge_layers(
            admin_routes,
            1024,
            Arc::clone(tracker),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        let request = http::Request::builder()
            .method("POST")
            .uri("/workers")
            .header(http::header::AUTHORIZATION, "Bearer admin-key")
            .body(Body::empty())
            .unwrap();

        let call: ClientCall = Box::pin(app.oneshot(request));
        (call, gate)
    }

    /// That mutation with its call polled once: the handler waits and the
    /// client is still there.
    fn a_mutation_at_its_gate(
        tracker: &Arc<InFlightRequestTracker>,
    ) -> (ClientCall, Arc<tokio::sync::Notify>) {
        use std::task::{Context, Waker};

        let (mut call, gate) = a_mutation(tracker);
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            call.as_mut().poll(&mut cx).is_pending(),
            "the handler waits at its gate"
        );
        (call, gate)
    }

    /// A control-plane mutation whose client left stays in the in-flight
    /// count until its handler answers. While the client waits, the mutation
    /// counts twice: the edge's guard and the task's hold.
    #[tokio::test]
    async fn a_departed_clients_mutation_stays_in_flight_until_it_answers() {
        let tracker = InFlightRequestTracker::new();
        let (call, gate) = a_mutation_at_its_gate(&tracker);
        assert_eq!(
            tracker.len(),
            2,
            "the waiting client's request counts twice: the edge's guard and the task's hold"
        );
        // The client leaves: the edge's future goes, the mutation's task runs on.
        drop(call);
        tokio::task::yield_now().await;
        assert_eq!(
            tracker.len(),
            1,
            "the departed client's mutation is in flight until it answers"
        );
        gate.notify_one();
        for _ in 0..1_000 {
            if tracker.is_empty() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            tracker.is_empty(),
            "the mutation answered and left the count"
        );
    }

    /// The ways out of serving: the shutdown signal; a listener that fails
    /// with no signal; a listener that fails once the signal has come; a
    /// listener that fails, and the signal three seconds later; the only
    /// listener, with no admin listener beside it, failing with no signal;
    /// the admin listener failing with no signal.
    #[derive(Clone, Copy, Debug)]
    enum WayOut {
        Signal,
        ListenerFailure,
        Both,
        FailureThenSignal,
        OnlyListenerFailure,
        AdminFailure,
    }

    /// The exit as `startup` runs it, on a paused clock: the shutdown task,
    /// then `serve_until_drained`, the function `startup` serves through,
    /// over both listeners. A stopped listener takes `closing` to close its
    /// connections: no time with none to close, the whole drain when one
    /// holds out. The listeners are stopped when the settle window ends
    /// under the signal; the data listener's failure stops the other at once
    /// with no signal, and a second into the settle window with one; on the
    /// fourth way the signal comes three seconds after the failure. On the
    /// fifth there is no admin listener, as by default: the data listener
    /// fails a second into serving, with no signal and nothing to stop: a
    /// second in, because a listener ready at its first poll, beside an admin
    /// serving that has ended, would leave the pick of the first to end to
    /// chance. On the last the admin listener fails at once, with no signal,
    /// and stops the data listener. A failure's leave of the mesh is
    /// `leave_mesh`, and `stop_mesh` the stop of one the drain cut short.
    /// Returns when the listeners ended and when the exit did.
    async fn exit_leaving(
        tracker: &Arc<InFlightRequestTracker>,
        budget: ShutdownBudget,
        way: WayOut,
        closing: Duration,
        leave_mesh: impl Future<Output = ()>,
        stop_mesh: impl FnOnce(),
    ) -> (Duration, Duration) {
        use tokio::sync::watch;

        let start = tokio::time::Instant::now();
        let (stop, stopped) = watch::channel(false);
        let stop = Arc::new(stop);
        let until_closed = |mut stopped: watch::Receiver<bool>| -> Serving {
            Box::pin(async move {
                let _ = stopped.wait_for(|stopped| *stopped).await;
                tokio::time::sleep(closing).await;
                Ok(())
            })
        };
        let failing_after = |delay: Duration| -> Serving {
            Box::pin(async move {
                tokio::time::sleep(delay).await;
                Err(std::io::Error::other("accept failed"))
            })
        };
        // The last listener to end notes when it does: the admin listener,
        // or the data listener where it is the only one or the one stopped.
        let (ended, listeners_ended) = watch::channel(Duration::ZERO);
        let noting_its_end = move |serving: Serving| -> Serving {
            Box::pin(async move {
                let result = serving.await;
                ended.send_replace(start.elapsed());
                result
            })
        };
        let data = match way {
            WayOut::Signal | WayOut::AdminFailure => until_closed(stopped.clone()),
            WayOut::ListenerFailure | WayOut::FailureThenSignal => failing_after(Duration::ZERO),
            WayOut::Both | WayOut::OnlyListenerFailure => failing_after(Duration::from_secs(1)),
        };
        let (data, admin) = match way {
            // The admin serving `serve_listeners` builds with no admin
            // listener: ended before it began.
            WayOut::OnlyListenerFailure => {
                let no_admin: Serving = Box::pin(std::future::ready(Ok(())));
                (noting_its_end(data), no_admin)
            }
            // The data listener, stopped by the admin listener's failure, is
            // the last to end.
            WayOut::AdminFailure => (noting_its_end(data), failing_after(Duration::ZERO)),
            _ => (data, noting_its_end(until_closed(stopped))),
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the stand-in for the shutdown task `startup` spawns"
        )]
        let shutdown = spawn({
            let tracker = Arc::clone(tracker);
            let stop = Arc::clone(&stop);
            async move {
                match way {
                    // The signal never comes.
                    WayOut::ListenerFailure
                    | WayOut::OnlyListenerFailure
                    | WayOut::AdminFailure => {
                        std::future::pending::<()>().await;
                    }
                    WayOut::FailureThenSignal => {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                    }
                    WayOut::Signal | WayOut::Both => {}
                }
                graceful_shutdown(
                    &tracker,
                    budget,
                    async {},
                    || {},
                    move |_| {
                        stop.send_replace(true);
                    },
                )
                .await
            }
        });
        // The shutdown task is under way before the listeners are served on.
        // An exit that never ends (it waits on a signal that never comes)
        // fails its case here; it does not hang the run.
        tokio::task::yield_now().await;
        let _ = tokio::time::timeout(
            Duration::from_secs(3600),
            serve_until_drained(
                data,
                admin,
                OnFailure {
                    stop_data: {
                        let stop = Arc::clone(&stop);
                        move || {
                            stop.send_replace(true);
                        }
                    },
                    stop_admin: move || {
                        stop.send_replace(true);
                    },
                    leave_mesh,
                    stop_mesh,
                },
                tracker,
                shutdown,
                budget.drain,
            ),
        )
        .await
        .expect("the exit ends");
        let listeners_ended = *listeners_ended.borrow();
        (listeners_ended, start.elapsed())
    }

    /// That exit for a gateway with no mesh: nothing to leave or to stop.
    async fn exit(
        tracker: &Arc<InFlightRequestTracker>,
        budget: ShutdownBudget,
        way: WayOut,
        closing: Duration,
    ) -> (Duration, Duration) {
        let (leave_mesh, stop_mesh) = (leave_the_mesh(None), || stop_the_mesh(None));
        exit_leaving(tracker, budget, way, closing, leave_mesh, stop_mesh).await
    }

    /// With nothing in flight the exit ends when the listeners do, on every
    /// way out: the wait before the teardown takes no time.
    #[tokio::test(start_paused = true)]
    async fn with_nothing_in_flight_the_exit_ends_with_the_listeners() {
        let secs = Duration::from_secs;
        for (way, ended) in [
            (WayOut::Signal, 5),
            (WayOut::ListenerFailure, 0),
            (WayOut::Both, 1),
        ] {
            let tracker = InFlightRequestTracker::new();
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            assert_eq!(
                exit(&tracker, budget, way, Duration::ZERO).await,
                (secs(ended), secs(ended)),
                "{way:?}"
            );
        }
    }

    /// A departed client's mutation holds the exit until it answers, on every
    /// way out: the listeners end with no connection to wait for, and the
    /// teardown still waits for the mutation's task, so its outcome line is
    /// written before logging closes.
    #[tokio::test(start_paused = true)]
    async fn a_departed_clients_mutation_holds_the_exit_until_it_answers() {
        let secs = Duration::from_secs;
        for (way, ended) in [
            (WayOut::Signal, 5),
            (WayOut::ListenerFailure, 0),
            (WayOut::Both, 1),
        ] {
            let tracker = InFlightRequestTracker::new();
            let (call, gate) = a_mutation_at_its_gate(&tracker);
            drop(call);
            tokio::task::yield_now().await;
            assert_eq!(tracker.len(), 1, "{way:?}: the mutation is in flight");
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            // The handler answers 8 s in.
            let answer = async {
                tokio::time::sleep(secs(8)).await;
                gate.notify_one();
            };
            let (times, ()) = tokio::join!(exit(&tracker, budget, way, Duration::ZERO), answer);
            assert_eq!(
                times,
                (secs(ended), secs(8)),
                "{way:?}: the exit waited for the mutation, past the listeners' end"
            );
            assert!(
                tracker.is_empty(),
                "{way:?}: the mutation answered before the teardown"
            );
        }
    }

    /// A mutation that never answers holds the exit to the shutdown's
    /// deadline and no longer: the end of the grace under the signal, the
    /// drain's time when a listener failed with no signal.
    #[tokio::test(start_paused = true)]
    async fn a_mutation_that_never_answers_holds_the_exit_to_the_deadline_and_no_longer() {
        let secs = Duration::from_secs;
        for (way, ended, deadline) in [
            (WayOut::Signal, 5, 30),
            (WayOut::ListenerFailure, 0, 25),
            (WayOut::Both, 1, 30),
        ] {
            let tracker = InFlightRequestTracker::new();
            let (call, _gate) = a_mutation_at_its_gate(&tracker);
            drop(call);
            tokio::task::yield_now().await;
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            assert_eq!(
                exit(&tracker, budget, way, Duration::ZERO).await,
                (secs(ended), secs(deadline)),
                "{way:?}"
            );
            assert_eq!(
                tracker.len(),
                1,
                "{way:?}: the mutation is given up on, still in flight"
            );
        }
    }

    /// With no signal a listener's failure stops the other with the drain,
    /// and a departed client's mutation shares that drain with the stopped
    /// listener's connections: the exit ends one drain after the failure,
    /// however much of it the connections took to close, never two.
    #[tokio::test(start_paused = true)]
    async fn a_stopped_listener_and_a_departed_clients_mutation_share_one_drain() {
        let secs = Duration::from_secs;
        for closing in [25, 10, 0] {
            let tracker = InFlightRequestTracker::new();
            let (call, _gate) = a_mutation_at_its_gate(&tracker);
            drop(call);
            tokio::task::yield_now().await;
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            assert_eq!(
                exit(&tracker, budget, WayOut::ListenerFailure, secs(closing)).await,
                (secs(closing), secs(25)),
                "the stopped listener closed its connections in {closing} s"
            );
            assert_eq!(
                tracker.len(),
                1,
                "the mutation is given up on, still in flight"
            );
        }
    }

    /// Under the signal the shutdown task's own drain ends as soon as nothing
    /// is in flight. A mutation admitted after that, while the listeners
    /// still close their connections, and whose client leaves, is waited for
    /// until it answers, or to the end of the grace when it never does.
    #[tokio::test(start_paused = true)]
    async fn a_mutation_admitted_while_the_listeners_close_holds_the_exit() {
        let secs = Duration::from_secs;
        for (answers_at, exit_at) in [(Some(9), 9), (None, 30)] {
            let tracker = InFlightRequestTracker::new();
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            // The listeners are stopped at 5 s, with nothing in flight, and
            // take 2 s to close; the mutation is admitted in between.
            let admitted = async {
                tokio::time::sleep(secs(6)).await;
                let (call, gate) = a_mutation_at_its_gate(&tracker);
                drop(call);
                if let Some(at) = answers_at {
                    tokio::time::sleep(secs(at - 6)).await;
                    gate.notify_one();
                }
            };
            let (times, ()) =
                tokio::join!(exit(&tracker, budget, WayOut::Signal, secs(2)), admitted);
            assert_eq!(
                times,
                (secs(7), secs(exit_at)),
                "the mutation answers at {answers_at:?} s"
            );
        }
    }

    /// The same once the task's drain gave up: what it gave up on left
    /// inside the notice, so that drain too ended ahead of the deadline, and
    /// a mutation admitted after it, while the listeners still close their
    /// connections, and whose client leaves, is waited for until it answers,
    /// or to the end of the grace when it never does.
    #[tokio::test(start_paused = true)]
    async fn a_mutation_admitted_after_the_notice_emptied_the_count_holds_the_exit() {
        use std::task::{Context, Poll, Waker};

        let secs = Duration::from_secs;
        // The drain of a grace of 30 s gives up one notice ahead of its end.
        // What it gives up on leaves a fifth into the notice, the mutation
        // is admitted a fifth later, and the listeners, stopped at 5 s, have
        // closed their connections a fifth after that.
        let (gave_up, fifth) = (secs(30) - SHUTDOWN_NOTICE, SHUTDOWN_NOTICE / 5);
        let (left_at, admitted_at, closed_at) =
            (gave_up + fifth, gave_up + 2 * fifth, gave_up + 3 * fifth);
        for (answers_at, exit_at) in [
            (Some(gave_up + 4 * fifth), gave_up + 4 * fifth),
            (None, secs(30)),
        ] {
            let tracker = InFlightRequestTracker::new();
            let budget = ShutdownBudget::from_grace_secs(30, Some(5));
            let given_up_on = tracker.track();
            let admitted = async {
                tokio::time::sleep(left_at).await;
                drop(given_up_on);
                tokio::time::sleep(admitted_at - left_at).await;
                // The drain gave up: the notice answers the client at the
                // first poll, and the mutation runs on, in the count.
                let (mut call, gate) = a_mutation(&tracker);
                let mut cx = Context::from_waker(Waker::noop());
                let Poll::Ready(Ok(answer)) = call.as_mut().poll(&mut cx) else {
                    panic!("the notice answers at the first poll");
                };
                assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
                drop((answer, call));
                if let Some(at) = answers_at {
                    tokio::time::sleep(at - admitted_at).await;
                    gate.notify_one();
                }
            };
            let (times, ()) = tokio::join!(
                exit(&tracker, budget, WayOut::Signal, closed_at - secs(5)),
                admitted
            );
            assert_eq!(
                times,
                (closed_at, exit_at),
                "the mutation answers at {answers_at:?}"
            );
        }
    }

    /// Whether the probes read draining at each of `at`, the seconds since
    /// the exit began.
    async fn draining_at<const N: usize>(
        tracker: &InFlightRequestTracker,
        at: [u64; N],
    ) -> [bool; N] {
        let start = tokio::time::Instant::now();
        let mut read = [false; N];
        for (slot, at) in read.iter_mut().zip(at) {
            tokio::time::sleep_until(start + Duration::from_secs(at)).await;
            *slot = tracker.is_draining();
        }
        read
    }

    /// A listener's failure with no signal takes the gateway down. From the
    /// instant it stops the other listener the probes read draining, for as
    /// long as that listener takes to close its connections: a gateway that
    /// no longer accepts connections is not ready.
    #[tokio::test(start_paused = true)]
    async fn a_listeners_failure_reports_not_ready_while_the_other_listener_closes() {
        let secs = Duration::from_secs;
        let tracker = InFlightRequestTracker::new();
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let (times, draining) = tokio::join!(
            exit(&tracker, budget, WayOut::ListenerFailure, secs(10)),
            draining_at(&tracker, [1, 9]),
        );
        assert_eq!(times, (secs(10), secs(10)));
        assert_eq!(draining, [true, true]);
    }

    /// The same while the exit waits for a departed client's mutation with
    /// both listeners closed, and the wait still ends one drain after the
    /// failure: the failure's own mark is not a shutdown's, so the exit does
    /// not wait on a shutdown task whose signal never comes.
    #[tokio::test(start_paused = true)]
    async fn a_listeners_failure_reports_not_ready_while_the_exit_waits_for_a_mutation() {
        let secs = Duration::from_secs;
        let tracker = InFlightRequestTracker::new();
        let (call, _gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let (times, draining) = tokio::join!(
            exit(&tracker, budget, WayOut::ListenerFailure, Duration::ZERO),
            draining_at(&tracker, [1, 24]),
        );
        assert_eq!(times, (secs(0), secs(25)));
        assert_eq!(draining, [true, true]);
    }

    /// The same with no admin listener, the default: the failure finds no
    /// other listener to stop, and it takes the gateway down all the same.
    /// The probes read ready until the failure, a second into serving, and
    /// draining from it; the exit ends one drain after the failure.
    #[tokio::test(start_paused = true)]
    async fn the_only_listeners_failure_reports_not_ready_while_the_exit_waits_for_a_mutation() {
        let secs = Duration::from_secs;
        let tracker = InFlightRequestTracker::new();
        let (call, _gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let (times, draining) = tokio::join!(
            exit(
                &tracker,
                budget,
                WayOut::OnlyListenerFailure,
                Duration::ZERO
            ),
            draining_at(&tracker, [0, 2, 25]),
        );
        assert_eq!(times, (secs(1), secs(26)));
        assert_eq!(draining, [false, true, true]);
    }

    /// A signal that comes after a listener's failure does not move the
    /// exit's deadline: the failure stopped the gateway with no shutdown
    /// under way, and the exit ends one drain after it.
    #[tokio::test(start_paused = true)]
    async fn a_signal_after_a_listeners_failure_does_not_move_the_exits_deadline() {
        let secs = Duration::from_secs;
        let tracker = InFlightRequestTracker::new();
        let (call, _gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        assert_eq!(
            exit(&tracker, budget, WayOut::FailureThenSignal, secs(10)).await,
            (secs(10), secs(25))
        );
    }

    /// Work the exit gives up on at the deadline is said, once, with its
    /// count: by the exit's own wait when it runs out, by the exit when the
    /// listeners took until the deadline and no time is left, and by the
    /// shutdown task alone when its own drain ran to the deadline.
    #[tokio::test(start_paused = true)]
    async fn work_given_up_on_at_the_deadline_is_said_once() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        // The drain lines so far that count one request in flight.
        let said_so_far = || {
            let said = std::cell::Cell::new(0);
            logs.assert(|lines: &[&str]| {
                said.set(
                    lines
                        .iter()
                        .filter(|line| line.contains("Drain timed out"))
                        .filter(|line| line.contains("remaining_requests=1"))
                        .filter(|line| line.contains("remaining_upgraded_sessions=0"))
                        .count(),
                );
                Ok(())
            });
            said.get()
        };
        let mut said = Vec::new();
        // A mutation admitted at 6 s, after the shutdown task's drain ended
        // on an empty count, never answers: the listeners close in 2 s, then
        // take the whole 25 s that were left.
        for closing in [2, 25] {
            let tracker = InFlightRequestTracker::new();
            let admitted = async {
                tokio::time::sleep(secs(6)).await;
                let (call, _gate) = a_mutation_at_its_gate(&tracker);
                drop(call);
            };
            let (times, ()) = tokio::join!(
                exit(&tracker, budget, WayOut::Signal, secs(closing)),
                admitted
            );
            assert_eq!(
                times,
                (secs(5 + closing), secs(30)),
                "closing in {closing} s"
            );
            said.push(said_so_far());
        }
        // A mutation in flight from the start never answers: the shutdown
        // task's own drain runs to the deadline.
        let tracker = InFlightRequestTracker::new();
        let (call, _gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let times = exit(&tracker, budget, WayOut::Signal, Duration::ZERO).await;
        assert_eq!(times, (secs(5), secs(30)));
        said.push(said_so_far());
        assert_eq!(
            said,
            [1, 2, 3],
            "the drain lines after each exit: one more every time"
        );
    }

    /// A mutation that answers inside the settle window holds nothing: the
    /// exit ends with the listeners, takes no drain wait and writes no drain
    /// line.
    #[tokio::test(start_paused = true)]
    async fn a_mutation_that_answers_inside_the_settle_window_holds_nothing() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let tracker = InFlightRequestTracker::new();
        let (call, gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let answered = async {
            tokio::time::sleep(secs(3)).await;
            gate.notify_one();
        };
        let signal = exit(&tracker, budget, WayOut::Signal, secs(2));
        let (times, ()) = tokio::join!(signal, answered);
        assert_eq!(times, (secs(7), secs(7)));
        assert!(!logs.contain("Drain timed out"));
    }

    /// Work admitted after the shutdown task's drain ended that answers
    /// before the deadline is waited for, and nothing is said of it: the
    /// exit ends at its answer.
    #[tokio::test(start_paused = true)]
    async fn work_that_ends_before_the_deadline_is_waited_for_and_not_said() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let tracker = InFlightRequestTracker::new();
        // Admitted at 6 s, after the task's drain ended on an empty count;
        // it answers at 12 s. The listeners close in 2 s.
        let admitted = async {
            tokio::time::sleep(secs(6)).await;
            let (call, gate) = a_mutation_at_its_gate(&tracker);
            drop(call);
            tokio::time::sleep(secs(6)).await;
            gate.notify_one();
        };
        let signal = exit(&tracker, budget, WayOut::Signal, secs(2));
        let (times, ()) = tokio::join!(signal, admitted);
        assert_eq!(times, (secs(7), secs(12)));
        assert!(!logs.contain("Drain timed out"));
    }

    /// A listener's failure is said at its own instant, once, at error
    /// level: which listener failed, and that readiness drains. The line is
    /// there two seconds in, while the stopped listener still closes; the
    /// listeners' end adds none, and a signal alone writes none. The admin
    /// listener's failure is noted at its instant like the data listener's:
    /// the exit ends one drain after it.
    #[tokio::test(start_paused = true)]
    async fn a_listeners_failure_is_said_at_its_own_instant() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        // The error lines so far that name the data listener, and the admin
        // listener, as the one that failed.
        let said_so_far = || {
            let said = std::cell::Cell::new((0, 0));
            logs.assert(|lines: &[&str]| {
                let naming = |listener: &str| {
                    let field = format!("listener=\"{listener}\"");
                    lines
                        .iter()
                        .filter(|line| line.contains("ERROR") && line.contains("A listener failed"))
                        .filter(|line| line.contains(&field))
                        .count()
                };
                said.set((naming("data"), naming("admin")));
                Ok(())
            });
            said.get()
        };
        for (way, wanted) in [
            (WayOut::Signal, (0, 0)),
            (WayOut::ListenerFailure, (1, 0)),
            (WayOut::OnlyListenerFailure, (2, 0)),
            (WayOut::Both, (3, 0)),
            (WayOut::AdminFailure, (3, 1)),
        ] {
            let tracker = InFlightRequestTracker::new();
            let (call, _gate) = a_mutation_at_its_gate(&tracker);
            drop(call);
            tokio::task::yield_now().await;
            let two_seconds_in = async {
                tokio::time::sleep(secs(2)).await;
                said_so_far()
            };
            let (times, early) =
                tokio::join!(exit(&tracker, budget, way, secs(10)), two_seconds_in);
            assert_eq!(early, wanted, "{way:?}: the lines two seconds in");
            assert_eq!(said_so_far(), wanted, "{way:?}: the lines after the exit");
            if matches!(way, WayOut::AdminFailure) {
                assert_eq!(
                    times,
                    (secs(10), secs(25)),
                    "the exit ends one drain after the admin listener's failure"
                );
            }
        }
    }

    /// A leave of the mesh that takes `leaving`, and the read of when it
    /// began, counted from now: `None` while it has not.
    fn a_leave_taking(
        leaving: Duration,
    ) -> (impl Future<Output = ()>, impl Fn() -> Option<Duration>) {
        use tokio::sync::watch;

        let start = tokio::time::Instant::now();
        let (began, leave_began) = watch::channel(None);
        let leave = async move {
            began.send_replace(Some(start.elapsed()));
            tokio::time::sleep(leaving).await;
        };
        (leave, move || *leave_began.borrow())
    }

    /// The stop of the mesh where no leave is cut short: never called.
    fn no_stop() -> impl FnOnce() {
        || panic!("the mesh is stopped only when the drain cuts a leave short")
    }

    /// A listener's failure with no shutdown under way leaves the mesh from
    /// its own instant: at once while the other listener still closes, and
    /// when the only listener fails. A failure during a shutdown starts no
    /// leave of its own, the shutdown task has left; nor does a signal.
    #[tokio::test(start_paused = true)]
    async fn a_listeners_failure_leaves_the_mesh_from_its_own_instant() {
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        for (way, wanted) in [
            (WayOut::ListenerFailure, Some(secs(0))),
            (WayOut::OnlyListenerFailure, Some(secs(1))),
            (WayOut::FailureThenSignal, Some(secs(0))),
            (WayOut::Both, None),
            (WayOut::Signal, None),
        ] {
            let tracker = InFlightRequestTracker::new();
            let (leave, began) = a_leave_taking(secs(1));
            exit_leaving(&tracker, budget, way, secs(10), leave, no_stop()).await;
            assert_eq!(began(), wanted, "{way:?}");
        }
    }

    /// The exit waits for the failure's leave of the mesh: with nothing in
    /// flight it ends when the leave does.
    #[tokio::test(start_paused = true)]
    async fn the_exit_waits_for_the_failures_leave() {
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        for (leaving, ended) in [(0, 1), (4, 5)] {
            let tracker = InFlightRequestTracker::new();
            let (leave, began) = a_leave_taking(secs(leaving));
            let way = WayOut::OnlyListenerFailure;
            let times = exit_leaving(&tracker, budget, way, Duration::ZERO, leave, no_stop()).await;
            assert_eq!(times, (secs(1), secs(ended)), "a leave of {leaving} s");
            assert_eq!(began(), Some(secs(1)), "a leave of {leaving} s");
        }
    }

    /// A leave the drain cannot hold is cut short at the drain's end and the
    /// mesh is stopped outright: the exit ends one drain after the failure,
    /// not when the leave would have.
    #[tokio::test(start_paused = true)]
    #[tracing_test::traced_test]
    async fn a_leave_that_outlasts_the_drain_is_cut_short_at_the_deadline() {
        let secs = Duration::from_secs;
        let tracker = InFlightRequestTracker::new();
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        let (leave, began) = a_leave_taking(secs(40));
        let mesh_stopped = Arc::new(AtomicBool::new(false));
        let stop_mesh = {
            let mesh_stopped = Arc::clone(&mesh_stopped);
            move || mesh_stopped.store(true, Ordering::SeqCst)
        };
        let way = WayOut::OnlyListenerFailure;
        let times = exit_leaving(&tracker, budget, way, Duration::ZERO, leave, stop_mesh).await;
        assert_eq!(times, (secs(1), secs(26)));
        assert_eq!(began(), Some(secs(1)));
        assert!(
            mesh_stopped.load(Ordering::SeqCst),
            "the leave was cut short"
        );
        assert!(logs_contain(
            "Leaving the mesh was cut short by the end of the drain"
        ));
    }

    /// With no mesh a listener's failure waits for no leave: the exit ends
    /// with the listeners.
    #[tokio::test(start_paused = true)]
    async fn with_no_mesh_a_listeners_failure_waits_for_no_leave() {
        let secs = Duration::from_secs;
        let budget = ShutdownBudget::from_grace_secs(30, Some(5));
        for (way, ended) in [
            (WayOut::ListenerFailure, 0),
            (WayOut::OnlyListenerFailure, 1),
        ] {
            let tracker = InFlightRequestTracker::new();
            assert_eq!(
                exit(&tracker, budget, way, Duration::ZERO).await,
                (secs(ended), secs(ended)),
                "{way:?}"
            );
        }
    }

    /// A mesh member on an ephemeral loopback port, serving and joining
    /// `peers`.
    async fn a_mesh_member(
        name: &str,
        peers: Vec<std::net::SocketAddr>,
    ) -> (std::net::SocketAddr, Arc<MeshServerHandler>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (server, handler) = MeshServerBuilder::new(name.to_string(), addr, addr, peers).build();
        #[expect(
            clippy::disallowed_methods,
            reason = "the member serves for the length of the case"
        )]
        spawn(async move {
            let _ = server.start_with_listener(listener).await;
        });
        (addr, Arc::new(handler))
    }

    /// What `member` holds for the member named `of`, read every 50 ms until
    /// it is `wanted` or `within` has passed: the last status read.
    async fn status_read_by(
        member: &MeshServerHandler,
        of: &str,
        wanted: smg_mesh::gossip::NodeStatus,
        within: Duration,
    ) -> Option<smg_mesh::gossip::NodeStatus> {
        let start = tokio::time::Instant::now();
        loop {
            let status = member.state.read().get(of).map(smg_mesh::status_of);
            if status == Some(wanted) || start.elapsed() >= within {
                return status;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// A listener's failure with no signal leaves the mesh, as a signal does:
    /// while the failed member's exit still waits for a departed client's
    /// mutation, the other member reads it `Leaving`. A second leave, as the
    /// shutdown task's is when a signal follows the failure, finds the member
    /// `Leaving`: it changes nothing and returns at once.
    #[tokio::test]
    async fn a_listeners_failure_leaves_the_mesh() {
        use smg_mesh::gossip::NodeStatus;

        let secs = Duration::from_secs;
        let (addr_a, a) = a_mesh_member("A", Vec::new()).await;
        let (_addr_b, b) = a_mesh_member("B", vec![addr_a]).await;
        assert_eq!(
            status_read_by(&a, "B", NodeStatus::Alive, secs(20)).await,
            Some(NodeStatus::Alive),
            "A sees B join"
        );
        assert_eq!(
            status_read_by(&b, "A", NodeStatus::Alive, secs(20)).await,
            Some(NodeStatus::Alive),
            "B sees A"
        );

        // B's exit: its only listener fails, with no signal, and a departed
        // client's mutation holds the exit.
        let tracker = InFlightRequestTracker::new();
        let (call, gate) = a_mutation_at_its_gate(&tracker);
        drop(call);
        tokio::task::yield_now().await;
        let data: Serving = Box::pin(async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            Err(std::io::Error::other("accept failed"))
        });
        let no_admin: Serving = Box::pin(std::future::ready(Ok(())));
        #[expect(
            clippy::disallowed_methods,
            reason = "the stand-in for the shutdown task `startup` spawns; its signal never comes"
        )]
        let shutdown = spawn(std::future::pending::<Option<tokio::time::Instant>>());
        let exit = serve_until_drained(
            data,
            no_admin,
            OnFailure {
                stop_data: || {},
                stop_admin: || {},
                leave_mesh: leave_the_mesh(Some(&b)),
                stop_mesh: || stop_the_mesh(Some(&b)),
            },
            &tracker,
            shutdown,
            secs(30),
        );
        tokio::pin!(exit);
        tokio::select! {
            _ = &mut exit => panic!("the exit ended while the mutation was in flight"),
            status = status_read_by(&a, "B", NodeStatus::Leaving, secs(20)) => assert_eq!(
                status,
                Some(NodeStatus::Leaving),
                "what A reads of B behind B's listener failure"
            ),
        }
        let own_entry = || b.state.read().get("B").map(|b| (b.status, b.version));
        let left = own_entry();
        tokio::time::timeout(Duration::from_millis(500), leave_the_mesh(Some(&b)))
            .await
            .expect("a second leave returns at once");
        assert_eq!(own_entry(), left, "a second leave changes nothing");
        gate.notify_one();
        let _ = exit.await;
        a.shutdown();
    }

    /// An unknown URL and a wrong method answer a JSON envelope in the shape
    /// of the API the request speaks: the Messages envelope on a Messages
    /// route or with the `anthropic-version` header, the OpenAI-shaped one
    /// otherwise; never an empty body.
    #[tokio::test]
    async fn unknown_routes_answer_the_envelope_of_the_api_spoken() {
        use axum::body::Body;
        use tower::ServiceExt;

        let app = attach_edge_layers(
            Router::new().route("/v1/chat/completions", post(|| async { StatusCode::OK })),
            1024,
            InFlightRequestTracker::new(),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        for (method, path, version, status, messages_shape) in [
            (
                "GET",
                "/v1/models/claude-x",
                None,
                StatusCode::NOT_FOUND,
                false,
            ),
            (
                "GET",
                "/v1/models/claude-x",
                Some("2023-06-01"),
                StatusCode::NOT_FOUND,
                true,
            ),
            (
                "GET",
                "/v1/messages/batches",
                None,
                StatusCode::NOT_FOUND,
                true,
            ),
            (
                "GET",
                "/v1/chat/completions",
                None,
                StatusCode::METHOD_NOT_ALLOWED,
                false,
            ),
        ] {
            let mut request = http::Request::builder().method(method).uri(path);
            if let Some(version) = version {
                request = request.header("anthropic-version", version);
            }
            let response = app
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), status, "{method} {path}");
            let request_id = response.headers()["x-request-id"]
                .to_str()
                .unwrap()
                .to_string();
            // The Messages shape carries the id as `request-id` as well.
            assert_eq!(
                response
                    .headers()
                    .get("request-id")
                    .map(|value| value.to_str().unwrap()),
                messages_shape.then_some(request_id.as_str()),
                "{method} {path}"
            );
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: Value = serde_json::from_slice(&body)
                .unwrap_or_else(|_| panic!("{method} {path}: not JSON: {body:?}"));
            if messages_shape {
                assert_eq!(json["type"], "error", "{json}");
                let expected = if status == StatusCode::NOT_FOUND {
                    "not_found_error"
                } else {
                    "invalid_request_error"
                };
                assert_eq!(json["error"]["type"], expected, "{json}");
                assert_eq!(json["request_id"], request_id, "{json}");
            } else {
                assert!(json["error"].is_object(), "{json}");
                assert!(
                    json["error"]["message"]
                        .as_str()
                        .is_some_and(|m| m.contains(path)),
                    "{json}"
                );
            }
        }
    }

    /// A chat request body over the edge layers' 1024-byte limit of these
    /// tests.
    fn over_limit_chat_body() -> String {
        format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
            "x".repeat(2048)
        )
    }

    /// Posts the over-limit body to `app` as 256-byte chunked frames with no
    /// Content-Length, so only the body read can discover the overrun (four
    /// frames fit, the fifth crosses), and checks the refusal: 413 with the
    /// `request_body_too_large` envelope, and the reading stopped at the
    /// limit (at most five frames pulled, fewer than the body has).
    async fn chunked_over_limit_post_is_refused_at_the_limit(app: Router) {
        use std::sync::atomic::AtomicUsize;

        use axum::{
            body::{to_bytes, Body},
            http::header::CONTENT_TYPE,
        };
        use bytes::Bytes;
        use futures::StreamExt;
        use tower::ServiceExt;

        let oversized = over_limit_chat_body();
        let frames: Vec<Result<Bytes, Infallible>> = oversized
            .as_bytes()
            .chunks(256)
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect();
        let total_frames = frames.len();
        let pulled = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&pulled);
        let body = Body::from_stream(futures::stream::iter(frames).inspect(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
        }));
        let response = app
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(CONTENT_TYPE, "application/json")
                    .body(body)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "request_body_too_large");
        let pulled = pulled.load(Ordering::SeqCst);
        assert!(
            pulled <= 5 && pulled < total_frames,
            "reading must stop at the limit: {pulled} of {total_frames} frames pulled"
        );
    }

    /// An over-limit body answers 413 whatever its framing: a declared
    /// Content-Length over the limit is refused by the limit layer before the
    /// body, and a chunked upload is refused the moment it crosses the limit,
    /// with the same status, the JSON error envelope (not 400
    /// json_parse_error) and no further frame pulled from the client.
    #[tokio::test]
    async fn over_limit_bodies_answer_413_whatever_the_framing() {
        use axum::{
            body::{to_bytes, Body},
            http::header::{CONTENT_LENGTH, CONTENT_TYPE},
        };
        use tower::ServiceExt;

        let app = attach_edge_layers(
            Router::new()
                .route(
                    "/v1/chat/completions",
                    post(
                        |ValidatedJson(_): ValidatedJson<ChatCompletionRequest>| async {
                            StatusCode::OK
                        },
                    ),
                )
                .route(
                    "/v1/messages",
                    post(
                        |ValidatedJson(_): ValidatedJson<ChatCompletionRequest>| async {
                            StatusCode::OK
                        },
                    ),
                ),
            1024,
            InFlightRequestTracker::new(),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        // Chunked: only the body read can discover the overrun.
        chunked_over_limit_post_is_refused_at_the_limit(app.clone()).await;
        let oversized = over_limit_chat_body();

        // Declared length on a Messages route: refused by the limit layer
        // before the body, and still the Messages envelope.
        let response = app
            .clone()
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_LENGTH, oversized.len())
                    .body(Body::from(oversized.clone()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let request_id = response.headers()["x-request-id"]
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(response.headers()["request-id"], request_id.as_str());
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["type"], "error", "{json}");
        assert_eq!(json["error"]["type"], "request_too_large", "{json}");
        assert_eq!(json["request_id"], request_id, "{json}");

        // Declared length: refused by the limit layer before the body, with
        // the JSON envelope and the same code as the chunked refusal.
        let response = app
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_LENGTH, oversized.len())
                    .body(Body::from(oversized))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            route_error::extract_error_code_from_response(&response),
            "request_body_too_large"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let json: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "request_body_too_large", "{json}");
        assert_eq!(json["error"]["type"], "invalid_request_error", "{json}");
    }

    /// The same answer survives the request-body watchdog the typed-JSON
    /// routes add inside the edge layers: it wraps the body, which boxes the
    /// limit error once more, past where the extractor looks for it. A
    /// chunked upload over the limit is still 413 request_body_too_large
    /// (not 400 json_parse_error) and no frame past the limit is pulled.
    #[tokio::test]
    async fn chunked_over_limit_body_is_413_behind_the_body_watchdog() {
        let app = attach_edge_layers(
            Router::new()
                .route(
                    "/v1/chat/completions",
                    post(
                        |ValidatedJson(_): ValidatedJson<ChatCompletionRequest>| async {
                            StatusCode::OK
                        },
                    ),
                )
                .route_layer(
                    middleware::RequestBodyTimeouts::from_config(&RouterConfig::default()).layer(),
                ),
            1024,
            InFlightRequestTracker::new(),
            vec![],
            vec![],
            middleware::AccessLogFields::NONE,
            false,
        );
        chunked_over_limit_post_is_refused_at_the_limit(app).await;
    }

    /// The CORS policy per `--cors-allowed-origins`, through the edge stack
    /// a request meets: nothing cross-origin without the flag, any origin
    /// for a lone `*`, the listed origins otherwise; on a preflight and on a
    /// plain request alike.
    #[tokio::test]
    async fn cors_is_off_without_the_flag_open_for_a_wildcard_and_listed_otherwise() {
        use axum::body::Body;
        use tower::ServiceExt;

        let allow_origin = |origins: Vec<String>, origin: &'static str, preflight: bool| async move {
            let app = attach_edge_layers(
                Router::new().route("/v1/models", get(|| async { StatusCode::OK })),
                1 << 20,
                InFlightRequestTracker::new(),
                vec![],
                origins,
                middleware::AccessLogFields::NONE,
                false,
            );
            let mut request = http::Request::builder()
                .method(if preflight { "OPTIONS" } else { "GET" })
                .uri("/v1/models")
                .header("origin", origin);
            if preflight {
                request = request
                    .header("access-control-request-method", "GET")
                    .header(
                        "access-control-request-headers",
                        "authorization,content-type",
                    );
            }
            let response = app
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            let header = |name: &str| {
                response
                    .headers()
                    .get(name)
                    .map(|value| value.to_str().unwrap().to_owned())
            };
            (
                response.status(),
                header("access-control-allow-origin"),
                header("access-control-allow-methods"),
                header("access-control-allow-headers"),
            )
        };
        let listed = || vec!["https://app.example".to_string()];
        let star = || vec!["*".to_string()];

        // Absent: no allowance for any origin, and a plain request still works.
        let (_, origin, methods, headers) =
            allow_origin(vec![], "https://evil.example", true).await;
        assert_eq!(
            (origin, methods, headers),
            (None, None, None),
            "preflight without the flag"
        );
        let (status, origin, _, _) = allow_origin(vec![], "https://evil.example", false).await;
        assert_eq!(
            (status, origin),
            (StatusCode::OK, None),
            "plain request without the flag"
        );

        // A lone `*`: the open policy.
        let (status, origin, methods, headers) =
            allow_origin(star(), "https://evil.example", true).await;
        assert!(status.is_success());
        assert_eq!(
            (origin.as_deref(), methods.as_deref(), headers.as_deref()),
            (Some("*"), Some("*"), Some("*")),
            "preflight with '*'"
        );
        let (status, origin, _, _) = allow_origin(star(), "https://evil.example", false).await;
        assert_eq!(
            (status, origin.as_deref()),
            (StatusCode::OK, Some("*")),
            "plain request with '*'"
        );

        // A list: the listed origin is echoed, every other origin gets nothing.
        let (status, origin, methods, _) =
            allow_origin(listed(), "https://app.example", true).await;
        assert!(status.is_success());
        assert_eq!(
            origin.as_deref(),
            Some("https://app.example"),
            "preflight from a listed origin"
        );
        assert!(
            methods.is_some_and(|m| m.contains("POST")),
            "the fixed method list"
        );
        let (_, origin, _, _) = allow_origin(listed(), "https://evil.example", true).await;
        assert_eq!(origin, None, "preflight from an unlisted origin");
        let (status, origin, _, _) = allow_origin(listed(), "https://app.example", false).await;
        assert_eq!(
            (status, origin.as_deref()),
            (StatusCode::OK, Some("https://app.example")),
            "plain request from a listed origin"
        );
    }

    #[tokio::test]
    async fn configured_cors_allows_anthropic_headers() {
        use axum::body::Body;
        use tower::ServiceExt;

        let app = Router::new()
            .route(
                "/v1/messages/count_tokens",
                post(|| async { StatusCode::OK }),
            )
            .layer(
                create_cors_layer(vec!["https://client.example".into()])
                    .expect("a configured origin list attaches the layer"),
            );
        let response = app
            .clone()
            .oneshot(
                http::Request::builder()
                    .method("OPTIONS")
                    .uri("/v1/messages/count_tokens")
                    .header("origin", "https://client.example")
                    .header("access-control-request-method", "POST")
                    .header(
                        "access-control-request-headers",
                        "content-type,authorization,anthropic-version,anthropic-beta",
                    )
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(response.status().is_success());
        assert_eq!(
            response.headers()["access-control-allow-origin"],
            "https://client.example"
        );
        let allowed = response.headers()["access-control-allow-headers"]
            .to_str()
            .unwrap();
        for header in [
            "content-type",
            "authorization",
            "anthropic-version",
            "anthropic-beta",
        ] {
            assert!(
                allowed.split(',').any(|value| value.trim() == header),
                "missing {header}"
            );
        }

        // A browser client may read the request id under both of its names.
        let response = app
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/messages/count_tokens")
                    .header("origin", "https://client.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let exposed = response.headers()["access-control-expose-headers"]
            .to_str()
            .unwrap();
        for header in ["x-request-id", "request-id"] {
            assert!(
                exposed.split(',').any(|value| value.trim() == header),
                "missing {header}"
            );
        }
    }

    /// A browser client under a named origin can replace the tenant
    /// rate-limit document: the preflight allows `PUT` and `If-Match`, and
    /// the answer's `ETag` and revision are readable.
    #[tokio::test]
    async fn configured_cors_allows_the_document_write() {
        use axum::body::Body;
        use tower::ServiceExt;

        let app = Router::new()
            .route(
                "/admin/v1/rate-limits/tenants",
                axum::routing::put(|| async { StatusCode::OK }),
            )
            .layer(
                create_cors_layer(vec!["https://client.example".into()])
                    .expect("a configured origin list attaches the layer"),
            );
        let preflight = app
            .clone()
            .oneshot(
                http::Request::builder()
                    .method("OPTIONS")
                    .uri("/admin/v1/rate-limits/tenants")
                    .header("origin", "https://client.example")
                    .header("access-control-request-method", "PUT")
                    .header("access-control-request-headers", "content-type,if-match")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(preflight.status().is_success());
        let listed = |name: &str| {
            preflight.headers()[name]
                .to_str()
                .unwrap()
                .split(',')
                .map(|value| value.trim().to_ascii_lowercase())
                .collect::<Vec<_>>()
        };
        assert!(
            listed("access-control-allow-methods")
                .iter()
                .any(|m| m == "put"),
            "PUT is not allowed"
        );
        assert!(
            listed("access-control-allow-headers")
                .iter()
                .any(|h| h == "if-match"),
            "If-Match is not allowed"
        );

        let response = app
            .oneshot(
                http::Request::builder()
                    .method("PUT")
                    .uri("/admin/v1/rate-limits/tenants")
                    .header("origin", "https://client.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let exposed = response.headers()["access-control-expose-headers"]
            .to_str()
            .unwrap();
        for header in ["etag", "x-smg-config-revision"] {
            assert!(
                exposed
                    .split(',')
                    .any(|value| value.trim().eq_ignore_ascii_case(header)),
                "{header} is not exposed"
            );
        }
    }

    /// A browser client under a named origin can read the code of a gateway
    /// error: the answer carries it in the `X-SMG-Error-Code` header, and
    /// the listed policy exposes that header.
    #[tokio::test]
    async fn configured_cors_exposes_the_error_code() {
        use axum::body::Body;
        use tower::ServiceExt;

        let code_header = route_error::HEADER_X_SMG_ERROR_CODE;
        let app = Router::new()
            .route(
                "/v1/messages",
                post(|| async { route_error::model_not_found("absent") }),
            )
            .layer(
                create_cors_layer(vec!["https://client.example".into()])
                    .expect("a configured origin list attaches the layer"),
            );
        let response = app
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("origin", "https://client.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(response.headers()[code_header], "model_not_found");
        let exposed = response.headers()["access-control-expose-headers"]
            .to_str()
            .unwrap();
        assert!(
            exposed
                .split(',')
                .any(|value| value.trim().eq_ignore_ascii_case(code_header)),
            "{code_header} is not exposed: {exposed}"
        );
    }

    /// A browser client under a named origin can read how long to back off
    /// from a shed answer: the answer carries `Retry-After`, and the listed
    /// policy exposes that header.
    #[tokio::test]
    async fn configured_cors_exposes_retry_after() {
        use axum::body::Body;
        use tower::ServiceExt;

        use crate::middleware::scheduler::SchedulerError;

        let app = Router::new()
            .route("/v1/messages", post(|| async { SchedulerError::QueueFull }))
            .layer(
                create_cors_layer(vec!["https://client.example".into()])
                    .expect("a configured origin list attaches the layer"),
            );
        let response = app
            .oneshot(
                http::Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("origin", "https://client.example")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(response.headers().contains_key(http::header::RETRY_AFTER));
        let exposed = response.headers()["access-control-expose-headers"]
            .to_str()
            .unwrap();
        assert!(
            exposed
                .split(',')
                .any(|value| value.trim().eq_ignore_ascii_case("retry-after")),
            "Retry-After is not exposed: {exposed}"
        );
    }

    #[tokio::test]
    async fn plain_http_acceptor_enables_nodelay() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (client, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
            let _client = client.unwrap();
            let (socket, _) = accepted.unwrap();
            socket.set_nodelay(false).unwrap();
            assert!(!socket.nodelay().unwrap());
            let service = Arc::new(());
            let server = bind_http_server(addr, ConnectionTimeouts::disabled());
            let (socket, returned_service) = server
                .get_ref()
                .accept(socket, service.clone())
                .await
                .unwrap();
            assert!(socket.get_ref().nodelay().unwrap());
            assert!(Arc::ptr_eq(&service, &returned_service.into_inner()));
        })
        .await
        .expect("plain HTTP acceptor test timed out");
    }

    #[tokio::test]
    async fn tls_acceptor_enables_nodelay_before_the_handshake() {
        use axum_server::tls_rustls::{RustlsAcceptor, RustlsConfig};
        use rustls::{
            crypto::ring,
            server::{ClientHello, ResolvesServerCert},
            sign::CertifiedKey,
            ServerConfig,
        };

        /// A server certificate is never reached: the client is gone before
        /// the handshake, which only needs to run after the TCP acceptor.
        #[derive(Debug)]
        struct NoCertificate;
        impl ResolvesServerCert for NoCertificate {
            fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
                None
            }
        }
        tokio::time::timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let (client, accepted) = tokio::join!(TcpStream::connect(addr), listener.accept());
            drop(client.unwrap());
            let (socket, _) = accepted.unwrap();
            socket.set_nodelay(false).unwrap();
            // The acceptor consumes the socket; a duplicate descriptor observes it.
            let socket = socket.into_std().unwrap();
            let probe = socket.try_clone().unwrap();
            let socket = TcpStream::from_std(socket).unwrap();
            let config = ServerConfig::builder_with_provider(Arc::new(ring::default_provider()))
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_cert_resolver(Arc::new(NoCertificate));
            let acceptor = tls_acceptor(
                RustlsAcceptor::new(RustlsConfig::from_config(Arc::new(config))),
                ConnectionTimeouts::disabled(),
            );
            assert!(acceptor.accept(socket, ()).await.is_err());
            assert!(probe.nodelay().unwrap());
        })
        .await
        .expect("TLS acceptor test timed out");
    }

    #[tokio::test]
    async fn plain_http_acceptor_preserves_response_bytes() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let handle = axum_server::Handle::new();
            let app = Router::new()
                .route(
                    "/plain",
                    get(|| async { Json(serde_json::json!({"ok": true})) }),
                )
                .route(
                    "/stream",
                    get(|| async {
                        Sse::new(futures::stream::iter([
                            Ok::<_, Infallible>(Event::default().data("first")),
                            Ok::<_, Infallible>(Event::default().data("second")),
                        ]))
                    }),
                );
            let serving = bind_http_server(
                "127.0.0.1:0".parse().unwrap(),
                ConnectionTimeouts::disabled(),
            )
            .handle(handle.clone())
            .serve(app.into_make_service_with_connect_info::<std::net::SocketAddr>());
            let checking = async {
                let addr = handle.listening().await.expect("HTTP server did not bind");
                let client = http_client_builder().no_proxy().build().unwrap();
                for (path, content_type, expected) in [
                    ("plain", "application/json", "{\"ok\":true}"),
                    (
                        "stream",
                        "text/event-stream",
                        "data: first\n\ndata: second\n\n",
                    ),
                ] {
                    let response = client
                        .get(format!("http://{addr}/{path}"))
                        .send()
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    assert_eq!(response.headers()["content-type"], content_type);
                    assert_eq!(response.text().await.unwrap(), expected);
                }
                handle.shutdown();
            };
            let (result, ()) = tokio::join!(serving, checking);
            result.unwrap();
        })
        .await
        .expect("plain HTTP response test timed out");
    }

    /// `startup` must reject an invalid config even when `RouterConfig` was
    /// built directly (struct literal or `Deserialize`), not via
    /// `RouterConfigBuilder::build()` — a Rust library caller can construct
    /// `ServerConfig` this way and bypass the builder's validation entirely.
    /// Regression test for a reviewer-flagged gap: an empty tenant_api_keys
    /// entry reaching `AuthConfig` unvalidated would make `Authorization:
    /// Bearer ` (empty token) a valid serving credential.
    #[tokio::test]
    async fn startup_validates_directly_constructed_router_config() {
        let router_config = RouterConfig {
            host: "127.0.0.1".to_string(),
            tenant_api_keys: vec![TenantApiKeyEntry {
                tenant_id: "team-a".to_string(),
                key: String::new(),
            }],
            ..Default::default()
        };

        // The refusal named, not any error: a listener that failed to bind
        // would also be one.
        let error = Box::pin(startup(ServerConfig::minimal(router_config)))
            .await
            .expect_err("startup must validate router_config even when constructed directly");
        assert!(
            error.to_string().contains("must have a non-empty key"),
            "startup refused for another reason: {error}"
        );
    }

    /// The start line names what places requests. Under the classic
    /// policies, and where Grand Central runs the spec the settings mean,
    /// it is the settings' policy in its debug form. A supplied spec is
    /// named in its place: by its path where it was read from one, and
    /// without one where the caller set it.
    #[test]
    fn the_start_line_names_a_supplied_spec() {
        let classic = RouterConfig::default();
        assert_eq!(start_line_policy(&classic), format!("{:?}", classic.policy));

        let the_settings_own = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        assert_eq!(
            start_line_policy(&the_settings_own),
            format!("{:?}", the_settings_own.policy)
        );

        let document = classic
            .policy_document()
            .expect("the default settings mean a document");
        let read_from_a_path = RouterConfig {
            grand_central: true,
            policy_spec_path: Some("routing.yaml".to_owned()),
            policy_spec: Some(document.clone()),
            ..RouterConfig::default()
        };
        assert_eq!(start_line_policy(&read_from_a_path), "spec routing.yaml");

        let set_by_the_caller = RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        };
        assert_eq!(start_line_policy(&set_by_the_caller), "a supplied spec");
    }

    /// Behind the spec's taking the start says once which engine decides:
    /// Grand Central, in process or in remote mode under its controller's
    /// address, and by which policy spec, for each of the spec's three
    /// sources. With the option off the start line reads as it did and
    /// the new line is not said. Nor is it said in a gateway whose one
    /// router is a provider's, where the option moves nothing.
    #[test]
    fn the_start_says_once_which_engine_decides_and_by_which_spec() {
        let classic = RouterConfig::default();
        assert_eq!(start_line_policy(&classic), format!("{:?}", classic.policy));
        assert_eq!(start_line_engine(&classic), None);
        let a_providers = RouterConfig {
            grand_central: true,
            mode: crate::config::RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            },
            ..RouterConfig::default()
        };
        assert_eq!(start_line_engine(&a_providers), None);

        let document = classic
            .policy_document()
            .expect("the default settings mean a document");
        let path = Some("routing.yaml".to_owned());
        let sources = [
            (
                (None, None),
                "Grand Central decides in process, by the policy spec that the routing settings mean",
                "Grand Central decides in remote mode: this gateway asks the controller at 127.0.0.1:30100, and runs the policy spec that the routing settings mean until that controller sends its own",
            ),
            (
                (Some(document.clone()), path),
                "Grand Central decides in process, by the policy spec routing.yaml",
                "Grand Central decides in remote mode: this gateway asks the controller at 127.0.0.1:30100, and runs the policy spec routing.yaml until that controller sends its own",
            ),
            (
                (Some(document), None),
                "Grand Central decides in process, by a supplied policy spec",
                "Grand Central decides in remote mode: this gateway asks the controller at 127.0.0.1:30100, and runs a supplied policy spec until that controller sends its own",
            ),
        ];
        for ((policy_spec, policy_spec_path), in_process, remote) in sources {
            let alone = RouterConfig {
                grand_central: true,
                policy_spec,
                policy_spec_path,
                ..RouterConfig::default()
            };
            assert_eq!(start_line_engine(&alone).as_deref(), Some(in_process));
            let under_a_controller = RouterConfig {
                grand_central_address: Some("127.0.0.1:30100".to_owned()),
                ..alone
            };
            assert_eq!(
                start_line_engine(&under_a_controller).as_deref(),
                Some(remote)
            );
        }
    }

    /// `minimal` leaves a library caller on the CLI's shutdown grace, not a
    /// shorter one of its own: in-flight streams get the product's drain.
    #[test]
    fn minimal_takes_the_default_shutdown_grace() {
        let config = ServerConfig::minimal(RouterConfig::default());
        assert_eq!(
            config.shutdown_grace_period_secs,
            DEFAULT_SHUTDOWN_GRACE_SECS
        );
        assert_eq!(config.shutdown_grace_period_secs, 180);
    }

    /// The HTTP listener queues as many unaccepted connections as its host
    /// allows: the runtime's own bind stopped at 128.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn the_http_listener_queues_what_its_host_allows() {
        let allowed: usize = std::fs::read_to_string("/proc/sys/net/core/somaxconn")
            .expect("the host's accept queue maximum")
            .trim()
            .parse()
            .expect("a number");
        let listeners = bind_listeners("127.0.0.1:0".parse().expect("an address"), None)
            .expect("the listeners");
        let addr = listeners.data.local_addr().expect("its address");
        // Nothing accepts: a connection past the queue waits on the kernel's
        // retries and is never queued. The bound is one connect's, not the
        // loop's, and outlasts four resends: a loaded host may drop the first
        // packets of a connection it would queue, and the kernel sends a
        // dropped one again after one second, then three, seven and fifteen.
        // A slow host makes this test slow, not red.
        let bound = Duration::from_secs(30);
        let wanted = allowed.min(256);
        let mut held = Vec::with_capacity(wanted);
        for nth in 1..=wanted {
            let stream = tokio::time::timeout(bound, TcpStream::connect(addr))
                .await
                .unwrap_or_else(|_| {
                    panic!("connection {nth} of {wanted} was not queued within {bound:?}")
                })
                .unwrap_or_else(|error| panic!("connection {nth} of {wanted} failed: {error}"));
            held.push(stream);
        }
    }
}
