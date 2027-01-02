use std::{
    borrow::{Borrow, Cow},
    cell::LazyCell,
    convert::Infallible,
    error::Error as _,
    future::Future,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    body::{to_bytes, Body},
    extract::Request,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use bytes::{Bytes, BytesMut};
use futures_util::{
    future::{BoxFuture, Either},
    stream, Stream, StreamExt,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    common::{GenerationRequest, SecondSend},
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    messages::{CountMessageTokensRequest, CreateMessageRequest},
    profile::ProviderProfile,
    realtime_session::{
        RealtimeClientSecretCreateRequest, RealtimeSessionCreateRequest,
        RealtimeTranscriptionSessionCreateRequest,
    },
    rerank::{RerankRequest, RerankResponse, RerankWorkerResponse},
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    transcription::{AudioFile, TranscriptionRequest},
    UNKNOWN_MODEL_ID,
};
use reqwest::multipart::{Form, Part};
use smg_external_router::worker::ExternalWorker;
use smg_grand_central::engine::{PlaceRequest, RefusalBlock};
#[cfg(feature = "gateway-api")]
use smg_worker::connection::http_client::WorkerHttpClientCache;
use smg_worker::{
    identity::{
        basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerLoadGuard, WorkerType},
        endpoint::Endpoint,
    },
    metrics::writers::Metrics as WorkerMetrics,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower::{Layer, Service};
use tracing::{debug, error, warn};

#[cfg(test)]
use crate::routers::common::copies::tests::before_copy_attempt;
use crate::{
    app_context::AppContext,
    config::types::RetryConfig,
    endpoints::messages::MessagesHeaders,
    middleware::{
        body_timeout::{
            request_body_stalled_response, REQUEST_BODY_STALLED, REQUEST_BODY_TOO_LARGE,
        },
        scheduler::PreemptionGuard,
        sse_keepalive::names_event_stream,
        AuthenticatedTenantId, TenantRequestMeta,
    },
    observability::{
        events::{self, Event},
        logging::logs_generations,
        metrics::{bool_to_static_str, error_reason_from_status, metrics_labels, Metrics},
        otel_trace::{inject_trace_context_http, with_trace_context_http},
    },
    policies::PolicyRegistry,
    rate_limit::RateLimitManager,
    routers::{
        common::{
            attach_sized_body,
            attempt_ledger::{
                closes_retry_window, is_upstream_answer, mark_upstream_answer, AttemptLedger,
                Charges, WORKER_BODY_TOO_LARGE,
            },
            body_policy::{
                decide_body_path, BodyPath, BodyPathInputs, BODY_PATH_BUFFERED, BODY_PATH_STREAMED,
                REASON_CONTENT_ENCODING, REASON_MESSAGES_PROFILE, REASON_MODEL_AMBIGUOUS,
                REASON_MODEL_SELECTION, REASON_NO_AVAILABLE_WORKER, REASON_POLICY_NEEDS_TEXT,
                REASON_WORKER_MUTATES_BODY,
            },
            cache_namespace::CacheNamespace,
            copies::{exceeds_collected, Copies, LiveGuard, RequestCopy},
            decisions::{SglangDecisionAdapter, UPSTREAM_ROUTE},
            header_utils,
            kv_transfer::DATA_PARALLEL_RANK_HEADER,
            overload,
            place_request::Callers,
            placement,
            placement::{CountAtSend, PlacementFailure, PlacementInputs, RefusalSite},
            realtime::{
                rest::forward_realtime_rest, webrtc, webrtc::handle_realtime_webrtc,
                ws::handle_realtime_ws, RealtimeLabels, RealtimeRegistry,
            },
            request_lease::{ReleasePoint, RequestLease, RoutingDerivatives},
            responses_compat::lower_responses_request_for_local_backend,
            retry::{
                is_request_timeout, is_retryable_response, is_retryable_status, mark_non_retryable,
                request_timeout_response, RetryExecutor,
            },
            snapshot::{
                BodyFacts, ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt,
            },
            stream::GuardedStream,
            worker_selection::{SelectWorkerRequest, WorkerSelector},
        },
        error::{self, extract_error_code_from_response},
        external::GatewayWorker,
        gateway::Gateway,
        grpc::{
            common::stages::helpers::middleware_request_id,
            utils::{
                error_reason_for_response, error_type_for_response, error_type_from_status,
                route_to_endpoint,
            },
            wire::Wire,
        },
        http::{
            answer_times::{states_failure, AnswerTimes},
            request_body::{
                ask_usage_frame, serialize_request_body, serialize_request_body_preserving_fields,
                with_model_len, RequestBodyError,
            },
            request_stream::{CappedBodyStream, StreamProgress},
            stream_failure::{self, cause, head_success_recorded, RelaySource},
            stream_relay::{relay_streaming_body, ChunkMode, Relay},
            tenant_rate_limit::{self, TenantEstimate, TenantReservation},
            token_estimate::TenantCharge,
            usage::{self, InterruptedUsage, StreamUsageObserver, TenantUsageTarget},
            ResolvedModel,
        },
        inference_pool::{
            pool_route_unsupported, pool_unavailable, scope_of_extensions, scope_of_meta,
            with_pool_filter, InferencePoolScope, Outbound,
        },
        BodyPolicy, RouterTrait,
    },
    wasm::module::{MiddlewareAttachPoint, WasmModuleAttachPoint},
};

const WEBRTC_REQUEST_BODY_LIMIT: usize = 10 * 1024 * 1024;

/// Abort codes the client caused carry no worker verdict: recording a breaker sample for one would
/// let slow or oversized uploaders open a healthy worker's breaker.
const STREAMED_BODY_ABORTED: &str = "request_body_aborted";

/// SGLang's per-request DP rank override for native routes (`/generate`), read only when the engine
/// sets SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.
const ROUTED_DP_RANK_OVERRIDE_HEADER: &str = "x-override-routed-dp-rank";

#[derive(Clone)]
struct StreamRelayMode {
    is_stream: bool,
    chat_wire: Option<Wire>,
    usage: Option<TenantUsageTarget>,
    samples: Option<u32>,
    /// Whether the route asked the stream's worker for its usage frame: the relay then keeps that
    /// frame from the client, which did not ask for it.
    keeps_frame: bool,
    hides_first_token: bool,
}

struct TypedAttempt<'a, T> {
    headers: Option<&'a HeaderMap>,
    caller: Option<&'a TenantRequestMeta>,
    lease: &'a RequestLease<T>,
    route: &'static str,
    model_id: &'a str,
    canonical_model: Option<&'a str>,
    is_stream: bool,
    ledger: &'a AttemptLedger,
    tried: &'a parking_lot::Mutex<Vec<String>>,
    usage_target: Option<&'a TenantUsageTarget>,
    body_tokens: Option<BodyTokens>,
    samples: u32,
    scope: Option<&'a InferencePoolScope>,
}

impl<T: TenantCharge> TypedAttempt<'_, T> {
    fn stated_of(&self, callers: &Callers, request: &T) -> placement::Stated {
        let sized = self.body_tokens.as_ref();
        stated_of_body(callers, request, sized, self.caller)
    }
}

struct TranscriptionAttempt<'a> {
    headers: Option<&'a HeaderMap>,
    caller: Option<&'a TenantRequestMeta>,
    body: &'a TranscriptionRequest,
    route: &'static str,
    model_id: &'a str,
    canonical_model: Option<&'a str>,
    routing: &'a RoutingDerivatives,
    is_stream: bool,
    outcome: &'a RouteOutcome<'a>,
    start: Instant,
    ledger: &'a AttemptLedger,
    tried: &'a parking_lot::Mutex<Vec<String>>,
    scope: Option<&'a InferencePoolScope>,
}

/// The regular HTTP router: it sends each request to a worker that a registered policy picks.
pub struct Router {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    retry_config: RetryConfig,
    max_payload_size: usize,
    stream_stall_timeout: Option<Duration>,
    /// Bounds buffering a request to keep it retryable and the transcription audio held for a
    /// resend; `0` disables both.
    max_buffered_request_bytes: u64,
    realtime_registry: Arc<RealtimeRegistry>,
    webrtc_bind_addr: Option<std::net::IpAddr>,
    webrtc_stun_server: Option<String>,
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    tenant_token_metrics_enabled: bool,
    enable_igw: bool,
    #[cfg(feature = "gateway-api")]
    worker_client_cache: Arc<WorkerHttpClientCache>,
}

trait RealtimeRestRequest: serde::Serialize + Clone {
    fn model(&self) -> Option<&str>;
    fn set_model(&mut self, model: String);
}

impl RealtimeRestRequest for RealtimeSessionCreateRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl RealtimeRestRequest for RealtimeClientSecretCreateRequest {
    fn model(&self) -> Option<&str> {
        self.session.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.session.model = Some(model);
    }
}

impl RealtimeRestRequest for RealtimeTranscriptionSessionCreateRequest {
    fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn set_model(&mut self, model: String) {
        self.model = Some(model);
    }
}

impl std::fmt::Debug for Router {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Router")
            .field("worker_registry", &self.worker_registry)
            .field("policy_registry", &self.policy_registry)
            .field("retry_config", &self.retry_config)
            .finish_non_exhaustive()
    }
}

impl Router {
    /// Builds the router from the app context's registries and router config; it never errs.
    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with other router constructors"
    )]
    pub async fn new(ctx: &Arc<AppContext>) -> Result<Self, String> {
        Ok(Router {
            worker_registry: ctx.worker_registry.clone(),
            policy_registry: ctx.policy_registry.clone(),
            retry_config: ctx.router_config.effective_retry_config(),
            max_payload_size: ctx.router_config.max_payload_size,
            stream_stall_timeout: match ctx.router_config.stream_body_stall_timeout_secs {
                0 => None,
                secs => Some(Duration::from_secs(secs)),
            },
            max_buffered_request_bytes: ctx.router_config.max_buffered_request_bytes,
            realtime_registry: ctx.realtime_registry.clone(),
            webrtc_bind_addr: ctx.webrtc_bind_addr,
            webrtc_stun_server: ctx.webrtc_stun_server.clone(),
            rate_limit_manager: ctx.rate_limit_manager.clone(),
            tenant_token_metrics_enabled: ctx.router_config.tenant_token_metrics_enabled,
            enable_igw: ctx.router_config.enable_igw,
            #[cfg(feature = "gateway-api")]
            worker_client_cache: ctx.worker_client_cache.clone(),
        })
    }

    #[cfg_attr(
        not(feature = "gateway-api"),
        expect(
            clippy::unused_self,
            clippy::unnecessary_wraps,
            reason = "uses worker_client_cache and returns Err when gateway-api is enabled"
        )
    )]
    #[inline]
    fn outbound_for(
        &self,
        worker: &dyn Worker,
        route: &str,
        scope: Option<&InferencePoolScope>,
    ) -> Result<Outbound, Response> {
        #[cfg(feature = "gateway-api")]
        {
            use crate::routers::inference_pool::outbound;
            outbound(worker, route, scope, &self.worker_client_cache)
        }
        #[cfg(not(feature = "gateway-api"))]
        {
            let _ = scope;
            Ok(Outbound::worker(worker, route))
        }
    }

    fn select_first_worker(
        &self,
        scope: Option<&InferencePoolScope>,
    ) -> Result<Arc<dyn Worker>, Response> {
        // Only HTTP-transport workers are eligible: a gRPC or ZMQ worker's URL cannot serve the
        // plain GET.
        self.worker_registry
            .get_routing_pool(UNKNOWN_MODEL_ID, RoutingPool::HttpRegular)
            .iter()
            .find(|worker| {
                worker.is_healthy() && scope.is_none_or(|pool| pool.accepts(worker.as_ref()))
            })
            .cloned()
            .ok_or_else(|| match scope {
                Some(pool) => pool_unavailable(format!(
                    "No healthy workers available in InferencePool {pool}"
                )),
                None => error::service_unavailable("no_workers", "No workers are available"),
            })
    }

    async fn proxy_get_request(&self, req: Request<Body>, endpoint: &str) -> Response {
        let headers = header_utils::copy_request_headers(&req);
        let scope = scope_of_extensions(req.extensions());

        match self.select_first_worker(scope) {
            Ok(worker) => {
                let route = format!("/{endpoint}");
                let outbound = match self.outbound_for(worker.as_ref(), &route, scope) {
                    Ok(outbound) => outbound,
                    Err(resp) => return resp,
                };
                let mut request_builder = outbound.client().get(outbound.url());
                // A public route outside the auth middleware: adding a configured worker key would
                // authenticate an anonymous caller as the worker.
                for (name, value) in headers {
                    if header_utils::should_forward_request_header(&name) {
                        request_builder = request_builder.header(name, value);
                    }
                }

                match send_with_stale_conn_retry(request_builder).await {
                    Ok(res) => {
                        let status = res.status();

                        let response_headers =
                            header_utils::preserve_response_headers(res.headers());

                        match Self::read_worker_body_capped(
                            res.bytes_stream(),
                            self.max_payload_size,
                            worker.url(),
                        )
                        .await
                        {
                            Ok(body) => {
                                let mut response = Response::new(Body::from(body));
                                *response.status_mut() = status;
                                *response.headers_mut() = response_headers;
                                response
                            }
                            Err(refusal) => refusal,
                        }
                    }
                    Err(e) => {
                        error!(
                            worker = Endpoint::redacted_str(worker.url()),
                            endpoint,
                            "Failed to proxy GET request: {}",
                            cause(&e)
                        );
                        convert_reqwest_error(e)
                    }
                }
            }
            Err(resp) => resp,
        }
    }

    #[inline(always)]
    fn select_worker_for_model(
        &self,
        own: placement::OwnPlacer,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
        stated: impl FnOnce() -> placement::Stated,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        let pool = RoutingPool::HttpRegular;
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        with_pool_filter(inputs, scope, |inputs| {
            own.select_single(workers, policies, model_id, pool, None, inputs, stated)
        })
    }

    fn ask_worker<'k>(
        &self,
        asking: &'k placement::Asking,
        model_id: &str,
        inputs: &PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
        stated: placement::Stated,
    ) -> placement::Ask<'k> {
        let pool = RoutingPool::HttpRegular;
        with_pool_filter(*inputs, scope, |inputs| {
            asking.ask(&self.worker_registry, model_id, pool, None, &inputs, stated)
        })
    }

    fn select_asked_worker_for_model(
        &self,
        asking: &placement::Asking,
        asked: placement::AskedSingle<'_>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
        stated: impl FnOnce() -> placement::Stated,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        let pool = RoutingPool::HttpRegular;
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let snapshot = workers.get_routing_snapshot(model_id);
        let answer = Some(asked);
        with_pool_filter(inputs, scope, |inputs| {
            asking.placer().select_single_of(
                workers, policies, model_id, &snapshot, pool, None, inputs, stated, answer,
            )
        })
    }

    async fn select_realtime_worker<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        let mut hold = placement::RequestHold::default();
        loop {
            let placing = self.place_realtime_session(model_id, headers, &caller, &hold);
            let placed = placing.await;
            let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                if let Some(placed) = placed {
                    return placed;
                }
                break;
            };
            drop(placed);
            hold = turn.await?;
        }
        WorkerSelector::new(&self.worker_registry)
            .select_worker(&SelectWorkerRequest {
                model_id,
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .map(GatewayWorker::handle)
    }

    async fn place_realtime_session<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta>,
        hold: &placement::RequestHold,
    ) -> Option<Result<Arc<dyn ExternalWorker>, Response>> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        own.0?;
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let canonical = workers.resolve_model_alias(model_id);
        let model_id = canonical.as_deref().unwrap_or(model_id);
        let realtime = |worker: &dyn Worker| worker.is_realtime_capable();
        let inputs = PlacementInputs {
            headers,
            candidate_filter: Some(&realtime),
            hold: Some(hold),
            ..PlacementInputs::default()
        };
        let pool = RoutingPool::HttpRegular;
        let callers = policies.callers();
        let stated = || callers.states_by(placement::Stated::nothing(), &caller);
        let live = policies.copies.get().map(|c| c.enter_live());
        let selected = match own.decider(policies) {
            placement::Decider::Here(own) => {
                own.select_single_uncounted(workers, policies, model_id, pool, inputs, stated, None)
            }
            placement::Decider::Controller(asking) => {
                let ask = asking.ask_realtime(workers, model_id, pool, &inputs, stated());
                let answer = Some(ask.await);
                asking.placer().select_single_uncounted(
                    workers, policies, model_id, pool, inputs, stated, answer,
                )
            }
        }?;
        // A set-up an admission holds is judged by nobody here: its route
        // reads the hold, and sends no word of this answer.
        if hold.waits() {
            return Some(Err(placement::decision_failed(model_id)));
        }
        let site = "Router::select_realtime_worker";
        let placed = self.selected_or_refusal(site, model_id, model_id, None, selected);
        Some(placed.map(|placed| GatewayWorker::placed(&placed, headers, live)))
    }

    async fn route_realtime_rest<T: RealtimeRestRequest + Sync>(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &T,
        endpoint: &'static str,
        endpoint_label: &'static str,
    ) -> Response {
        if let Some(scope) = scope_of_meta(caller) {
            return pool_route_unsupported(format!(
                "Realtime routes are not supported for InferencePool {scope}"
            ));
        }
        let requested_model = body.model().unwrap_or_default();
        let canonical_model = self.worker_registry.resolve_model_alias(requested_model);
        let model = canonical_model.as_deref().unwrap_or(requested_model);
        let worker = self.select_realtime_worker(model, headers, || caller).await;

        if let Some(canonical_model) = canonical_model.as_deref() {
            let mut body = body.clone();
            body.set_model(canonical_model.to_string());
            forward_realtime_rest(
                RealtimeLabels::HTTP,
                worker,
                headers,
                &body,
                model,
                endpoint,
                endpoint_label,
            )
            .await
        } else {
            forward_realtime_rest(
                RealtimeLabels::HTTP,
                worker,
                headers,
                body,
                model,
                endpoint,
                endpoint_label,
            )
            .await
        }
    }

    fn report_refusal(
        &self,
        function: &'static str,
        model_id: &str,
        refusal: Response,
    ) -> Response {
        placement::report_refusal(
            &self.worker_registry,
            RefusalSite {
                function,
                mode: "Regular",
                pools: &[("regular", RoutingPool::HttpRegular)],
                canonical: false,
            },
            None,
            model_id,
            refusal,
        )
    }

    pub(crate) fn route_typed_request<'a, T>(
        &'a self,
        headers: Option<&'a HeaderMap>,
        tenant_meta: Option<&'a TenantRequestMeta>,
        typed_req: T,
        route: &'static str,
        model_id: &'a str,
    ) -> impl Future<Output = Response> + Send + 'a
    where
        T: TenantCharge + serde::Serialize + Send + 'a,
    {
        self.route_typed_request_of(
            headers,
            tenant_meta,
            tenant_meta,
            typed_req,
            route,
            model_id,
        )
    }

    pub(crate) fn route_typed_request_of<'a, T>(
        &'a self,
        headers: Option<&'a HeaderMap>,
        tenant_meta: Option<&'a TenantRequestMeta>,
        caller: Option<&'a TenantRequestMeta>,
        typed_req: T,
        route: &'static str,
        model_id: &'a str,
    ) -> impl Future<Output = Response> + Send + 'a
    where
        T: TenantCharge + serde::Serialize + Send + 'a,
    {
        self.route_resolved_request(
            headers,
            tenant_meta,
            caller,
            typed_req,
            route,
            ResolvedModel::new(&self.worker_registry, model_id),
        )
    }

    /// Route a typed request to a worker serving `model`, retried as the
    /// model's retry config allows. With `tenant_meta` (the routes that take a
    /// tenant reservation) and the tenant rate limiter on, the request
    /// reserves its estimate once, before any dispatch, and the one answer the
    /// dispatch paths converge on resolves the reservation once
    /// (`tenant_rate_limit::resolve`).
    ///
    /// A plain fn around an async block, not an async fn: everything the
    /// route reads from the request by reference (whether it streams, its
    /// routing derivatives, the tenant's estimate) is read here, before the
    /// request moves into the lease, and the block uses the lease in place.
    /// An async fn re-binds its by-value argument and keeps that local once
    /// it has been borrowed, two copies of the request in the task beside
    /// the lease's; the block holds the lease alone.
    ///
    /// `caller` is the request's caller, named apart from the tenant the
    /// route charges: a route that takes no reservation still holds one.
    /// It is stated to Grand Central under a spec that reads a
    /// caller ([`Self::select_worker_for_attempt`]).
    fn route_resolved_request<'a, T>(
        &'a self,
        headers: Option<&'a HeaderMap>,
        tenant_meta: Option<&'a TenantRequestMeta>,
        caller: Option<&'a TenantRequestMeta>,
        typed_req: T,
        route: &'static str,
        model: ResolvedModel<'a>,
    ) -> impl Future<Output = Response> + Send + 'a
    where
        T: TenantCharge + serde::Serialize + Send + 'a,
    {
        let start = Instant::now();
        let is_stream = typed_req.is_stream();
        let samples = typed_req.samples_per_prompt();
        let routing = self.routing_derivatives(headers, &typed_req);
        let ResolvedModel {
            requested: model_id,
            canonical: canonical_model,
        } = model;
        let estimate = tenant_rate_limit::estimate(
            self.rate_limit_manager.as_deref(),
            tenant_meta,
            &typed_req,
            routing.text.as_deref(),
        );
        let per_model_retry_config = self
            .worker_registry
            .get_retry_config(canonical_model.as_deref().unwrap_or(model_id));
        let lease = RequestLease::new(
            typed_req,
            routing,
            ReleasePoint::from_retry_config(
                per_model_retry_config
                    .as_ref()
                    .unwrap_or(&self.retry_config),
            ),
        );
        async move {
            let model_id = canonical_model.as_deref().unwrap_or(model_id);
            let retry_config = per_model_retry_config
                .as_ref()
                .unwrap_or(&self.retry_config);
            let outcome = self.begin_route(route, model_id, is_stream);
            let usage_target = self.usage_target(
                tenant_meta,
                outcome.model_label.as_ref(),
                route,
                outcome.endpoint,
            );
            let body_tokens = tenant_meta.map(|_| BodyTokens::of(estimate.as_ref()));
            let (reservation, denial) = tenant_rate_limit::reserve(estimate, model_id).await;
            let tried = parking_lot::Mutex::new(Vec::new());
            let ledger = AttemptLedger::default();
            let attempt = TypedAttempt {
                headers,
                caller,
                lease: &lease,
                route,
                model_id,
                canonical_model: canonical_model.as_deref(),
                is_stream,
                ledger: &ledger,
                tried: &tried,
                usage_target: usage_target.as_ref(),
                body_tokens,
                samples,
                scope: scope_of_meta(caller.or(tenant_meta)),
            };

            let mut response = if let Some(denied) = denial {
                denied
            } else if lease.release_point() == ReleasePoint::AfterDispatch {
                self.dispatch_once(&attempt, outcome.endpoint).await
            } else {
                self.dispatch_with_retries(&attempt, retry_config, outcome.endpoint)
                    .await
            };
            InterruptedUsage::record_final(&mut response);
            let response = self
                .resolve_tenant_reservation(reservation.as_ref(), route, is_stream, response)
                .await;
            outcome.answered_typed(&response, start);
            response
        }
    }

    fn routing_derivatives<T: GenerationRequest>(
        &self,
        headers: Option<&HeaderMap>,
        typed_req: &T,
    ) -> RoutingDerivatives {
        let tokens: Option<Vec<u32>> =
            header_utils::parse_routing_tokens_hint(headers).or_else(|| {
                typed_req
                    .routing_tokens()
                    // the generate route's validator refuses a negative `input_ids`
                    // entry before routing: the cast of a validated id cannot wrap
                    .map(|ids| ids.iter().map(|&id| id as u32).collect())
            });
        let cache_namespace = CacheNamespace::derive(&typed_req.cache_partition());
        // The hint was read above and a document's answer follows no routing key, so the registry
        // is asked without the headers.
        let text = (tokens.is_none()
            && (cache_namespace.is_some()
                || self.policy_registry.any_policy_needs_request_text(None)))
        .then(|| typed_req.routing_text());
        let rid_key = self
            .policy_registry
            .derive_rid_key(typed_req.rid())
            .map(str::to_string);
        RoutingDerivatives {
            tokens,
            text,
            rid_key,
            cache_namespace,
        }
    }

    fn begin_route<'a>(
        &self,
        route: &'static str,
        model_id: &'a str,
        is_stream: bool,
    ) -> RouteOutcome<'a> {
        Self::begin_route_for(&self.worker_registry, route, model_id, is_stream)
    }

    fn begin_route_for<'a>(
        registry: &WorkerRegistry,
        route: &'static str,
        model_id: &'a str,
        is_stream: bool,
    ) -> RouteOutcome<'a> {
        let model_label = registry.metric_model_label(model_id);
        let endpoint = route_to_endpoint(route);

        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model_label,
            endpoint,
            bool_to_static_str(is_stream),
        );
        RouteOutcome {
            model_label: Cow::Borrowed(model_label),
            endpoint,
        }
    }

    async fn dispatch_once<T: TenantCharge + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        endpoint: &'static str,
    ) -> Response {
        let res = self.route_typed_request_once(attempt).await;
        Metrics::record_router_upstream_response(
            metrics_labels::ROUTER_HTTP,
            res.status().as_u16(),
            extract_error_code_from_response(&res),
        );
        if is_retryable_response(&res) {
            Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
        }
        res
    }

    async fn dispatch_with_retries<T: TenantCharge + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        retry_config: &RetryConfig,
        endpoint: &'static str,
    ) -> Response {
        RetryExecutor::execute_response_with_retry(
            retry_config,
            |_: u32| async {
                let res = self.route_typed_request_once(attempt).await;

                Metrics::record_router_upstream_response(
                    metrics_labels::ROUTER_HTTP,
                    res.status().as_u16(),
                    extract_error_code_from_response(&res),
                );

                res
            },
            |res, _attempt| is_retryable_response(res),
            |delay, attempt| {
                Metrics::record_worker_retry(metrics_labels::WORKER_REGULAR, endpoint);
                Metrics::record_worker_retry_backoff(attempt, delay);
            },
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
            },
        )
        .await
    }

    async fn resolve_tenant_reservation(
        &self,
        reservation: Option<&TenantReservation>,
        route: &'static str,
        is_stream: bool,
        response: Response,
    ) -> Response {
        tenant_rate_limit::resolve(
            reservation,
            route,
            is_stream,
            response,
            self.max_payload_size,
        )
        .await
    }

    fn usage_target(
        &self,
        tenant_meta: Option<&TenantRequestMeta>,
        model_label: &str,
        route: &'static str,
        endpoint: &'static str,
    ) -> Option<TenantUsageTarget> {
        (self.tenant_token_metrics_enabled && usage::is_usage_route(route))
            .then(|| {
                tenant_meta
                    .and_then(|meta| meta.extension::<AuthenticatedTenantId>())
                    .map(|tenant_id| {
                        TenantUsageTarget::new(
                            Arc::clone(tenant_id.arc()),
                            model_label,
                            route,
                            endpoint,
                        )
                    })
            })
            .flatten()
    }

    async fn route_typed_request_once<T: TenantCharge + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
    ) -> Response {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        let route_id = attempt.model_id;
        let mut served = route_id;
        let named_by;
        let mut carried_placed = None;
        let mut live_guard = None;
        let mut reselect = false;
        let mut paid_admission = None;
        if own.0.is_some() {
            if route_id == UNKNOWN_MODEL_ID {
                named_by = self.worker_of_the_served_model();
                let named = named_by.as_deref();
                served = named.map_or(route_id, |worker| worker.model_id());
            }
            match self.carried_handback(attempt, served) {
                Some(Carried::Answer(answer)) => return answer,
                Some(Carried::Placed(p, g)) => (carried_placed, live_guard) = (Some(p), g),
                Some(Carried::Reselect) => reselect = true,
                Some(Carried::Paid(paid)) => paid_admission = Some(paid),
                None => {}
            }
        }
        let reask = if reselect {
            Reask::Reselect
        } else if let Some(paid) = paid_admission.as_ref() {
            Reask::Paid(paid)
        } else {
            Reask::Fresh
        };
        let selected = if let Some(placed) = carried_placed {
            Ok(placed)
        } else if own.0.is_none() {
            self.select_worker_for_attempt(attempt, own, served, None, Reask::Fresh)
        } else {
            let decider = own.decider(&self.policy_registry);
            let mut hold = placement::RequestHold::default();
            loop {
                live_guard = self.policy_registry.copies.get().map(|c| c.enter_live());
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_worker_for_attempt(attempt, *own, served, Some(&hold), reask)
                    }
                    placement::Decider::Controller(asking) => {
                        let asked =
                            self.ask_worker_for_attempt(attempt, asking, served, &hold, reask);
                        asked.await
                    }
                };
                let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                    break selected;
                };
                drop(selected);
                drop(live_guard.take());
                hold = match turn.await {
                    Ok(hold) => hold,
                    Err(refusal) => return refusal,
                };
            }
        };
        let site = "Router::route_typed_request";
        let placed = match self.selected_or_refusal(site, route_id, served, attempt.scope, selected)
        {
            Ok(placed) => placed,
            Err(refusal) => return refusal,
        };
        let worker = placed.worker();

        // The only thing that closes the window between selection and dispatch in which a load
        // report can flip the veto.
        if let Some(shed) = overload::shed_if_worker_overloaded(
            worker.as_ref(),
            attempt.model_id,
            self.policy_registry.dispatch_shed(&self.worker_registry),
        ) {
            return self.report_refusal(site, route_id, shed);
        }

        let mut decision_adapter =
            match Self::decision_adapter_for_attempt(attempt, worker.as_ref()) {
                Ok(adapter) => adapter,
                Err(response) => return response,
            };

        // The guard drops behind the breaker's charge: the place it gives back wakes a held request.
        let mut g = None;
        let picked = (&placed, live_guard);
        let response = self
            .dispatch_attempt(attempt, served, picked, &mut decision_adapter, &mut g)
            .await;

        let head_success_recorded = head_success_recorded(&response);

        let response = if let Some(adapter) = decision_adapter {
            adapter
                .convert_response(response, self.max_payload_size)
                .await
        } else {
            response
        };

        events::RequestReceivedEvent {}.emit();

        self.account_attempt_outcome(attempt, &placed, response, head_success_recorded)
    }

    fn select_worker_for_attempt<T: TenantCharge>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        own: placement::OwnPlacer,
        asked_under: &str,
        hold: Option<&placement::RequestHold>,
        reask: Reask<'_>,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        Self::with_attempt_inputs(attempt, reask, |inputs, request| {
            let policies = &self.policy_registry;
            let stated = move || attempt.stated_of(policies.callers(), request);
            let inputs = PlacementInputs { hold, ..inputs };
            self.select_worker_for_model(own, asked_under, inputs, attempt.scope, stated)
        })
    }

    /// The route waits with the lease's lock let go and nothing of the request held, and the inputs
    /// are lent again where the answer is placed.
    async fn ask_worker_for_attempt<T: TenantCharge>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        asking: &placement::Asking,
        model_id: &str,
        hold: &placement::RequestHold,
        reask: Reask<'_>,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        let hold = Some(hold);
        let ask = Self::with_attempt_inputs(attempt, reask, |inputs, request| {
            let stated = attempt.stated_of(self.policy_registry.callers(), request);
            let inputs = PlacementInputs { hold, ..inputs };
            self.ask_worker(asking, model_id, &inputs, attempt.scope, stated)
        });
        let asked = ask.await;
        Self::with_attempt_inputs(attempt, reask, |inputs, request| {
            let policies = &self.policy_registry;
            let stated = move || attempt.stated_of(policies.callers(), request);
            let inputs = PlacementInputs { hold, ..inputs };
            self.select_asked_worker_for_model(
                asking,
                asked,
                model_id,
                inputs,
                attempt.scope,
                stated,
            )
        })
    }

    fn refused_unread(
        &self,
        route: &'static str,
        stream_reason: &'static str,
        refusal: Response,
    ) -> Response {
        Metrics::record_request_body_path(BODY_PATH_STREAMED, stream_reason);
        let outcome = self.begin_route(route, UNKNOWN_MODEL_ID, false);
        outcome.answered_typed(&refusal, Instant::now());
        refusal
    }

    fn igw_external(&self, worker: &dyn Worker) -> bool {
        self.enable_igw && worker.metadata().spec.runtime_type == RuntimeType::External
    }

    fn can_carry_placement(&self, own: placement::OwnPlacer, placed: &placement::Placed) -> bool {
        own.0.is_some() && !self.igw_external(placed.worker().as_ref())
    }

    fn placed_worker_usable(&self, worker: &Arc<dyn Worker>) -> bool {
        self.worker_registry
            .get_by_url(worker.url())
            .is_some_and(|current| {
                let state = current.routing_state();
                Arc::ptr_eq(&current, worker) && state.healthy && state.can_execute
            })
    }

    fn has_selection_candidates(&self, model_id: &str, scope: Option<&InferencePoolScope>) -> bool {
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        match scope {
            Some(scope) => snapshot
                .routing()
                .inference_pool(scope.key())
                .is_some_and(|pool| pool.http() > 0),
            None => !snapshot.pool(RoutingPool::HttpRegular).is_empty(),
        }
    }

    fn carried_handback<T>(&self, attempt: &TypedAttempt<'_, T>, served: &str) -> Option<Carried> {
        let carried = attempt.caller?.extension::<HandedBack>()?;
        let (outcome, preemptible, paid) = carried.take_all();
        let Some(outcome) = outcome else {
            return paid.map(Carried::Paid);
        };
        let mut answer = if carried.model.as_ref() == served {
            match outcome {
                HandedBackOutcome::Placed(placed, guard) => {
                    if let Some(wait) = preemptible.as_ref() {
                        let mut noop = Context::from_waker(std::task::Waker::noop());
                        if let Some(answer) = placement::poll_preemptible(wait, &mut noop) {
                            drop((placed, guard, preemptible));
                            return Some(Carried::Answer(answer));
                        }
                    }
                    let usable = attempt
                        .scope
                        .is_none_or(|scope| scope.accepts(placed.worker().as_ref()))
                        && self.placed_worker_usable(placed.worker())
                        && placed
                            .dispatch_deadline()
                            .is_none_or(|due| Instant::now() < due);
                    if !usable {
                        drop((placed, guard, preemptible));
                        return Some(Carried::Reselect);
                    }
                    if let Some(wait) =
                        preemptible.and_then(|w| placement::restore_preemptible(w).err())
                    {
                        carried.state.lock().preemptible = Some(wait);
                    }
                    return Some(Carried::Placed(placed, guard));
                }
                HandedBackOutcome::PutOut(answer) => {
                    drop(preemptible);
                    answer
                }
                HandedBackOutcome::Refusal(refusal) => {
                    drop(preemptible);
                    self.selection_answer(STREAMED_SITE, served, refusal)
                }
                HandedBackOutcome::Paid => {
                    drop(preemptible);
                    return paid.map(Carried::Paid);
                }
            }
        } else {
            drop((outcome, preemptible));
            if self.has_selection_candidates(served, attempt.scope) {
                return paid.map(Carried::Paid);
            }
            let model = attempt.model_id;
            let response = placement_response(model, attempt.scope, PlacementFailure::NoCandidates);
            self.report_refusal("Router::route_typed_request", model, response)
        };
        mark_non_retryable(&mut answer);
        Some(Carried::Answer(answer))
    }

    fn selection_candidates(
        &self,
        model_id: &str,
        scope: Option<&InferencePoolScope>,
    ) -> placement::Candidates {
        let pool = RoutingPool::HttpRegular;
        let drawn = placement::candidates(&self.worker_registry, model_id, pool, None);
        let scoped = scope.and_then(|scope| {
            placement::accepted_by(drawn.as_slice(), Some(&|worker| scope.accepts(worker)))
        });
        scoped.map_or(drawn, placement::Candidates::Pinned)
    }

    fn selected_or_refusal(
        &self,
        function: &'static str,
        model_id: &str,
        drew_from: &str,
        scope: Option<&InferencePoolScope>,
        selected: Result<placement::Placed, placement::SingleMiss>,
    ) -> Result<placement::Placed, Response> {
        selected.map_err(|miss| {
            let refusal = self.selection_refusal(model_id, drew_from, scope, miss);
            self.selection_answer(function, model_id, refusal)
        })
    }

    fn selection_refusal(
        &self,
        model_id: &str,
        drew_from: &str,
        scope: Option<&InferencePoolScope>,
        miss: placement::SingleMiss,
    ) -> SelectionRefusal {
        use placement::MissVerdict;

        let pool = self.selection_candidates(drew_from, scope);
        let named = if miss.is_unbound() {
            drew_from
        } else {
            model_id
        };
        let shed = miss.is_shed();
        let miss = match (scope, pool.as_slice()) {
            (Some(_), []) => placement::SingleMiss::UNSAID,
            _ => miss,
        };
        let shedding = self.worker_registry.overload_shed_enabled();
        let (slice, sum) = (pool.as_slice(), pool.summary());
        let failure = match placement::classify_miss(miss, slice, sum, named, shedding) {
            MissVerdict::AllOverloaded(block) => return SelectionRefusal::AllOverloaded(block),
            MissVerdict::Other(failure) => failure,
        };
        let answer = placement_response(model_id, scope, failure);
        if shed {
            SelectionRefusal::OfModel(answer)
        } else {
            SelectionRefusal::Ready(answer)
        }
    }

    fn selection_answer(
        &self,
        function: &'static str,
        model: &str,
        refusal: SelectionRefusal,
    ) -> Response {
        match refusal {
            SelectionRefusal::Ready(response) | SelectionRefusal::OfModel(response) => {
                self.report_refusal(function, model, response)
            }
            SelectionRefusal::AllOverloaded(block) => self.report_refusal(
                function,
                model,
                overload::selection_shed_with(model, block.as_ref()),
            ),
        }
    }

    fn with_attempt_inputs<T: GenerationRequest, R>(
        attempt: &TypedAttempt<'_, T>,
        reask: Reask<'_>,
        place: impl FnOnce(PlacementInputs<'_>, &T) -> R,
    ) -> R {
        let (asked_again, paid_admission) = match reask {
            Reask::Fresh => (false, None),
            Reask::Reselect => (true, None),
            Reask::Paid(paid) => (false, Some(paid)),
        };
        attempt.lease.with_view(|view| {
            let tried = attempt.tried.lock();
            attempt.ledger.with_candidate_filter(|candidate_filter| {
                let inputs = PlacementInputs {
                    text: view.text,
                    tokens: view.tokens,
                    headers: attempt.headers,
                    rid_key: view.rid_key,
                    rid: view.request.rid(),
                    cache_namespace: view.cache_namespace,
                    prefill_image_prefix: None,
                    candidate_filter,
                    tried: &tried,
                    attempt: None,
                    hold: None,
                    asked_again,
                    missed: None,
                    paid_admission,
                    paid_admission_kept: None,
                    one_decode_room: Default::default(),
                };
                place(inputs, view.request)
            })
        })
    }

    fn decision_adapter_for_attempt<T: serde::Serialize>(
        attempt: &TypedAttempt<'_, T>,
        worker: &dyn Worker,
    ) -> Result<Option<SglangDecisionAdapter>, Response> {
        if attempt.route == "/v1/decisions"
            && worker.metadata().spec.runtime_type == RuntimeType::Sglang
        {
            attempt.lease.with_view(|view| {
                let request = serde_json::to_value(view.request)
                    .and_then(serde_json::from_value::<DecisionsRequest>)
                    .map_err(|error| {
                        error::bad_request(
                            "serialization_failed",
                            format!("Failed to serialize Decisions request: {error}"),
                        )
                    })?;
                SglangDecisionAdapter::new(&request)
                    .map(Some)
                    .map_err(|message| error::bad_request("unsupported_decisions_request", message))
            })
        } else {
            Ok(None)
        }
    }

    async fn dispatch_attempt<T: GenerationRequest + serde::Serialize>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        served: &str,
        (placed, live_guard): (&placement::Placed, Option<LiveGuard>),
        decision_adapter: &mut Option<SglangDecisionAdapter>,
        load_guard: &mut Option<WorkerLoadGuard>,
    ) -> Response {
        let worker = placed.worker();
        let headers = attempt.headers;
        let lease = attempt.lease;
        let route = attempt.route;
        let upstream_route = if decision_adapter.is_some() {
            UPSTREAM_ROUTE
        } else {
            route
        };

        *load_guard = Some(lease.with_view(|view| {
            placed.guard_keeping_end(self.policy_registry.sticky_key(headers, view.rid_key))
        }));

        events::RequestSentEvent {
            url: worker.redacted_url(),
        }
        .emit();
        let raw_body_len = header_utils::content_length(headers);
        let headers_with_trace = with_trace_context_http(headers);
        let headers = Some(&*headers_with_trace);

        let mut mode = Self::relay_mode_for_attempt(attempt);
        match Self::serialize_attempt_body(
            attempt,
            decision_adapter.as_ref(),
            worker.as_ref(),
            raw_body_len,
            self.policy_registry.callers(),
            &mut mode.keeps_frame,
        ) {
            Ok(body) => {
                let outbound = self.outbound_for(worker.as_ref(), upstream_route, attempt.scope);
                let mut source = RelaySource::new(attempt.model_id, route, Arc::clone(worker));
                source.live = live_guard;
                if logs_generations() {
                    source.logged_id = middleware_request_id(attempt.caller).map(str::to_owned);
                }
                if let (Some(copies), Ok(_)) = (self.policy_registry.copies.get(), &outbound) {
                    let live = source.live.as_ref();
                    if live.is_some_and(|g| copies.is_active_at(g.epoch)) {
                        #[cfg(test)]
                        before_copy_attempt(copies).await;
                        let worker = worker.as_ref();
                        self.copy_attempt(copies, attempt, served, worker, &body, &mut source);
                    }
                }
                lease.release_dispatch();
                if let Some(adapter) = decision_adapter.as_mut() {
                    adapter.release_request();
                }
                self.send_serialized_request(
                    headers,
                    body,
                    upstream_route,
                    mode,
                    source,
                    (load_guard, placed.take_count()),
                    outbound,
                )
                .await
            }
            Err(response) => response,
        }
    }

    /// Starts the copy that the request's binding asks for at its first send.
    #[inline(never)]
    fn copy_attempt<T: GenerationRequest>(
        &self,
        copies: &'static Copies,
        attempt: &TypedAttempt<'_, T>,
        served: &str,
        worker: &dyn Worker,
        body: &Bytes,
        source: &mut RelaySource,
    ) {
        let policies = &self.policy_registry;
        Self::with_attempt_inputs(attempt, Reask::Fresh, |inputs, request| {
            let stated = placement::Stated::of_limit(request.max_output_tokens());
            let live = policies.engine().filter(|_| inputs.tried.is_empty());
            let under = live.and_then(|live| {
                let ask = |request: &PlaceRequest<'_>| live.copied_under(request);
                let list = self.worker_registry.get_routing_snapshot(served);
                let to = (served, None);
                let copied =
                    placement::with_copy_request(live, &list, policies, to, &inputs, stated, ask)?;
                let followed = |count| list.routing().is_among_the_first(worker, count);
                copied.live_workers.is_none_or(followed).then_some(copied)
            });
            let at = source.live.as_ref().map(|g| g.epoch);
            let Some((copied, at)) = under.zip(at).filter(|(_, a)| copies.is_active_at(*a)) else {
                return;
            };
            let (binding, sets) = (
                copied.binding,
                copies.sets((copied.binding, copied.by_labels), served),
            );
            let reason = match attempt.scope {
                Some(_) => "inference_pool",
                None if worker.mutates_request() => "worker_edit",
                None if served == UNKNOWN_MODEL_ID
                    || attempt.canonical_model == Some(UNKNOWN_MODEL_ID) =>
                {
                    "unjudged"
                }
                None => {
                    let head = inputs.headers.into_iter().flatten();
                    let head = head.map(|(name, value)| name.as_str().len() + value.len());
                    let text = inputs.text.map_or(0, str::len) + inputs.rid.map_or(0, str::len);
                    let logged = source.logged_id.as_deref().map_or(0, str::len);
                    let held = body.len() + head.sum::<usize>() + text + logged;
                    let held = held + inputs.tokens.map_or(0, size_of_val);
                    let named = request.get_model().is_some_and(|m| m != UNKNOWN_MODEL_ID);
                    let edit = if named {
                        0
                    } else {
                        with_model_len(body, served)
                    };
                    let harmless = LazyCell::new(|| request.second_send() == SecondSend::Harmless);
                    let routing = LazyCell::new(|| {
                        Arc::new(RoutingDerivatives {
                            tokens: inputs.tokens.map(<[u32]>::to_vec),
                            text: inputs.text.map(str::to_owned),
                            rid_key: inputs.rid_key.map(str::to_owned),
                            cache_namespace: inputs.cache_namespace,
                        })
                    });
                    let held = (held + edit, Some(attempt.is_stream));
                    let (slot, logged_id) = (&mut source.mirror, &source.logged_id);
                    return copies.send(sets, (binding, at), held, policies, slot, || {
                        harmless.then(|| RequestCopy {
                            model: served.to_owned(),
                            edit,
                            route: attempt.route,
                            headers: inputs.headers.cloned().unwrap_or_default(),
                            body: body.clone(),
                            grpc: None,
                            routing: Arc::clone(&routing),
                            rid: inputs.rid.map(str::to_owned),
                            stated,
                            is_stream: attempt.is_stream,
                            hides_first_token: request.hides_first_token(),
                            samples: attempt.samples,
                            logged_id: logged_id.clone(),
                        })
                    });
                }
            };
            sets.iter().for_each(|set| set.dropped(binding, reason));
        });
    }

    /// Choose the chat wire while the lease still holds the requested model name.
    fn relay_mode_for_attempt<T: GenerationRequest>(
        attempt: &TypedAttempt<'_, T>,
    ) -> StreamRelayMode {
        let is_stream = attempt.is_stream;
        let chat_wire = (is_stream && attempt.route == "/v1/chat/completions")
            .then(|| {
                attempt
                    .lease
                    .with_view(|view| view.request.get_model().map(Wire::for_model))
            })
            .flatten();
        StreamRelayMode {
            is_stream,
            chat_wire,
            usage: attempt.usage_target.cloned(),
            samples: Some(attempt.samples),
            keeps_frame: false,
            hides_first_token: attempt
                .lease
                .with_view(|view| view.request.hides_first_token()),
        }
    }

    fn serialize_attempt_body<T: serde::Serialize>(
        attempt: &TypedAttempt<'_, T>,
        decision_adapter: Option<&SglangDecisionAdapter>,
        worker: &dyn Worker,
        raw_body_len: Option<usize>,
        callers: &Callers,
        keeps_frame: &mut bool,
    ) -> Result<Bytes, Response> {
        let route = attempt.route;
        let canonical_model = attempt.canonical_model;
        attempt
            .lease
            .serialize_with(|view| {
                let mut body = if let Some(adapter) = decision_adapter {
                    serialize_request_body(adapter.request(), canonical_model, worker, raw_body_len)
                } else if matches!(route, "/v1/decisions" | "/v1/systemone") {
                    serialize_request_body_preserving_fields(
                        view.request,
                        canonical_model,
                        worker,
                        raw_body_len,
                    )
                } else {
                    serialize_request_body(view.request, canonical_model, worker, raw_body_len)
                }?;
                if attempt.is_stream && usage::asks_frame(route, callers) {
                    *keeps_frame =
                        ask_usage_frame(&mut body).map_err(RequestBodyError::Serialize)?;
                }
                Ok(body)
            })
            .map_err(|failure| match failure {
                RequestBodyError::Serialize(e) => error::bad_request(
                    "serialization_failed",
                    format!("Failed to serialize request body: {e}"),
                ),
                RequestBodyError::Prepare(e) => error::bad_request(
                    "request_preparation_failed",
                    format!("Failed to prepare request: {e}"),
                ),
            })
    }

    fn account_attempt_outcome<T>(
        &self,
        attempt: &TypedAttempt<'_, T>,
        placed: &placement::Placed,
        mut response: Response,
        head_success_recorded: bool,
    ) -> Response {
        let worker = placed.worker();
        let model_id = attempt.model_id;
        let ledger = attempt.ledger;
        let status = response.status();
        placement::insert_issued_session(response.headers_mut(), placed);
        if !head_success_recorded || !status.is_success() {
            ledger.record_outcome(worker.as_ref(), status.as_u16());
            placed.ended(status.as_u16(), || worker_answered(&response));
        }
        if closes_retry_window(&response) {
            let pool = self
                .worker_registry
                .get_routing_pool(model_id, RoutingPool::HttpRegular);
            let scope = attempt.scope;
            ledger.settle(
                &mut response,
                [worker],
                pool.iter()
                    .filter(move |w| scope.is_none_or(|s| s.accepts(w.as_ref()))),
            );
        }
        if is_retryable_response(&response) {
            placement::note_tried(&mut attempt.tried.lock(), worker.base_url());
        }

        if status.is_server_error() {
            Metrics::record_worker_error(
                metrics_labels::WORKER_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                error_type_from_status(status),
            );
        }

        response
    }

    async fn route_simple_request(
        &self,
        headers: Option<&HeaderMap>,
        scope: Option<&InferencePoolScope>,
        endpoint: &str,
        method: Method,
    ) -> Response {
        // A background response lives in the memory of the HTTP worker that answered it, or of a PD
        // pair's decode worker, so all of them are asked. The provider and PD routers have no
        // cancel: this one asks their workers.
        let workers: Vec<_> = {
            let fleet = self.worker_registry.global_generation();
            [RoutingPool::HttpRegular, RoutingPool::HttpDecode]
                .into_iter()
                .flat_map(|family| fleet.pool(family).iter())
                .filter(|worker| scope.is_none_or(|pool| pool.accepts(worker.as_ref())))
                .cloned()
                .collect()
        };
        if workers.is_empty() {
            return match scope {
                Some(pool) => {
                    pool_unavailable(format!("No available workers in InferencePool {pool}"))
                }
                None => error::service_unavailable("no_workers", "No available workers"),
            };
        }

        let client_auth = header_utils::extract_auth_header(headers, None);
        let filtered_headers: Vec<_> = headers
            .map(|hdrs| {
                hdrs.iter()
                    .filter(|(name, _)| {
                        !name.as_str().eq_ignore_ascii_case("authorization")
                            && header_utils::should_forward_request_header(name.as_str())
                    })
                    .collect()
            })
            .unwrap_or_default();

        let route = format!("/{endpoint}");
        let futures: Vec<_> = workers
            .into_iter()
            .map(|worker| {
                let outbound = self
                    .outbound_for(worker.as_ref(), &route, scope)
                    .map(|ob| (ob.client().clone(), ob.url().to_owned()));
                let method = method.clone();

                let headers = filtered_headers.clone();
                // The caller's credential may be another provider's: a provider gets its own key.
                let client_auth = client_auth
                    .clone()
                    .filter(|_| !RoutingPool::External.matches(worker.as_ref()));
                let api_key = worker.api_key().cloned();

                async move {
                    let (client, url) = outbound?;
                    let mut request_builder = match method {
                        Method::GET => client.get(url),
                        Method::POST => client.post(url),
                        _ => {
                            return Err(error::method_not_allowed(
                                "unsupported_method",
                                "Unsupported method for simple routing",
                            ))
                        }
                    };

                    let auth = client_auth.or_else(|| {
                        api_key.and_then(|k| HeaderValue::from_str(&format!("Bearer {k}")).ok())
                    });
                    if let Some(auth) = auth {
                        request_builder = request_builder.header("Authorization", auth);
                    }

                    for (name, value) in headers {
                        request_builder = request_builder.header(name.clone(), value.clone());
                    }

                    send_with_stale_conn_retry(request_builder)
                        .await
                        .map_err(|e| {
                            error!(
                                worker = Endpoint::redacted_str(worker.url()),
                                endpoint,
                                "Failed to send request: {}",
                                cause(&e)
                            );
                            convert_reqwest_error(e)
                        })
                }
            })
            .collect();

        let mut stream = stream::iter(futures).buffer_unordered(32);
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Rank {
            NotFound,
            Failure,
            Refusal,
        }
        // The answers come in any order. A worker that refuses, or that could not be asked or
        // read, may hold the call, so neither gives way to a 404 of another.
        let mut fallback: Option<(Rank, Response)> = None;
        let mut keep = |rank: Rank, response: Response| {
            if fallback.as_ref().is_none_or(|&(held, _)| rank >= held) {
                fallback = Some((rank, response));
            }
        };

        while let Some(result) = stream.next().await {
            match result {
                Ok(res) => {
                    let status = res.status();

                    let response_headers = header_utils::preserve_response_headers(res.headers());
                    let worker_url = res.url().clone();

                    let answer = match Self::read_worker_body_capped(
                        res.bytes_stream(),
                        self.max_payload_size,
                        worker_url.as_str(),
                    )
                    .await
                    {
                        Ok(body) => {
                            let mut response = Response::new(Body::from(body));
                            *response.status_mut() = status;
                            *response.headers_mut() = response_headers;
                            response
                        }
                        Err(unread) if status.is_success() => unread,
                        Err(unread) => {
                            keep(Rank::Failure, unread);
                            continue;
                        }
                    };
                    // A 2xx is from the worker that holds the call: it ends the fan-out, even when
                    // its body is over the limit, cut short or timed out.
                    if status.is_success() {
                        return answer;
                    }
                    let rank = if status == StatusCode::NOT_FOUND {
                        Rank::NotFound
                    } else {
                        Rank::Refusal
                    };
                    keep(rank, answer);
                }
                Err(e) => {
                    keep(Rank::Failure, e);
                }
            }
        }

        fallback.map_or_else(
            || error::bad_gateway("no_worker_response", "No worker response"),
            |(_, response)| response,
        )
    }

    async fn route_multipart_transcription(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &TranscriptionRequest,
        audio: AudioFile,
        route: &'static str,
        model_id: &str,
    ) -> Response {
        let start = Instant::now();
        let is_stream = body.is_stream();
        let routing = self.routing_derivatives(headers, body);
        // Only `get_by_model` understands aliases, so the policy and hash ring lookups below would
        // silently fall back to router defaults on an alias.
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        let model_id = canonical_model.as_deref().unwrap_or(model_id);
        let outcome = self.begin_route(route, model_id, is_stream);
        let endpoint = outcome.endpoint;
        let tried = parking_lot::Mutex::new(Vec::new());
        let ledger = AttemptLedger::default();
        let attempt = TranscriptionAttempt {
            headers,
            caller,
            body,
            route,
            model_id,
            canonical_model: canonical_model.as_deref(),
            routing: &routing,
            is_stream,
            outcome: &outcome,
            start,
            ledger: &ledger,
            tried: &tried,
            scope: scope_of_meta(caller),
        };

        // Endpoint input has nonempty audio: the multipart extractor rejects
        // an empty file, so a zero limit cannot make a resend eligible.
        if audio.bytes.len() as u64 > self.max_buffered_request_bytes {
            return self
                .transcription_attempt(&attempt, audio, false, false)
                .await;
        }
        let per_model_retry_config = self.worker_registry.get_retry_config(model_id);
        let retry_config = per_model_retry_config
            .as_ref()
            .unwrap_or(&self.retry_config);
        let last = retry_config.max_retries.max(1) - 1;
        RetryExecutor::execute_response_with_retry(
            retry_config,
            |index: u32| self.transcription_attempt(&attempt, &audio, true, index < last),
            |res, _| is_retryable_response(res),
            |delay, index| {
                Metrics::record_worker_retry(metrics_labels::WORKER_REGULAR, endpoint);
                Metrics::record_worker_retry_backoff(index, delay);
            },
            || {
                Metrics::record_worker_retries_exhausted(metrics_labels::WORKER_REGULAR, endpoint);
            },
        )
        .await
    }

    async fn transcription_attempt<A: Borrow<AudioFile>>(
        &self,
        attempt: &TranscriptionAttempt<'_>,
        audio: A,
        resend: bool,
        moves: bool,
    ) -> Response {
        let outcome = attempt.outcome;
        let own = placement::OwnPlacer(self.policy_registry.engine());
        let mut live_guard = None;
        let selected = if own.0.is_none() {
            self.select_transcription_worker_for_attempt(attempt, own, None)
        } else {
            let decider = own.decider(&self.policy_registry);
            let mut hold = placement::RequestHold::default();
            loop {
                live_guard = self.policy_registry.copies.get().map(|c| c.enter_live());
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_transcription_worker_for_attempt(attempt, *own, Some(&hold))
                    }
                    placement::Decider::Controller(asking) => {
                        let asked = self.ask_transcription_worker(attempt, asking, &hold);
                        asked.await
                    }
                };
                let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                    break selected;
                };
                drop(selected);
                drop(live_guard.take());
                hold = match turn.await {
                    Ok(hold) => hold,
                    Err(refusal) => break Err(refusal),
                };
            }
        };
        let placed = match selected {
            Ok(placed) => placed,
            Err(refusal) => {
                outcome.pre_send_error(&refusal);
                return refusal;
            }
        };
        let worker = placed.worker();

        if let Some(resp) = overload::shed_if_worker_overloaded(
            worker.as_ref(),
            attempt.model_id,
            self.policy_registry.dispatch_shed(&self.worker_registry),
        ) {
            let resp = self.report_refusal(
                "Router::route_multipart_transcription",
                attempt.model_id,
                resp,
            );
            outcome.pre_send_error(&resp);
            return resp;
        }

        let load_guard =
            placed.guard_keeping_end(self.policy_registry.sticky_header_key(attempt.headers));

        let res = match self
            .send_transcription(
                attempt.headers,
                attempt.body,
                audio,
                resend,
                &placed,
                attempt.route,
                attempt.canonical_model,
                outcome,
                attempt.ledger,
                moves,
                attempt.scope,
            )
            .await
        {
            Ok(res) => res,
            Err(response) => {
                if moves && is_retryable_response(&response) {
                    placement::note_tried(&mut attempt.tried.lock(), worker.base_url());
                }
                return response;
            }
        };

        let status = res.status();

        Metrics::record_router_upstream_response(metrics_labels::ROUTER_HTTP, status.as_u16(), "");

        events::RequestReceivedEvent {}.emit();

        let mut stands = false;
        if resend && is_retryable_status(status) {
            let mut moved = Response::new(Body::empty());
            *moved.status_mut() = status;
            mark_upstream_answer(&mut moved);
            if closes_retry_window(&moved) {
                let pool = self
                    .worker_registry
                    .get_routing_pool(attempt.model_id, RoutingPool::HttpRegular);
                let scope = attempt.scope;
                attempt.ledger.settle(
                    &mut moved,
                    [worker],
                    pool.iter()
                        .filter(move |w| scope.is_none_or(|s| s.accepts(w.as_ref()))),
                );
            }
            if moves && is_retryable_response(&moved) {
                worker_outcome(attempt.ledger, worker.as_ref(), status);
                placed.ended(status.as_u16(), || worker_answered(&moved));
                placement::note_tried(&mut attempt.tried.lock(), worker.base_url());
                return moved;
            }
            stands = !is_retryable_response(&moved);
        }

        let mut response = if attempt.is_stream {
            relay_transcription_stream(
                res,
                status,
                worker,
                placement::RequestEnd::of(&load_guard),
                (load_guard, live_guard),
                outcome.clone(),
                attempt.ledger.charges().clone(),
                attempt.start,
            )
        } else {
            buffer_transcription_response(
                res,
                status,
                &placed,
                self.max_payload_size,
                outcome,
                attempt.ledger,
                attempt.start,
            )
            .await
        };
        if stands
            || (resend && !is_retryable_status(status) && is_retryable_status(response.status()))
        {
            mark_non_retryable(&mut response);
        }
        placement::insert_issued_session(response.headers_mut(), &placed);
        response
    }

    fn select_transcription_worker_for_attempt(
        &self,
        attempt: &TranscriptionAttempt<'_>,
        own: placement::OwnPlacer,
        hold: Option<&placement::RequestHold>,
    ) -> Result<placement::Placed, Response> {
        Self::with_transcription_inputs(attempt, |inputs| {
            let inputs = PlacementInputs { hold, ..inputs };
            self.select_transcription_worker(
                own,
                attempt.caller,
                attempt.model_id,
                inputs,
                attempt.scope,
            )
        })
    }

    fn select_transcription_worker(
        &self,
        own: placement::OwnPlacer,
        caller: Option<&TenantRequestMeta>,
        model_id: &str,
        inputs: PlacementInputs<'_>,
        scope: Option<&InferencePoolScope>,
    ) -> Result<placement::Placed, Response> {
        let _pool_hold = placement::arm_pool_hold(
            inputs.hold,
            &self.policy_registry,
            model_id,
            RoutingPool::HttpRegular,
        );
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        let all_workers = snapshot.pool(RoutingPool::HttpRegular);
        if let Some(pool) = scope {
            if snapshot
                .routing()
                .inference_pool(pool.key())
                .is_none_or(|c| c.http() == 0)
            {
                return Err(self.report_refusal(
                    "Router::route_multipart_transcription",
                    model_id,
                    pool_unavailable(format!(
                        "No eligible workers in InferencePool {pool} for model '{model_id}'"
                    )),
                ));
            }
        } else if all_workers.is_empty() {
            return Err(self.no_transcription_pool(model_id));
        }
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let (pool, stated) = (RoutingPool::HttpRegular, placement::Stated::nothing);
        let stated = placement::stating(policies, caller, stated);
        let placed = with_pool_filter(inputs, scope, |inputs| {
            own.select_single_of(
                workers, policies, model_id, &snapshot, pool, None, inputs, stated, None,
            )
        });
        if inputs.hold.is_some_and(placement::RequestHold::waits) {
            return Err(placement::decision_failed(model_id));
        }
        placed.map_err(|miss| self.transcription_refusal(model_id, &snapshot, pool, scope, miss))
    }

    async fn ask_transcription_worker(
        &self,
        attempt: &TranscriptionAttempt<'_>,
        asking: &placement::Asking,
        hold: &placement::RequestHold,
    ) -> Result<placement::Placed, Response> {
        let model_id = attempt.model_id;
        let pool = RoutingPool::HttpRegular;
        let hold = Some(hold);
        let ask = {
            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            let pool_workers = snapshot.pool(pool);
            if let Some(scope) = attempt.scope {
                if snapshot
                    .routing()
                    .inference_pool(scope.key())
                    .is_none_or(|c| c.http() == 0)
                {
                    return Err(self.report_refusal(
                        "Router::route_multipart_transcription",
                        model_id,
                        pool_unavailable(format!(
                            "No eligible workers in InferencePool {scope} for model '{model_id}'"
                        )),
                    ));
                }
            } else if pool_workers.is_empty() && hold.is_none_or(|h| h.stated().is_none()) {
                return Err(self.no_transcription_pool(model_id));
            }
            Self::with_transcription_inputs(attempt, |inputs| {
                let stated = placement::Stated::nothing();
                let callers = self.policy_registry.callers();
                let stated = callers.states(stated, attempt.caller);
                let inputs = PlacementInputs { hold, ..inputs };
                with_pool_filter(inputs, attempt.scope, |inputs| {
                    asking.ask_of(model_id, &snapshot, pool, None, &inputs, stated)
                })
            })
        };
        let asked = ask.await;
        // A list read ahead of the wait may still hold the object of a worker the registry has
        // since laid again, under the address it left.
        let snapshot = self.worker_registry.get_routing_snapshot(model_id);
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let placed = Self::with_transcription_inputs(attempt, |inputs| {
            let (stated, answer) = (placement::Stated::nothing, Some(asked));
            let stated = placement::stating(policies, attempt.caller, stated);
            let inputs = PlacementInputs { hold, ..inputs };
            with_pool_filter(inputs, attempt.scope, |inputs| {
                asking.placer().select_single_of(
                    workers, policies, model_id, &snapshot, pool, None, inputs, stated, answer,
                )
            })
        });
        if hold.is_some_and(placement::RequestHold::waits) {
            return Err(placement::decision_failed(model_id));
        }
        placed.map_err(|miss| {
            self.transcription_refusal(model_id, &snapshot, pool, attempt.scope, miss)
        })
    }

    fn with_transcription_inputs<R>(
        attempt: &TranscriptionAttempt<'_>,
        place: impl FnOnce(PlacementInputs<'_>) -> R,
    ) -> R {
        let routing = attempt.routing;
        let tried = attempt.tried.lock();
        attempt.ledger.with_candidate_filter(|candidate_filter| {
            place(PlacementInputs {
                text: routing.text.as_deref(),
                tokens: routing.tokens.as_deref(),
                headers: attempt.headers,
                rid_key: routing.rid_key.as_deref(),
                rid: attempt.body.rid(),
                cache_namespace: routing.cache_namespace,
                prefill_image_prefix: None,
                candidate_filter,
                tried: &tried,
                attempt: None,
                hold: None,
                asked_again: false,
                missed: None,
                paid_admission: None,
                paid_admission_kept: None,
                one_decode_room: Default::default(),
            })
        })
    }

    fn no_transcription_pool(&self, model_id: &str) -> Response {
        self.report_refusal(
            "Router::route_multipart_transcription",
            model_id,
            error::model_not_found(model_id),
        )
    }

    fn transcription_refusal(
        &self,
        model_id: &str,
        snapshot: &ModelWorkerSnapshot,
        pool: RoutingPool,
        scope: Option<&InferencePoolScope>,
        miss: placement::SingleMiss,
    ) -> Response {
        let all_workers = snapshot.pool(pool);
        let scoped_workers: Option<Vec<Arc<dyn Worker>>> = if let Some(pool) = scope {
            let filtered: Vec<Arc<dyn Worker>> = all_workers
                .iter()
                .filter(|w| pool.accepts(w.as_ref()))
                .cloned()
                .collect();
            if filtered.is_empty() {
                return self.report_refusal(
                    "Router::route_multipart_transcription",
                    model_id,
                    pool_unavailable(format!(
                        "No eligible workers in InferencePool {pool} for model '{model_id}'"
                    )),
                );
            }
            Some(filtered)
        } else {
            None
        };
        let candidates = scoped_workers.as_deref().unwrap_or(all_workers);
        let summary = scoped_workers
            .is_none()
            .then(|| snapshot.routing().pool_summary(pool).map(Arc::as_ref))
            .flatten();
        let unavailable = || {
            if overload::any_available_with(candidates, summary) {
                "Policy returned no eligible worker"
            } else {
                "All workers are unavailable (circuit breaker open or unhealthy)"
            }
        };
        let resp = match placement::miss_failure(
            miss,
            candidates,
            summary,
            model_id,
            self.worker_registry.overload_shed_enabled(),
        ) {
            PlacementFailure::AllOverloaded(refusal)
            | PlacementFailure::NoPlanBound(refusal)
            | PlacementFailure::DecisionFailed(refusal)
            | PlacementFailure::Refused(refusal) => refusal,
            PlacementFailure::ShedUnder(name) => placement::no_available_workers_because(
                unavailable(),
                placement::shed_under(name, None),
            ),
            PlacementFailure::NoCandidates => error::model_not_found(model_id),
            PlacementFailure::Unavailable
            | PlacementFailure::PolicyDeclined(_)
            | PlacementFailure::NoCompatiblePair { .. }
            | PlacementFailure::PrefillAtCapacity => placement::no_available_workers(unavailable()),
        };
        self.report_refusal("Router::route_multipart_transcription", model_id, resp)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the form inputs and the dispatch accounting are passed separately"
    )]
    async fn send_transcription<A: Borrow<AudioFile>>(
        &self,
        headers: Option<&HeaderMap>,
        body: &TranscriptionRequest,
        audio: A,
        resend: bool,
        placed: &placement::Placed,
        route: &'static str,
        canonical_model: Option<&str>,
        outcome: &RouteOutcome<'_>,
        ledger: &AttemptLedger,
        moves: bool,
        scope: Option<&InferencePoolScope>,
    ) -> Result<reqwest::Response, Response> {
        let worker = placed.worker().as_ref();
        let outbound = match self.outbound_for(worker, route, scope) {
            Ok(outbound) => outbound,
            Err(mut resp) => {
                mark_non_retryable(&mut resp);
                outcome.pre_send_error(&resp);
                return Err(resp);
            }
        };
        let mut headers_with_trace = headers.cloned().unwrap_or_default();
        inject_trace_context_http(&mut headers_with_trace);
        let headers = Some(&headers_with_trace);

        events::RequestSentEvent {
            url: worker.redacted_url(),
        }
        .emit();

        let request = |audio: &AudioFile| {
            let form = build_transcription_form(body, audio, canonical_model)?;
            Ok::<_, String>(header_utils::apply_forwarded_request_headers(
                outbound.client().post(outbound.url()).multipart(form),
                headers,
                worker.api_key(),
            ))
        };
        let first = match request(audio.borrow()) {
            Ok(first) => first,
            Err(e) => {
                let resp = error::bad_request("multipart_build_failed", e);
                outcome.pre_send_error(&resp);
                return Err(resp);
            }
        };
        let held = resend.then_some(audio);

        WorkerMetrics::record_worker_request(worker);
        placed.take_count().count();
        let sent = match send_with_stale_conn_retry(first).await {
            // The form's streamed body cannot be cloned, so the helper's own resend never fires for
            // it: build the request again.
            Err(e) if is_pre_response_transport_error(&e) => {
                match held.as_ref().and_then(|audio| request(audio.borrow()).ok()) {
                    Some(again) => {
                        Metrics::record_upstream_send_retry(metrics_labels::ROUTER_HTTP);
                        untraced(again.send()).await
                    }
                    None => Err(e),
                }
            }
            sent => sent,
        };
        match sent {
            Ok(res) => Ok(res),
            Err(e) => {
                stream_failure::cool_down_if_disconnected(placed.worker(), &e);
                error!(
                    "Failed to send multipart transcription request worker_url={} route={} error={}",
                    Endpoint::redacted_str(worker.url()),
                    route,
                    cause(&e)
                );
                let err_resp = convert_reqwest_error(e);
                placed.ended(err_resp.status().as_u16(), || worker_answered(&err_resp));
                if moves && is_retryable_response(&err_resp) {
                    worker_outcome(ledger, worker, err_resp.status());
                    Metrics::record_router_upstream_response(
                        metrics_labels::ROUTER_HTTP,
                        err_resp.status().as_u16(),
                        extract_error_code_from_response(&err_resp),
                    );
                } else {
                    outcome.send_failure(ledger, worker, &err_resp);
                }
                Err(err_resp)
            }
        }
    }

    async fn read_worker_body_capped<S>(
        stream: S,
        limit: usize,
        worker: &str,
    ) -> Result<Bytes, Response>
    where
        S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
    {
        match read_body_capped(stream, limit).await {
            Ok(body) => Ok(body),
            Err(BodyReadError::Transport(e)) if is_request_timeout(&e) => Err(
                request_timeout_response(format!("Failed to get response body: {}", cause(&e))),
            ),
            Err(BodyReadError::Transport(e)) => Err(error::bad_gateway(
                "read_response_body_failed",
                format!("Failed to get response body: {}", cause(&e)),
            )),
            Err(BodyReadError::TooLarge) => Err(worker_body_too_large(limit, worker)),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal HTTP dispatch helper threading route, relay mode, and the resolved outbound"
    )]
    async fn send_serialized_request(
        &self,
        headers: Option<&HeaderMap>,
        body: Bytes,
        route: &'static str,
        mode: StreamRelayMode,
        mut source: RelaySource,
        (load_guard, count): (&mut Option<WorkerLoadGuard>, CountAtSend),
        outbound: Result<Outbound, Response>,
    ) -> Response {
        let worker = source.worker();
        let api_key = worker.api_key().cloned();
        let outbound = match outbound {
            Ok(outbound) => outbound,
            Err(mut resp) => {
                mark_non_retryable(&mut resp);
                return resp;
            }
        };

        let mut request_builder = attach_sized_body(
            outbound
                .client()
                .post(outbound.url())
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json")),
            body,
        );

        request_builder = header_utils::apply_forwarded_request_headers(
            request_builder,
            headers,
            api_key.as_ref(),
        );
        // SGLang >= 1.0 OpenAI routes read `X-Data-Parallel-Rank`; native routes read
        // `x-override-routed-dp-rank` only with SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1. The body
        // field stays for older engines.
        if let Some(rank) = worker.dp_rank() {
            let rank = rank.to_string();
            request_builder = request_builder
                .header(DATA_PARALLEL_RANK_HEADER, &rank)
                .header(ROUTED_DP_RANK_OVERRIDE_HEADER, rank);
        }

        WorkerMetrics::record_worker_request(worker);
        count.count();
        let times = AnswerTimes::sent_now(source.route(), mode.hides_first_token);
        let res = match send_with_stale_conn_retry(request_builder).await {
            Ok(res) => res,
            Err(e) => {
                source.cool_down_if_disconnected(&e);
                error!(
                    "Failed to send typed request worker_url={} route={} error={}",
                    Endpoint::redacted_str(worker.url()),
                    route,
                    cause(&e)
                );

                source.end_mirror("error");
                return convert_reqwest_error(e);
            }
        };

        source.times = times;
        self.forward_worker_response(res, mode, source, load_guard)
            .await
    }

    /// Cap buffered responses and keep the load guard on streamed bodies. Only SSE
    /// uses the requested model's rechunker. Record errors after a successful head
    /// against the source and end a failed SSE stream with a typed error event.
    async fn forward_worker_response(
        &self,
        res: reqwest::Response,
        mode: StreamRelayMode,
        mut source: RelaySource,
        load_guard: &mut Option<WorkerLoadGuard>,
    ) -> Response {
        let StreamRelayMode {
            is_stream,
            chat_wire,
            usage,
            samples,
            keeps_frame,
            ..
        } = mode;
        let status = res.status();
        let logs_usage = source.times.is_some() && source.logged_id.is_some();

        debug_assert!(!is_stream || load_guard.is_some(), "streaming needs guard");
        if is_stream {
            let Some(load_guard) = load_guard.take() else {
                return error::internal_error("missing_load_guard", "Missing load guard");
            };
            let mut response_headers = header_utils::preserve_response_headers(res.headers());
            header_utils::insert_routed_worker_id(
                &mut response_headers,
                source.worker().redacted_url(),
            );
            if status.is_success() && !response_headers.contains_key(CONTENT_TYPE) {
                response_headers
                    .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
            }

            let upstream_sse = match res
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
            {
                Some(ct) => names_event_stream(ct),
                None => status.is_success(),
            };
            let rechunker = chat_wire.filter(|_| upstream_sse).and_then(Wire::rechunker);
            let end = placement::RequestEnd::of(&load_guard);
            let callers = self.policy_registry.callers();
            let read = status.is_success()
                && (keeps_frame || usage.is_some() || usage::end_takes(&end, callers));
            let cached = usage::CachedPart::Stated;
            let route = source.route();
            let usage = read
                .then(|| {
                    StreamUsageObserver::for_stream(
                        usage,
                        route,
                        &end,
                        callers,
                        cached,
                        keeps_frame,
                    )
                })
                .flatten()
                .or_else(|| logs_usage.then(|| StreamUsageObserver::reading(None, route, None)));
            let mut response = relay_streaming_body(
                res.bytes_stream(),
                Relay {
                    status,
                    upstream_sse,
                    source,
                    end,
                    guard: load_guard,
                    headers: response_headers,
                    mode: rechunker.map_or(ChunkMode::Plain, |rechunker| {
                        ChunkMode::Rechunk(Box::new(rechunker))
                    }),
                    usage,
                },
            );
            mark_upstream_answer(&mut response);
            response
        } else {
            let response_headers = header_utils::preserve_response_headers(res.headers());

            let mut seen = 0u64;
            let mut oversized =
                status.is_success() && res.content_length().is_some_and(exceeds_collected);
            let stream = res.bytes_stream().inspect(|item| {
                if let Err(e) = item {
                    source.cool_down_if_disconnected(e);
                }
            });
            let stream = stream.inspect(|item| {
                if let Some(chunk) = item.as_ref().ok().filter(|_| status.is_success()) {
                    seen = seen.saturating_add(chunk.len() as u64);
                    oversized |= exceeds_collected(seen);
                }
            });
            let mut response = match Self::read_worker_body_capped(
                stream,
                self.max_payload_size,
                source.worker().url(),
            )
            .await
            {
                Ok(body) => {
                    if status.is_success() {
                        if oversized {
                            source.skip_mirror_oversized();
                        }
                        source.times.take_if(|_| states_failure(&body));
                        let route = source.route();
                        source.record_times(|| {
                            logs_usage.then(|| usage::usage_of_whole(route, &body, samples))?
                        });
                        // One reading for the tenant's metrics and for the
                        // request's end. Under a spec that limits tokens
                        // the end takes the answer's tokens, ahead of the
                        // report its route makes. The guard is asked for
                        // its handle behind the two readers' tests: an
                        // answer nobody reads asks it nothing.
                        let callers = self.policy_registry.callers();
                        if usage.is_some() || callers.limits_tokens() {
                            let end = load_guard
                                .as_ref()
                                .map_or_else(Default::default, placement::RequestEnd::of);
                            let (route, cached) = (source.route(), usage::CachedPart::Stated);
                            let usage = usage.as_ref();
                            usage::read_whole(route, &body, usage, &end, callers, samples, cached);
                        }
                    } else {
                        source.end_mirror("error");
                    }
                    let mut response = Response::new(Body::from(body));
                    *response.status_mut() = status;
                    *response.headers_mut() = response_headers;
                    mark_upstream_answer(&mut response);
                    response
                }
                Err(mut error_response) => {
                    if oversized {
                        source.skip_mirror_oversized();
                    } else {
                        source.end_mirror("error");
                    }
                    if status.is_success() {
                        if let Some(target) = usage {
                            InterruptedUsage::mark(&mut error_response, target);
                        }
                    }
                    error_response
                }
            };
            header_utils::insert_routed_worker_id(
                response.headers_mut(),
                source.worker().redacted_url(),
            );

            response
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal streamed HTTP dispatch helper threading route, usage, and optional InferencePool scope"
    )]
    async fn send_streamed_request(
        &self,
        headers: &HeaderMap,
        body: Body,
        route: &'static str,
        usage: Option<TenantUsageTarget>,
        source: RelaySource,
        (load_guard, count): (&mut Option<WorkerLoadGuard>, CountAtSend),
        scope: Option<&InferencePoolScope>,
    ) -> Response {
        let worker = source.worker();
        let api_key = worker.api_key().cloned();
        let outbound = match self.outbound_for(worker, route, scope) {
            Ok(outbound) => outbound,
            Err(mut resp) => {
                mark_non_retryable(&mut resp);
                return resp;
            }
        };

        let progress = Arc::new(StreamProgress::new());
        let capped = CappedBodyStream::new(
            body.into_data_stream(),
            self.max_payload_size,
            Arc::clone(&progress),
        );

        let mut request_builder = outbound
            .client()
            .post(outbound.url())
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(reqwest::Body::wrap_stream(capped));
        request_builder = header_utils::apply_forwarded_request_headers(
            request_builder,
            Some(headers),
            api_key.as_ref(),
        );

        WorkerMetrics::record_worker_request(worker);
        count.count();
        let send = send_with_stale_conn_retry(request_builder);
        tokio::pin!(send);
        let sent = tokio::select! {
            sent = &mut send => sent,
            () = progress.stalled(self.stream_stall_timeout) => {
                let timeout_secs = self.stream_stall_timeout.map_or(0, |d| d.as_secs());
                warn!(
                    timeout_secs,
                    "Streamed request body stalled waiting on the client; aborting dispatch"
                );
                return request_body_stalled_response(timeout_secs);
            }
        };

        let res = match sent {
            Ok(res) => res,
            Err(_) if progress.limit_exceeded() => {
                warn!(
                    limit = self.max_payload_size,
                    "Streamed request body exceeded the payload limit"
                );
                return error::create_error(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    REQUEST_BODY_TOO_LARGE,
                    format!("Request body exceeded {} bytes", self.max_payload_size),
                );
            }
            Err(_) if progress.inbound_error() => {
                return error::create_error(
                    StatusCode::BAD_REQUEST,
                    STREAMED_BODY_ABORTED,
                    "The request body stream failed before it was fully forwarded",
                );
            }
            Err(e) => {
                source.cool_down_if_disconnected(&e);
                error!(
                    "Failed to send streamed request worker_url={} route={} error={}",
                    Endpoint::redacted_str(worker.url()),
                    route,
                    cause(&e)
                );
                return convert_reqwest_error(e);
            }
        };

        let is_stream = res
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|ct| ct.to_str().ok())
            .is_some_and(names_event_stream);
        self.forward_worker_response(
            res,
            StreamRelayMode {
                is_stream,
                chat_wire: None,
                usage,
                samples: None,
                keeps_frame: false,
                hides_first_token: false,
            },
            source,
            load_guard,
        )
        .await
    }

    pub(super) async fn build_rerank_response(
        req: RerankResponseSpec,
        canonical_model: Option<&str>,
        response: Response,
        max_body_bytes: usize,
    ) -> Response {
        let (parts, response_body) = response.into_parts();
        let keep_worker = |mut answer: Response| {
            if let Some(worker) = parts.headers.get(&header_utils::HEADER_ROUTED_WORKER_ID) {
                answer.headers_mut().insert(
                    header_utils::HEADER_ROUTED_WORKER_ID.clone(),
                    worker.clone(),
                );
            }
            answer
        };
        let body_bytes = match to_bytes(response_body, max_body_bytes).await {
            Ok(bytes) => bytes,
            Err(e) => {
                if e.source()
                    .and_then(|s| s.downcast_ref::<http_body_util::LengthLimitError>())
                    .is_some()
                {
                    warn!(
                        limit = max_body_bytes,
                        "Rerank worker response exceeded the body limit"
                    );
                    return keep_worker(error::bad_gateway(
                        WORKER_BODY_TOO_LARGE,
                        format!("Rerank response from worker exceeded {max_body_bytes} bytes"),
                    ));
                }
                error!("Failed to read rerank worker response: {e}");
                return keep_worker(error::bad_gateway(
                    "read_response_body_failed",
                    format!("Failed to get response body: {e}"),
                ));
            }
        };
        let worker = match serde_json::from_slice::<RerankWorkerResponse>(&body_bytes) {
            Ok(worker) => worker,
            Err(e) => {
                let status = parts.status;
                let content_type = parts
                    .headers
                    .get(CONTENT_TYPE)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("no content type");
                warn!(
                    %status,
                    content_type,
                    body_bytes = body_bytes.len(),
                    "Rerank worker response is in no rerank shape"
                );
                debug!(error = %e, "Rerank worker response error text");
                return keep_worker(error::bad_gateway(
                    "call_upstream_decode_error",
                    format!(
                        "Rerank response from worker ({status}, {content_type}) is not a rerank answer: {e}"
                    ),
                ));
            }
        };
        let model = canonical_model.map_or(req.model, ToOwned::to_owned);
        let mut rerank_response =
            RerankResponse::new(worker.results, model, worker.usage, req.rid.or(worker.id));
        if let Some(top_k) = req.top_k {
            rerank_response.apply_top_k(top_k);
        }
        if !req.return_documents {
            rerank_response.drop_documents();
        }
        keep_worker(Json(rerank_response).into_response())
    }
}

#[inline]
pub(super) fn stated_of_body<T: TenantCharge>(
    callers: &Callers,
    request: &T,
    sized: Option<&BodyTokens>,
    caller: Option<&TenantRequestMeta>,
) -> placement::Stated {
    let limit = placement::Stated::of_limit(request.max_output_tokens());
    let Some(sized) = sized else {
        return callers.states(limit, caller);
    };
    callers.states_sized(limit, caller, || sized.of_body(request))
}

pub(super) enum BodyTokens {
    Charged(u32),
    /// No routing text is handed on: the estimate reads the body, which a caller's tokens header
    /// does not stand for.
    Walked(OnceLock<u32>),
}

impl BodyTokens {
    pub(super) fn of(estimate: Option<&TenantEstimate<'_>>) -> Self {
        match estimate {
            Some(estimate) => Self::Charged(estimate.estimated_input_tokens),
            None => Self::Walked(OnceLock::new()),
        }
    }

    fn of_body<T: TenantCharge>(&self, request: &T) -> u32 {
        match self {
            Self::Charged(tokens) => *tokens,
            Self::Walked(cell) => *cell.get_or_init(|| request.estimated_input_tokens(None)),
        }
    }
}

pub(super) enum BodyReadError {
    TooLarge,
    Transport(reqwest::Error),
}

const HELD_CHUNKS_MAX: usize = 16;

pub(super) async fn read_body_capped<S>(mut stream: S, limit: usize) -> Result<Bytes, BodyReadError>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Unpin,
{
    let mut first = Bytes::new();
    let second = loop {
        let Some(chunk) = stream.next().await else {
            return Ok(first);
        };
        let chunk = chunk.map_err(BodyReadError::Transport)?;
        if first.len().saturating_add(chunk.len()) > limit {
            return Err(BodyReadError::TooLarge);
        }
        if first.is_empty() {
            first = chunk;
        } else if !chunk.is_empty() {
            break chunk;
        }
    };
    let mut len = first.len() + second.len();
    let mut chunks = vec![first, second];
    let mut joined: Option<BytesMut> = None;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(BodyReadError::Transport)?;
        len = len.saturating_add(chunk.len());
        if len > limit {
            return Err(BodyReadError::TooLarge);
        }
        if chunk.is_empty() {
            continue;
        }
        if let Some(joined) = joined.as_mut() {
            joined.extend_from_slice(&chunk);
        } else if chunks.len() < HELD_CHUNKS_MAX {
            chunks.push(chunk);
        } else {
            // Mirrors the standard buffer's growth rule, which the standard library does not
            // promise: first two lengths (at least 8 bytes), then the larger of filled length and
            // twice the room.
            let mut room = (chunks[0].len() + chunks[1].len()).max(8);
            let mut filled = 0;
            for piece in chunks.iter().chain([&chunk]) {
                filled += piece.len();
                if filled > room {
                    room = filled.max(room.saturating_mul(2));
                }
            }
            let mut buf = BytesMut::with_capacity(room);
            for held in std::mem::take(&mut chunks) {
                buf.extend_from_slice(&held);
            }
            buf.extend_from_slice(&chunk);
            joined = Some(buf);
        }
    }
    if let Some(joined) = joined {
        return Ok(joined.freeze());
    }
    let mut body = Vec::with_capacity(len);
    for chunk in &chunks {
        body.extend_from_slice(chunk);
    }
    Ok(body.into())
}

pub(super) fn worker_body_too_large(limit: usize, worker: &str) -> Response {
    warn!(
        worker = Endpoint::redacted_str(worker),
        limit, "Worker response exceeded the body limit"
    );
    error::bad_gateway(
        WORKER_BODY_TOO_LARGE,
        format!("Response from worker exceeded {limit} bytes"),
    )
}

/// The over-limit refusal carries no mark: the mark's other readers take it as before.
pub(super) fn worker_answered(response: &Response) -> bool {
    is_upstream_answer(response)
        || extract_error_code_from_response(response) == WORKER_BODY_TOO_LARGE
}

pub(super) struct RerankResponseSpec {
    model: String,
    rid: Option<openai_protocol::common::StringOrArray>,
    top_k: Option<usize>,
    return_documents: bool,
}

impl From<&RerankRequest> for RerankResponseSpec {
    fn from(req: &RerankRequest) -> Self {
        Self {
            model: req.model.clone(),
            rid: req.rid.clone(),
            top_k: req.top_k,
            return_documents: req.return_documents,
        }
    }
}

/// The worker was registered under the canonical ID and has never heard of the alias, so that is
/// the name the form carries.
fn build_transcription_form(
    body: &TranscriptionRequest,
    audio: &AudioFile,
    canonical_model: Option<&str>,
) -> Result<Form, String> {
    let AudioFile {
        bytes,
        file_name,
        content_type,
    } = audio;

    let file_len = bytes.len() as u64;
    let mut file_part = Part::stream_with_length(reqwest::Body::from(bytes.clone()), file_len)
        .file_name(file_name.clone());
    if let Some(ct) = content_type.as_deref() {
        file_part = file_part
            .mime_str(ct)
            .map_err(|e| format!("Invalid audio content-type '{ct}': {e}"))?;
    }

    let mut form = Form::new().part("file", file_part).text(
        "model",
        canonical_model.map_or_else(|| body.model.clone(), ToOwned::to_owned),
    );

    if let Some(ref language) = body.language {
        form = form.text("language", language.clone());
    }
    if let Some(ref prompt) = body.prompt {
        form = form.text("prompt", prompt.clone());
    }
    if let Some(ref fmt) = body.response_format {
        form = form.text("response_format", fmt.clone());
    }
    if let Some(temp) = body.temperature {
        form = form.text("temperature", temp.to_string());
    }
    if let Some(ref grans) = body.timestamp_granularities {
        for g in grans {
            form = form.text("timestamp_granularities[]", g.clone());
        }
    }
    if let Some(stream) = body.stream {
        form = form.text("stream", stream.to_string());
    }
    for (name, value) in &body.other {
        form = form.text(name.clone(), value.clone());
    }

    Ok(form)
}

fn placement_response(
    model_id: &str,
    scope: Option<&InferencePoolScope>,
    failure: PlacementFailure,
) -> Response {
    const UNAVAILABLE: &str = "All workers are unavailable (circuit breaker open or unhealthy)";
    match failure {
        PlacementFailure::NoCandidates => match scope {
            Some(scope) => pool_unavailable(format!(
                "No eligible workers in InferencePool {scope} for model '{model_id}'"
            )),
            None => error::model_not_found(model_id),
        },
        PlacementFailure::AllOverloaded(refusal)
        | PlacementFailure::NoPlanBound(refusal)
        | PlacementFailure::DecisionFailed(refusal)
        | PlacementFailure::Refused(refusal) => refusal,
        PlacementFailure::ShedUnder(name) => {
            placement::no_available_workers_because(UNAVAILABLE, placement::shed_under(name, None))
        }
        PlacementFailure::Unavailable
        | PlacementFailure::PolicyDeclined(_)
        | PlacementFailure::NoCompatiblePair { .. }
        | PlacementFailure::PrefillAtCapacity => placement::no_available_workers(UNAVAILABLE),
    }
}

const STREAMED_SITE: &str = "Router::route_streaming_request";

enum SelectionRefusal {
    Ready(Response),
    /// Building the overload response counts a shed, so it waits until the body's model is known.
    AllOverloaded(Option<RefusalBlock>),
    OfModel(Response),
}

enum HandedBackOutcome {
    Placed(placement::Placed, Option<LiveGuard>),
    PutOut(Response),
    Refusal(SelectionRefusal),
    Paid,
}

enum Carried {
    Placed(placement::Placed, Option<LiveGuard>),
    Answer(Response),
    Reselect,
    Paid(Arc<str>),
}

#[derive(Clone, Copy)]
enum Reask<'a> {
    Fresh,
    Reselect,
    Paid(&'a Arc<str>),
}

struct HandedBackState {
    outcome: Option<HandedBackOutcome>,
    preemptible: Option<placement::Preemptible>,
    paid_admission: Option<Arc<str>>,
}

#[derive(Clone)]
struct HandedBack {
    model: Arc<str>,
    state: Arc<parking_lot::Mutex<HandedBackState>>,
}

impl HandedBack {
    fn carry(
        req: &mut Request<Body>,
        model: &str,
        outcome: HandedBackOutcome,
        paid_admission: Option<Arc<str>>,
    ) {
        let wait = matches!(outcome, HandedBackOutcome::Placed(..))
            .then(placement::take_preemptible)
            .flatten();
        if let Some(caller) = req.extensions_mut().get_mut::<TenantRequestMeta>() {
            let state = HandedBackState {
                outcome: Some(outcome),
                preemptible: wait,
                paid_admission,
            };
            caller.insert_extension(Self {
                model: model.into(),
                state: Arc::new(parking_lot::Mutex::new(state)),
            });
        }
    }

    fn carry_paid(req: &mut Request<Body>, model: &str, paid: Option<Arc<str>>) {
        if let Some(paid) = paid {
            Self::carry(req, model, HandedBackOutcome::Paid, Some(paid));
        }
    }

    #[cfg(all(test, feature = "gateway-api"))]
    fn carry_placed(req: &mut Request<Body>, model: &str, placed: placement::Placed) {
        Self::carry(req, model, HandedBackOutcome::Placed(placed, None), None);
    }

    #[cfg(test)]
    fn carry_refusal(req: &mut Request<Body>, model: &str, refusal: SelectionRefusal) {
        Self::carry(req, model, HandedBackOutcome::Refusal(refusal), None);
    }

    fn state_of(req: &Request<Body>) -> Option<Arc<parking_lot::Mutex<HandedBackState>>> {
        let caller = req.extensions().get::<TenantRequestMeta>()?;
        Some(Arc::clone(&caller.extension::<Self>()?.state))
    }

    fn take_all(
        &self,
    ) -> (
        Option<HandedBackOutcome>,
        Option<placement::Preemptible>,
        Option<Arc<str>>,
    ) {
        let mut state = self.state.lock();
        (
            state.outcome.take(),
            state.preemptible.take(),
            state.paid_admission.take(),
        )
    }

    fn take_outcome(&self) -> (Option<HandedBackOutcome>, Option<placement::Preemptible>) {
        let mut state = self.state.lock();
        (state.outcome.take(), state.preemptible.take())
    }

    fn take_paid(&self) -> Option<Arc<str>> {
        self.state.lock().paid_admission.take()
    }
}

fn is_terminal_policy_refusal(answer: &Response) -> bool {
    matches!(
        extract_error_code_from_response(answer),
        placement::POLICY_RATE_LIMIT_CODE
            | placement::PREEMPTED_CODE
            | placement::UNKNOWN_PROFILE_CODE
    )
}

pub(crate) fn take_paid_admission(caller: &TenantRequestMeta) -> Option<Arc<str>> {
    caller.extension::<HandedBack>()?.take_paid()
}

pub(crate) fn take_handback(
    registry: &WorkerRegistry,
    router: Option<&dyn RouterTrait>,
    caller: &TenantRequestMeta,
    model_id: &str,
    route: &'static str,
    is_stream: bool,
) -> Option<Response> {
    if router.is_some_and(|r| r.as_any().downcast_ref::<Router>().is_some()) {
        return None;
    }
    let carried = caller.extension::<HandedBack>()?;
    let (outcome, wait) = carried.take_outcome();
    let canonical = registry.resolve_model_alias(model_id);
    let canonical = canonical.as_deref().unwrap_or(model_id);
    let same_model = carried.model.as_ref() == canonical;
    let answer = match (same_model, outcome) {
        (true, Some(HandedBackOutcome::PutOut(answer))) => Some(answer),
        (true, Some(HandedBackOutcome::Refusal(SelectionRefusal::Ready(answer))))
            if is_terminal_policy_refusal(&answer) =>
        {
            Some(answer)
        }
        (true, Some(HandedBackOutcome::Placed(..))) => {
            wait.as_ref().filter(|wait| !wait.commit()).map(|wait| {
                let mut noop = Context::from_waker(std::task::Waker::noop());
                placement::poll_preemptible(wait, &mut noop)
                    .unwrap_or_else(|| placement::preempted(Some(std::num::NonZeroU16::MIN)))
            })
        }
        _ => None,
    };
    drop(wait);
    let mut answer = answer?;
    let _ = carried.take_paid();
    mark_non_retryable(&mut answer);
    let outcome = Router::begin_route_for(registry, route, canonical, is_stream);
    outcome.answered_typed(&answer, Instant::now());
    Some(answer)
}

#[derive(Clone)]
struct RouteOutcome<'a> {
    model_label: Cow<'a, str>,
    endpoint: &'static str,
}

impl RouteOutcome<'_> {
    fn pre_send_error(&self, response: &Response) {
        let rstatus = response.status();
        Metrics::record_router_upstream_response(
            metrics_labels::ROUTER_HTTP,
            rstatus.as_u16(),
            extract_error_code_from_response(response),
        );
        // A terminal shed carries a retryable status but must still count as a router error.
        if !is_retryable_response(response) {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                &self.model_label,
                self.endpoint,
                error_type_for_response(response),
                error_reason_for_response(response),
            );
        }
    }

    fn send_failure(&self, ledger: &AttemptLedger, worker: &dyn Worker, err_resp: &Response) {
        let err_status = err_resp.status();
        worker_outcome(ledger, worker, err_status);
        Metrics::record_router_upstream_response(
            metrics_labels::ROUTER_HTTP,
            err_status.as_u16(),
            extract_error_code_from_response(err_resp),
        );
        Metrics::record_router_error(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            &self.model_label,
            self.endpoint,
            error_type_from_status(err_status),
            error_reason_for_response(err_resp),
        );
    }

    fn answered(&self, status: StatusCode, start: Instant) {
        self.answered_as(status, error_reason_from_status(status), start);
    }

    fn answered_as(&self, status: StatusCode, reason: &'static str, start: Instant) {
        if status.is_success() {
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                &self.model_label,
                self.endpoint,
                start.elapsed(),
            );
        } else {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                &self.model_label,
                self.endpoint,
                error_type_from_status(status),
                reason,
            );
        }
    }

    fn answered_typed(&self, response: &Response, start: Instant) {
        if response.status().is_success() {
            let duration = start.elapsed();
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                &self.model_label,
                self.endpoint,
                duration,
            );
        } else {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                &self.model_label,
                self.endpoint,
                error_type_for_response(response),
                error_reason_for_response(response),
            );
        }
    }

    fn into_owned(self) -> RouteOutcome<'static> {
        RouteOutcome {
            model_label: Cow::Owned(self.model_label.into_owned()),
            endpoint: self.endpoint,
        }
    }
}

fn worker_outcome(ledger: &AttemptLedger, worker: &dyn Worker, status: StatusCode) {
    ledger.record_outcome(worker, status.as_u16());
    worker_error(status);
}

fn worker_error(status: StatusCode) {
    if status.is_server_error() {
        Metrics::record_worker_error(
            metrics_labels::WORKER_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            error_type_from_status(status),
        );
    }
}

const STREAM_RELAY_BUFFER: usize = 32;
#[expect(
    clippy::too_many_arguments,
    reason = "the answer, its accounting and the request's end are passed separately"
)]
fn relay_transcription_stream(
    res: reqwest::Response,
    status: StatusCode,
    worker: &Arc<dyn Worker>,
    end: placement::RequestEnd,
    (load_guard, live_guard): (WorkerLoadGuard, Option<LiveGuard>),
    outcome: RouteOutcome<'_>,
    charges: Charges,
    start: Instant,
) -> Response {
    // Whisper backends may ignore `stream=true` and return a normal JSON body; do not relabel
    // non-SSE responses as SSE.
    let mut response_headers = header_utils::preserve_response_headers(res.headers());
    header_utils::insert_routed_worker_id(&mut response_headers, worker.redacted_url());
    let stream = res.bytes_stream();
    let (tx, rx) = mpsc::channel::<Result<Bytes, String>>(STREAM_RELAY_BUFFER);
    let worker_for_stream = worker.clone();
    let stream_header_status = status;
    let outcome = outcome.into_owned();
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
    )]
    tokio::spawn(placement::scope_relay_outcome(async move {
        let _live = live_guard;
        let mut stream = stream;
        let mut stream_failed = false;
        let mut client_disconnected = false;
        let client_gone = tx.closed();
        tokio::pin!(client_gone);
        loop {
            tokio::select! {
                chunk = stream.next() => match chunk {
                    // hyper's h2 server sends an empty chunk as an empty DATA frame, and h2 >=
                    // 0.4.16 clients close the connection with ENHANCE_YOUR_CALM after 100 of them;
                    // send none.
                    Some(Ok(bytes)) if bytes.is_empty() => {}
                    Some(Ok(bytes)) => {
                        if tx.send(Ok(bytes)).await.is_err() {
                            client_disconnected = true;
                            break;
                        }
                    }
                    Some(Err(e)) => {
                        stream_failure::cool_down_if_disconnected(&worker_for_stream, &e);
                        stream_failed = true;
                        charges.record_outcome(worker_for_stream.as_ref(), 502);
                        let _ = tx.send(Err(format!("Stream error: {}", cause(&e)))).await;
                        break;
                    }
                    None => break,
                },
                // Break so the reqwest stream drops, closing the upstream connection and letting
                // the engine abort generation.
                () = &mut client_gone => {
                    client_disconnected = true;
                    break;
                }
            }
        }
        let effective_status = if stream_failed {
            StatusCode::BAD_GATEWAY
        } else {
            charges.record_outcome(worker_for_stream.as_ref(), stream_header_status.as_u16());
            stream_header_status
        };
        worker_error(effective_status);
        if !(client_disconnected && stream_header_status.is_success()) {
            end.report(effective_status.as_u16(), || !stream_failed);
        }
        // A client disconnect gets no terminal router metric: it is neither a completed request nor
        // a router or worker failure.
        if client_disconnected {
            return;
        }
        outcome.answered(effective_status, start);
    }));
    // The load guard rides in the body's own stream: released when
    // the body is dropped, at its end or when the client leaves.
    let body = Body::from_stream(GuardedStream::new(ReceiverStream::new(rx), load_guard));
    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = response_headers;
    response
}

async fn buffer_transcription_response(
    res: reqwest::Response,
    status: StatusCode,
    placed: &placement::Placed,
    max_payload_size: usize,
    outcome: &RouteOutcome<'_>,
    ledger: &AttemptLedger,
    start: Instant,
) -> Response {
    let worker = placed.worker().as_ref();
    let response_headers = header_utils::preserve_response_headers(res.headers());
    let stream = res.bytes_stream().inspect(|item| {
        if let Err(e) = item {
            stream_failure::cool_down_if_disconnected(placed.worker(), e);
        }
    });
    let (mut response, reason, read) =
        match Router::read_worker_body_capped(stream, max_payload_size, worker.url()).await {
            Ok(body) => {
                let mut response = Response::new(Body::from(body));
                *response.status_mut() = status;
                *response.headers_mut() = response_headers;
                (response, error_reason_from_status(status), true)
            }
            Err(error_response) => {
                let reason = error_reason_for_response(&error_response);
                (error_response, reason, false)
            }
        };
    header_utils::insert_routed_worker_id(response.headers_mut(), worker.redacted_url());

    let final_status = response.status();
    worker_outcome(ledger, worker, final_status);
    placed.ended(final_status.as_u16(), || read || worker_answered(&response));
    outcome.answered_as(final_status, reason, start);

    response
}

/// The usual cause is a pooled connection the backend closed while idle, which never processed the
/// request, so one resend is safe for any route.
fn is_pre_response_transport_error(e: &reqwest::Error) -> bool {
    e.status().is_none()
        && !e.is_timeout()
        && !e.is_body()
        && !e.is_decode()
        && !e.is_builder()
        && !e.is_redirect()
}

/// hyper spawns each new pooled connection with `in_current_span()`, so a connection created under
/// a request span would enter it on every poll for its life; poll the send under no dispatcher.
pub(crate) async fn untraced<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    std::future::poll_fn(|cx| {
        tracing::dispatcher::with_default(&tracing::Dispatch::none(), || future.as_mut().poll(cx))
    })
    .await
}

pub(crate) async fn send_with_stale_conn_retry(
    builder: reqwest::RequestBuilder,
) -> Result<reqwest::Response, reqwest::Error> {
    send_with_stale_conn_retry_if(builder, || true).await
}

pub(crate) async fn send_with_stale_conn_retry_if(
    builder: reqwest::RequestBuilder,
    should_retry: impl FnOnce() -> bool,
) -> Result<reqwest::Response, reqwest::Error> {
    let retry = builder.try_clone();
    match untraced(builder.send()).await {
        Err(e) if is_pre_response_transport_error(&e) => match retry {
            Some(retry) if should_retry() => {
                Metrics::record_upstream_send_retry(metrics_labels::ROUTER_HTTP);
                untraced(retry.send()).await
            }
            _ => Err(e),
        },
        other => other,
    }
}

pub(super) fn convert_reqwest_error(e: reqwest::Error) -> Response {
    let message = cause(&e);

    if is_request_timeout(&e) {
        return request_timeout_response(message);
    }

    // reqwest files a request timeout under `Kind::Request`, so `is_request()` is true for it too:
    // the timeout and connect arms must be consulted before the generic request arm.
    let (status, code) = if let Some(upstream_status) = e.status() {
        (upstream_status, "call_upstream_status_error")
    } else if e.is_timeout() {
        (StatusCode::GATEWAY_TIMEOUT, "call_upstream_timeout")
    } else if e.is_connect() {
        (StatusCode::BAD_GATEWAY, "call_upstream_connection_failed")
    } else if e.is_builder() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_builder_error",
        )
    } else if e.is_request() {
        (StatusCode::BAD_GATEWAY, "call_upstream_request_error")
    } else if e.is_redirect() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_redirect_error",
        )
    } else if e.is_body() {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_body_error",
        )
    } else if e.is_decode() {
        (StatusCode::BAD_GATEWAY, "call_upstream_decode_error")
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "call_upstream_request_failed",
        )
    };

    error::create_error(status, code, message)
}

use async_trait::async_trait;

/// Whether a directly served model needs buffered Messages preparation under either its
/// configured ingress profile or its effective dispatch profile.
fn direct_model_mutates_messages(model_id: &str) -> bool {
    let configured = ProviderProfile::for_model(model_id);
    configured.mutates_messages()
        || configured
            .effective_dispatch_profile(model_id, None)
            .mutates_messages()
}

/// Whether the single served model of an unambiguous, unaliased worker mutates Messages bodies.
fn single_worker_mutates_messages(worker: &dyn Worker) -> bool {
    let mut card_mutates = None;
    let _ = worker.any_model(&mut |card| {
        card_mutates = Some(direct_model_mutates_messages(&card.id));
        true
    });
    card_mutates.unwrap_or_else(|| direct_model_mutates_messages(worker.model_id()))
}

fn kept_body_facts(workers: &[Arc<dyn Worker>]) -> Option<BodyFacts> {
    let mut mutates = false;
    for worker in workers {
        // The type of the object itself: `Worker::as_any` is a worker's own
        // answer, and one that wraps a built-in worker may give that one.
        let object: &dyn std::any::Any = &**worker;
        if !object.is::<BasicWorker>() {
            return None;
        }
        mutates |= worker.mutates_request();
    }
    Some(BodyFacts { mutates })
}

impl Router {
    fn request_body_path(&self, headers: &HeaderMap, wasm_request_hooks: bool) -> BodyPath {
        let (generation, held_back_edit) = self.worker_registry.fleet_and_held_back_body_edit();
        let kept = generation.body_facts(kept_body_facts);
        let live = || generation.pool(RoutingPool::HttpRegular);
        let copying = self
            .policy_registry
            .copies
            .get()
            .is_some_and(|c| c.is_active());
        decide_body_path(&BodyPathInputs {
            routing_key_override: self.policy_registry.routing_key_override_enabled(),
            policy_needs_text: self
                .policy_registry
                .any_policy_needs_request_body(Some(headers)),
            // A worker knows a model's canonical id alone, and only a body
            // read here has an alias in it rewritten to that id.
            model_ambiguous: self.model_ambiguous(&generation),
            worker_mutates_body: held_back_edit
                || match kept {
                    Some(facts) => facts.mutates,
                    None => live().iter().any(|worker| worker.mutates_request()),
                },
            wasm_request_hooks,
            content_length: header_utils::content_length(Some(headers)).map(|len| len as u64),
            // The model sits inside the unread body, so any per-model retry override that still
            // allows retries counts as retries-enabled.
            // A `shadow`'s copy needs the whole body, as a retry does.
            retries_enabled: copying
                || self.retry_config.max_retries > 1
                || self
                    .worker_registry
                    .any_model_retry_override_enables_retries(),
            max_buffered_request_bytes: self.max_buffered_request_bytes,
            tenant_rate_limited: self.rate_limit_manager.is_some(),
            message_thread: header_utils::anthropic_beta_named(headers, "message-threads"),
        })
    }

    /// `fleet` answers for its own models and aliases, so no publication falls between the two;
    /// `model_count` adds a model that a batch holds back.
    fn model_ambiguous(&self, fleet: &ModelWorkerSnapshot) -> bool {
        let several = fleet.routing().several_models() || self.worker_registry.model_count() > 1;
        several || fleet.aliased()
    }

    fn worker_of_the_served_model(&self) -> Result<Arc<dyn Worker>, &'static str> {
        let fleet = self.worker_registry.global_generation();
        if fleet.routing().several_models() {
            return Err(REASON_MODEL_AMBIGUOUS);
        }
        let first = fleet.pool(RoutingPool::HttpRegular).first().cloned();
        first.ok_or(REASON_NO_AVAILABLE_WORKER)
    }

    /// `None` under a spec with a limit of tokens, whose requests are not streamed: such a limit
    /// charges the size of a body this road does not read.
    #[inline]
    fn streamed_caller(&self, req: &Request<Body>) -> Option<placement::Stated> {
        let caller = || req.extensions().get::<TenantRequestMeta>();
        let callers = self.policy_registry.callers();
        callers.states_unread(placement::Stated::nothing(), caller)
    }

    pub(crate) async fn route_streaming_request(
        &self,
        mut req: Request<Body>,
        route: &'static str,
        wasm_request_hooks: bool,
    ) -> Result<Response, Request<Body>> {
        let stream_reason = match self.request_body_path(req.headers(), wasm_request_hooks) {
            BodyPath::Buffer(reason) => {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
                return Err(req);
            }
            BodyPath::Stream(reason) => reason,
        };
        // Only the extractor decodes a `gzip` body, so such a request goes back for the buffered
        // path.
        if openai_protocol::validated::under_gzip_alone(&req) {
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_CONTENT_ENCODING);
            return Err(req);
        }
        // A streamed request reaches no handler or extractor, so the Messages version check is made
        // here, and a Messages profile that mutates bodies goes back to the buffered path.
        if route == "/v1/messages" {
            if let Err(refused) = MessagesHeaders::check_version(req.headers()) {
                return Ok(refused);
            }
            let (fleet, held_back) = self.worker_registry.fleet_and_held_back_body_edit();
            let reason = if held_back {
                Some(REASON_WORKER_MUTATES_BODY)
            } else if self.model_ambiguous(&fleet) {
                Some(REASON_MODEL_AMBIGUOUS)
            } else if fleet
                .pool(RoutingPool::HttpRegular)
                .first()
                .is_some_and(|w| single_worker_mutates_messages(w.as_ref()))
            {
                Some(REASON_MESSAGES_PROFILE)
            } else {
                None
            };
            if let Some(reason) = reason {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
                return Err(req);
            }
        }
        let model_id = UNKNOWN_MODEL_ID;
        // Streamed requests have no rid key and no cache namespace: a request that needs
        // partitioned affinity must take the buffered path.
        let hinted_tokens = header_utils::parse_routing_tokens_hint(Some(req.headers()));
        let inputs = PlacementInputs {
            tokens: hinted_tokens.as_deref(),
            headers: Some(req.headers()),
            ..Default::default()
        };
        let scope = scope_of_extensions(req.extensions());
        let stated = placement::Stated::nothing;
        let own = placement::OwnPlacer(self.policy_registry.engine());
        let mut served = model_id;
        let mut waited = false;
        let mut live_guard = None;
        let named_by;
        let paid_admission = OnceLock::new();
        let selected = if own.0.is_none() {
            let selected = self.select_worker_for_model(own, model_id, inputs, scope, stated);
            selected.map_err(|_| None)
        } else {
            let Some(stated) = self.streamed_caller(&req) else {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_POLICY_NEEDS_TEXT);
                return Err(req);
            };
            named_by = self.worker_of_the_served_model();
            let named = match named_by.as_deref() {
                Ok(named) => named,
                Err(&reason) => {
                    Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
                    return Err(req);
                }
            };
            served = named.model_id();
            let decider = own.decider(&self.policy_registry);
            let mut hold = placement::RequestHold::default();
            let mut stated = stated;
            loop {
                live_guard = self.policy_registry.copies.get().map(|c| c.enter_live());
                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    paid_admission_kept: Some(&paid_admission),
                    ..inputs
                };
                let selected = match &decider {
                    placement::Decider::Here(own) => {
                        self.select_worker_for_model(*own, served, inputs, scope, move || stated)
                    }
                    placement::Decider::Controller(asking) => {
                        let ask = self.ask_worker(asking, served, &inputs, scope, stated);
                        let asked = ask.await;
                        let stated = || self.streamed_caller(&req).unwrap_or(stated);
                        self.select_asked_worker_for_model(
                            asking, asked, served, inputs, scope, stated,
                        )
                    }
                };
                let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                    break selected.map_err(|miss| {
                        let shed = miss.is_shed();
                        (waited || shed || miss.is_typed())
                            .then(|| self.selection_refusal(served, served, scope, miss))
                    });
                };
                drop(selected);
                drop(live_guard.take());
                hold = match turn.await {
                    Ok(hold) => hold,
                    Err(refusal) => break Err(Some(SelectionRefusal::Ready(refusal))),
                };
                waited = true;
                stated = self.streamed_caller(&req).unwrap_or(stated);
            }
        };
        let paid = paid_admission.into_inner();
        let of_model = !waited && matches!(selected, Err(Some(SelectionRefusal::OfModel(_))));
        let ambiguous = {
            let (fleet, held_back) = self.worker_registry.fleet_and_held_back_body_edit();
            held_back || self.model_ambiguous(&fleet)
        };
        use HandedBackOutcome as Out;
        if of_model || ambiguous {
            let reason = if of_model {
                REASON_NO_AVAILABLE_WORKER
            } else {
                REASON_MODEL_AMBIGUOUS
            };
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
            match selected {
                Ok(placed) if self.can_carry_placement(own, &placed) => {
                    HandedBack::carry(&mut req, served, Out::Placed(placed, live_guard), paid);
                }
                Err(Some(refusal)) => {
                    HandedBack::carry(&mut req, served, Out::Refusal(refusal), paid);
                }
                Ok(_) | Err(None) => HandedBack::carry_paid(&mut req, served, paid),
            }
            return Err(req);
        }
        let placed = match selected {
            Ok(placed) => placed,
            Err(Some(refusal)) => {
                let refusal = self.selection_answer(STREAMED_SITE, served, refusal);
                return Ok(self.refused_unread(route, stream_reason, refusal));
            }
            Err(None) => {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_NO_AVAILABLE_WORKER);
                HandedBack::carry_paid(&mut req, served, paid);
                return Err(req);
            }
        };
        if self.igw_external(placed.worker().as_ref()) {
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, REASON_MODEL_SELECTION);
            drop(placed);
            HandedBack::carry_paid(&mut req, served, paid);
            return Err(req);
        }
        let worker = placed.worker();
        let buffer_reason = if worker.mutates_request() {
            Some(REASON_WORKER_MUTATES_BODY)
        } else if route == "/v1/messages" && single_worker_mutates_messages(worker.as_ref()) {
            Some(REASON_MESSAGES_PROFILE)
        } else {
            None
        };
        if let Some(reason) = buffer_reason {
            Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
            if self.can_carry_placement(own, &placed) {
                HandedBack::carry(&mut req, served, Out::Placed(placed, live_guard), paid);
            } else {
                HandedBack::carry_paid(&mut req, served, paid);
            }
            return Err(req);
        }
        let shedding = self.policy_registry.dispatch_shed(&self.worker_registry);
        if let Some(shed) = overload::shed_if_worker_overloaded(worker.as_ref(), served, shedding) {
            let shed = self.report_refusal(STREAMED_SITE, served, shed);
            return Ok(self.refused_unread(route, stream_reason, shed));
        }
        Metrics::record_request_body_path(BODY_PATH_STREAMED, stream_reason);

        let start = Instant::now();
        let endpoint = route_to_endpoint(route);
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            model_id,
            endpoint,
            "false",
        );

        // As in `route_typed_request_once`, the guard drops behind the breaker's charge.
        let key = self.policy_registry.sticky_header_key(Some(req.headers()));
        let mut g = Some(placed.guard_keeping_end(key));
        events::RequestSentEvent {
            url: worker.redacted_url(),
        }
        .emit();

        let (parts, body) = req.into_parts();
        let scope = scope_of_extensions(&parts.extensions);
        let usage_model_label = self.worker_registry.metric_model_label(worker.model_id());
        let usage_target = self.usage_target(
            parts.extensions.get::<TenantRequestMeta>(),
            usage_model_label,
            route,
            endpoint,
        );
        let mut headers_with_trace = parts.headers;
        inject_trace_context_http(&mut headers_with_trace);

        let mut source = RelaySource::new(model_id, route, Arc::clone(worker));
        source.live = live_guard;
        let mut response = self
            .send_streamed_request(
                &headers_with_trace,
                body,
                route,
                usage_target,
                source,
                (&mut g, placed.take_count()),
                scope,
            )
            .await;
        InterruptedUsage::record_final(&mut response);
        placement::insert_issued_session(response.headers_mut(), &placed);

        events::RequestReceivedEvent {}.emit();
        let status = response.status();
        let error_code = extract_error_code_from_response(&response);
        // These three codes are the client's own faults: no worker answered, so they are neither
        // the worker's outcome nor the router's error.
        let client_body_fault = matches!(
            error_code,
            REQUEST_BODY_STALLED | REQUEST_BODY_TOO_LARGE | STREAMED_BODY_ABORTED
        );
        if !client_body_fault {
            if !head_success_recorded(&response) {
                worker.record_outcome(status.as_u16());
                placed.ended(status.as_u16(), || worker_answered(&response));
            }
            if status.is_server_error() {
                Metrics::record_worker_error(
                    metrics_labels::WORKER_REGULAR,
                    metrics_labels::CONNECTION_HTTP,
                    error_type_from_status(status),
                );
            }
        }
        Metrics::record_router_upstream_response(
            metrics_labels::ROUTER_HTTP,
            status.as_u16(),
            error_code,
        );
        if status.is_success() {
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                model_id,
                endpoint,
                start.elapsed(),
            );
        } else if !client_body_fault {
            Metrics::record_router_error(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                model_id,
                endpoint,
                error_type_from_status(status),
                error_reason_from_status(status),
            );
        }
        Ok(response)
    }
}

/// State of [`StreamBodyLayer`]: the app-level router handle (the manager in production, a concrete
/// router in tests) and the app context carrying the WASM manager.
#[derive(Clone)]
pub struct StreamBodyState {
    router: Arc<dyn RouterTrait>,
    context: Arc<AppContext>,
}

impl StreamBodyState {
    pub fn new(router: Arc<dyn RouterTrait>, context: Arc<AppContext>) -> Self {
        Self { router, context }
    }

    /// A route layer that streams a request's body to a router able to forward it, and hands every
    /// other request to the route unchanged.
    pub fn layer(self) -> StreamBodyLayer {
        StreamBodyLayer { state: self }
    }

    /// A manager error counts as present: never stream past a hook we could not enumerate.
    fn wasm_request_hooks(&self) -> bool {
        self.context.router_config.enable_wasm
            && self.context.wasm_manager.as_ref().is_some_and(|manager| {
                manager
                    .get_modules_by_attach_point(WasmModuleAttachPoint::Middleware(
                        MiddlewareAttachPoint::OnRequest,
                    ))
                    .map_or(true, |modules| !modules.is_empty())
            })
    }

    fn forward_capable_router(&self, route: &str) -> Result<Arc<dyn RouterTrait>, &'static str> {
        let resolved = match self.router.as_any().downcast_ref::<Gateway>() {
            Some(manager) => manager.forward_capable_router(route)?,
            None => {
                if let BodyPolicy::MustBuffer(reason) = self.router.request_body_policy() {
                    return Err(reason);
                }
                Arc::clone(&self.router)
            }
        };
        if resolved.as_any().downcast_ref::<Router>().is_none() {
            return Err(REASON_MODEL_SELECTION);
        }
        Ok(resolved)
    }
}

fn streamable_route(path: &str) -> Option<&'static str> {
    Some(match path {
        "/generate" => "/generate",
        "/v1/chat/completions" => "/v1/chat/completions",
        "/v1/completions" => "/v1/completions",
        "/v1/messages" => "/v1/messages",
        "/v1/embeddings" => "/v1/embeddings",
        "/v1/classify" => "/v1/classify",
        _ => return None,
    })
}

#[derive(Clone)]
pub struct StreamBodyLayer {
    state: StreamBodyState,
}

impl<S> Layer<S> for StreamBodyLayer {
    type Service = StreamBodyService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        StreamBodyService {
            inner,
            state: self.state.clone(),
        }
    }
}

/// Must sit inside the admission layer: a streamed request it answers never reaches the route, yet
/// holds a permit and races the preemption token.
#[derive(Clone)]
pub struct StreamBodyService<S> {
    inner: S,
    state: StreamBodyState,
}

impl<S> Service<Request<Body>> for StreamBodyService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<S::Future, BoxFuture<'static, Result<Response, Infallible>>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request<Body>) -> Self::Future {
        let Some(route) = streamable_route(req.uri().path()) else {
            return Either::Left(self.inner.call(req));
        };
        let resolved = match self.state.forward_capable_router(route) {
            Ok(resolved) => resolved,
            Err(reason) => {
                Metrics::record_request_body_path(BODY_PATH_BUFFERED, reason);
                return Either::Left(self.inner.call(req));
            }
        };
        let wasm_request_hooks = self.state.wasm_request_hooks();
        let context = Arc::clone(&self.state.context);
        let cancel = PreemptionGuard::from_extensions(req.extensions());
        // The route service a declined request is handed to is the one that
        // reported ready, as tower's contract has it; the clone stays here.
        let clone = self.inner.clone();
        let inner = std::mem::replace(&mut self.inner, clone);
        Either::Right(Box::pin(async move {
            let response = cancel
                .guard(async move {
                    let Some(http) = resolved.as_any().downcast_ref::<Router>() else {
                        return route_request(inner, req).await;
                    };
                    match placement::watched_result(
                        &context.policy_registry,
                        http.route_streaming_request(req, route, wasm_request_hooks),
                    )
                    .await
                    {
                        Ok(response) => response,
                        Err(req) => {
                            let carried = HandedBack::state_of(&req);
                            watch_handed_back(carried, route_request(inner, req)).await
                        }
                    }
                })
                .await;
            Ok(response)
        }))
    }
}

async fn watch_handed_back<W: Future<Output = Response>>(
    carried: Option<Arc<parking_lot::Mutex<HandedBackState>>>,
    work: W,
) -> Response {
    let Some(state) = carried else {
        return work.await;
    };
    let mut work = std::pin::pin!(work);
    let (response, wait) = std::future::poll_fn(|cx| {
        let polled = work.as_mut().poll(cx);
        let wait = state.lock().preemptible.take();
        let put_out = wait
            .as_ref()
            .and_then(|w| placement::poll_preemptible(w, cx));
        match (put_out, polled) {
            (Some(answer), Poll::Pending) => {
                let mut guard = state.lock();
                if matches!(guard.outcome, Some(HandedBackOutcome::Placed(..))) {
                    let old = guard.outcome.replace(HandedBackOutcome::PutOut(answer));
                    drop(guard);
                    drop((old, wait));
                    Poll::Pending
                } else {
                    let outcome = guard.outcome.take();
                    drop(guard);
                    drop((outcome, wait));
                    Poll::Ready((answer, None))
                }
            }
            (Some(answer), Poll::Ready(response)) => {
                let outcome = state.lock().outcome.take();
                let provisional = matches!(outcome, Some(HandedBackOutcome::Placed(..)));
                drop((outcome, wait));
                Poll::Ready((if provisional { response } else { answer }, None))
            }
            (None, Poll::Ready(response)) => {
                let outcome = state.lock().outcome.take();
                let wait = match (outcome, wait) {
                    (None, Some(wait)) => Some(wait),
                    _ => None,
                };
                Poll::Ready((response, wait))
            }
            (None, Poll::Pending) => {
                if let Some(wait) = wait {
                    state.lock().preemptible = Some(wait);
                }
                Poll::Pending
            }
        }
    })
    .await;
    match wait {
        Some(wait) => placement::await_first_frame(response, wait).await,
        None => response,
    }
}

async fn route_request<S>(mut route: S, req: Request<Body>) -> Response
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    let Ok(response) = route.call(req).await;
    response
}

impl Router {
    /// Returns `validation` when a selection candidate exists, else reports the pool refusal and
    /// records route metrics for either outcome.
    fn early_refusal(
        &self,
        route: &'static str,
        served: &str,
        stream: bool,
        tenant_meta: &TenantRequestMeta,
        validation: Response,
    ) -> Response {
        let scope = scope_of_meta(Some(tenant_meta));
        let response = if self.has_selection_candidates(served, scope) {
            validation
        } else {
            self.report_refusal(
                "Router::route_typed_request",
                served,
                placement_response(served, scope, PlacementFailure::NoCandidates),
            )
        };
        self.begin_route(route, served, stream)
            .answered_typed(&response, Instant::now());
        response
    }
}

#[async_trait]
impl RouterTrait for Router {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn request_body_policy(&self) -> BodyPolicy {
        BodyPolicy::ForwardCapable
    }

    async fn health_generate(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "health_generate").await
    }

    async fn get_server_info(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "get_server_info").await
    }

    async fn get_model_info(&self, req: Request<Body>) -> Response {
        self.proxy_get_request(req, "get_model_info").await
    }

    async fn route_generate(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        self.route_typed_request(headers, Some(tenant_meta), body, "/generate", model_id)
            .await
    }

    async fn route_chat(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        let model = ResolvedModel::new(&self.worker_registry, model_id);
        let mut body = Arc::unwrap_or_clone(body);
        if let Err(validation) = model.prepare_chat(&mut body) {
            // A valid buffered request must reach carried_handback, even if its pool emptied.
            return self.early_refusal(
                "/v1/chat/completions",
                model.id(),
                body.stream,
                tenant_meta,
                validation,
            );
        }
        self.route_resolved_request(
            headers,
            Some(tenant_meta),
            Some(tenant_meta),
            body,
            "/v1/chat/completions",
            model,
        )
        .await
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: Arc<CreateMessageRequest>,
        model_id: &str,
    ) -> Response {
        if let Some(refused) = super::refuse_max_tokens_zero(body.max_tokens) {
            return refused;
        }
        let model = ResolvedModel::new(&self.worker_registry, model_id);
        let mut body = Arc::unwrap_or_clone(body);
        if let Err(validation) = model.prepare_messages(
            &self.worker_registry,
            &mut body,
            header_utils::messages_betas(headers),
        ) {
            return self.early_refusal(
                "/v1/messages",
                model.id(),
                body.is_stream(),
                tenant_meta,
                validation,
            );
        }
        self.route_resolved_request(
            headers,
            Some(tenant_meta),
            Some(tenant_meta),
            body,
            "/v1/messages",
            model,
        )
        .await
    }

    async fn route_messages_count_tokens(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: CountMessageTokensRequest,
        model_id: &str,
    ) -> Response {
        let route = "/v1/messages/count_tokens";
        let model = ResolvedModel::new(&self.worker_registry, model_id);
        if let Err(validation) =
            model.prepare_messages_count_tokens(&self.worker_registry, &mut body)
        {
            return self.early_refusal(route, model.id(), false, tenant_meta, validation);
        }
        self.route_resolved_request(headers, None, Some(tenant_meta), body, route, model)
            .await
    }

    async fn route_completion(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CompletionRequest,
        model_id: &str,
    ) -> Response {
        self.route_typed_request(
            headers,
            Some(tenant_meta),
            body,
            "/v1/completions",
            model_id,
        )
        .await
    }

    async fn route_responses(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        mut body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        if let Err(response) = lower_responses_request_for_local_backend(&mut body) {
            return response;
        }
        self.route_typed_request(headers, Some(tenant_meta), body, "/v1/responses", model_id)
            .await
    }

    async fn cancel_response(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        response_id: &str,
    ) -> Response {
        // A URL reads `.` and `..` as steps of the path, percent-coded or
        // not, so neither can be a segment: no worker is asked for them.
        if matches!(response_id, "." | "..") {
            return error::not_found(
                "response_not_found",
                format!("Response with id '{response_id}' not found"),
            );
        }
        // The form encoder writes a space as `+`, which a path reads as a plus.
        let id = url::form_urlencoded::byte_serialize(response_id.as_bytes())
            .collect::<String>()
            .replace('+', "%20");
        let endpoint = format!("v1/responses/{id}/cancel");
        self.route_simple_request(
            headers,
            scope_of_meta(Some(tenant_meta)),
            &endpoint,
            Method::POST,
        )
        .await
    }

    async fn route_embeddings(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: EmbeddingRequest,
        model_id: &str,
    ) -> Response {
        self.route_typed_request(headers, Some(tenant_meta), body, "/v1/embeddings", model_id)
            .await
    }

    async fn route_classify(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: ClassifyRequest,
        model_id: &str,
    ) -> Response {
        self.route_typed_request(headers, Some(tenant_meta), body, "/v1/classify", model_id)
            .await
    }

    async fn route_decisions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: DecisionsRequest,
        model_id: &str,
    ) -> Response {
        let route = "/v1/decisions";
        self.route_typed_request_of(headers, None, Some(tenant_meta), body, route, model_id)
            .await
    }

    async fn route_systemone(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: SystemOneRequest,
        model_id: &str,
    ) -> Response {
        if model_id == UNKNOWN_MODEL_ID
            || self
                .worker_registry
                .resolve_model_alias(model_id)
                .as_deref()
                == Some(UNKNOWN_MODEL_ID)
        {
            return error::model_not_found(model_id);
        }
        let route = "/v1/systemone";
        self.route_typed_request_of(headers, None, Some(tenant_meta), body, route, model_id)
            .await
    }

    async fn route_audio_transcriptions(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: &TranscriptionRequest,
        audio: AudioFile,
        model_id: &str,
    ) -> Response {
        self.route_multipart_transcription(
            headers,
            Some(tenant_meta),
            body,
            audio,
            "/v1/audio/transcriptions",
            model_id,
        )
        .await
    }

    async fn route_rerank(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: RerankRequest,
        model_id: &str,
    ) -> Response {
        let canonical_model = self.worker_registry.resolve_model_alias(model_id);
        let response_spec = RerankResponseSpec::from(&body);
        let caller = Some(tenant_meta);
        let response = self
            .route_typed_request_of(headers, None, caller, body, "/v1/rerank", model_id)
            .await;
        if response.status().is_success() {
            Self::build_rerank_response(
                response_spec,
                canonical_model.as_deref(),
                response,
                self.max_payload_size,
            )
            .await
        } else {
            response
        }
    }

    async fn route_realtime_session(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeSessionCreateRequest,
    ) -> Response {
        self.route_realtime_rest(
            headers,
            caller,
            body,
            "/v1/realtime/sessions",
            metrics_labels::ENDPOINT_REALTIME_SESSIONS,
        )
        .await
    }

    async fn route_realtime_client_secret(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeClientSecretCreateRequest,
    ) -> Response {
        self.route_realtime_rest(
            headers,
            caller,
            body,
            "/v1/realtime/client_secrets",
            metrics_labels::ENDPOINT_REALTIME_CLIENT_SECRETS,
        )
        .await
    }

    async fn route_realtime_transcription_session(
        &self,
        headers: Option<&HeaderMap>,
        caller: Option<&TenantRequestMeta>,
        body: &RealtimeTranscriptionSessionCreateRequest,
    ) -> Response {
        self.route_realtime_rest(
            headers,
            caller,
            body,
            "/v1/realtime/transcription_sessions",
            metrics_labels::ENDPOINT_REALTIME_TRANSCRIPTION,
        )
        .await
    }

    async fn route_realtime_ws(&self, req: Request<Body>, model: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_route_unsupported(format!(
                "Realtime WebSocket is not supported for InferencePool {scope}"
            ));
        }
        let (parts, _body) = req.into_parts();

        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_WEBSOCKET,
            self.worker_registry.metric_model_label(model),
            metrics_labels::ENDPOINT_REALTIME,
            "false",
        );

        let auth_header = header_utils::extract_auth_header(Some(&parts.headers), None);
        let caller = || parts.extensions.get::<TenantRequestMeta>();
        let worker = self
            .select_realtime_worker(model, Some(&parts.headers), caller)
            .await;

        handle_realtime_ws(
            RealtimeLabels::HTTP,
            parts,
            model.to_owned(),
            worker,
            auth_header,
            Arc::clone(&self.realtime_registry),
        )
        .await
    }

    async fn route_realtime_webrtc(&self, req: Request<Body>, model: &str) -> Response {
        if let Some(scope) = scope_of_extensions(req.extensions()) {
            return pool_route_unsupported(format!(
                "Realtime WebRTC is not supported for InferencePool {scope}"
            ));
        }
        let (parts, body) = req.into_parts();
        let body = match to_bytes(body, WEBRTC_REQUEST_BODY_LIMIT).await {
            Ok(b) => b,
            Err(e) => {
                if e.source()
                    .and_then(|s| s.downcast_ref::<http_body_util::LengthLimitError>())
                    .is_some()
                {
                    return StatusCode::PAYLOAD_TOO_LARGE.into_response();
                }
                return error::bad_request("invalid_body", format!("Failed to read body: {e}"));
            }
        };

        let parsed = match webrtc::parse_webrtc_request(&parts, &body, model).await {
            Ok(p) => p,
            Err(resp) => return resp,
        };

        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_WEBRTC,
            self.worker_registry.metric_model_label(&parsed.model),
            metrics_labels::ENDPOINT_REALTIME,
            "false",
        );

        let auth_header = header_utils::extract_auth_header(Some(&parts.headers), None);
        let caller = || parts.extensions.get::<TenantRequestMeta>();
        let worker = self
            .select_realtime_worker(&parsed.model, Some(&parts.headers), caller)
            .await;

        let bind_addr = self
            .webrtc_bind_addr
            .unwrap_or_else(|| std::net::Ipv4Addr::UNSPECIFIED.into());

        handle_realtime_webrtc(
            RealtimeLabels::HTTP,
            parts.headers,
            parsed,
            worker,
            auth_header,
            bind_addr,
            self.webrtc_stun_server.clone(),
            Arc::clone(&self.realtime_registry),
        )
        .await
    }

    fn router_type(&self) -> &'static str {
        "regular"
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/body_sizes.rs"]
pub(super) mod body_sizes;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/callers.rs"]
mod callers;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/counted_at_send.rs"]
mod counted_at_send;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/transport_cooldown.rs"]
mod transport_cooldown;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/holds.rs"]
mod holds;

#[cfg(all(test, feature = "gateway-api"))]
#[path = "../../../tests/unit/routers/http/router/inference_pool.rs"]
mod inference_pool;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/overload_sheds.rs"]
mod overload_sheds;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/realtime_sessions.rs"]
mod realtime_sessions;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/realtime_under_controller.rs"]
mod realtime_under_controller;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/answer_times.rs"]
mod answer_times;

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/usage_frame.rs"]
pub(super) mod usage_frame;

#[cfg(test)]
mod tests {
    use std::{
        net::SocketAddr,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering},
            mpsc as thread_mpsc,
        },
    };

    use axum::http::header::{CONTENT_LENGTH, RETRY_AFTER};
    use openai_protocol::{model_card::ModelCard, rerank::RerankResult};
    use serde_json::{json, Value};
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{
            circuit_breaker::{CircuitBreakerConfig, CircuitState},
            resilience::ResolvedResilience,
        },
        identity::{basic::WorkerMetadata, error::WorkerResult},
        test_support::{no_health_check, RefusedAddress},
    };

    use super::*;
    use crate::{
        app_context::testing::create_test_app_context,
        config::{
            types::{PolicyConfig, RoutingKeyOverrideConfig},
            RouterConfig,
        },
        middleware::ReportedRefusal,
        observability::logging::test_support::{test_subscriber, RefusalLineCounter},
        routers::{
            common::{
                body_policy::{
                    REASON_MESSAGE_THREAD, REASON_NO_CONTENT_LENGTH, REASON_POLICY_NEEDS_TEXT,
                    REASON_RETRYABLE, REASON_RETRY_FORFEITED, REASON_ROUTING_KEY_OVERRIDE,
                    REASON_WASM_REQUEST_HOOK,
                },
                place_request::callers::limiting_tokens_on,
                placement::{
                    hold::placing_by,
                    tests::{engine_on, engine_registry, hearing_engine_on, placing, Refusing},
                },
                request_lease::test_probe::{spawn_release_gated_stub, DropProbeRequest},
                test_support::fast_retry_config,
            },
            grpc::backend_client::BasicWorkerBuilder,
            http::test_support,
        },
        server::{http_client, http_client_builder},
        tenant::TenantKey,
    };

    mod tenant_token_metrics;
    mod transcription;

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server task; lives no longer than the test"
    )]
    async fn flaky_upstream(kill_first: usize) -> (SocketAddr, Arc<AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_clone = Arc::clone(&accepted);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let n = accepted_clone.fetch_add(1, AtomicOrdering::SeqCst);
                if n < kill_first {
                    drop(sock);
                    continue;
                }
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok")
                    .await;
            }
        });
        (addr, accepted)
    }

    #[tokio::test]
    async fn stale_conn_retry_recovers_on_second_connection() {
        let (addr, accepted) = flaky_upstream(1).await;
        let client = http_client();
        let builder = client.post(format!("http://{addr}/generate")).body("{}");

        let res = send_with_stale_conn_retry(builder).await.unwrap();
        assert_eq!(res.status().as_u16(), 200);
        assert_eq!(accepted.load(AtomicOrdering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stale_conn_retry_is_bounded_to_one() {
        let (addr, accepted) = flaky_upstream(usize::MAX).await;
        let client = http_client();
        let builder = client.post(format!("http://{addr}/generate")).body("{}");

        let err = send_with_stale_conn_retry(builder).await.unwrap_err();
        assert!(is_pre_response_transport_error(&err));
        assert_eq!(accepted.load(AtomicOrdering::SeqCst), 2);
    }

    #[tokio::test]
    async fn stale_conn_retry_skips_unclonable_bodies() {
        let (addr, accepted) = flaky_upstream(usize::MAX).await;
        let client = http_client();
        let stream_body = reqwest::Body::wrap_stream(stream::once(async {
            Ok::<_, std::io::Error>(Bytes::from_static(b"{}"))
        }));
        let builder = client
            .post(format!("http://{addr}/generate"))
            .body(stream_body);

        send_with_stale_conn_retry(builder).await.unwrap_err();
        assert_eq!(accepted.load(AtomicOrdering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_transcription_is_sent_once_more_when_its_connection_closes_unanswered() {
        let (addr, accepted) = flaky_upstream(1).await;
        let mut router = breaker_router(&[&format!("http://{addr}")], fast_retry_config(1), 1);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64; // the edge: held
        let worker = router.worker_registry.get_all().remove(0);
        let body = TranscriptionRequest {
            model: "m".to_string(),
            ..Default::default()
        };
        let audio = AudioFile {
            bytes: Bytes::from_static(b"RIFF-clip"),
            file_name: "clip.wav".to_string(),
            content_type: Some("audio/wav".to_string()),
        };

        let response = router
            .route_multipart_transcription(
                None,
                None,
                &body,
                audio,
                "/v1/audio/transcriptions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            accepted.load(AtomicOrdering::SeqCst),
            2,
            "one send and one resend reach the worker"
        );
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    }

    async fn transcribe_clip(router: &Router) -> Response {
        transcribe_clip_as(router, false).await
    }

    async fn transcribe_clip_as(router: &Router, stream: bool) -> Response {
        let body = TranscriptionRequest {
            model: "m".to_string(),
            stream: stream.then_some(true),
            ..Default::default()
        };
        let audio = AudioFile {
            bytes: Bytes::from_static(b"RIFF-clip"),
            file_name: "clip.wav".to_string(),
            content_type: Some("audio/wav".to_string()),
        };
        router
            .route_multipart_transcription(
                None,
                None,
                &body,
                audio,
                "/v1/audio/transcriptions",
                UNKNOWN_MODEL_ID,
            )
            .await
    }

    #[tokio::test]
    async fn a_transcription_moves_to_another_worker_behind_a_retryable_answer() {
        let route = ["/v1/audio/transcriptions"];
        let (failing, failed) =
            fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let (serving, served) = fixed_status_upstream(&route, StatusCode::OK).await;
        let mut router = breaker_router(&[&failing, &serving], fast_retry_config(3), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;

        for _ in 0..2 {
            assert_eq!(transcribe_clip(&router).await.status(), StatusCode::OK);
        }

        assert_eq!(served.load(AtomicOrdering::SeqCst), 2);
        assert!(
            failed.load(AtomicOrdering::SeqCst) >= 1,
            "the failing worker was asked first at least once"
        );
    }

    #[tokio::test]
    async fn a_transcription_moves_to_another_worker_behind_a_failed_send() {
        let (dead, refused) = flaky_upstream(usize::MAX).await;
        let (live, _) = flaky_upstream(0).await;
        let mut router = breaker_router(
            &[&format!("http://{dead}"), &format!("http://{live}")],
            fast_retry_config(3),
            5,
        );
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;

        for _ in 0..2 {
            assert_eq!(transcribe_clip(&router).await.status(), StatusCode::OK);
        }

        assert!(
            refused.load(AtomicOrdering::SeqCst) >= 2,
            "the dead worker took a send and its resend at least once"
        );
    }

    #[tokio::test]
    async fn a_transcription_out_of_attempts_is_answered_by_its_last_worker() {
        let route = ["/v1/audio/transcriptions"];
        let (first, first_hits) =
            fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let (second, second_hits) =
            fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let mut router = breaker_router(&[&first, &second], fast_retry_config(2), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("upstream failed"));
        assert_eq!(first_hits.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(second_hits.load(AtomicOrdering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_transcription_larger_than_the_retry_buffer_stays_with_its_worker() {
        let route = ["/v1/audio/transcriptions"];
        let (failing, failed) =
            fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let (serving, served) = fixed_status_upstream(&route, StatusCode::OK).await;
        let mut router = breaker_router(&[&failing, &serving], fast_retry_config(3), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64 - 1;

        let mut statuses = Vec::new();
        for _ in 0..2 {
            statuses.push(transcribe_clip(&router).await.status());
        }
        statuses.sort();

        assert_eq!(
            statuses,
            [StatusCode::OK, StatusCode::SERVICE_UNAVAILABLE],
            "the rotation names each worker once and each answer stands"
        );
        assert_eq!(failed.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(served.load(AtomicOrdering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_transcription_charges_its_worker_one_failure_a_request() {
        let route = ["/v1/audio/transcriptions"];
        let (url, hits) = fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let mut router = breaker_router(&[&url], fast_retry_config(3), 2);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let worker = router.worker_registry.get_all().remove(0);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            String::from_utf8_lossy(&body).contains("upstream failed"),
            "the third attempt reaches the worker and its answer is relayed"
        );
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 3);
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Closed,
            "one failed request is one failure, under the threshold of two"
        );

        transcribe_clip(&router).await;
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Open,
            "the second failed request reaches the threshold"
        );
    }

    #[tokio::test]
    async fn a_streamed_transcription_charges_its_worker_one_failure_a_request() {
        let route = ["/v1/audio/transcriptions"];
        let (url, hits) = fixed_status_upstream(&route, StatusCode::SERVICE_UNAVAILABLE).await;
        let mut router = breaker_router(&[&url], fast_retry_config(3), 2);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let worker = router.worker_registry.get_all().remove(0);

        let response = transcribe_clip_as(&router, true).await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("upstream failed"));
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 3);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    }

    #[tokio::test]
    async fn a_transcription_whose_sends_fail_charges_its_worker_one_failure() {
        let (dead, accepted) = flaky_upstream(usize::MAX).await;
        let mut router = breaker_router(&[&format!("http://{dead}")], fast_retry_config(3), 2);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let worker = router.worker_registry.get_all().remove(0);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            accepted.load(AtomicOrdering::SeqCst),
            6,
            "three attempts reach the worker, each a send and its resend"
        );
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    }

    async fn tried_behind_two_attempts(url: &str) -> Vec<String> {
        let mut router = breaker_router(&[url], fast_retry_config(3), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let body = TranscriptionRequest {
            model: "m".to_string(),
            ..Default::default()
        };
        let audio = AudioFile {
            bytes: Bytes::from_static(b"RIFF-clip"),
            file_name: "clip.wav".to_string(),
            content_type: Some("audio/wav".to_string()),
        };
        let route = "/v1/audio/transcriptions";
        let routing = router.routing_derivatives(None, &body);
        let outcome = router.begin_route(route, UNKNOWN_MODEL_ID, false);
        let tried = parking_lot::Mutex::new(Vec::new());
        let ledger = AttemptLedger::default();
        let attempt = TranscriptionAttempt {
            headers: None,
            caller: None,
            body: &body,
            route,
            model_id: UNKNOWN_MODEL_ID,
            canonical_model: None,
            routing: &routing,
            is_stream: false,
            outcome: &outcome,
            start: Instant::now(),
            ledger: &ledger,
            tried: &tried,
            scope: None,
        };
        for _ in 0..2 {
            let moved = router
                .transcription_attempt(&attempt, &audio, true, true)
                .await;
            assert!(is_retryable_response(&moved), "the attempt moves on");
        }
        let engines = tried.lock().clone();
        engines
    }

    #[tokio::test]
    async fn a_transcription_answered_twice_by_a_worker_tried_it_once() {
        let (url, hits) = fixed_status_upstream(
            &["/v1/audio/transcriptions"],
            StatusCode::SERVICE_UNAVAILABLE,
        )
        .await;

        let tried = tried_behind_two_attempts(&url).await;

        assert_eq!(
            hits.load(AtomicOrdering::SeqCst),
            2,
            "both attempts reach it"
        );
        assert_eq!(tried, [url]);
    }

    #[tokio::test]
    async fn a_transcription_whose_sends_failed_twice_tried_its_worker_once() {
        let (dead, accepted) = flaky_upstream(usize::MAX).await;
        let url = format!("http://{dead}");

        let tried = tried_behind_two_attempts(&url).await;

        assert_eq!(
            accepted.load(AtomicOrdering::SeqCst),
            4,
            "both attempts reach it, each a send and its resend"
        );
        assert_eq!(tried, [url]);
    }

    #[tokio::test]
    async fn a_workers_own_500_is_not_replayed_on_a_transcription() {
        let route = ["/v1/audio/transcriptions"];
        let (url, hits) = fixed_status_upstream(&route, StatusCode::INTERNAL_SERVER_ERROR).await;
        let mut router = breaker_router(&[&url], fast_retry_config(5), 2);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let worker = router.worker_registry.get_all().remove(0);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            hits.load(AtomicOrdering::SeqCst),
            1,
            "the worker's answer is definitive for this audio"
        );
        assert!(!is_retryable_response(&response));
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("upstream failed"));
    }

    #[tokio::test]
    async fn a_workers_own_500_moves_a_transcription_to_another_worker_once() {
        let route = ["/v1/audio/transcriptions"];
        let (url_a, hits_a) =
            fixed_status_upstream(&route, StatusCode::INTERNAL_SERVER_ERROR).await;
        let (url_b, hits_b) =
            fixed_status_upstream(&route, StatusCode::INTERNAL_SERVER_ERROR).await;
        let mut router = breaker_router(&[&url_a, &url_b], fast_retry_config(5), 5);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("upstream failed"));
        assert_eq!(hits_a.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(hits_b.load(AtomicOrdering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_transcription_larger_than_the_retry_buffer_is_sent_once() {
        let (addr, accepted) = flaky_upstream(usize::MAX).await;
        let mut router = breaker_router(&[&format!("http://{addr}")], fast_retry_config(1), 1);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64 - 1;
        let body = TranscriptionRequest {
            model: "m".to_string(),
            ..Default::default()
        };
        let audio = AudioFile {
            bytes: Bytes::from_static(b"RIFF-clip"),
            file_name: "clip.wav".to_string(),
            content_type: Some("audio/wav".to_string()),
        };

        let response = router
            .route_multipart_transcription(
                None,
                None,
                &body,
                audio,
                "/v1/audio/transcriptions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(accepted.load(AtomicOrdering::SeqCst), 1);
    }

    fn create_test_regular_router() -> Router {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let policy_registry = Arc::new(placing("round_robin"));

        let worker1 = BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        let worker2 = BasicWorkerBuilder::new("http://worker2:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        worker_registry.register_or_replace(Arc::new(worker1));
        worker_registry.register_or_replace(Arc::new(worker2));

        Router {
            worker_registry,
            policy_registry,
            retry_config: RetryConfig::default(),
            max_payload_size: 536_870_912,
            stream_stall_timeout: Some(Duration::from_secs(60)),
            max_buffered_request_bytes: 0,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            rate_limit_manager: None,
            tenant_token_metrics_enabled: false,
            enable_igw: false,
            #[cfg(feature = "gateway-api")]
            worker_client_cache: test_worker_client_cache(),
        }
    }

    #[cfg(feature = "gateway-api")]
    pub(super) fn test_worker_client_cache() -> Arc<WorkerHttpClientCache> {
        use smg_worker::connection::http_client::WorkerHttpClientSettings;
        Arc::new(WorkerHttpClientCache::new(WorkerHttpClientSettings {
            client_identity: None,
            ca_certificates: Vec::new(),
            upstream_http2: false,
            request_timeout_secs: 60,
            pool_idle_timeout_secs: 3,
        }))
    }

    fn create_test_unhealthy_router() -> Router {
        let router = create_test_regular_router();
        let workers = router.worker_registry.get_all();
        workers[0].set_status(openai_protocol::worker::WorkerStatus::NotReady);
        router
    }

    #[derive(Clone, Default)]
    struct EventTexts(Arc<std::sync::Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EventTexts {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Text(String);
            impl tracing::field::Visit for Text {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    use std::fmt::Write as _;
                    let _ = write!(self.0, " {}={value:?}", field.name());
                }
            }
            let mut text = Text(String::new());
            event.record(&mut text);
            self.0.lock().unwrap().push(text.0);
        }
    }

    #[tokio::test]
    async fn a_failed_call_to_a_worker_with_userinfo_is_logged_log_safe() {
        let texts = EventTexts::default();
        let _subscriber = test_subscriber(texts.clone());
        let refused = RefusedAddress::reserve();
        let port = refused.port();
        let worker_registry = Arc::new(WorkerRegistry::new());
        worker_registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(format!("http://alice:s3cret@127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        ));
        let router = Router {
            worker_registry,
            ..create_test_regular_router()
        };

        let response = router
            .proxy_get_request(Request::new(Body::empty()), "health")
            .await;

        assert!(response.status().is_server_error(), "{}", response.status());
        let texts = texts.0.lock().unwrap();
        let line = texts
            .iter()
            .find(|text| text.contains("Failed to proxy GET request"))
            .expect("the failure line");
        assert!(
            line.contains(&format!("http://***@127.0.0.1:{port}")),
            "{line}"
        );
        assert!(!line.contains("s3cret"), "{line}");
        assert!(!line.contains("alice"), "{line}");
        assert!(
            texts.iter().all(|text| !text.contains("s3cret")),
            "{texts:?}"
        );
    }

    #[tokio::test]
    async fn a_get_pass_through_joins_to_a_slashed_registration_with_one_slash() {
        use std::sync::Mutex;

        use axum::http::Uri;

        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let app = axum::Router::new().fallback(move |uri: Uri| {
            let recorder = Arc::clone(&recorder);
            async move {
                recorder.lock().unwrap().push(uri.path().to_owned());
                ([(CONTENT_TYPE, "application/json")], "{}").into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let slashed = BasicWorkerBuilder::new(format!("http://{addr}/"))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![slashed]);

        let response = router
            .proxy_get_request(
                Request::builder().body(Body::empty()).unwrap(),
                "get_server_info",
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(seen.lock().unwrap().as_slice(), ["/get_server_info"]);
    }

    #[tokio::test]
    async fn a_cancel_id_reaches_the_worker_as_one_path_segment() {
        use axum::http::Uri;

        let app = axum::Router::new().fallback(|uri: Uri| async move { uri.to_string() });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let worker = plain_worker(&format!("http://{addr}"));
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = router
            .cancel_response(None, &tenant, "a/b\\c?d#e%f g")
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let target = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        assert_eq!(target, "/v1/responses/a%2Fb%5Cc%3Fd%23e%25f%20g/cancel");

        for id in [".", ".."] {
            let response = router.cancel_response(None, &tenant, id).await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND, "{id}");
        }
    }

    #[tokio::test]
    async fn a_cancel_sends_the_callers_credential_to_no_provider_worker() {
        use std::sync::Mutex;

        use axum::http::{header::AUTHORIZATION, Uri};

        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let app = axum::Router::new().fallback(move |uri: Uri, headers: HeaderMap| {
            let recorder = Arc::clone(&recorder);
            async move {
                let sent = headers.get_all(AUTHORIZATION).iter();
                let sent: Vec<_> = sent.map(|value| value.to_str().unwrap()).collect();
                recorder.lock().unwrap().push(format!("{uri}: {sent:?}"));
                if sent.is_empty() {
                    return StatusCode::UNAUTHORIZED;
                }
                // The others say that they do not know the response after the refusal.
                tokio::time::sleep(Duration::from_millis(100)).await;
                StatusCode::NOT_FOUND
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let worker = |name: &str, runtime: RuntimeType| {
            BasicWorkerBuilder::new(format!("http://{addr}/{name}"))
                .worker_type(WorkerType::Regular)
                .runtime_type(runtime)
                .health_config(no_health_check())
        };
        let router = streaming_router(
            PolicyConfig::RoundRobin,
            1024,
            vec![
                worker("engine", RuntimeType::Sglang)
                    .api_key("engine-key")
                    .build(),
                worker("keyed", RuntimeType::External)
                    .api_key("provider-key")
                    .build(),
                worker("keyless", RuntimeType::External).build(),
            ],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let caller =
            HeaderMap::from_iter([(AUTHORIZATION, HeaderValue::from_static("Bearer caller-key"))]);

        for (headers, engine_gets) in [(Some(&caller), "caller-key"), (None, "engine-key")] {
            let response = router.cancel_response(headers, &tenant, "resp_1").await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            let mut sent = std::mem::take(&mut *seen.lock().unwrap());
            sent.sort();
            assert_eq!(
                sent,
                [
                    format!("/engine/v1/responses/resp_1/cancel: [\"Bearer {engine_gets}\"]"),
                    r#"/keyed/v1/responses/resp_1/cancel: ["Bearer provider-key"]"#.to_owned(),
                    "/keyless/v1/responses/resp_1/cancel: []".to_owned(),
                ]
            );
        }
    }

    #[tokio::test]
    async fn a_cancel_no_worker_accepts_answers_a_refusal_then_a_failure_then_a_404() {
        use axum::http::Uri;

        let refused = RefusedAddress::reserve();
        // A worker's path says what it answers, and after how many milliseconds.
        let app = axum::Router::new().fallback(|uri: Uri| async move {
            let mut path = uri.path().split('/').skip(1);
            let (answer, wait) = (path.next().unwrap(), path.next().unwrap());
            tokio::time::sleep(Duration::from_millis(wait.parse().unwrap())).await;
            // The head and the first byte go out before the cut.
            let cut = stream::iter([0, 50]).then(|wait| async move {
                tokio::time::sleep(Duration::from_millis(wait)).await;
                let first = (wait == 0).then_some(Bytes::from_static(b"{"));
                first.ok_or_else(|| std::io::Error::other("cut"))
            });
            match answer {
                "unknown" => StatusCode::NOT_FOUND.into_response(),
                "refusal" => StatusCode::UNAUTHORIZED.into_response(),
                "cut" => (StatusCode::NOT_FOUND, Body::from_stream(cut)).into_response(),
                _ => std::future::pending().await,
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let worker = |path: &str| match path {
            "closed" => plain_worker(&format!("http://{}", refused.addr())),
            "silent" => BasicWorkerBuilder::new(format!("http://{addr}/silent/0"))
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .http_client(client_with_timeout(Duration::from_millis(300)))
                .build(),
            _ => plain_worker(&format!("http://{addr}/{path}")),
        };
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let mut read = Vec::new();
        for (first, second) in [
            ("unknown/0", "cut/200"),
            ("cut/0", "unknown/200"),
            ("closed", "unknown/200"),
            ("refusal/0", "silent"),
        ] {
            let workers = vec![worker(first), worker(second)];
            let router = streaming_router(PolicyConfig::RoundRobin, 1024, workers);
            let response = router.cancel_response(None, &tenant, "resp_1").await;
            let code = extract_error_code_from_response(&response).to_owned();
            read.push((first, second, response.status().as_u16(), code));
        }

        let of = |first, second, status, code: &str| (first, second, status, code.to_owned());
        assert_eq!(
            read,
            [
                of("unknown/0", "cut/200", 502, "read_response_body_failed"),
                of("cut/0", "unknown/200", 502, "read_response_body_failed"),
                of(
                    "closed",
                    "unknown/200",
                    502,
                    "call_upstream_connection_failed"
                ),
                of("refusal/0", "silent", 401, ""),
            ]
        );
    }

    #[tokio::test]
    async fn a_cancel_answer_above_the_payload_limit_follows_the_fan_out_rule() {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut read = Vec::new();
        for (first, second) in [
            (StatusCode::OK, StatusCode::NOT_FOUND),
            (StatusCode::NOT_FOUND, StatusCode::OK),
        ] {
            let mut workers = Vec::new();
            for (status, body, wait) in [(first, "above the limit", 0), (second, "{}", 100)] {
                let app = axum::Router::new().fallback(move || async move {
                    tokio::time::sleep(Duration::from_millis(wait)).await;
                    (status, body)
                });
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test stub server lives for the duration of the test process"
                )]
                tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                workers.push(plain_worker(&format!("http://{addr}")));
            }
            let router = streaming_router(PolicyConfig::RoundRobin, 8, workers);
            let response = router.cancel_response(None, &tenant, "resp_1").await;
            let code = response.headers().get(error::HEADER_X_SMG_ERROR_CODE);
            read.push((response.status(), code.cloned()));
        }

        let too_large = HeaderValue::from_static("upstream_response_too_large");
        assert_eq!(
            read,
            [
                (StatusCode::BAD_GATEWAY, Some(too_large)),
                (StatusCode::OK, None)
            ]
        );
    }

    #[tokio::test]
    async fn a_cancel_answer_cut_short_ends_the_fan_out() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let holder = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let holder_addr = holder.local_addr().unwrap();
        let held = Arc::new(tokio::sync::Notify::new());
        let answered = Arc::clone(&held);
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            let (mut socket, _) = holder.accept().await.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let read = socket.read(&mut chunk).await.unwrap();
                request.extend_from_slice(&chunk[..read]);
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 64\r\n\r\n{\"id\"")
                .await
                .unwrap();
            drop(socket);
            answered.notify_one();
        });
        let app = axum::Router::new().fallback(move || {
            let held = Arc::clone(&held);
            async move {
                held.notified().await;
                StatusCode::NOT_FOUND
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let late = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let workers = vec![
            plain_worker(&format!("http://{holder_addr}")),
            plain_worker(&format!("http://{late}")),
        ];
        let router = streaming_router(PolicyConfig::RoundRobin, 1024, workers);

        let response = router.cancel_response(None, &tenant, "resp_1").await;

        let code = response.headers().get(error::HEADER_X_SMG_ERROR_CODE);
        assert_eq!(
            (response.status(), code.cloned()),
            (
                StatusCode::BAD_GATEWAY,
                Some(HeaderValue::from_static("read_response_body_failed"))
            )
        );
    }

    #[test]
    fn an_unserved_model_is_counted_under_other_and_a_served_one_under_its_id() {
        use openai_protocol::validated::Normalizable;

        use crate::observability::metrics::test_support::render_with_recorder;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let rendered = render_with_recorder(|| {
            runtime.block_on(async {
                let app = axum::Router::new().route(
                    "/v1/chat/completions",
                    axum::routing::post(|| async {
                        ([(CONTENT_TYPE, "application/json")], "{}").into_response()
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test stub server lives for the duration of the test process"
                )]
                tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                let served = BasicWorkerBuilder::new(format!("http://{addr}"))
                    .worker_type(WorkerType::Regular)
                    .model(ModelCard::new("m1"))
                    .health_config(no_health_check())
                    .build();
                let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![served]);
                let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
                for model in ["ghost-1", "ghost-2", "m1"] {
                    let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                        "model": model,
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 4,
                    }))
                    .unwrap();
                    request.normalize();
                    let response = router
                        .route_chat(None, &tenant, Arc::new(request), model)
                        .await;
                    let expected = if model == "m1" {
                        StatusCode::OK
                    } else {
                        StatusCode::NOT_FOUND
                    };
                    assert_eq!(response.status(), expected, "{model}");
                }
            });
        });
        assert!(
            !rendered.contains("ghost-"),
            "a client-named model reached a label:\n{rendered}"
        );
        let requests: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_router_requests_total{"))
            .collect();
        assert!(
            requests
                .iter()
                .any(|line| line.contains(r#"model="other""#) && line.ends_with(" 2")),
            "{requests:?}"
        );
        assert!(
            requests
                .iter()
                .any(|line| line.contains(r#"model="m1""#) && line.ends_with(" 1")),
            "{requests:?}"
        );
        let errors: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_router_request_errors_total{"))
            .collect();
        assert!(
            errors.iter().any(|line| {
                line.contains(r#"model="other""#)
                    && line.contains(r#"error_type="no_workers""#)
                    && line.ends_with(" 2")
            }),
            "{errors:?}"
        );
        assert!(
            !errors.iter().any(|line| line.contains(r#"model="m1""#)),
            "{errors:?}"
        );
    }

    #[test]
    fn test_router_get_worker_urls_regular() {
        let router = create_test_regular_router();
        let workers = router.worker_registry.get_all();
        let urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();

        assert_eq!(urls.len(), 2);
        assert!(urls.contains(&"http://worker1:8080".to_string()));
        assert!(urls.contains(&"http://worker2:8080".to_string()));
    }

    #[test]
    fn test_select_first_worker_regular() {
        let router = create_test_regular_router();
        let result = router.select_first_worker(None);

        assert!(result.is_ok());
        let url = result.unwrap().url().to_string();
        // DashMap doesn't guarantee order, so just check we get one of the workers
        assert!(url == "http://worker1:8080" || url == "http://worker2:8080");
    }

    #[test]
    fn select_first_worker_skips_non_http_transports() {
        let router = create_test_regular_router();
        let grpc = BasicWorkerBuilder::new("grpc://grpc-worker:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build();
        router.worker_registry.register_or_replace(Arc::new(grpc));

        let url = router.select_first_worker(None).unwrap().url().to_string();
        assert!(
            url.starts_with("http://worker"),
            "picked a non-HTTP transport: {url}"
        );

        for worker in router.worker_registry.get_all() {
            if *worker.connection_mode() == ConnectionMode::Http {
                worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
            }
        }
        assert!(router.select_first_worker(None).is_err());
    }

    #[test]
    fn test_select_first_worker_with_unhealthy_worker() {
        let router = create_test_unhealthy_router();
        let result = router.select_first_worker(None);

        assert!(result.is_ok());
        let url = result.unwrap().url().to_string();

        let worker = router.worker_registry.get_by_url(&url).unwrap();
        assert!(worker.is_healthy());
    }

    fn own_placer(router: &Router) -> placement::OwnPlacer {
        let own = placement::OwnPlacer(router.policy_registry.engine());
        match own.decider(&router.policy_registry) {
            placement::Decider::Here(own) => own,
            placement::Decider::Controller(_) => panic!("no controller is asked"),
        }
    }

    fn select_for(
        router: &Router,
        model_id: &str,
        rid: Option<&str>,
    ) -> Result<placement::Placed, placement::SingleMiss> {
        let inputs = PlacementInputs {
            rid,
            ..Default::default()
        };
        let stated = placement::Stated::nothing;
        router.select_worker_for_model(own_placer(router), model_id, inputs, None, stated)
    }

    #[test]
    fn model_less_selection_uses_live_availability_from_shared_pool() {
        let router = create_test_unhealthy_router();

        let selected = select_for(&router, UNKNOWN_MODEL_ID, None).unwrap();
        assert!(selected.is_available());

        for worker in router.worker_registry.get_all() {
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        assert!(select_for(&router, UNKNOWN_MODEL_ID, None).is_err());
    }

    pub(super) fn router_holding_model_a_to_gold(workers: Vec<BasicWorker>) -> Router {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        use crate::config::types::RouterConfig;

        const HOLDS_MODEL_A: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "view":{"labels":["tier=gold"]},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"model-a"},"labels":["tier=gold"],"profile":"p"},
                        {"match":{"model":"*"},"profile":"p"}]}"#;
        let document: PolicySpec = serde_json::from_str(HOLDS_MODEL_A).expect("a policy document");
        let stages = RouterConfig::default().stage_table(None);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        engine_on(&policies, spec.expect("the gateway's table holds labels"));
        streaming_router_with_registry(Arc::new(policies), 1024 * 1024, workers)
    }

    fn labelled_worker(url: &str, model: &str, labels: &[(&str, &str)]) -> BasicWorker {
        let mut worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new(model)]);
        for (label, value) in labels {
            worker = worker.label(*label, *value);
        }
        worker.build()
    }

    #[tokio::test]
    async fn a_labelled_bindings_request_reaches_its_labelled_worker() {
        let mut workers = Vec::new();
        let mut counts = Vec::new();
        for (model, labels) in [("model-a", &[][..]), ("model-a", &[("tier", "gold")][..])] {
            let (url, count) = fixed_status_upstream(&["/generate"], StatusCode::OK).await;
            workers.push(labelled_worker(&url, model, labels));
            counts.push(count);
        }
        let router = router_holding_model_a_to_gold(workers);

        for _ in 0..4 {
            let typed: GenerateRequest =
                serde_json::from_value(json!({ "text": "hello" })).unwrap();
            let response = router
                .route_typed_request(None, None, typed, "/generate", "model-a")
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(answered_by(&counts), [0, 4], "the labelled worker alone");
        for _ in 0..4 {
            let streamed = router
                .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
                .await;
            let Ok(response) = streamed else {
                panic!("the labelled binding did not take the streamed body");
            };
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(answered_by(&counts), [0, 8], "the streamed bodies too");
        for _ in 0..4 {
            assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        }
        assert_eq!(
            answered_by(&counts),
            [0, 12],
            "and the requests of no model"
        );
        assert_eq!(router.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn unavailable_workers_answer_503_with_retry_after() {
        let router = create_test_regular_router();
        for worker in router.worker_registry.get_all() {
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }

        let response = router
            .route_typed_request(
                None,
                None,
                DropProbeRequest {
                    text: "unavailable".to_string(),
                    _probe: Arc::new(()),
                },
                "/generate",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get(error::HEADER_X_SMG_ERROR_CODE)
                .expect("gateway error code header"),
            "no_available_workers"
        );
        assert_eq!(
            response
                .headers()
                .get(RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
            Some("1")
        );
    }

    #[tokio::test]
    async fn the_typed_route_answers_a_single_request_by_the_engines_word() {
        let answered = |refusing: Option<Refusing>, model: &'static str| async move {
            let mut router = create_test_regular_router();
            match refusing {
                Some(refusing) => {
                    router = without_engine(router);
                    refusing.single_on(&router.policy_registry);
                }
                None => router.worker_registry.get_all().iter().for_each(|worker| {
                    worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
                }),
            }
            let request = DropProbeRequest {
                text: "refused".to_string(),
                _probe: Arc::new(()),
            };
            router
                .route_typed_request(None, None, request, "/generate", model)
                .await
        };
        let hint = |response: &Response| {
            let hint = response.headers().get(RETRY_AFTER);
            hint.and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };

        let unbound = answered(Some(Refusing::Unbound), UNKNOWN_MODEL_ID).await;
        assert_eq!(unbound.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            extract_error_code_from_response(&unbound),
            placement::NO_PLAN_BOUND_CODE
        );
        assert_eq!(
            placement::refusal_reason(&unbound),
            Some("the policy spec in force binds no single-request plan for model 'unknown'")
        );

        let faulted = answered(Some(Refusing::Faulted), UNKNOWN_MODEL_ID).await;
        assert_eq!(faulted.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            extract_error_code_from_response(&faulted),
            placement::DECISION_FAILED_CODE
        );
        for refused in [&unbound, &faulted] {
            assert_eq!(hint(refused), None);
            assert!(!is_retryable_response(refused));
        }

        let nobody = answered(Some(Refusing::Nobody), UNKNOWN_MODEL_ID).await;
        let down = answered(None, UNKNOWN_MODEL_ID).await;
        for response in [&nobody, &down] {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                extract_error_code_from_response(response),
                placement::NO_AVAILABLE_WORKERS_CODE
            );
            assert_eq!(hint(response).as_deref(), Some("1"));
        }
        assert_eq!(
            placement::refusal_reason(&nobody),
            Some("Grand Central shed the request under nobody")
        );
        assert_eq!(
            placement::refusal_reason(&down),
            Some("Grand Central shed the request under healthy")
        );

        for refusing in [Refusing::Unbound, Refusing::Faulted, Refusing::Nobody] {
            let unserved = answered(Some(refusing), "nobody-serves-this").await;
            assert_eq!(unserved.status(), StatusCode::NOT_FOUND, "{refusing:?}");
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    pub(super) async fn fixed_status_upstream(
        paths: &[&str],
        status: StatusCode,
    ) -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&hits);
        let post = axum::routing::post(move || {
            let seen = Arc::clone(&seen);
            async move {
                seen.fetch_add(1, AtomicOrdering::SeqCst);
                (
                    status,
                    [(CONTENT_TYPE, "application/json")],
                    r#"{"error":{"message":"upstream failed","type":"InternalServerError"}}"#,
                )
            }
        });
        let mut app = axum::Router::new();
        for path in paths {
            app = app.route(path, post.clone());
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), hits)
    }

    fn breaker_router(worker_urls: &[&str], retry: RetryConfig, failure_threshold: u32) -> Router {
        breaker_router_with_client(worker_urls, retry, failure_threshold, None)
    }

    fn breaker_router_with_client(
        worker_urls: &[&str],
        retry: RetryConfig,
        failure_threshold: u32,
        client: Option<Arc<reqwest::Client>>,
    ) -> Router {
        let worker_registry = Arc::new(WorkerRegistry::new());
        for url in worker_urls {
            let mut builder = BasicWorkerBuilder::new(*url)
                .worker_type(WorkerType::Regular)
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    window_duration: Duration::from_secs(60),
                })
                .health_config(no_health_check());
            if let Some(client) = &client {
                builder = builder.http_client(Arc::clone(client));
            }
            worker_registry.register_or_replace(Arc::new(builder.build()));
        }
        Router {
            worker_registry,
            policy_registry: Arc::new(placing("round_robin")),
            retry_config: retry,
            max_payload_size: 536_870_912,
            stream_stall_timeout: Some(Duration::from_secs(60)),
            max_buffered_request_bytes: 0,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            rate_limit_manager: None,
            tenant_token_metrics_enabled: false,
            enable_igw: false,
            #[cfg(feature = "gateway-api")]
            worker_client_cache: test_worker_client_cache(),
        }
    }

    async fn generate(router: &Router, text: &str) -> Response {
        router
            .route_typed_request(
                None,
                None,
                DropProbeRequest {
                    text: text.to_string(),
                    _probe: Arc::new(()),
                },
                "/generate",
                UNKNOWN_MODEL_ID,
            )
            .await
    }

    #[tokio::test]
    async fn transient_upstream_failures_charge_the_breaker_once_per_request() {
        let (url, hits) =
            fixed_status_upstream(&["/generate"], StatusCode::SERVICE_UNAVAILABLE).await;
        let router = breaker_router(&[&url], fast_retry_config(3), 2);
        let worker = router.worker_registry.get_all().remove(0);

        let response = generate(&router, "busy").await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            hits.load(AtomicOrdering::SeqCst),
            3,
            "a 503 is replayed up to the retry limit"
        );
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Closed,
            "one failed request is one failure, under the threshold of two"
        );

        generate(&router, "busy again").await;
        assert_eq!(
            worker.circuit_breaker_state(),
            CircuitState::Open,
            "the second failed request reaches the threshold"
        );
    }

    #[tokio::test]
    async fn a_workers_own_500_is_not_replayed_on_it() {
        let (url, hits) =
            fixed_status_upstream(&["/generate"], StatusCode::INTERNAL_SERVER_ERROR).await;
        let router = breaker_router(&[&url], fast_retry_config(5), 2);
        let worker = router.worker_registry.get_all().remove(0);

        let response = generate(&router, "bad payload").await;

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            hits.load(AtomicOrdering::SeqCst),
            1,
            "the worker's answer is definitive for this payload"
        );
        assert!(!is_retryable_response(&response));
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            body.windows(15).any(|w| w == b"upstream failed"),
            "the client gets the worker's own body"
        );
    }

    #[tokio::test]
    async fn a_workers_own_500_moves_the_request_to_another_worker_once() {
        let (url_a, hits_a) =
            fixed_status_upstream(&["/generate"], StatusCode::INTERNAL_SERVER_ERROR).await;
        let (url_b, hits_b) =
            fixed_status_upstream(&["/generate"], StatusCode::INTERNAL_SERVER_ERROR).await;
        let router = breaker_router(&[&url_a, &url_b], fast_retry_config(5), 5);

        let response = generate(&router, "bad payload").await;

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(hits_a.load(AtomicOrdering::SeqCst), 1);
        assert_eq!(hits_b.load(AtomicOrdering::SeqCst), 1);
        for worker in router.worker_registry.get_all() {
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        }
    }

    #[tokio::test]
    async fn an_attempt_never_selects_the_worker_that_answered_definitively() {
        let router = breaker_router(
            &["http://w1:8080", "http://w2:8080"],
            fast_retry_config(5),
            5,
        );
        let request = DropProbeRequest {
            text: "a prompt".to_string(),
            _probe: Arc::new(()),
        };
        let routing = router.routing_derivatives(None, &request);
        let lease = RequestLease::new(
            request,
            routing,
            ReleasePoint::from_retry_config(&router.retry_config),
        );
        let tried = parking_lot::Mutex::new(Vec::new());
        let ledger = AttemptLedger::default();
        let attempt = TypedAttempt {
            headers: None,
            caller: None,
            lease: &lease,
            route: "/generate",
            model_id: UNKNOWN_MODEL_ID,
            canonical_model: None,
            is_stream: false,
            ledger: &ledger,
            tried: &tried,
            usage_target: None,
            body_tokens: None,
            samples: 1,
            scope: None,
        };
        let site = "Router::route_typed_request";
        let select = || {
            let own = own_placer(&router);
            let selected = router.select_worker_for_attempt(
                &attempt,
                own,
                UNKNOWN_MODEL_ID,
                None,
                Reask::Fresh,
            );
            let worker = router
                .selected_or_refusal(site, UNKNOWN_MODEL_ID, UNKNOWN_MODEL_ID, None, selected)
                .expect("the pool has a worker to give");
            worker.url().to_string()
        };

        let first_attempts: std::collections::HashSet<String> = (0..4).map(|_| select()).collect();
        assert_eq!(
            first_attempts.len(),
            2,
            "a first attempt places over the whole pool"
        );

        let pool = router.worker_registry.get_all();
        let answering = &pool[0];
        let mut failed = (StatusCode::INTERNAL_SERVER_ERROR, "upstream failed").into_response();
        mark_upstream_answer(&mut failed);
        ledger.settle(&mut failed, [answering], pool.iter());

        for _ in 0..4 {
            assert_ne!(
                select(),
                answering.url(),
                "the worker that answered takes no later attempt"
            );
        }
    }

    #[tokio::test]
    async fn no_retry_runs_against_a_pool_of_open_breakers() {
        let (url, hits) = fixed_status_upstream(&["/generate"], StatusCode::OK).await;
        let router = breaker_router(&[&url], fast_retry_config(5), 1);
        let worker = router.worker_registry.get_all().remove(0);
        worker.record_outcome(500);
        assert!(!worker.is_available());

        let response = generate(&router, "anything").await;

        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&response),
            "no_available_workers"
        );
        assert!(!is_retryable_response(&response));
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 0);
    }

    async fn delayed_upstream(delay: Duration) -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&hits);
        let app = axum::Router::new().route(
            "/generate",
            axum::routing::post(move || {
                let seen = Arc::clone(&seen);
                async move {
                    seen.fetch_add(1, AtomicOrdering::SeqCst);
                    tokio::time::sleep(delay).await;
                    ([(CONTENT_TYPE, "application/json")], "{}")
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), hits)
    }

    fn client_with_timeout(timeout: Duration) -> Arc<reqwest::Client> {
        Arc::new(http_client_builder().timeout(timeout).build().unwrap())
    }

    #[tokio::test]
    async fn a_request_timeout_is_answered_once_and_not_replayed() {
        let (slow_a, hits_a) = delayed_upstream(Duration::from_secs(10)).await;
        let (slow_b, hits_b) = delayed_upstream(Duration::from_secs(10)).await;
        let router = breaker_router_with_client(
            &[&slow_a, &slow_b],
            fast_retry_config(3),
            1,
            Some(client_with_timeout(Duration::from_secs(1))),
        );

        let response = generate(&router, "slow").await;

        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            extract_error_code_from_response(&response),
            "call_upstream_timeout"
        );
        assert!(!is_retryable_response(&response));
        assert_eq!(
            hits_a.load(AtomicOrdering::SeqCst) + hits_b.load(AtomicOrdering::SeqCst),
            1,
            "one attempt, on one worker"
        );
        let open = router
            .worker_registry
            .get_all()
            .iter()
            .filter(|worker| worker.circuit_breaker_state() == CircuitState::Open)
            .count();
        assert_eq!(open, 1, "the timeout is the one worker's failure sample");
    }

    fn rerank_request() -> RerankRequest {
        RerankRequest {
            query: "q".to_string(),
            documents: vec!["d1".to_string(), "d2".to_string()],
            model: "test-model".to_string(),
            top_k: Some(1),
            return_documents: false,
            rid: None,
            user: None,
        }
    }

    fn rerank_worker_body() -> Vec<u8> {
        serde_json::to_vec(&vec![
            RerankResult {
                score: 0.9,
                document: Some("d1".to_string()),
                index: 0,
                meta_info: None,
            },
            RerankResult {
                score: 0.5,
                document: Some("d2".to_string()),
                index: 1,
                meta_info: None,
            },
        ])
        .unwrap()
    }

    async fn rerank_response_of(body: &str) -> RerankResponse {
        let req = RerankRequest {
            top_k: None,
            return_documents: true,
            ..rerank_request()
        };
        let upstream = Response::new(Body::from(body.to_string()));
        let response = Router::build_rerank_response(
            RerankResponseSpec::from(&req),
            None,
            upstream,
            usize::MAX,
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "the body is read: {body}"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn a_results_object_with_relevance_scores_is_answered_in_the_gateway_shape() {
        let rerank = rerank_response_of(
            r#"{"model": "test-model", "object": "list",
                "usage": {"prompt_tokens": 12, "total_tokens": 12},
                "results": [{"index": 1, "relevance_score": 0.93},
                            {"index": 0, "relevance_score": 0.07}]}"#,
        )
        .await;
        assert_eq!(rerank.model, "test-model");
        let (first, second) = (&rerank.results[0], &rerank.results[1]);
        assert_eq!((first.index, first.score), (1, 0.93));
        assert_eq!((second.index, second.score), (0, 0.07));
        assert_eq!(
            first.document, None,
            "a worker that echoes no document yields none"
        );
        assert_eq!(
            rerank
                .usage
                .map(|usage| (usage.prompt_tokens, usage.total_tokens)),
            Some((12, 12)),
            "the worker's usage is carried"
        );
    }

    #[tokio::test]
    async fn a_document_object_and_the_text_spelling_read_as_the_document() {
        let rerank = rerank_response_of(
            r#"{"id": "r1", "model": "test-model", "usage": {"total_tokens": 9},
                "results": [{"index": 0, "document": {"text": "d1"}, "relevance_score": 0.8}]}"#,
        )
        .await;
        assert_eq!(rerank.results[0].document.as_deref(), Some("d1"));

        let rerank = rerank_response_of(
            r#"[{"index": 1, "score": 0.6, "text": "d2"}, {"index": 0, "score": 0.4}]"#,
        )
        .await;
        assert_eq!(rerank.results[0].document.as_deref(), Some("d2"));
        assert_eq!(rerank.results[1].document, None);
        assert_eq!((rerank.results[1].index, rerank.results[1].score), (0, 0.4));
    }

    #[tokio::test]
    async fn top_k_and_return_documents_apply_to_a_results_object_as_to_the_native_list() {
        let req = rerank_request();
        let body = r#"{"results": [{"index": 0, "document": {"text": "d1"}, "relevance_score": 0.9},
                                   {"index": 1, "document": {"text": "d2"}, "relevance_score": 0.5}]}"#;
        let response = Router::build_rerank_response(
            RerankResponseSpec::from(&req),
            None,
            Response::new(Body::from(body)),
            usize::MAX,
        )
        .await;

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let rerank: RerankResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(rerank.results.len(), 1, "top_k truncates the worker's list");
        assert_eq!(
            rerank.results[0].document, None,
            "return_documents false drops the echoed document"
        );
    }

    #[tokio::test]
    async fn a_body_in_no_rerank_shape_is_a_502_not_a_pass_through() {
        for body in [
            r#"{"error": {"message": "no reranker loaded"}}"#,
            r#"[{"index": 0}]"#,
            "not json",
        ] {
            let req = rerank_request();
            let response = Router::build_rerank_response(
                RerankResponseSpec::from(&req),
                None,
                Response::new(Body::from(body)),
                usize::MAX,
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{body}");
            assert_eq!(
                extract_error_code_from_response(&response),
                "call_upstream_decode_error",
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn build_rerank_response_accepts_body_at_limit() {
        let req = rerank_request();
        let body = rerank_worker_body();
        let limit = body.len();
        let upstream = Response::new(Body::from(body));

        let response =
            Router::build_rerank_response(RerankResponseSpec::from(&req), None, upstream, limit)
                .await;

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let rerank: RerankResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(rerank.model, "test-model");
        assert_eq!(rerank.results.len(), 1);
        assert_eq!(rerank.results[0].document, None);
    }

    #[tokio::test]
    async fn build_rerank_response_caps_oversized_body_with_502() {
        let req = rerank_request();
        let body = rerank_worker_body();
        let limit = body.len() - 1;
        let upstream = Response::new(Body::from(body));

        let response =
            Router::build_rerank_response(RerankResponseSpec::from(&req), None, upstream, limit)
                .await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&response),
            "upstream_response_too_large"
        );
    }

    #[tokio::test]
    async fn a_worker_body_cut_short_in_transit_is_a_502_read_failure() {
        let req = rerank_request();
        let mut upstream = Response::new(Body::from_stream(stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(b"[{\"index\": 0, \"score\": 0.9}")),
            Err(std::io::Error::other("connection cut")),
        ])));
        header_utils::insert_routed_worker_id(upstream.headers_mut(), "http://worker");
        let response = Router::build_rerank_response(
            RerankResponseSpec::from(&req),
            None,
            upstream,
            usize::MAX,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()["x-smg-routed-worker-id"],
            "http://worker"
        );
        assert_eq!(
            extract_error_code_from_response(&response),
            "read_response_body_failed"
        );
    }

    #[tokio::test]
    async fn an_unsorted_worker_answer_keeps_its_best_row_under_top_k() {
        let req = rerank_request();
        let upstream = Response::new(Body::from(
            r#"[{"index":0,"relevance_score":0.1},{"index":1,"relevance_score":0.9}]"#,
        ));
        let response = Router::build_rerank_response(
            RerankResponseSpec::from(&req),
            None,
            upstream,
            usize::MAX,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let rerank: RerankResponse = serde_json::from_slice(&bytes).unwrap();
        let rows: Vec<(usize, f32)> = rerank.results.iter().map(|r| (r.index, r.score)).collect();
        assert_eq!(rows, [(1, 0.9)], "top_k keeps the best row, not the first");
    }

    #[tokio::test]
    async fn the_worker_s_usage_and_id_are_carried_and_the_request_s_rid_names_the_answer() {
        let body = r#"{"id":"rerank-up-1","model":"m","results":[{"index":0,"relevance_score":0.5}],"usage":{"prompt_tokens":11,"total_tokens":11}}"#;
        let rerank = rerank_response_of(body).await;
        assert_eq!(
            rerank.id,
            Some(openai_protocol::common::StringOrArray::String(
                "rerank-up-1".to_string()
            ))
        );
        let usage = rerank.usage.expect("the worker's usage is carried");
        assert_eq!((usage.prompt_tokens, usage.total_tokens), (11, 11));

        let req = RerankRequest {
            top_k: None,
            rid: Some(openai_protocol::common::StringOrArray::String(
                "client-1".to_string(),
            )),
            ..rerank_request()
        };
        let response = Router::build_rerank_response(
            RerankResponseSpec::from(&req),
            None,
            Response::new(Body::from(body)),
            usize::MAX,
        )
        .await;
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let rerank: RerankResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            rerank.id,
            Some(openai_protocol::common::StringOrArray::String(
                "client-1".to_string()
            ))
        );
    }

    async fn worker_body(
        client: &reqwest::Client,
        url: &str,
    ) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Unpin {
        client
            .post(format!("{url}/body"))
            .send()
            .await
            .unwrap()
            .bytes_stream()
    }

    #[tokio::test]
    async fn a_buffered_transcription_read_failure_names_the_gateways_reason() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let client = http_client();
        let placed = placement::Placed::from(Arc::new(
            BasicWorkerBuilder::new("http://worker:8080").build(),
        ));
        let outcome = RouteOutcome {
            model_label: Cow::Borrowed("m"),
            endpoint: "transcriptions",
        };

        let cut = spawn_cut_stub("/body", "application/json", &["abc"], true).await;
        let res = client.post(format!("{cut}/body")).send().await.unwrap();
        let status = res.status();
        let answer = buffer_transcription_response(
            res,
            status,
            &placed,
            1 << 20,
            &outcome,
            &AttemptLedger::default(),
            Instant::now(),
        )
        .await;
        assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&answer),
            "read_response_body_failed"
        );
        let rendered = handle.render();
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_router_request_errors_total{")
                    && line.contains("endpoint=\"transcriptions\"")
                    && line.contains("reason=\"transport_disconnect\"")
                    && line.ends_with(" 1")
            }),
            "{rendered}"
        );
        assert!(
            !rendered.contains("reason=\"engine_internal\""),
            "{rendered}"
        );

        let whole = spawn_cut_stub("/body", "application/json", &["abc"], false).await;
        let res = client.post(format!("{whole}/body")).send().await.unwrap();
        let status = res.status();
        let answer = buffer_transcription_response(
            res,
            status,
            &placed,
            1 << 20,
            &outcome,
            &AttemptLedger::default(),
            Instant::now(),
        )
        .await;
        assert_eq!(answer.status(), StatusCode::OK);
        let rendered = handle.render();
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_router_request_duration_seconds_count{")
                    && line.contains("endpoint=\"transcriptions\"")
                    && line.ends_with(" 1")
            }),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn read_worker_body_capped_accepts_body_at_limit() {
        let url = spawn_cut_stub("/body", "application/json", &["abc", "def", "gh"], false).await;

        let body =
            Router::read_worker_body_capped(worker_body(&http_client(), &url).await, 8, &url)
                .await
                .unwrap();

        assert_eq!(body.as_ref(), b"abcdefgh");
    }

    #[tokio::test]
    async fn read_worker_body_capped_rejects_oversized_body_with_502() {
        let url = spawn_cut_stub("/body", "application/json", &["abc", "def", "gh"], false).await;

        let response =
            Router::read_worker_body_capped(worker_body(&http_client(), &url).await, 7, &url)
                .await
                .unwrap_err();

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&response),
            "upstream_response_too_large"
        );
    }

    #[tokio::test]
    async fn read_worker_body_capped_maps_a_read_failure_to_a_bad_gateway() {
        let url = spawn_cut_stub("/body", "application/json", &["abc"], true).await;

        let response =
            Router::read_worker_body_capped(worker_body(&http_client(), &url).await, 8, &url)
                .await
                .unwrap_err();

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&response),
            "read_response_body_failed"
        );
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server task; lives no longer than the test"
    )]
    pub(super) async fn spawn_close_after_headers_stub() -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                          content-length: 1000\r\n\r\n{\"partial\":",
                    )
                    .await;
                let _ = sock.shutdown().await;
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_worker_that_closes_mid_body_is_a_bad_gateway() {
        let url = spawn_close_after_headers_stub().await;

        let response =
            Router::read_worker_body_capped(worker_body(&http_client(), &url).await, 1 << 20, &url)
                .await
                .unwrap_err();

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&response),
            "read_response_body_failed"
        );
    }

    #[tokio::test]
    async fn read_worker_body_capped_ends_the_request_at_its_timeout() {
        let url = spawn_stalled_stream_stub("/body", "application/json", &["{\"partial\":"]).await;
        let client = client_with_timeout(Duration::from_secs(30));
        let body = worker_body(&client, &url).await;
        tokio::time::pause();

        let response = Router::read_worker_body_capped(body, 1 << 20, &url)
            .await
            .unwrap_err();

        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            extract_error_code_from_response(&response),
            "call_upstream_timeout"
        );
        assert!(!is_retryable_response(&response));
    }

    #[tokio::test]
    async fn a_body_of_several_chunks_is_held_in_a_buffer_of_its_length() {
        let chunks = [16 << 10, 16 << 10, 1].map(|n| Ok(Bytes::from(vec![7u8; n])));
        let Ok(body) = read_body_capped(stream::iter(chunks), 1 << 20).await else {
            panic!("a body under the limit is read whole");
        };
        assert_eq!(body.len(), (32 << 10) + 1);
        let Ok(held) = body.try_into_mut() else {
            panic!("the body has one owner");
        };
        assert_eq!(held.capacity(), (32 << 10) + 1);
    }

    #[tokio::test]
    async fn a_body_of_many_small_chunks_holds_a_bounded_count_of_them() {
        struct Counted(Arc<AtomicUsize>);
        impl AsRef<[u8]> for Counted {
            fn as_ref(&self) -> &[u8] {
                b"c"
            }
        }
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_sub(1, AtomicOrdering::Relaxed);
            }
        }
        let alive = Arc::new(AtomicUsize::new(0));
        let most = Arc::new(AtomicUsize::new(0));
        let chunks = stream::iter(0..100_000).map({
            let (alive, most) = (Arc::clone(&alive), Arc::clone(&most));
            move |_| {
                let now = alive.fetch_add(1, AtomicOrdering::Relaxed) + 1;
                most.fetch_max(now, AtomicOrdering::Relaxed);
                Ok(Bytes::from_owner(Counted(Arc::clone(&alive))))
            }
        });
        let Ok(body) = read_body_capped(chunks, usize::MAX).await else {
            panic!("a body under the limit is read whole");
        };
        assert_eq!(body.len(), 100_000);
        assert!(body.iter().all(|&byte| byte == b'c'));
        assert!(most.load(AtomicOrdering::Relaxed) <= HELD_CHUNKS_MAX + 1);
        let mut grown = BytesMut::with_capacity(2);
        for _ in 0..100_000 {
            grown.extend_from_slice(b"c");
        }
        let Ok(held) = body.try_into_mut() else {
            panic!("the body has one owner");
        };
        assert!(held.capacity() <= grown.capacity());
    }

    #[tokio::test]
    async fn a_body_past_the_held_chunks_reads_in_the_order_it_came() {
        let piece = |at: u8| vec![at; usize::from(at % 3) + 1];
        let chunks = stream::iter((0..40_u8).map(move |at| Ok(Bytes::from(piece(at)))));
        let Ok(body) = read_body_capped(chunks, usize::MAX).await else {
            panic!("a body under the limit is read whole");
        };
        let want: Vec<u8> = (0..40_u8).flat_map(piece).collect();
        assert_eq!(body.as_ref(), want.as_slice());
    }

    fn least_load_policy() -> PolicyConfig {
        PolicyConfig::LeastLoad {
            kv_pressure_weight: 0.15,
            mean_prefill_tokens: 1024,
            default_throughput: 2000.0,
        }
    }

    fn cache_aware_policy() -> PolicyConfig {
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
    }

    fn classic_router(workers: Vec<BasicWorker>) -> Router {
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        streaming_router_with_registry(policies, 1024 * 1024, workers)
    }

    pub(super) fn streaming_router_placed_by(
        settings: &RouterConfig,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        let policies = Arc::new(engine_registry());
        let mut router = streaming_router_with_registry(policies, max_payload_size, workers);
        router.policy_registry = Arc::new(placing_by(settings, &router.worker_registry));
        router
    }

    /// `router` with no engine yet, for a test that sets its own: a registry keeps its first one.
    fn without_engine(router: Router) -> Router {
        Router {
            policy_registry: Arc::new(engine_registry()),
            ..router
        }
    }

    pub(super) fn streaming_router(
        policy: PolicyConfig,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        let settings = RouterConfig {
            policy,
            ..RouterConfig::default()
        };
        streaming_router_placed_by(&settings, max_payload_size, workers)
    }

    fn streaming_router_with_key_override(
        policy: PolicyConfig,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        let settings = RouterConfig {
            policy,
            routing_key_override: RoutingKeyOverrideConfig {
                enabled: true,
                ..Default::default()
            },
            ..RouterConfig::default()
        };
        streaming_router_placed_by(&settings, max_payload_size, workers)
    }

    pub(super) fn streaming_router_with_registry(
        policy_registry: Arc<PolicyRegistry>,
        max_payload_size: usize,
        workers: Vec<BasicWorker>,
    ) -> Router {
        let worker_registry = Arc::new(WorkerRegistry::new());
        for worker in workers {
            worker_registry.register_or_replace(Arc::new(worker));
        }
        Router {
            worker_registry,
            policy_registry,
            retry_config: RetryConfig::default(),
            max_payload_size,
            stream_stall_timeout: Some(Duration::from_secs(60)),
            // 0 never buffers for retries.
            max_buffered_request_bytes: 0,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
            rate_limit_manager: None,
            tenant_token_metrics_enabled: false,
            enable_igw: false,
            #[cfg(feature = "gateway-api")]
            worker_client_cache: test_worker_client_cache(),
        }
    }

    pub(super) fn plain_worker(url: &str) -> BasicWorker {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build()
    }

    fn aliased_worker(url: &str) -> BasicWorker {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("model-a").with_alias("model-a-latest")])
            .build()
    }

    type CapturedUpstreamRequest = Arc<tokio::sync::Mutex<Option<(HeaderMap, Bytes)>>>;

    pub(super) async fn spawn_capture_stub(
        content_type: &'static str,
        response_body: &'static str,
    ) -> (String, CapturedUpstreamRequest) {
        spawn_capture_stub_on("/generate", content_type, response_body).await
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    pub(super) async fn spawn_capture_stub_on(
        path: &'static str,
        content_type: &'static str,
        response_body: &'static str,
    ) -> (String, CapturedUpstreamRequest) {
        let captured: CapturedUpstreamRequest = Arc::new(tokio::sync::Mutex::new(None));
        let sink = Arc::clone(&captured);
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move |headers: HeaderMap, body: Bytes| {
                let sink = Arc::clone(&sink);
                async move {
                    *sink.lock().await = Some((headers, body));
                    ([(CONTENT_TYPE, content_type)], response_body)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), captured)
    }

    pub(super) fn streamed_request(chunks: &[&'static [u8]]) -> Request<Body> {
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let chunks: Vec<Result<Bytes, std::io::Error>> =
            chunks.iter().map(|c| Ok(Bytes::from_static(c))).collect();
        Request::builder()
            .method(Method::POST)
            .uri("/generate")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(CONTENT_LENGTH, total)
            .body(Body::from_stream(stream::iter(chunks)))
            .unwrap()
    }

    fn headers_with_content_length(len: Option<&str>) -> HeaderMap {
        let mut headers = HeaderMap::new();
        if let Some(len) = len {
            headers.insert(CONTENT_LENGTH, len.parse().unwrap());
        }
        headers
    }

    #[test]
    fn a_message_thread_turn_decides_buffer() {
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        let mut headers = headers_with_content_length(Some("64"));
        headers.insert(
            "anthropic-beta",
            "fine-grained-tool-streaming-2025-05-14, message-threads-2026-08-12"
                .parse()
                .unwrap(),
        );
        assert_eq!(
            router.request_body_path(&headers, false),
            BodyPath::Buffer(REASON_MESSAGE_THREAD)
        );
    }

    #[test]
    fn text_needing_policy_without_waiver_decides_buffer() {
        let router = streaming_router(
            cache_aware_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_POLICY_NEEDS_TEXT)
        );

        let mut headers = headers_with_content_length(Some("64"));
        headers.insert("x-smg-routing-tokens", "1,2,3".parse().unwrap());
        assert_eq!(
            router.request_body_path(&headers, false),
            BodyPath::Stream(REASON_RETRY_FORFEITED)
        );
    }

    #[test]
    fn mutating_worker_decides_buffer() {
        let worker = BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .dp_config(3, 8)
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_WORKER_MUTATES_BODY)
        );
    }

    #[test]
    fn wasm_request_hook_decides_buffer() {
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), true),
            BodyPath::Buffer(REASON_WASM_REQUEST_HOOK)
        );
    }

    #[test]
    fn missing_or_invalid_content_length_decides_buffer() {
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        for headers in [
            headers_with_content_length(None),
            headers_with_content_length(Some("not-a-number")),
        ] {
            assert_eq!(
                router.request_body_path(&headers, false),
                BodyPath::Buffer(REASON_NO_CONTENT_LENGTH)
            );
        }
    }

    #[test]
    fn multi_model_registry_decides_buffer() {
        let worker_for = |url: &str, model: &str| {
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(model)])
                .build()
        };
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![
                worker_for("http://worker1:8080", "model-a"),
                worker_for("http://worker2:8080", "model-b"),
            ],
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_MODEL_AMBIGUOUS)
        );

        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![
                worker_for("http://worker1:8080", "model-a"),
                worker_for("http://worker2:8080", "model-a"),
            ],
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Stream(REASON_RETRY_FORFEITED)
        );
    }

    #[test]
    fn an_aliased_lone_model_decides_buffer() {
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![aliased_worker("http://worker1:8080")],
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_MODEL_AMBIGUOUS),
            "a body that may name an alias is read first"
        );

        router.worker_registry.publish_again();
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_MODEL_AMBIGUOUS),
            "a fleet published again keeps its aliases"
        );
    }

    #[test]
    fn a_fleet_replaced_behind_its_read_still_answers_for_its_own_models() {
        let declaring = |url: &str| {
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .model(ModelCard::new("model-a").with_alias("model-b"))
                .build()
        };
        let shadowing = BasicWorkerBuilder::new("http://worker2:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new("model-b"))
            .build();
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![declaring("http://worker1:8080"), shadowing],
        );
        let registry = &router.worker_registry;
        let read = registry.global_generation();
        assert!(!read.aliased(), "a served model shadows the alias");

        registry.register_or_replace(Arc::new(declaring("http://worker2:8080")));
        assert_eq!(registry.model_count(), 1);
        assert!(router.model_ambiguous(&read));
        assert!(router.model_ambiguous(&registry.global_generation()));
    }

    #[test]
    fn the_body_decision_asks_the_workers_once_a_generation() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        router
            .worker_registry
            .register_or_replace(Arc::new(plain_worker("http://worker1:8080")));
        let headers = headers_with_content_length(Some("64"));
        let streamed = BodyPath::Stream(REASON_RETRY_FORFEITED);
        let kept = || {
            let generation = router.worker_registry.global_generation();
            generation.body_facts(|_| panic!("no decision kept the answers"))
        };
        let plain = BodyFacts { mutates: false };

        assert_eq!(router.request_body_path(&headers, false), streamed);
        assert_eq!(kept(), Some(plain), "the first decision keeps the answers");
        assert_eq!(router.request_body_path(&headers, false), streamed);

        let mutating = BasicWorkerBuilder::new("http://worker2:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .dp_config(3, 8)
            .build();
        let joined = router
            .worker_registry
            .register_or_replace(Arc::new(mutating));
        assert_eq!(
            router.request_body_path(&headers, false),
            BodyPath::Buffer(REASON_WORKER_MUTATES_BODY)
        );
        assert_eq!(kept(), Some(BodyFacts { mutates: true }));
        router.worker_registry.remove(&joined).unwrap();
        assert_eq!(router.request_body_path(&headers, false), streamed);
        assert_eq!(kept(), Some(plain));
    }

    /// The reads of a worker's models to let by, then the ends of the pause.
    type ModelsPause = (usize, thread_mpsc::Sender<()>, thread_mpsc::Receiver<()>);

    #[derive(Debug)]
    pub(super) struct Wrapper {
        inner: BasicWorker,
        mutates: AtomicBool,
        asked: AtomicUsize,
        models_pause: parking_lot::Mutex<Option<ModelsPause>>,
    }

    impl Wrapper {
        fn around(url: &str) -> Self {
            Self {
                inner: plain_worker(url),
                mutates: AtomicBool::new(false),
                asked: AtomicUsize::new(0),
                models_pause: parking_lot::Mutex::new(None),
            }
        }

        pub(super) fn pausing(inner: BasicWorker, pause: ModelsPause) -> Self {
            Self {
                inner,
                models_pause: parking_lot::Mutex::new(Some(pause)),
                ..Self::around("http://unused:1")
            }
        }
    }

    #[async_trait]
    impl Worker for Wrapper {
        fn as_any(&self) -> &dyn std::any::Any {
            self.inner.as_any()
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> openai_protocol::worker::WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: openai_protocol::worker::WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.inner.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.inner.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.inner.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn any_model(&self, pick: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
            let mut pause = self.models_pause.lock();
            let due = pause.take_if(|(left, ..)| *left == 0);
            if let Some((left, ..)) = pause.as_mut() {
                *left -= 1;
            }
            drop(pause);
            if let Some((_, reached, resume)) = due {
                reached.send(()).expect("the test waits for the pause");
                let _ = resume.recv_timeout(Duration::from_secs(10));
            }
            self.inner.any_model(pick)
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
        fn mutates_request(&self) -> bool {
            self.asked.fetch_add(1, AtomicOrdering::SeqCst);
            self.mutates.load(AtomicOrdering::SeqCst)
        }
    }

    #[test]
    fn the_body_decision_asks_a_worker_of_another_type_every_time() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let wrapper = Arc::new(Wrapper::around("http://worker1:8080"));
        router
            .worker_registry
            .register_or_replace(Arc::clone(&wrapper) as Arc<dyn Worker>);
        let headers = headers_with_content_length(Some("64"));

        wrapper.mutates.store(true, AtomicOrdering::SeqCst);
        assert_eq!(
            router.request_body_path(&headers, false),
            BodyPath::Buffer(REASON_WORKER_MUTATES_BODY)
        );
        wrapper.mutates.store(false, AtomicOrdering::SeqCst);
        assert_eq!(
            router.request_body_path(&headers, false),
            BodyPath::Stream(REASON_RETRY_FORFEITED)
        );
        assert_eq!(wrapper.asked.load(AtomicOrdering::SeqCst), 2);
    }

    #[test]
    fn the_body_decision_asks_no_worker_behind_kept_answers() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let counted = Arc::new(Wrapper::around("http://worker1:8080"));
        router
            .worker_registry
            .register_or_replace(Arc::clone(&counted) as Arc<dyn Worker>);
        let headers = headers_with_content_length(Some("64"));
        let kept = BodyFacts { mutates: true };
        let generation = router.worker_registry.global_generation();
        assert_eq!(generation.body_facts(|_| Some(kept)), Some(kept));

        for _ in 0..2 {
            assert_eq!(
                router.request_body_path(&headers, false),
                BodyPath::Buffer(REASON_WORKER_MUTATES_BODY)
            );
        }
        assert_eq!(counted.asked.load(AtomicOrdering::SeqCst), 0);
    }

    #[test]
    fn the_body_decision_counts_the_body_edit_of_a_worker_a_batch_holds_back() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let registry = &router.worker_registry;
        registry.register_or_replace(Arc::new(Wrapper::around("http://worker1:8080")));
        let headers = headers_with_content_length(Some("64"));
        let editing = Arc::new(Wrapper::around("http://worker2:8080"));
        editing.mutates.store(true, AtomicOrdering::SeqCst);

        let path = registry.batch_membership(2, || {
            registry.register_or_replace(editing);
            router.request_body_path(&headers, false)
        });
        assert_eq!(path, BodyPath::Buffer(REASON_WORKER_MUTATES_BODY));
    }

    #[test]
    fn per_model_retry_override_keeps_small_bodies_buffered() {
        let mut router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        router.retry_config = RetryConfig {
            max_retries: 1,
            ..Default::default()
        };
        router.max_buffered_request_bytes = 1024;
        router.worker_registry.set_model_retry_config(
            "some-model",
            RetryConfig {
                max_retries: 3,
                ..Default::default()
            },
            true,
        );
        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_RETRYABLE)
        );
    }

    #[tokio::test]
    async fn model_less_generate_forwards_without_the_placeholder_model() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("model-a")])
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);
        let req: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hello" })).unwrap();
        assert_eq!(req.model, UNKNOWN_MODEL_ID);
        let response = router
            .route_typed_request(None, None, req, "/generate", UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let (_headers, body) = captured.lock().await.take().unwrap();
        let forwarded: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(forwarded["text"], "hello");
        assert!(
            forwarded.get("model").is_none(),
            "the wildcard placeholder leaked upstream: {forwarded}"
        );
    }

    fn dp_aware_worker(url: &str) -> BasicWorker {
        BasicWorkerBuilder::new(url)
            .dp_config(1, 2)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("model-a")])
            .build()
    }

    fn assert_rank_headers(headers: &HeaderMap, rank: Option<&str>) {
        for name in [DATA_PARALLEL_RANK_HEADER, ROUTED_DP_RANK_OVERRIDE_HEADER] {
            assert_eq!(
                headers.get(name).and_then(|v| v.to_str().ok()),
                rank,
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn dp_aware_worker_forwards_its_rank_on_generate() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![dp_aware_worker(&url)],
        );
        let req: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hello" })).unwrap();
        let response = router
            .route_typed_request(None, None, req, "/generate", UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let (headers, body) = captured.lock().await.take().unwrap();
        assert_rank_headers(&headers, Some("1"));
        let forwarded: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(forwarded["data_parallel_rank"], 1);
    }

    #[tokio::test]
    async fn dp_aware_worker_forwards_its_rank_on_chat_completions() {
        use openai_protocol::validated::Normalizable;

        let (url, captured) = spawn_capture_stub_on(
            "/v1/chat/completions",
            "application/json",
            r#"{"id":"x","object":"chat.completion","created":0,"model":"model-a","choices":[]}"#,
        )
        .await;
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![dp_aware_worker(&url)],
        );
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "model-a",
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        request.normalize();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let response = router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let (headers, body) = captured.lock().await.take().unwrap();
        assert_rank_headers(&headers, Some("1"));
        let forwarded: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(forwarded["data_parallel_rank"], 1);
    }

    #[tokio::test]
    async fn plain_worker_sends_no_rank_header() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("model-a")])
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);
        let req: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hello" })).unwrap();
        let response = router
            .route_typed_request(None, None, req, "/generate", UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let (headers, _body) = captured.lock().await.take().unwrap();
        assert_rank_headers(&headers, None);
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub servers live for the duration of the test process"
    )]
    async fn a_streamed_messages_request_takes_the_version_check() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut counts = Vec::new();
        let mut workers = Vec::new();
        for _ in 0..2 {
            let count = Arc::new(AtomicUsize::new(0));
            counts.push(Arc::clone(&count));
            let app = axum::Router::new().route(
                "/v1/messages",
                axum::routing::post(move || {
                    count.fetch_add(1, Ordering::SeqCst);
                    async { ([(CONTENT_TYPE, "application/json")], "{}") }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            workers.push(plain_worker(&format!("http://{addr}")));
        }
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
        let received = || -> Vec<usize> {
            counts
                .iter()
                .map(|count| count.load(Ordering::SeqCst))
                .collect()
        };
        let request = |version: Option<&'static str>| {
            let mut request = streamed_request(&[b"{\"max_tokens\":8,\"messages\":[]}"]);
            if let Some(version) = version {
                request
                    .headers_mut()
                    .insert("anthropic-version", HeaderValue::from_static(version));
            }
            request
        };

        let served = router
            .route_streaming_request(request(Some("2023-06-01")), "/v1/messages", false)
            .await
            .unwrap();
        assert_eq!(served.status(), StatusCode::OK);

        let refused = router
            .route_streaming_request(request(Some("2023-6-1")), "/v1/messages", false)
            .await
            .unwrap();
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_code_from_response(&refused),
            "invalid_anthropic_version"
        );

        let served = router
            .route_streaming_request(request(None), "/v1/messages", false)
            .await
            .unwrap();
        assert_eq!(served.status(), StatusCode::OK);
        assert_eq!(
            received(),
            [1, 1],
            "the refused request reached a worker or took a turn of the rotation"
        );
    }

    #[tokio::test]
    async fn streamed_request_forwards_chunked_and_relays_response() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);

        let response = router
            .route_streaming_request(
                streamed_request(&[b"{\"text\":\"", b"hello\"}"]),
                "/generate",
                false,
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get("x-smg-routed-worker-id").is_some());
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(body.as_ref(), br#"{"text":"ok"}"#);

        let (headers, body) = captured.lock().await.take().unwrap();
        assert_eq!(body.as_ref(), b"{\"text\":\"hello\"}");
        assert!(
            headers.get(CONTENT_LENGTH).is_none(),
            "streamed forward must not carry a Content-Length"
        );
        assert_eq!(
            headers
                .get(http::header::TRANSFER_ENCODING)
                .and_then(|v| v.to_str().ok()),
            Some("chunked")
        );
        assert_eq!(
            headers.get(CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("application/json")
        );
    }

    #[tokio::test]
    async fn streamed_sse_response_relays_as_event_stream() {
        let (url, _captured) = spawn_capture_stub("text/event-stream", "data: hi\n\n").await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);

        let response = router
            .route_streaming_request(
                streamed_request(&[b"{\"stream\":true}"]),
                "/generate",
                false,
            )
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("text/event-stream")
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(body.as_ref(), b"data: hi\n\n");
    }

    #[tokio::test]
    async fn oversized_streamed_body_yields_413() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
        let router = streaming_router(least_load_policy(), 8, vec![plain_worker(&url)]);

        let response = router
            .route_streaming_request(streamed_request(&[b"12345678", b"9"]), "/generate", false)
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            extract_error_code_from_response(&response),
            "request_body_too_large"
        );
        let rendered = handle.render();
        assert!(
            !rendered.contains("smg_router_request_errors_total"),
            "a client's oversized upload is not the router's error:\n{rendered}"
        );
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_router_upstream_responses_total{")
                    && line.contains("status_code=\"413\"")
                    && line.contains("error_code=\"request_body_too_large\"")
            }),
            "{rendered}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_streamed_body_yields_408_without_breaker_sample() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);

        let stalled_body = Body::from_stream(
            stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(b"{\"text\":\""))])
                .chain(stream::pending()),
        );
        let req = Request::builder()
            .method(Method::POST)
            .uri("/generate")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(CONTENT_LENGTH, 1024)
            .body(stalled_body)
            .unwrap();

        let response = router
            .route_streaming_request(req, "/generate", false)
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
        assert_eq!(
            extract_error_code_from_response(&response),
            "request_body_stalled"
        );
        let worker = &router.worker_registry.get_all()[0];
        assert!(
            worker.circuit_breaker_can_execute(),
            "a client-caused stall must not record a breaker failure"
        );
        let rendered = handle.render();
        assert!(
            !rendered.contains("smg_router_request_errors_total"),
            "a client's stall is not the router's error:\n{rendered}"
        );
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_router_upstream_responses_total{")
                    && line.contains("status_code=\"408\"")
                    && line.contains("error_code=\"request_body_stalled\"")
            }),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn aborted_streamed_body_yields_400_without_breaker_sample() {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);

        let aborted_body = Body::from_stream(stream::iter([
            Ok(Bytes::from_static(b"{\"text\":\"")),
            Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "client reset",
            )),
        ]));
        let req = Request::builder()
            .method(Method::POST)
            .uri("/generate")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(CONTENT_LENGTH, 1024)
            .body(aborted_body)
            .unwrap();

        let response = router
            .route_streaming_request(req, "/generate", false)
            .await
            .unwrap();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            extract_error_code_from_response(&response),
            "request_body_aborted"
        );
        let worker = &router.worker_registry.get_all()[0];
        assert!(
            worker.circuit_breaker_can_execute(),
            "a client abort must not record a breaker failure"
        );
        let rendered = handle.render();
        assert!(
            !rendered.contains("smg_router_request_errors_total"),
            "a client's abort is not the router's error:\n{rendered}"
        );
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_router_upstream_responses_total{")
                    && line.contains("status_code=\"400\"")
                    && line.contains("error_code=\"request_body_aborted\"")
            }),
            "{rendered}"
        );
    }

    async fn assert_falls_back_with_body_intact(router: &Router) {
        let req = router
            .route_streaming_request(
                streamed_request(&[b"{\"text\":\"hello\"}"]),
                "/generate",
                false,
            )
            .await
            .unwrap_err();

        let body = to_bytes(req.into_body(), usize::MAX).await.unwrap();
        assert_eq!(body.as_ref(), b"{\"text\":\"hello\"}");
    }

    #[tokio::test]
    async fn text_needing_policy_falls_back_to_buffered() {
        let router = streaming_router(
            cache_aware_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        assert_falls_back_with_body_intact(&router).await;
    }

    #[tokio::test]
    async fn a_body_that_may_name_an_alias_is_not_streamed_to_the_worker() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![aliased_worker(&url)]);

        let handed_back = router
            .route_streaming_request(
                streamed_request(&[b"{\"model\":\"model-a-latest\",\"text\":\"hello\"}"]),
                "/generate",
                false,
            )
            .await;

        let sent = captured.lock().await.take().map(|(_, body)| body);
        assert_eq!(
            sent, None,
            "the worker was sent the alias: a body that may name an alias is read first"
        );
        assert!(handed_back.is_err());
    }

    #[tokio::test]
    async fn an_active_alias_that_no_http_spec_names_is_not_streamed_to_the_worker() {
        let plain = || ModelCard::new("model-a");
        let aliased = || plain().with_alias("model-a-latest");
        let worker = |url: &str, mode, card| {
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(mode)
                .health_config(no_health_check())
                .model(card)
                .build()
        };
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let learned = worker(&url, ConnectionMode::Http, plain());
        learned.set_models(vec![aliased()]);
        let beside_grpc = vec![
            worker(&url, ConnectionMode::Http, plain()),
            worker("grpc://worker2:8080", ConnectionMode::Grpc, aliased()),
        ];

        let mut sent_the_alias = Vec::new();
        for (case, workers) in [
            ("a card set before the registration", vec![learned]),
            ("a gRPC worker of the model", beside_grpc),
        ] {
            let router = streaming_router(least_load_policy(), 1024 * 1024, workers);
            let named = router.worker_registry.resolve_model_alias("model-a-latest");
            assert_eq!(named.as_deref(), Some("model-a"), "{case}");

            let handed_back = router
                .route_streaming_request(
                    streamed_request(&[b"{\"model\":\"model-a-latest\",\"text\":\"hello\"}"]),
                    "/generate",
                    false,
                )
                .await;
            if captured.lock().await.take().is_some() || handed_back.is_ok() {
                sent_the_alias.push(case);
            }
        }
        assert_eq!(sent_the_alias, [""; 0], "the worker was sent the alias of");
    }

    fn with_header(mut req: Request<Body>, name: &'static str, value: &str) -> Request<Body> {
        req.headers_mut().insert(name, value.parse().unwrap());
        req
    }

    async fn routed_worker_id(router: &Router, req: Request<Body>) -> String {
        let response = router
            .route_streaming_request(req, "/generate", false)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response
            .headers()
            .get("x-smg-routed-worker-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string()
    }

    #[tokio::test]
    async fn the_routed_worker_header_and_the_event_mask_a_workers_credentials() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        let (url, _cap) = spawn_capture_stub("application/json", "{}").await;
        let with_secret = url.replacen("http://", "http://user:secret@", 1);
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&with_secret)],
        );

        let header = routed_worker_id(&router, streamed_request(&[b"{\"text\":\"hello\"}"])).await;

        assert_eq!(header, url.replacen("http://", "http://***@", 1));
        assert!(!header.contains("secret"), "{header}");
        assert!(!logs.contain("secret"));
        assert!(logs.contain(&url.replacen("http://", "http://***@", 1)));
    }

    #[tokio::test]
    async fn tokens_hint_streams_under_cache_aware_with_tree_affinity() {
        let (url_a, _cap_a) = spawn_capture_stub("application/json", "{}").await;
        let (url_b, _cap_b) = spawn_capture_stub("application/json", "{}").await;
        let router = streaming_router(
            cache_aware_policy(),
            1024 * 1024,
            vec![plain_worker(&url_a), plain_worker(&url_b)],
        );

        // The token tree pages by 16, so shorter hints train no affinity.
        let hint: String = (1..=32u32)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let first = routed_worker_id(
            &router,
            with_header(
                streamed_request(&[b"{\"text\":\"hello\"}"]),
                "x-smg-routing-tokens",
                &hint,
            ),
        )
        .await;
        let second = routed_worker_id(
            &router,
            with_header(
                streamed_request(&[b"{\"text\":\"other\"}"]),
                "x-smg-routing-tokens",
                &hint,
            ),
        )
        .await;
        assert_eq!(first, second, "same hint must stick to the tree tenant");
    }

    #[tokio::test]
    async fn invalid_tokens_hint_keeps_text_needing_policy_buffered() {
        let router = streaming_router(
            cache_aware_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        let over_cap = vec!["7"; 513].join(",");
        for hint in ["1,,3", over_cap.as_str()] {
            let req = with_header(
                streamed_request(&[b"{\"text\":\"hello\"}"]),
                "x-smg-routing-tokens",
                hint,
            );
            let req = router
                .route_streaming_request(req, "/generate", false)
                .await
                .unwrap_err();
            let body = to_bytes(req.into_body(), usize::MAX).await.unwrap();
            assert_eq!(body.as_ref(), b"{\"text\":\"hello\"}");
        }
    }

    #[test]
    fn routing_key_override_always_decides_buffer() {
        let cache_aware = streaming_router_with_key_override(
            cache_aware_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );

        let no_hint = headers_with_content_length(Some("64"));
        let mut key_hint = no_hint.clone();
        key_hint.insert("x-smg-routing-key", "request-unique-key".parse().unwrap());
        let mut tokens_hint = no_hint.clone();
        tokens_hint.insert("x-smg-routing-tokens", "1,2,3".parse().unwrap());
        for headers in [&no_hint, &key_hint, &tokens_hint] {
            assert_eq!(
                cache_aware.request_body_path(headers, false),
                BodyPath::Buffer(REASON_ROUTING_KEY_OVERRIDE)
            );
        }

        let text_free = streaming_router_with_key_override(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker("http://worker1:8080")],
        );
        assert_eq!(
            text_free.request_body_path(&no_hint, false),
            BodyPath::Buffer(REASON_ROUTING_KEY_OVERRIDE)
        );
    }

    #[tokio::test]
    async fn disabled_retries_release_parsed_request_before_upstream_responds() {
        let probe = Arc::new(());
        let (url, released) = spawn_release_gated_stub(Arc::downgrade(&probe)).await;
        let mut router =
            streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        router.retry_config = RetryConfig {
            max_retries: 1,
            ..Default::default()
        };

        let req = DropProbeRequest {
            text: "hello".to_string(),
            _probe: Arc::clone(&probe),
        };
        let response = router
            .route_typed_request(None, None, req, "/generate", UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            released.load(AtomicOrdering::SeqCst),
            "the parsed request must be freed before the upstream answers"
        );
    }

    #[tokio::test]
    async fn messages_count_tokens_forwards_to_the_selected_worker() {
        let (tx, mut rx) = mpsc::unbounded_channel::<(HeaderMap, Value)>();
        let app = axum::Router::new().route(
            "/v1/messages/count_tokens",
            axum::routing::post(move |headers: HeaderMap, body: Bytes| {
                let tx = tx.clone();
                async move {
                    let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let _ = tx.send((headers, body));
                    (
                        [(CONTENT_TYPE, "application/json")],
                        r#"{"input_tokens":42}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&format!("http://{addr}"))],
        );
        let body: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "system": "be brief",
            "messages": [{"role": "user", "content": "hello"}],
            "context_management": {"edits": []},
            "mcp_servers": [{"type": "url", "name": "tools", "url": "https://example.com"}],
        }))
        .unwrap();
        let mut headers = HeaderMap::new();
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("token-counting-2024-11-01"),
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = router
            .route_messages_count_tokens(Some(&headers), &tenant, body, UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&bytes[..], br#"{"input_tokens":42}"#);
        let (seen_headers, seen_body) = rx.recv().await.unwrap();
        assert_eq!(seen_headers["anthropic-version"], "2023-06-01");
        assert_eq!(seen_headers["anthropic-beta"], "token-counting-2024-11-01");
        assert_eq!(seen_body["system"], "be brief");
        assert_eq!(seen_body["context_management"], json!({"edits": []}));
        assert_eq!(
            seen_body["mcp_servers"],
            json!([
                {"type": "url", "name": "tools", "url": "https://example.com"}
            ])
        );
        assert!(seen_body.get("max_tokens").is_none());
    }

    #[tokio::test]
    async fn override_priority_header_reaches_the_worker_alone() {
        let (url, captured) = spawn_capture_stub("application/json", "{}").await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let mut headers = HeaderMap::new();
        headers.insert("X-Override-Priority", HeaderValue::from_static("7"));
        headers.insert("x-override-rid", HeaderValue::from_static("client-rid"));
        headers.insert(
            "x-override-bootstrap-host",
            HeaderValue::from_static("evil.invalid"),
        );

        let typed = router
            .route_typed_request(
                Some(&headers),
                None,
                DropProbeRequest {
                    text: "hello".to_string(),
                    _probe: Arc::new(()),
                },
                "/generate",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(typed.status(), StatusCode::OK);
        let (seen, _) = captured.lock().await.take().unwrap();
        assert_eq!(seen["x-override-priority"], "7");
        assert!(seen.get("x-override-rid").is_none());
        assert!(seen.get("x-override-bootstrap-host").is_none());

        let mut request = streamed_request(&[b"{\"text\":\"hello\"}"]);
        request.headers_mut().extend(headers);
        let streamed = router
            .route_streaming_request(request, "/generate", false)
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let (seen, _) = captured.lock().await.take().unwrap();
        assert_eq!(seen["x-override-priority"], "7");
        assert!(seen.get("x-override-rid").is_none());
        assert!(seen.get("x-override-bootstrap-host").is_none());
    }

    #[tokio::test]
    async fn messages_count_tokens_without_workers_is_not_forwarded() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        let body: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let response = router
            .route_messages_count_tokens(None, &tenant, body, "m")
            .await;

        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn max_tokens_zero_is_refused_by_the_relay_and_not_forwarded() {
        let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
        let app = axum::Router::new().route(
            "/v1/messages",
            axum::routing::post(move |body: Bytes| {
                let tx = tx.clone();
                async move {
                    let _ = tx.send(serde_json::from_slice(&body).unwrap_or(Value::Null));
                    (
                        [(CONTENT_TYPE, "application/json")],
                        r#"{"type":"message"}"#,
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&format!("http://{addr}"))],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request = |max_tokens: u32, stream: bool| -> CreateMessageRequest {
            serde_json::from_value(json!({
                "model": "m",
                "max_tokens": max_tokens,
                "stream": stream,
                "messages": [{"role": "user", "content": "hello"}],
            }))
            .unwrap()
        };

        for stream in [false, true] {
            let response = router
                .route_messages(
                    None,
                    &tenant,
                    Arc::new(request(0, stream)),
                    UNKNOWN_MODEL_ID,
                )
                .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                extract_error_code_from_response(&response),
                "max_tokens_zero_not_relayed"
            );
        }
        assert!(
            rx.try_recv().is_err(),
            "a refused request reached the worker"
        );

        let response = router
            .route_messages(
                None,
                &tenant,
                Arc::new(request(16, false)),
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let forwarded = rx.recv().await.unwrap();
        assert_eq!(forwarded["max_tokens"], 16);
    }

    #[tokio::test]
    async fn enabled_retries_replay_an_identical_body() {
        use tokio::sync::Mutex;

        let bodies: Arc<Mutex<Vec<Bytes>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&bodies);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        let app = axum::Router::new().route(
            "/generate",
            axum::routing::post(move |body: Bytes| {
                let sink = Arc::clone(&sink);
                let hits = Arc::clone(&hits_clone);
                async move {
                    sink.lock().await.push(body);
                    if hits.fetch_add(1, AtomicOrdering::SeqCst) == 0 {
                        (StatusCode::SERVICE_UNAVAILABLE, "busy").into_response()
                    } else {
                        (StatusCode::OK, "{}").into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&format!("http://{addr}"))],
        );
        router.retry_config = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 2,
            ..Default::default()
        };

        let req = DropProbeRequest {
            text: "replay me".to_string(),
            _probe: Arc::new(()),
        };
        let response = router
            .route_typed_request(None, None, req, "/generate", UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let bodies = bodies.lock().await;
        assert_eq!(bodies.len(), 2, "503 then 200 must mean two attempts");
        assert_eq!(bodies[0], bodies[1], "the retry must replay the same body");
    }

    #[tokio::test]
    async fn relayed_chat_body_keeps_the_clients_sampling_fields() {
        use openai_protocol::validated::Normalizable;
        use tokio::sync::Mutex;

        let bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&bodies);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |body: Bytes| {
                let sink = Arc::clone(&sink);
                async move {
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    let stream = body["stream"].as_bool().unwrap_or(false);
                    sink.lock().await.push(body);
                    if stream {
                        ([(CONTENT_TYPE, "text/event-stream")], "data: [DONE]\n\n").into_response()
                    } else {
                        ([(CONTENT_TYPE, "application/json")], "{}").into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&format!("http://{addr}"))],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for stream in [true, false] {
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4096,
                "min_tokens": 16,
                "ignore_eos": true,
                "temperature": 0.7,
                "top_p": 0.9,
                "seed": 7,
                "stream": stream,
            }))
            .unwrap();
            request.normalize();
            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
        }

        let bodies = bodies.lock().await;
        assert_eq!(bodies.len(), 2, "one streamed and one unary dispatch");
        for (body, stream) in bodies.iter().zip([true, false]) {
            assert_eq!(body["stream"], json!(stream));
            assert_eq!(
                body["max_tokens"],
                json!(4096),
                "the cap reaches the upstream under the name the client wrote"
            );
            assert!(
                body.get("max_completion_tokens").is_none(),
                "no field the client did not send"
            );
            assert_eq!(body["min_tokens"], json!(16));
            assert_eq!(body["ignore_eos"], json!(true));
            assert_eq!(body["temperature"], json!(0.7));
            assert_eq!(body["top_p"], json!(0.9));
            assert_eq!(body["seed"], json!(7));
        }
    }

    #[tokio::test]
    async fn the_relay_forwards_the_minimax_stream_usage_default() {
        use openai_protocol::validated::Normalizable;
        use tokio::sync::Mutex;

        let bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&bodies);
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |body: Bytes| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock()
                        .await
                        .push(serde_json::from_slice(&body).unwrap());
                    ([(CONTENT_TYPE, "text/event-stream")], "data: [DONE]\n\n").into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![plain_worker(&format!("http://{addr}"))],
        );
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for model in ["MiniMax-M3", "self-hosted-model"] {
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
            }))
            .unwrap();
            request.normalize();
            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{model}");
        }

        let bodies = bodies.lock().await;
        assert_eq!(bodies.len(), 2, "one dispatch per model");
        assert_eq!(
            bodies[0]["stream_options"]["include_usage"],
            json!(true),
            "the MiniMax stream asks the upstream for the usage chunk"
        );
        assert!(
            bodies[1].get("stream_options").is_none(),
            "a plain served model's stream carries no stream_options the client did not send: {}",
            bodies[1]
        );
    }

    #[tokio::test]
    async fn a_keyed_retry_moves_to_another_worker_after_a_transient_failure() {
        async fn stub(status: StatusCode, body: &'static str) -> (String, Arc<AtomicUsize>) {
            let hits = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&hits);
            let app = axum::Router::new().route(
                "/generate",
                axum::routing::post(move || {
                    let counter = Arc::clone(&counter);
                    async move {
                        counter.fetch_add(1, AtomicOrdering::SeqCst);
                        (status, body).into_response()
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub server lives for the duration of the test process"
            )]
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            (format!("http://{addr}"), hits)
        }
        let (refusing, refused) = stub(StatusCode::SERVICE_UNAVAILABLE, "busy").await;
        let (serving, served) = stub(StatusCode::OK, "{}").await;

        let mut router = streaming_router(
            PolicyConfig::ConsistentHashing,
            1024 * 1024,
            vec![plain_worker(&refusing), plain_worker(&serving)],
        );
        router.retry_config = RetryConfig {
            max_retries: 3,
            initial_backoff_ms: 1,
            max_backoff_ms: 2,
            ..Default::default()
        };

        for key in (0..64).map(|i| format!("session-{i}")) {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-routing-key", key.parse().unwrap());
            let refused_before = refused.load(AtomicOrdering::SeqCst);
            let served_before = served.load(AtomicOrdering::SeqCst);
            let response = router
                .route_typed_request(
                    Some(&headers),
                    None,
                    DropProbeRequest {
                        text: "pinned".to_string(),
                        _probe: Arc::new(()),
                    },
                    "/generate",
                    UNKNOWN_MODEL_ID,
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK, "key {key}");
            let refused_now = refused.load(AtomicOrdering::SeqCst) - refused_before;
            let served_now = served.load(AtomicOrdering::SeqCst) - served_before;
            if refused_now == 0 {
                assert_eq!(
                    served_now, 1,
                    "a key owned by the serving worker: one attempt"
                );
                continue;
            }
            assert_eq!(
                refused_now, 1,
                "the refusing worker sees the request once, not once per retry"
            );
            assert_eq!(served_now, 1, "the retry landed on the other worker");
            return;
        }
        panic!("no key hashed to the refusing worker");
    }

    #[tokio::test]
    async fn mutating_worker_falls_back_to_buffered() {
        let worker = BasicWorkerBuilder::new("http://worker1:8080")
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .dp_config(3, 8)
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);
        assert_falls_back_with_body_intact(&router).await;
    }

    #[tokio::test]
    async fn missing_worker_falls_back_to_buffered() {
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![]);
        assert_falls_back_with_body_intact(&router).await;
    }

    #[tokio::test]
    async fn upstream_timeout_is_a_gateway_timeout() {
        // Never accepted: the connect completes into the backlog and the request waits until the
        // client timeout fires.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = http_client_builder()
            .timeout(Duration::from_millis(100))
            .build()
            .unwrap();
        let err = client
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap_err();
        drop(listener);
        assert!(err.is_timeout());
        assert!(err.is_request(), "the kind reqwest gives a timeout");

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_timeout"
        );
        assert!(
            !is_retryable_response(&response),
            "the request's own timeout is its end, not a worker fault to route around"
        );
    }

    #[tokio::test]
    async fn a_timeout_below_the_client_is_not_the_requests_own() {
        let app = axum::Router::new().route(
            "/generate",
            axum::routing::post(|_body: Bytes| async { "{}" }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let body = stream::iter([
            Ok(Bytes::from_static(b"{\"text\":")),
            Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "the peer stopped answering",
            )),
        ]);
        let err = http_client()
            .post(format!("http://{addr}/generate"))
            .body(reqwest::Body::wrap_stream(body))
            .send()
            .await
            .unwrap_err();
        assert!(
            err.is_timeout(),
            "reqwest reads the io timeout as one: {err:?}"
        );
        assert!(!is_request_timeout(&err));

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_timeout"
        );
        assert!(is_retryable_response(&response));
    }

    #[tokio::test]
    async fn an_upstream_failures_answer_names_the_reason_and_not_the_worker() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        let err = http_client_builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap_err();
        assert!(err.url().is_some(), "reqwest attaches the URL to the error");

        let response = convert_reqwest_error(err);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_connection_failed"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.starts_with("error sending request: "), "{message}");
        assert!(!message.contains(&addr.to_string()), "{message}");
        assert!(!message.contains("URL"), "{message}");
    }

    #[tokio::test]
    async fn upstream_connection_failure_keeps_its_own_code() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        let err = http_client_builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap_err();
        assert!(err.is_connect());

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_connection_failed"
        );
        assert!(
            is_retryable_response(&response),
            "a connect failure before any byte is replayed, as before"
        );
    }

    #[tokio::test]
    async fn a_connection_closed_before_the_head_is_an_upstream_failure() {
        let (addr, _accepted) = flaky_upstream(usize::MAX).await;
        let err = http_client()
            .post(format!("http://{addr}/generate"))
            .body("{}")
            .send()
            .await
            .unwrap_err();
        assert!(err.is_request(), "{err:?}");
        assert!(!err.is_connect() && !err.is_timeout(), "{err:?}");

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_request_error"
        );
        assert!(is_retryable_response(&response));
    }

    #[tokio::test]
    async fn a_body_cut_short_is_an_upstream_failure() {
        let addr = spawn_short_body_stub().await;
        let response = http_client()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap();
        let err = response.bytes().await.unwrap_err();
        assert!(err.is_decode(), "{err:?}");
        assert!(!err.is_body(), "{err:?}");

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_decode_error"
        );
    }

    #[tokio::test]
    async fn a_body_cut_short_is_one_upstream_failure_on_every_buffered_route() {
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for route in ["proxied GET", "response cancel"] {
            let addr = spawn_short_body_stub().await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            worker_registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::new(format!("http://{addr}"))
                    .worker_type(WorkerType::Regular)
                    .health_config(no_health_check())
                    .build(),
            ));
            let router = Router {
                worker_registry,
                ..create_test_regular_router()
            };

            let response = match route {
                "proxied GET" => {
                    router
                        .proxy_get_request(Request::new(Body::empty()), "health")
                        .await
                }
                _ => router.cancel_response(None, &tenant, "resp_1").await,
            };

            assert_eq!(
                (
                    response.status(),
                    extract_error_code_from_response(&response)
                ),
                (StatusCode::BAD_GATEWAY, "read_response_body_failed"),
                "{route}"
            );
        }
    }

    #[tokio::test]
    async fn an_answer_that_does_not_decode_is_an_upstream_failure() {
        let (addr, _accepted) = flaky_upstream(0).await;
        let response = http_client()
            .get(format!("http://{addr}/generate"))
            .send()
            .await
            .unwrap();
        let err = response.json::<Value>().await.unwrap_err();
        assert!(err.is_decode(), "{err:?}");

        let response = convert_reqwest_error(err);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            response.headers()[error::HEADER_X_SMG_ERROR_CODE],
            "call_upstream_decode_error"
        );
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server task; lives no longer than the test"
    )]
    async fn spawn_short_body_stub() -> SocketAddr {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let _ = sock
                    .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 64\r\n\r\n{\"text\":")
                    .await;
                let _ = sock.shutdown().await;
            }
        });
        addr
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_cut_stub(
        path: &'static str,
        content_type: &'static str,
        chunks: &'static [&'static str],
        cut: bool,
    ) -> String {
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move || async move {
                let items: Vec<Result<Bytes, std::io::Error>> = chunks
                    .iter()
                    .map(|chunk| Ok(Bytes::from_static(chunk.as_bytes())))
                    .chain(cut.then(|| Err(std::io::Error::other("the engine went away"))))
                    .collect();
                let body = stream::iter(items).then(|item| async move {
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    item
                });
                ([(CONTENT_TYPE, content_type)], Body::from_stream(body))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_abrupt_cut_stub(path: &'static str, chunk: &'static str) -> String {
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move || async move {
                let head = stream::iter(vec![Ok(Bytes::from_static(chunk.as_bytes()))]);
                let cut = stream::once(async {
                    tokio::task::yield_now().await;
                    Err::<Bytes, std::io::Error>(std::io::Error::other("the engine went away"))
                });
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(head.chain(cut)),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    pub(super) fn half_open_worker(url: &str) -> BasicWorker {
        half_open_worker_closing_after(url, 1)
    }

    fn half_open_worker_closing_after(url: &str, successes: u32) -> BasicWorker {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                success_threshold: successes,
                timeout_duration: Duration::ZERO,
                ..Default::default()
            })
            .build();
        worker.record_circuit_breaker_outcome(false);
        worker.record_circuit_breaker_outcome(false);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
        worker
    }

    pub(super) fn fragile_worker(url: &str) -> BasicWorker {
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build()
    }

    fn streaming_chat_request() -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "m",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap()
    }

    fn sse_events(body: &str) -> Vec<&str> {
        body.split("\n\n")
            .filter(|event| !event.is_empty())
            .collect()
    }

    const CHAT_SSE_CHUNKS: &[&str] = &[
        "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
    ];

    const MESSAGES_SSE_CHUNKS: &[&str] = &[
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\
         \"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"m\",\
         \"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":1,\
         \"output_tokens\":0}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\
         \"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    ];

    #[tokio::test]
    async fn an_upstream_cut_mid_stream_ends_the_sse_response_with_a_typed_error_event_and_done() {
        let url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            true,
        )
        .await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![fragile_worker(&url)]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body ends cleanly after the error event");
        let body = std::str::from_utf8(&body).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 4, "{body}");
        assert_eq!(events[0], CHAT_SSE_CHUNKS[0].trim_end());
        assert_eq!(events[1], CHAT_SSE_CHUNKS[1].trim_end());
        let error: Value = serde_json::from_str(events[2].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(error["error"]["type"], "stream_error", "{body}");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("Stream error: "),
            "{body}"
        );
        assert_eq!(events[3], "data: [DONE]");
        let worker = &router.worker_registry.get_all()[0];
        assert!(
            !worker.circuit_breaker_can_execute(),
            "the cut is the worker's failure: its threshold-1 breaker opens"
        );
    }

    #[tokio::test]
    async fn a_streamed_heads_success_is_recorded_before_the_relay_can_sample_a_cut() {
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![half_open_worker("http://127.0.0.1:9")],
        );
        let worker = Arc::clone(&router.worker_registry.get_all()[0]);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let sample = |family: &str| {
            handle
                .render()
                .lines()
                .find(|line| {
                    line.starts_with(family) && line.contains(r#"worker="http://127.0.0.1:9""#)
                })
                .map(str::to_string)
        };
        let items: Vec<Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from_static(CHAT_SSE_CHUNKS[0].as_bytes())),
            Err(std::io::Error::other("the engine went away")),
        ];
        let upstream = http::Response::builder()
            .status(StatusCode::OK)
            .header(CONTENT_TYPE, "text/event-stream")
            .body(reqwest::Body::wrap_stream(stream::iter(items)))
            .unwrap();

        let mut load_guard = Some(WorkerLoadGuard::with_key(Arc::clone(&worker), None));
        let response = router
            .forward_worker_response(
                reqwest::Response::from(upstream),
                StreamRelayMode {
                    is_stream: true,
                    chat_wire: None,
                    usage: None,
                    samples: None,
                    keeps_frame: false,
                    hides_first_token: false,
                },
                RelaySource::new("m", "/v1/chat/completions", Arc::clone(&worker)),
                &mut load_guard,
            )
            .await;

        assert!(load_guard.is_none(), "the body holds it");

        assert!(head_success_recorded(&response));
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert!(
            sample("smg_worker_cb_outcomes_total{")
                .is_some_and(|line| line.contains(r#"outcome="success""#) && line.ends_with(" 1")),
            "{}",
            handle.render()
        );

        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = std::str::from_utf8(&body).unwrap();
        assert_eq!(sse_events(body).len(), 3, "{body}");
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(
            sample("smg_worker_cb_consecutive_failures{").as_deref(),
            Some(r#"smg_worker_cb_consecutive_failures{worker="http://127.0.0.1:9"} 1"#),
            "{}",
            handle.render()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cut_right_behind_the_head_is_sampled_after_the_heads_success_on_the_typed_route() {
        const ROUNDS: usize = 40;
        let url = spawn_abrupt_cut_stub("/v1/chat/completions", CHAT_SSE_CHUNKS[0]).await;
        let mut reopened = Vec::new();
        for round in 0..ROUNDS {
            let router = streaming_router(
                least_load_policy(),
                1024 * 1024,
                vec![half_open_worker(&url)],
            );
            let response = router
                .route_typed_request(
                    None,
                    None,
                    streaming_chat_request(),
                    "/v1/chat/completions",
                    UNKNOWN_MODEL_ID,
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let state = router.worker_registry.get_all()[0].circuit_breaker_state();
            if state != CircuitState::Closed {
                reopened.push((round, state));
            }
        }
        assert!(
            reopened.is_empty(),
            "the cut was sampled before the head's success in {} of {ROUNDS} rounds: {reopened:?}",
            reopened.len()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cut_right_behind_the_head_is_sampled_after_the_heads_success_on_the_streamed_route()
    {
        const ROUNDS: usize = 40;
        let url = spawn_abrupt_cut_stub("/generate", CHAT_SSE_CHUNKS[0]).await;
        let mut reopened = Vec::new();
        for round in 0..ROUNDS {
            let router = streaming_router(
                least_load_policy(),
                1024 * 1024,
                vec![half_open_worker(&url)],
            );
            let response = router
                .route_streaming_request(
                    streamed_request(&[b"{\"text\":\"hi\"}"]),
                    "/generate",
                    false,
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let state = router.worker_registry.get_all()[0].circuit_breaker_state();
            if state != CircuitState::Closed {
                reopened.push((round, state));
            }
        }
        assert!(
            reopened.is_empty(),
            "the cut was sampled before the head's success in {} of {ROUNDS} rounds: {reopened:?}",
            reopened.len()
        );
    }

    #[tokio::test]
    async fn a_streamed_heads_success_is_recorded_once_on_both_routes() {
        let url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![half_open_worker_closing_after(&url, 2)],
        );
        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            router.worker_registry.get_all()[0].circuit_breaker_state(),
            CircuitState::HalfOpen,
            "the typed route recorded the head's success once"
        );

        let url = spawn_cut_stub("/generate", "text/event-stream", CHAT_SSE_CHUNKS, false).await;
        let router = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![half_open_worker_closing_after(&url, 2)],
        );
        let response = router
            .route_streaming_request(
                streamed_request(&[b"{\"text\":\"hi\"}"]),
                "/generate",
                false,
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            router.worker_registry.get_all()[0].circuit_breaker_state(),
            CircuitState::HalfOpen,
            "the streamed route recorded the head's success once"
        );
    }

    #[tokio::test]
    async fn an_upstream_cut_inside_a_frame_writes_the_error_event_on_its_own_frame() {
        const CHUNKS: &[&str] = &[
            "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"con",
        ];
        let url = spawn_cut_stub("/v1/chat/completions", "text/event-stream", CHUNKS, true).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![fragile_worker(&url)]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body ends cleanly after the error event");
        let body = std::str::from_utf8(&body).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 4, "{body}");
        assert_eq!(events[0], CHUNKS[0].trim_end());
        assert_eq!(events[1], CHUNKS[1], "the partial frame stands alone");
        let error: Value = serde_json::from_str(events[2].strip_prefix("data: ").unwrap())
            .expect("the error event is a frame of its own");
        assert_eq!(error["error"]["type"], "stream_error", "{body}");
        assert_eq!(events[3], "data: [DONE]");
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_stalled_stream_stub(
        path: &'static str,
        content_type: &'static str,
        chunks: &'static [&'static str],
    ) -> String {
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move || async move {
                let sent =
                    stream::iter(chunks.iter().map(|chunk| {
                        Ok::<_, std::io::Error>(Bytes::from_static(chunk.as_bytes()))
                    }));
                (
                    [(CONTENT_TYPE, content_type)],
                    Body::from_stream(sent.chain(stream::pending())),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_stream_the_request_timeout_cuts_ends_with_the_timeouts_code() {
        let url =
            spawn_stalled_stream_stub("/v1/chat/completions", "text/event-stream", CHAT_SSE_CHUNKS)
                .await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .http_client(client_with_timeout(Duration::from_millis(300)))
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body ends cleanly after the error event");
        let body = std::str::from_utf8(&body).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 4, "{body}");
        let error: Value = serde_json::from_str(events[2].strip_prefix("data: ").unwrap())
            .expect("the error event is a frame of its own");
        assert_eq!(error["error"]["type"], "stream_error", "{body}");
        assert_eq!(
            error["error"]["code"], "call_upstream_timeout",
            "the event names the timeout as the 504 does: {body}"
        );
        assert_eq!(events[3], "data: [DONE]");
    }

    #[tokio::test]
    async fn streams_the_request_timeout_ends_open_the_breaker_at_its_threshold() {
        let url =
            spawn_stalled_stream_stub("/v1/chat/completions", "text/event-stream", CHAT_SSE_CHUNKS)
                .await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .http_client(client_with_timeout(Duration::from_secs(30)))
            .build();
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![worker]);
        let worker = Arc::clone(&router.worker_registry.get_all()[0]);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let chat = || {
            router.route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
        };

        for (stream, behind_it) in [(1, CircuitState::Closed), (2, CircuitState::Open)] {
            let response = chat().await;
            assert_eq!(response.status(), StatusCode::OK, "stream {stream}");
            tokio::time::pause();
            let body = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("the body ends cleanly after the error event");
            tokio::time::resume();
            let body = std::str::from_utf8(&body).unwrap();
            assert!(
                body.contains("call_upstream_timeout"),
                "stream {stream}: {body}"
            );
            assert_eq!(
                worker.circuit_breaker_state(),
                behind_it,
                "behind stream {stream} of the two the timeout ended"
            );
        }

        let response = chat().await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&response),
            "no_available_workers"
        );
        let rendered = handle.render();
        let outcomes: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_worker_cb_outcomes_total{"))
            .collect();
        assert_eq!(outcomes.len(), 1, "{rendered}");
        assert!(
            outcomes[0].contains(r#"outcome="failure""#) && outcomes[0].ends_with(" 2"),
            "{rendered}"
        );
    }

    #[tokio::test]
    async fn an_upstream_cut_on_a_messages_stream_ends_it_with_the_api_s_error_event() {
        let url = spawn_cut_stub(
            "/v1/messages",
            "text/event-stream",
            MESSAGES_SSE_CHUNKS,
            true,
        )
        .await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![fragile_worker(&url)]);
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();

        let response = router
            .route_typed_request(None, None, request, "/v1/messages", UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body ends cleanly after the error event");
        let body = std::str::from_utf8(&body).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 3, "{body}");
        let (name, data) = events[2].split_once("\ndata: ").unwrap();
        assert_eq!(name, "event: error", "{body}");
        let error: Value = serde_json::from_str(data).unwrap();
        assert_eq!(error["type"], "error");
        assert_eq!(error["error"]["type"], "api_error");
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .starts_with("Stream error: "),
            "{body}"
        );
        assert!(!body.contains("[DONE]"), "{body}");
        let worker = &router.worker_registry.get_all()[0];
        assert!(!worker.circuit_breaker_can_execute());
    }

    #[tokio::test]
    async fn an_upstream_cut_on_a_non_sse_body_still_ends_the_transfer_in_error_and_is_counted() {
        let url = spawn_cut_stub(
            "/v1/chat/completions",
            "application/json",
            &["{\"choices\":[{\"message\":{\"content\":\"par"],
            true,
        )
        .await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![fragile_worker(&url)]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            to_bytes(response.into_body(), usize::MAX).await.is_err(),
            "a cut JSON body is not made to look complete"
        );
        let worker = &router.worker_registry.get_all()[0];
        assert!(
            !worker.circuit_breaker_can_execute(),
            "the cut is the worker's failure: its threshold-1 breaker opens"
        );
    }

    #[tokio::test]
    async fn a_stream_the_upstream_completes_is_relayed_unchanged() {
        let url = spawn_cut_stub(
            "/v1/chat/completions",
            "text/event-stream",
            CHAT_SSE_CHUNKS,
            false,
        )
        .await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![fragile_worker(&url)]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(
            std::str::from_utf8(&body).unwrap(),
            CHAT_SSE_CHUNKS.concat()
        );
        let worker = &router.worker_registry.get_all()[0];
        assert!(worker.circuit_breaker_can_execute());
    }

    #[tokio::test]
    async fn a_refusal_is_marked_and_written_at_warn_within_the_allowance() {
        let errors = Arc::new(AtomicUsize::new(0));
        let refusal_lines = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(RefusalLineCounter {
            errors: Arc::clone(&errors),
            refusal_lines: Arc::clone(&refusal_lines),
        });
        let clock = placement::tests::refusal_log_clock();
        let router = create_test_regular_router();
        for worker in router.worker_registry.get_all() {
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        let allowance = usize::try_from(placement::REFUSAL_LINES_PER_SECOND).unwrap();
        let refusals = 5 * allowance;
        let cases = [
            (
                UNKNOWN_MODEL_ID,
                StatusCode::SERVICE_UNAVAILABLE,
                placement::NO_AVAILABLE_WORKERS_CODE,
            ),
            (
                "nobody-serves-this",
                StatusCode::NOT_FOUND,
                placement::MODEL_NOT_FOUND_CODE,
            ),
        ];
        let send = |model: &'static str, status: StatusCode, code: &'static str| {
            let router = &router;
            async move {
                let response = router
                    .route_typed_request(
                        None,
                        None,
                        DropProbeRequest {
                            text: "refused".to_string(),
                            _probe: Arc::new(()),
                        },
                        "/generate",
                        model,
                    )
                    .await;
                assert_eq!(response.status(), status, "{code}");
                assert_eq!(extract_error_code_from_response(&response), code);
                assert!(
                    response.extensions().get::<ReportedRefusal>().is_some(),
                    "the {code} refusal is marked as reported, so the access log keeps quiet"
                );
            }
        };

        for (i, &(model, status, code)) in cases.iter().enumerate() {
            for _ in 0..refusals {
                send(model, status, code).await;
            }
            assert_eq!(
                refusal_lines.load(AtomicOrdering::Relaxed),
                (i + 1) * allowance,
                "{refusals} refusals of {code} inside one second write {allowance} lines"
            );
        }
        clock.advance(placement::REFUSAL_LOG_WINDOW - Duration::from_millis(1));
        for (model, status, code) in cases {
            send(model, status, code).await;
        }
        assert_eq!(
            refusal_lines.load(AtomicOrdering::Relaxed),
            2 * allowance,
            "the allowance stays spent until the second ends"
        );
        clock.advance(Duration::from_millis(1));
        for (model, status, code) in cases {
            send(model, status, code).await;
        }
        assert_eq!(
            refusal_lines.load(AtomicOrdering::Relaxed),
            2 * allowance + 2,
            "a new second opens a fresh allowance for each kind"
        );
        assert_eq!(
            errors.load(AtomicOrdering::Relaxed),
            0,
            "a refusal is not an error of the gateway"
        );
    }

    #[test]
    fn a_refusal_this_router_answers_is_counted_as_unavailable() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        let router = create_test_regular_router();
        for worker in router.worker_registry.get_all() {
            worker.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let response = metrics::with_local_recorder(&recorder, || {
            runtime.block_on(router.route_typed_request(
                None,
                None,
                DropProbeRequest {
                    text: "refused".to_string(),
                    _probe: Arc::new(()),
                },
                "/generate",
                UNKNOWN_MODEL_ID,
            ))
        });
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&response),
            placement::NO_AVAILABLE_WORKERS_CODE
        );
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_router_request_errors_total{")
                    && line.contains("router_type=\"http\"")
                    && line.contains("backend_type=\"regular\"")
            })
            .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
        assert!(line.contains("error_type=\"unavailable\""), "{line}");
        assert!(line.ends_with(" 1"), "{line}");
    }

    #[test]
    fn an_exhausted_requests_last_retryable_answer_counts_as_its_error() {
        use crate::observability::metrics::test_support::render_with_recorder;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let hits = Arc::new(AtomicUsize::new(0));
        let rendered = render_with_recorder(|| {
            runtime.block_on(async {
                let mut workers = Vec::new();
                for _ in 0..2 {
                    let hits = Arc::clone(&hits);
                    let app = axum::Router::new().route(
                        "/generate",
                        axum::routing::post(move || {
                            let hits = Arc::clone(&hits);
                            async move {
                                hits.fetch_add(1, AtomicOrdering::SeqCst);
                                (
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    [(CONTENT_TYPE, "application/json")],
                                    r#"{"error":"busy"}"#,
                                )
                                    .into_response()
                            }
                        }),
                    );
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let addr = listener.local_addr().unwrap();
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "test stub server lives for the duration of the test process"
                    )]
                    tokio::spawn(async move {
                        axum::serve(listener, app).await.unwrap();
                    });
                    workers.push(plain_worker(&format!("http://{addr}")));
                }
                let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
                router.retry_config = fast_retry_config(2);
                let request: GenerateRequest =
                    serde_json::from_value(json!({ "text": "hello" })).unwrap();
                let response = router
                    .route_typed_request(None, None, request, "/generate", UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            });
        });
        assert_eq!(
            hits.load(AtomicOrdering::SeqCst),
            2,
            "one attempt per worker"
        );
        let errors: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_router_request_errors_total{"))
            .collect();
        assert!(
            errors.iter().any(|line| {
                line.contains("router_type=\"http\"")
                    && line.contains("backend_type=\"regular\"")
                    && line.contains("endpoint=\"generate\"")
                    && line.contains("error_type=\"backend_error\"")
                    && line.contains("reason=\"engine_unavailable\"")
                    && line.ends_with(" 1")
            }),
            "the exhausted request's last answer counts once as its error:\n{rendered}"
        );
        assert_eq!(errors.len(), 1, "one sample, one label set:\n{rendered}");
        assert!(
            rendered.lines().any(|line| {
                line.starts_with("smg_worker_retries_exhausted_total{")
                    && line.contains("endpoint=\"generate\"")
                    && line.ends_with(" 1")
            }),
            "{rendered}"
        );
        assert!(
            !rendered.contains("smg_router_request_duration_seconds"),
            "nothing succeeded, so no duration:\n{rendered}"
        );
    }

    #[test]
    fn a_streamed_requests_retryable_answer_counts_as_its_error() {
        use crate::observability::metrics::test_support::render_with_recorder;

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let rendered = render_with_recorder(|| {
            runtime.block_on(async {
                let app = axum::Router::new().route(
                    "/generate",
                    axum::routing::post(|| async {
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"error":"busy"}"#,
                        )
                            .into_response()
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test stub server lives for the duration of the test process"
                )]
                tokio::spawn(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                let router = streaming_router(
                    least_load_policy(),
                    1024 * 1024,
                    vec![plain_worker(&format!("http://{addr}"))],
                );
                let response = router
                    .route_streaming_request(
                        streamed_request(&[b"{\"text\":\"hello\"}"]),
                        "/generate",
                        false,
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            });
        });
        let errors: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_router_request_errors_total{"))
            .collect();
        assert_eq!(errors.len(), 1, "one sample, one label set:\n{rendered}");
        assert!(
            errors[0].contains("router_type=\"http\"")
                && errors[0].contains("backend_type=\"regular\"")
                && errors[0].contains("endpoint=\"generate\"")
                && errors[0].contains("error_type=\"backend_error\"")
                && errors[0].contains("reason=\"engine_unavailable\"")
                && errors[0].ends_with(" 1"),
            "{rendered}"
        );
        assert!(
            !rendered.contains("smg_worker_retries_exhausted_total"),
            "no retry budget was spent:\n{rendered}"
        );
    }

    const RELAY_DELTAS: usize = 12;
    /// The upstream parks after this many deltas until the client has read
    /// their text: whatever the client reads meanwhile left before the next
    /// delta existed, with no clock in the assertion.
    const RELAY_PARK_AFTER: usize = RELAY_DELTAS / 2;
    /// The client's patience per half; a path that held the deltas back
    /// fails here instead of hanging the suite.
    const RELAY_PATIENCE: Duration = Duration::from_secs(10);

    fn relay_text(i: usize) -> String {
        format!("{i:02}")
    }

    async fn spawn_parked_sse_worker(resume: Arc<tokio::sync::Notify>) -> String {
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move |_body: Bytes| {
                let resume = resume.clone();
                async move {
                    let frames = stream::unfold((0usize, resume), |(i, resume)| async move {
                        if i > RELAY_DELTAS {
                            return None;
                        }
                        if i == RELAY_PARK_AFTER {
                            resume.notified().await;
                        }
                        let frame = if i < RELAY_DELTAS {
                            format!(
                                "data: {{\"id\":\"chatcmpl-parked\",\"object\":\"chat.completion.chunk\",\
                                 \"created\":1700000000,\"model\":\"m\",\"choices\":[{{\"index\":0,\
                                 \"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                                relay_text(i)
                            )
                        } else {
                            "data: [DONE]\n\n".to_string()
                        };
                        Some((Ok::<_, std::io::Error>(Bytes::from(frame)), (i + 1, resume)))
                    });
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(frames),
                    )
                        .into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    async fn next_relayed_content_delta(body: &mut Body, pending: &mut Vec<u8>) -> Option<String> {
        loop {
            while let Some(end) = pending.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = pending.drain(..end + 2).collect();
                let event = String::from_utf8_lossy(&event);
                let Some(payload) = event.strip_prefix("data: ") else {
                    continue;
                };
                let Ok(json) = serde_json::from_str::<Value>(payload.trim()) else {
                    continue;
                };
                if let Some(content) = json["choices"][0]["delta"]["content"].as_str() {
                    if !content.is_empty() {
                        return Some(content.to_string());
                    }
                }
            }
            let frame = http_body_util::BodyExt::frame(body)
                .await?
                .expect("an SSE frame");
            if let Some(data) = frame.data_ref() {
                pending.extend_from_slice(data);
            }
        }
    }

    /// The content deltas of one streamed chat completion for `model` through
    /// the relay, in two halves: those read while the upstream was parked
    /// after its `RELAY_PARK_AFTER`th delta, and those read after it resumed.
    async fn relayed_content_deltas_around_the_park(model: &str) -> (Vec<String>, Vec<String>) {
        use openai_protocol::validated::Normalizable;

        let resume = Arc::new(tokio::sync::Notify::new());
        let url = spawn_parked_sse_worker(resume.clone()).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "stream": true,
        }))
        .unwrap();
        request.normalize();
        let response = router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK, "{model}");
        let mut body = response.into_body();
        let mut pending = Vec::new();

        let parked_text: String = (0..RELAY_PARK_AFTER).map(relay_text).collect();
        let mut parked = Vec::new();
        let read = tokio::time::timeout(RELAY_PATIENCE, async {
            while parked.concat() != parked_text {
                assert!(
                    parked_text.starts_with(&parked.concat()),
                    "{model}: the parked half read as {parked:?}"
                );
                let delta = next_relayed_content_delta(&mut body, &mut pending)
                    .await
                    .unwrap_or_else(|| panic!("{model}: the stream ended at {parked:?}"));
                parked.push(delta);
            }
        })
        .await;
        assert!(
            read.is_ok(),
            "{model}: the parked half did not reach the client within {RELAY_PATIENCE:?}: {parked:?}"
        );

        resume.notify_one();
        let mut resumed = Vec::new();
        let read = tokio::time::timeout(RELAY_PATIENCE, async {
            while let Some(delta) = next_relayed_content_delta(&mut body, &mut pending).await {
                resumed.push(delta);
            }
        })
        .await;
        assert!(
            read.is_ok(),
            "{model}: the stream did not end within {RELAY_PATIENCE:?} of the upstream resuming: {resumed:?}"
        );
        (parked, resumed)
    }

    async fn assert_relay_keeps_one_delta_per_event(model: &str) {
        let (parked, resumed) = relayed_content_deltas_around_the_park(model).await;
        let expected = |deltas: std::ops::Range<usize>| deltas.map(relay_text).collect::<Vec<_>>();
        assert_eq!(
            parked,
            expected(0..RELAY_PARK_AFTER),
            "{model}: one event per upstream delta while the upstream was parked"
        );
        assert_eq!(
            resumed,
            expected(RELAY_PARK_AFTER..RELAY_DELTAS),
            "{model}: one event per upstream delta after the upstream resumed"
        );
    }

    #[tokio::test]
    async fn the_relay_keeps_one_delta_per_event_for_deepseek() {
        assert_relay_keeps_one_delta_per_event("deepseek-v4.1").await;
    }

    #[tokio::test]
    async fn the_relay_keeps_one_delta_per_event_for_kimi() {
        assert_relay_keeps_one_delta_per_event("kimi-k3").await;
    }

    #[tokio::test]
    async fn the_relay_keeps_one_delta_per_event_for_glm() {
        assert_relay_keeps_one_delta_per_event("glm-5").await;
    }

    #[tokio::test]
    async fn the_relay_keeps_one_delta_per_event_for_a_plain_served_model() {
        assert_relay_keeps_one_delta_per_event("served-plain-relay-model").await;
    }

    /// Alias names are unique to this test: the table is process-wide.
    #[tokio::test]
    async fn the_relay_keeps_one_delta_per_event_for_a_served_model_aliased_under_a_kimi_name() {
        ProviderProfile::register_model_aliases([("kimi-k3-relay-guard", "served-relay-guard")]);
        assert_eq!(
            ProviderProfile::for_model("served-relay-guard"),
            ProviderProfile::Kimi
        );
        assert_relay_keeps_one_delta_per_event("served-relay-guard").await;
        assert_relay_keeps_one_delta_per_event("kimi-k3-relay-guard").await;
    }

    /// The relay uses the requested model even when the worker names a different one.
    #[tokio::test]
    async fn the_relay_sends_the_first_m31_flash_batch_early() {
        let (parked, resumed) = relayed_content_deltas_around_the_park("MiniMax-M3.1-Flash").await;
        assert_eq!(parked, ["000102", "030405"]);
        assert_eq!(resumed.concat(), "060708091011");
    }

    #[tokio::test]
    async fn the_relay_re_slices_a_minimax_stream_as_the_contract_asks() {
        let (parked, resumed) = relayed_content_deltas_around_the_park("MiniMax-M3").await;
        assert!(
            parked.len() < RELAY_PARK_AFTER,
            "re-sliced into fewer events than upstream deltas, got {parked:?}"
        );
        let all: String = parked.iter().chain(&resumed).map(String::as_str).collect();
        let expected: String = (0..RELAY_DELTAS).map(relay_text).collect();
        assert_eq!(
            all, expected,
            "the re-slicing changes the cuts, not the text"
        );
    }

    #[derive(Debug)]
    struct BufferingStub;

    #[async_trait]
    impl RouterTrait for BufferingStub {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn router_type(&self) -> &'static str {
            "stub"
        }
    }

    fn echo_app(state: StreamBodyState) -> axum::Router {
        let echo = || axum::routing::post(|body: Bytes| async move { body });
        axum::Router::new()
            .route("/v1/chat/completions", echo())
            .route("/generate", echo())
            .route("/other", echo())
            .route_layer(state.layer())
    }

    async fn posted(app: axum::Router, request: Request<Body>) -> (StatusCode, Bytes) {
        use tower::ServiceExt;

        let response = app.oneshot(request).await.unwrap();
        let status = response.status();
        (
            status,
            to_bytes(response.into_body(), usize::MAX).await.unwrap(),
        )
    }

    fn sized_post(path: &str, body: impl Into<Bytes>) -> Request<Body> {
        let body = body.into();
        Request::builder()
            .method(Method::POST)
            .uri(path)
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .header(CONTENT_LENGTH, body.len())
            .body(Body::from(body))
            .unwrap()
    }

    #[tokio::test]
    async fn the_stream_body_layer_passes_a_buffering_family_and_other_routes_through() {
        let context = create_test_app_context();
        let app = echo_app(StreamBodyState::new(Arc::new(BufferingStub), context));

        assert_eq!(
            posted(
                app.clone(),
                sized_post("/v1/chat/completions", r#"{"a":1}"#)
            )
            .await,
            (StatusCode::OK, Bytes::from_static(br#"{"a":1}"#))
        );
        assert_eq!(
            posted(app, sized_post("/other", "plain")).await,
            (StatusCode::OK, Bytes::from_static(b"plain"))
        );
    }

    #[tokio::test]
    async fn messages_controls_precede_http_admission() {
        let seen: Arc<std::sync::Mutex<Vec<Value>>> = Arc::default();
        let cap = Arc::clone(&seen);
        let app = axum::Router::new().fallback(axum::routing::any(move |req: Request<Body>| {
            let cap = Arc::clone(&cap);
            async move {
                if let Ok(json) = serde_json::from_slice::<Value>(
                    &to_bytes(req.into_body(), usize::MAX).await.unwrap_or_default(),
                ) {
                    cap.lock().unwrap().push(json);
                }
                (
                    [(CONTENT_TYPE, "application/json")],
                    r#"{"id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"model":"m","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
                )
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only stub upstream aborted at test end"
        )]
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        for (name, initial_cards, req_model, is_deepseek) in [
            (
                "direct",
                Some(vec![ModelCard::new("deepseek-v4-pro")]),
                "deepseek-v4-pro",
                true,
            ),
            ("lazy", None, "deepseek-v4-pro", true),
            (
                "glm-alias",
                Some(vec![
                    ModelCard::new("glm-5.2").with_alias("card-alias/deepseek-v4-pro")
                ]),
                "card-alias/deepseek-v4-pro",
                false,
            ),
        ] {
            seen.lock().unwrap().clear();
            let mut builder = BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check());
            if let Some(cards) = initial_cards {
                builder = builder.models(cards);
            }
            let router = without_engine(streaming_router(
                least_load_policy(),
                1024 * 1024,
                vec![builder.build()],
            ));
            if name == "lazy" {
                let w = router.worker_registry.get_all()[0].clone();
                assert!(!single_worker_mutates_messages(w.as_ref()));
                assert!(router
                    .worker_registry
                    .refresh_models(&w, vec![ModelCard::new("deepseek-v4-pro")]));
                assert!(single_worker_mutates_messages(w.as_ref()));
            }
            holds::holding_rpm_on(&router, 1).await;

            let mut stream_req = sized_post(
                "/v1/messages",
                json!({"model": req_model, "max_tokens": 32, "thinking": {"type": "enabled"}, "top_k": 0, "messages": [{"role": "user", "content": "hi"}]}).to_string(),
            );
            stream_req
                .headers_mut()
                .insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
            stream_req
                .extensions_mut()
                .insert(TenantRequestMeta::new(TenantKey::new("t-pre")));
            assert!(
                router
                    .route_streaming_request(stream_req, "/v1/messages", false)
                    .await
                    .is_err(),
                "{name}"
            );

            let tenant = TenantRequestMeta::new(TenantKey::new("t-pre"));
            let route_model = if name == "lazy" {
                UNKNOWN_MODEL_ID
            } else {
                req_model
            };
            let bad: CreateMessageRequest = serde_json::from_value(if is_deepseek {
                json!({"model": req_model, "max_tokens": 32, "output_config": {"effort": "extreme"}, "messages": [{"role": "user", "content": "hi"}]})
            } else {
                json!({"model": req_model, "max_tokens": 32, "thinking": {"type": "enabled"}, "messages": [{"role": "user", "content": "hi"}]})
            }).unwrap();
            assert_eq!(
                router
                    .route_messages(None, &tenant, Arc::new(bad), route_model)
                    .await
                    .status(),
                StatusCode::BAD_REQUEST,
                "{name}"
            );
            assert!(seen.lock().unwrap().is_empty(), "{name}");

            let ok: CreateMessageRequest = serde_json::from_value(if is_deepseek {
                json!({"model": req_model, "max_tokens": 32, "thinking": {"type": "enabled", "budget_tokens": 0}, "top_k": 0, "output_config": {"effort": "ultra"}, "messages": [{"role": "user", "content": "hi"}]})
            } else {
                json!({"model": req_model, "max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 1024}, "top_k": 40, "messages": [{"role": "user", "content": "hi"}]})
            }).unwrap();
            assert_eq!(
                router
                    .route_messages(None, &tenant, Arc::new(ok), route_model)
                    .await
                    .status(),
                StatusCode::OK,
                "{name}"
            );
            let forwarded = seen.lock().unwrap().pop().expect("upstream request");
            if is_deepseek {
                assert_eq!(
                    (
                        &forwarded["thinking"]["budget_tokens"],
                        forwarded.get("top_k"),
                        &forwarded["output_config"]["effort"]
                    ),
                    (&json!(0), None, &json!("max")),
                    "{name}"
                );
            } else {
                assert_eq!(
                    (&forwarded["thinking"]["budget_tokens"], &forwarded["top_k"]),
                    (&json!(1024), &json!(40)),
                    "{name}"
                );
            }
        }
        // Directly served DeepSeek shadowing a non-DeepSeek startup alias still buffers and
        // enforces DeepSeek effort/top_k controls.
        const SHADOW_DS: &str = "toggle-projection/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([(SHADOW_DS, "toggle-projection/MiniMax-M3")]);
        seen.lock().unwrap().clear();
        let shadowed = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new(SHADOW_DS)])
                .build()],
        );
        let mut shadow_stream = sized_post(
            "/v1/messages",
            json!({"model": SHADOW_DS, "max_tokens": 32, "output_config": {"effort": "extreme"}, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        );
        shadow_stream
            .headers_mut()
            .insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        assert!(shadowed
            .route_streaming_request(shadow_stream, "/v1/messages", false)
            .await
            .is_err());
        let shadow_tenant = TenantRequestMeta::new(TenantKey::new("t-pre"));
        let shadow_bad: CreateMessageRequest = serde_json::from_value(json!({
            "model": SHADOW_DS, "max_tokens": 32, "output_config": {"effort": "extreme"},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(
            shadowed
                .route_messages(None, &shadow_tenant, Arc::new(shadow_bad), SHADOW_DS)
                .await
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert!(seen.lock().unwrap().is_empty());
        let shadow_ok: CreateMessageRequest = serde_json::from_value(json!({
            "model": SHADOW_DS, "max_tokens": 32, "top_k": 40,
            "output_config": {"effort": "ultra"},
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        assert_eq!(
            shadowed
                .route_messages(None, &shadow_tenant, Arc::new(shadow_ok), SHADOW_DS)
                .await
                .status(),
            StatusCode::OK
        );
        let forwarded = seen.lock().unwrap().pop().expect("shadow upstream");
        assert_eq!(
            (
                forwarded.get("top_k"),
                &forwarded["output_config"]["effort"]
            ),
            (None, &json!("max"))
        );

        let plain_glm = streaming_router(
            least_load_policy(),
            1024 * 1024,
            vec![BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .models(vec![ModelCard::new("glm-5.2")])
                .build()],
        );
        let mut glm_req = sized_post(
            "/v1/messages",
            json!({"model": "glm-5.2", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        );
        glm_req
            .headers_mut()
            .insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        assert_eq!(
            plain_glm
                .route_streaming_request(glm_req, "/v1/messages", false)
                .await
                .expect("single-model non-DeepSeek worker streams")
                .status(),
            StatusCode::OK
        );
        server.abort();

        let empty = Router::new(&create_test_app_context()).await.unwrap();
        let count_bad: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": "deepseek-v4-pro", "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "extreme"},
        }))
        .unwrap();
        assert_eq!(
            empty
                .route_messages_count_tokens(
                    None,
                    &TenantRequestMeta::new(TenantKey::new("t-empty")),
                    count_bad,
                    "deepseek-v4-pro"
                )
                .await
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn the_stream_body_layer_declines_to_the_route_and_streams_past_it() {
        let (url, captured) = spawn_capture_stub("application/json", r#"{"text":"ok"}"#).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let context = create_test_app_context();
        let app = echo_app(StreamBodyState::new(Arc::new(router), context));

        assert_eq!(
            posted(app.clone(), sized_post("/other", "plain")).await,
            (StatusCode::OK, Bytes::from_static(b"plain"))
        );
        assert!(
            captured.lock().await.is_none(),
            "a request outside the typed set reached the upstream"
        );

        let declined = Request::builder()
            .method(Method::POST)
            .uri("/generate")
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .body(Body::from(r#"{"text":"hello"}"#))
            .unwrap();
        assert_eq!(
            posted(app.clone(), declined).await,
            (StatusCode::OK, Bytes::from_static(br#"{"text":"hello"}"#))
        );
        assert!(
            captured.lock().await.is_none(),
            "a declined request reached the upstream"
        );

        let (status, body) = posted(app, streamed_request(&[b"{\"text\":\"", b"hello\"}"])).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), br#"{"text":"ok"}"#);
        let (_headers, forwarded) = captured.lock().await.take().unwrap();
        assert_eq!(forwarded.as_ref(), b"{\"text\":\"hello\"}");
    }

    #[tokio::test]
    async fn the_stream_body_layer_answers_a_preempted_streamed_request() {
        use tokio_util::sync::CancellationToken;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let context = create_test_app_context();
        let app = echo_app(StreamBodyState::new(Arc::new(router), context));

        let token = CancellationToken::new();
        let mut request = streamed_request(&[b"{\"text\":\"hello\"}"]);
        request.extensions_mut().insert(token.clone());
        token.cancel();
        let (status, _) = posted(app, request).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        drop(listener);
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn spawn_sized_worker(body: &'static str, content_type: &'static str) -> String {
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(move || async move { ([(CONTENT_TYPE, content_type)], body) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    const SIZED_DELTA_BODY: &str = "data: {\"id\":\"sized\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
                            \"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\
                            \"finish_reason\":null}]}\n\n\
                            data: {\"id\":\"sized\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
                            \"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\
                            \"finish_reason\":null}]}\n\n\
                            data: [DONE]\n\n";

    #[tokio::test]
    async fn a_typed_routes_event_stream_is_one_however_the_worker_spells_its_type() {
        use openai_protocol::validated::Normalizable;

        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let mut answers = Vec::new();
        for content_type in ["text/event-stream", "Text/Event-Stream"] {
            let url = spawn_sized_worker(SIZED_DELTA_BODY, content_type).await;
            let router =
                streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "served-plain-relay-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
                "stream": true,
            }))
            .unwrap();
            request.normalize();
            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{content_type}");
            let sized = response.headers().contains_key(CONTENT_LENGTH);
            let bytes = http_body_util::BodyExt::collect(response.into_body())
                .await
                .unwrap()
                .to_bytes();
            answers.push((sized, bytes));
        }
        assert!(!answers[0].0, "an event stream carries no upstream length");
        assert_eq!(
            answers[1], answers[0],
            "the answer under `Text/Event-Stream` is the one under `text/event-stream`"
        );
    }

    #[tokio::test]
    async fn a_passed_through_event_stream_is_relayed_however_the_worker_spells_its_type() {
        for content_type in ["text/event-stream", "Text/Event-Stream"] {
            let (url, _captured) = spawn_capture_stub(content_type, SIZED_DELTA_BODY).await;
            let router = streaming_router(PolicyConfig::RoundRobin, 64, vec![plain_worker(&url)]);

            let response = router
                .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{content_type}");
            let bytes = http_body_util::BodyExt::collect(response.into_body())
                .await
                .unwrap()
                .to_bytes();
            assert_eq!(bytes, SIZED_DELTA_BODY.as_bytes(), "{content_type}");
        }
    }

    #[tokio::test]
    async fn a_streamed_sse_relay_drops_the_upstreams_content_length() {
        use openai_protocol::validated::Normalizable;

        let url = spawn_sized_worker(SIZED_DELTA_BODY, "text/event-stream").await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for model in ["MiniMax-M3", "served-plain-relay-model"] {
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
                "stream": true,
            }))
            .unwrap();
            request.normalize();
            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{model}");
            assert!(
                !response.headers().contains_key(CONTENT_LENGTH),
                "{model}: the Content-Length of a sized upstream answer"
            );
            let bytes = http_body_util::BodyExt::collect(response.into_body())
                .await
                .unwrap()
                .to_bytes();
            let text: String = sse_events(std::str::from_utf8(&bytes).unwrap())
                .iter()
                .filter_map(|event| event.strip_prefix("data: "))
                .filter_map(|data| serde_json::from_str::<Value>(data).ok())
                .filter_map(|json| {
                    json["choices"][0]["delta"]["content"]
                        .as_str()
                        .map(str::to_owned)
                })
                .collect();
            assert_eq!(text, "Hello", "{model}: the text is whole");
        }
    }

    #[tokio::test]
    async fn a_streamed_relay_keeps_the_content_length_of_a_sized_non_sse_answer() {
        use openai_protocol::validated::Normalizable;

        let url = spawn_sized_worker(SIZED_DELTA_BODY, "application/json").await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for model in ["MiniMax-M3", "served-plain-relay-model"] {
            let mut request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
                "stream": true,
            }))
            .unwrap();
            request.normalize();
            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{model}");
            assert_eq!(
                response
                    .headers()
                    .get(CONTENT_LENGTH)
                    .and_then(|length| length.to_str().ok()),
                Some(SIZED_DELTA_BODY.len().to_string().as_str()),
                "{model}: the upstream's Content-Length of a sized non-SSE answer"
            );
            let bytes = http_body_util::BodyExt::collect(response.into_body())
                .await
                .unwrap()
                .to_bytes();
            assert_eq!(
                bytes.as_ref(),
                SIZED_DELTA_BODY.as_bytes(),
                "{model}: the bytes are whole"
            );
        }
    }

    #[tokio::test]
    async fn a_typed_request_renders_no_text_for_a_policy_that_reads_none() {
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        let salted: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "cache_salt": "tenant-a",
        }))
        .unwrap();
        assert!(router.routing_derivatives(None, &request).text.is_none());
        assert!(router.routing_derivatives(None, &salted).text.is_some());

        let reads_text = streaming_router(
            PolicyConfig::PrefixHash {
                prefix_token_count: 256,
                load_factor: 1.25,
                balance_abs_threshold: 10,
                cache_boundaries: vec![],
            },
            1024 * 1024,
            vec![],
        );
        assert!(reads_text
            .routing_derivatives(None, &request)
            .text
            .is_some());

        let router =
            streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![]);
        let _heard = hearing_engine_on(&router.policy_registry);
        assert!(router.routing_derivatives(None, &request).text.is_none());
        assert!(router.routing_derivatives(None, &salted).text.is_some());
    }

    #[tokio::test]
    async fn a_decisions_request_routes_on_a_marker_at_the_place_of_each_image() {
        let make = |parts: Value| -> DecisionsRequest {
            serde_json::from_value(json!({
                "model": "m",
                "input": [{"role": "user", "content": parts}],
                "questions": [{"type": "predicate", "instructions": "Is this positive?"}],
            }))
            .unwrap()
        };
        let round_robin = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![]);
        let cache_aware = streaming_router(cache_aware_policy(), 1024 * 1024, vec![]);
        let text = json!({"type": "input_text", "text": "what does it show"});
        let image = |data: &str| {
            json!({
                "type": "input_image",
                "image_url": format!("data:image/png;base64,{data}"),
            })
        };
        let around = |part: Value| json!([text, part, text]);

        let plain = make(json!([text, text]));
        assert!(round_robin.routing_derivatives(None, &plain).text.is_none());
        assert_eq!(
            cache_aware
                .routing_derivatives(None, &plain)
                .text
                .as_deref(),
            Some("what does it show what does it show")
        );

        let with_a = make(around(image("AAAA")));
        let with_b = make(around(image("BBBB")));
        let first = cache_aware.routing_derivatives(None, &with_a).text.unwrap();
        let other = cache_aware.routing_derivatives(None, &with_b).text.unwrap();
        assert_eq!(
            first,
            cache_aware.routing_derivatives(None, &with_a).text.unwrap()
        );
        assert_eq!(first[..18], other[..18]);
        assert_ne!(first[18..34], other[18..34]);
        assert!(first.starts_with("what does it show ") && first.ends_with(" what does it show"));
        assert_eq!(first.len(), 18 + 256 + 18);
        assert_eq!(first[18..274], first[18..34].repeat(16));

        let plain_words = plain.estimated_input_tokens(None);
        assert_eq!(with_a.estimated_input_tokens(Some(&first)), plain_words);
        assert_eq!(with_a.estimated_input_tokens(None), plain_words);
    }

    /// A typed request Grand Central placed reaches the engine by its
    /// load guard and by its answer: one dispatch where this route makes
    /// the guard, and one end with the status the attempt recorded, told
    /// through the answer the attempt keeps. No release.
    #[tokio::test]
    async fn the_engine_hears_a_typed_request_by_its_load_guard() {
        let url = spawn_sized_worker(r#"{"choices":[]}"#, "application/json").await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();

        let response = router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);

        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", "completed Ok 200"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_the_tokens_of_an_answer_this_router_reads() {
        const WHOLE: &str = r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}"#;
        const STREAMED: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                                data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n\
                                data: [DONE]\n\n";
        for (body, content_type, streamed, limited) in [
            (WHOLE, "application/json", false, false),
            (STREAMED, "text/event-stream", true, false),
            (WHOLE, "application/json", false, true),
            (STREAMED, "text/event-stream", true, true),
        ] {
            let url = spawn_sized_worker(body, content_type).await;
            let router = streaming_router_with_registry(
                Arc::new(engine_registry()),
                1024 * 1024,
                vec![plain_worker(&url)],
            );
            let heard = hearing_engine_on(&router.policy_registry);
            if limited {
                limiting_tokens_on(&router.policy_registry);
            }
            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "stream": streamed,
                "messages": [{"role": "user", "content": "hello"}],
            }))
            .unwrap();

            let response = router
                .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "streamed={streamed} limited={limited}"
            );
            drop(http_body_util::BodyExt::collect(response.into_body()).await);

            let completed = if limited {
                "completed Ok 200 in 7 out 9 cached 4"
            } else {
                "completed Ok 200"
            };
            assert_eq!(
                heard_after(&heard, 3).await,
                ["issued", "dispatched Single", completed],
                "streamed={streamed} limited={limited}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_hears_the_tokens_of_a_whole_generate_answer() {
        const SAMPLES: &str = r#"[{"meta_info":{"prompt_tokens":7,"completion_tokens":9}},{"meta_info":{"prompt_tokens":7,"completion_tokens":4}}]"#;
        const OTHER: &str = r#"{"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;
        for (body, completed) in [
            (SAMPLES, "completed Ok 200 in 7 out 13"),
            (OTHER, "completed Ok 200"),
        ] {
            let (url, _captured) = spawn_capture_stub("application/json", body).await;
            let router = streaming_router_with_registry(
                Arc::new(engine_registry()),
                1024 * 1024,
                vec![plain_worker(&url)],
            );
            let heard = hearing_engine_on(&router.policy_registry);
            limiting_tokens_on(&router.policy_registry);
            let request: GenerateRequest = serde_json::from_value(json!({
                "text": "a prompt",
                "sampling_params": {"n": 2},
            }))
            .unwrap();

            let response = router
                .route_typed_request(None, None, request, "/generate", UNKNOWN_MODEL_ID)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            drop(response);

            assert_eq!(
                heard_of(&heard),
                ["issued", "dispatched Single", completed],
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_reads_the_output_limit_a_typed_request_states() {
        let url = spawn_sized_worker(r#"{"choices":[]}"#, "application/json").await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "max_completion_tokens": 64,
        }))
        .unwrap();

        let response = router
            .route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);

        assert_eq!(
            *heard.lock().expect("the stage heard"),
            [
                "limit 64",
                "issued",
                "dispatched Single",
                "completed Ok 200"
            ]
        );
    }

    fn heard_of(heard: &placement::tests::Heard) -> Vec<String> {
        heard.lock().expect("the stage heard").clone()
    }

    async fn heard_after(heard: &placement::tests::Heard, words: usize) -> Vec<String> {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let said = heard_of(heard);
                if said.len() >= words {
                    return said;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| heard_of(heard))
    }

    #[tokio::test]
    async fn the_engine_hears_the_status_a_worker_answered() {
        for (status, word) in [
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "completed ServerError 500",
            ),
            (StatusCode::BAD_REQUEST, "completed ClientError 400"),
        ] {
            let (url, hits) = fixed_status_upstream(&["/generate"], status).await;
            let router = breaker_router(&[&url], fast_retry_config(1), 5);
            let router = without_engine(router);
            let heard = hearing_engine_on(&router.policy_registry);

            let response = generate(&router, "a prompt").await;
            drop(response);

            assert_eq!(hits.load(AtomicOrdering::SeqCst), 1, "{status}");
            assert_eq!(
                heard_of(&heard),
                ["issued", "dispatched Single", word],
                "{status}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_hears_a_failed_connection_as_the_routers_status() {
        // A port nobody listens on, held refused for the whole case: a port
        // bound and let go is drawn by a neighbouring case's listener.
        let refused = RefusedAddress::reserve();
        let url = refused.http_url();
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let router = without_engine(router);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = generate(&router, "a prompt").await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_refused_decisions_answer_as_the_servers_error() {
        let (url, hits) = fixed_status_upstream(&[UPSTREAM_ROUTE], StatusCode::OK).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build();
        let mut router =
            streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![worker]);
        router.retry_config = fast_retry_config(1);
        let heard = hearing_engine_on(&router.policy_registry);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: DecisionsRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "The sky is blue.",
            "questions": [{"type": "predicate", "instructions": "Is the sky blue?"}],
        }))
        .unwrap();

        let response = router
            .route_decisions(None, &tenant, request, UNKNOWN_MODEL_ID)
            .await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(hits.load(AtomicOrdering::SeqCst), 1);
        drop(response);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 502"]
        );
    }

    const REFUSED_OVER: usize = 256;
    const _: () = assert!(SIZED_DELTA_BODY.len() > REFUSED_OVER);

    async fn spawn_long_answer(path: &'static str) -> String {
        spawn_cut_stub(path, "application/json", &[SIZED_DELTA_BODY], false).await
    }

    fn assert_refused_over_the_limit(response: &Response) {
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(response),
            "upstream_response_too_large"
        );
        assert!(!is_upstream_answer(response));
    }

    #[tokio::test]
    async fn the_engine_hears_a_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer("/generate").await;
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let mut router = without_engine(router);
        router.max_payload_size = REFUSED_OVER;
        let heard = hearing_engine_on(&router.policy_registry);

        let response = generate(&router, "a prompt").await;

        assert_refused_over_the_limit(&response);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_decisions_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer(UPSTREAM_ROUTE).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .build();
        let mut router =
            streaming_router_with_registry(Arc::new(engine_registry()), REFUSED_OVER, vec![worker]);
        router.retry_config = fast_retry_config(1);
        let heard = hearing_engine_on(&router.policy_registry);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let request: DecisionsRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "The sky is blue.",
            "questions": [{"type": "predicate", "instructions": "Is the sky blue?"}],
        }))
        .unwrap();

        let response = router
            .route_decisions(None, &tenant, request, UNKNOWN_MODEL_ID)
            .await;

        assert_refused_over_the_limit(&response);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_each_attempts_own_end() {
        let seen = Arc::new(AtomicUsize::new(0));
        let first = refusing_first("/generate", Arc::clone(&seen)).await;
        let second = refusing_first("/generate", Arc::clone(&seen)).await;
        let router = breaker_router(&[&first, &second], fast_retry_config(3), 5);
        let router = without_engine(router);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = generate(&router, "a prompt").await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(seen.load(AtomicOrdering::SeqCst), 2);
        assert_eq!(
            heard_of(&heard),
            [
                "issued",
                "dispatched Single",
                "completed ServerError 503",
                "issued",
                "dispatched Single",
                "completed Ok 200"
            ]
        );
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    async fn refusing_first(path: &'static str, seen: Arc<AtomicUsize>) -> String {
        let app = axum::Router::new().route(
            path,
            axum::routing::post(move || {
                let seen = Arc::clone(&seen);
                async move {
                    if seen.fetch_add(1, AtomicOrdering::SeqCst) == 0 {
                        (StatusCode::SERVICE_UNAVAILABLE, "busy").into_response()
                    } else {
                        (StatusCode::OK, "{}").into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    const TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";

    #[tokio::test]
    async fn the_engine_hears_the_status_a_transcriptions_worker_answered() {
        for (status, word) in [
            (StatusCode::OK, "completed Ok 200"),
            (StatusCode::BAD_REQUEST, "completed ClientError 400"),
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "completed ServerError 500",
            ),
        ] {
            let (url, hits) = fixed_status_upstream(&[TRANSCRIPTIONS], status).await;
            let router = breaker_router(&[&url], fast_retry_config(1), 5);
            let router = without_engine(router);
            let heard = hearing_engine_on(&router.policy_registry);

            let response = transcribe_clip(&router).await;
            assert_eq!(response.status(), status);
            drop(response);

            assert_eq!(hits.load(AtomicOrdering::SeqCst), 1, "{status}");
            assert_eq!(
                heard_of(&heard),
                ["issued", "dispatched Single", word],
                "{status}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_hears_each_attempt_of_a_transcription() {
        let seen = Arc::new(AtomicUsize::new(0));
        let first = refusing_first(TRANSCRIPTIONS, Arc::clone(&seen)).await;
        let second = refusing_first(TRANSCRIPTIONS, Arc::clone(&seen)).await;
        let router = breaker_router(&[&first, &second], fast_retry_config(3), 5);
        let mut router = without_engine(router);
        router.max_buffered_request_bytes = b"RIFF-clip".len() as u64;
        let heard = hearing_engine_on(&router.policy_registry);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(seen.load(AtomicOrdering::SeqCst), 2);
        assert_eq!(
            heard_of(&heard),
            [
                "issued",
                "dispatched Single",
                "completed ServerError 503",
                "issued",
                "dispatched Single",
                "completed Ok 200"
            ]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_transcriptions_failed_send_as_the_routers_status() {
        // A port nobody listens on, held refused for the whole case: a port
        // bound and let go is drawn by a neighbouring case's listener.
        let refused = RefusedAddress::reserve();
        let url = refused.http_url();
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let router = without_engine(router);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = transcribe_clip(&router).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_streamed_transcriptions_end_from_its_relay() {
        for (status, word) in [
            (StatusCode::OK, "completed Ok 200"),
            (StatusCode::SERVICE_UNAVAILABLE, "completed ServerError 503"),
        ] {
            let (url, _) = fixed_status_upstream(&[TRANSCRIPTIONS], status).await;
            let router = breaker_router(&[&url], fast_retry_config(1), 5);
            let router = without_engine(router);
            let heard = hearing_engine_on(&router.policy_registry);

            let response = transcribe_clip_as(&router, true).await;
            assert_eq!(response.status(), status);
            drop(to_bytes(response.into_body(), usize::MAX).await);

            assert_eq!(
                heard_after(&heard, 3).await,
                ["issued", "dispatched Single", word],
                "{status}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_hears_a_transcriptions_client_that_left_as_cancelled() {
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        async fn parked() -> String {
            let app = axum::Router::new().route(
                TRANSCRIPTIONS,
                axum::routing::post(|| async {
                    let line = Ok::<_, std::io::Error>(Bytes::from_static(b"data: a\n\n"));
                    let frames = stream::once(async { line }).chain(stream::pending());
                    (
                        [(CONTENT_TYPE, "text/event-stream")],
                        Body::from_stream(frames),
                    )
                        .into_response()
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://{addr}")
        }
        let url = parked().await;
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let router = without_engine(router);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = transcribe_clip_as(&router, true).await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Cancelled"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_streamed_answers_end_from_its_relay() {
        let url = spawn_sized_worker(SIZED_DELTA_BODY, "text/event-stream").await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        assert_eq!(heard_of(&heard), ["issued", "dispatched Single"]);

        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        assert!(!bytes.is_empty());
        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Ok 200"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_cut_stream_by_the_cuts_status() {
        const BODY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                            data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n\
                            data: [DONE]\n\n";
        let first = BODY.find("\n\n").unwrap() + 2;
        let url = test_support::spawn_sized_sse_worker_cut_after(BODY, first).await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(http_body_util::BodyExt::collect(response.into_body()).await);

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed ConnectFailed 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_client_that_left_as_cancelled() {
        let resume = Arc::new(tokio::sync::Notify::new());
        let url = spawn_parked_sse_worker(Arc::clone(&resume)).await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Cancelled"]
        );
        resume.notify_waiters();
    }

    #[tokio::test]
    async fn the_engine_hears_a_streams_failed_head_from_its_route() {
        let (url, _) =
            fixed_status_upstream(&["/v1/chat/completions"], StatusCode::INTERNAL_SERVER_ERROR)
                .await;
        let router = breaker_router(&[&url], fast_retry_config(1), 5);
        let router = without_engine(router);
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        drop(response);

        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 500"]
        );
    }

    #[tokio::test]
    async fn a_relays_hook_that_ends_the_stream_reports_its_end() {
        use crate::routers::http::stream_relay::ChunkStep;

        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker("http://127.0.0.1:1")],
        );
        let heard = hearing_engine_on(&router.policy_registry);
        let placed = select_for(&router, UNKNOWN_MODEL_ID, None).expect("the one worker");
        let guard = placed.guard(None);
        let hook = Box::new(|bytes: Bytes| ChunkStep {
            last: bytes.as_ref() == b"data: [DONE]\n\n",
            rest: Vec::new(),
            bytes,
        });
        let chunks: [&'static [u8]; 2] = [b"data: a\n\n", b"data: [DONE]\n\n"];
        let upstream = stream::iter(chunks.map(|chunk| Ok(Bytes::from_static(chunk))))
            .chain(stream::pending::<Result<Bytes, reqwest::Error>>());
        let response = relay_streaming_body(
            upstream,
            Relay {
                status: StatusCode::OK,
                upstream_sse: true,
                source: RelaySource::new("m", "/v1/chat/completions", Arc::clone(placed.worker())),
                end: placement::RequestEnd::of(&guard),
                guard,
                headers: HeaderMap::new(),
                mode: ChunkMode::Hook(hook),
                usage: None,
            },
        );
        drop(placed);
        drop(http_body_util::BodyExt::collect(response.into_body()).await);

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Ok 200"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_passed_through_answer_by_its_status() {
        for (status, word) in [
            (StatusCode::OK, "completed Ok 200"),
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "completed ServerError 500",
            ),
        ] {
            let (url, hits) = fixed_status_upstream(&["/generate"], status).await;
            let router = streaming_router_with_registry(
                Arc::new(engine_registry()),
                1024 * 1024,
                vec![plain_worker(&url)],
            );
            let heard = hearing_engine_on(&router.policy_registry);

            let response = router
                .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
                .await
                .unwrap();

            assert_eq!(response.status(), status);
            assert_eq!(hits.load(AtomicOrdering::SeqCst), 1, "{status}");
            drop(response);
            assert_eq!(
                heard_of(&heard),
                ["issued", "dispatched Single", word],
                "{status}"
            );
        }
    }

    #[tokio::test]
    async fn the_engine_hears_a_passed_through_streams_end_from_its_relay() {
        let (url, _captured) = spawn_capture_stub("text/event-stream", SIZED_DELTA_BODY).await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        assert!(!bytes.is_empty());

        assert_eq!(
            heard_after(&heard, 3).await,
            ["issued", "dispatched Single", "completed Ok 200"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_a_passed_through_body_over_the_limit_as_the_servers_error() {
        let url = spawn_long_answer("/generate").await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            REFUSED_OVER,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await
            .unwrap();

        assert_refused_over_the_limit(&response);
        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed ServerError 502"]
        );
    }

    #[tokio::test]
    async fn the_engine_hears_no_status_of_a_clients_own_body_fault() {
        let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
        let router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            8,
            vec![plain_worker(&url)],
        );
        let heard = hearing_engine_on(&router.policy_registry);

        let response = router
            .route_streaming_request(streamed_request(&[b"12345678", b"9"]), "/generate", false)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        drop(response);

        assert_eq!(
            heard_of(&heard),
            ["issued", "dispatched Single", "completed Cancelled"]
        );
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub servers live for the duration of the test process"
    )]
    async fn a_document_keyed_by_the_request_id_takes_its_request_off_the_content_blind_dispatch() {
        use smg_grand_central::document::{AppliedSpec, KeySourceSpec, PolicySpec, RoutingKeySpec};

        let mut counts = Vec::new();
        let mut workers = Vec::new();
        for _ in 0..4 {
            let count = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&count);
            let app = axum::Router::new().route(
                "/generate",
                axum::routing::post(move || {
                    counted.fetch_add(1, AtomicOrdering::SeqCst);
                    async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            workers.push(plain_worker(&url));
            counts.push((url, count));
        }
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let router = streaming_router_with_registry(Arc::new(policies), 1024 * 1024, workers);
        let mut document = PolicySpec::preset("consistent_hashing").expect("a stock preset");
        let mut source = KeySourceSpec::default();
        source.rid = true;
        document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&router.policy_registry, spec);

        assert_eq!(
            router.request_body_path(&headers_with_content_length(Some("64")), false),
            BodyPath::Buffer(REASON_POLICY_NEEDS_TEXT)
        );
        let received = || -> Vec<usize> {
            counts
                .iter()
                .map(|(_, count)| count.load(AtomicOrdering::SeqCst))
                .collect()
        };
        for turn in 0..12 {
            let id = format!("conversation-{}", turn % 6);
            let owner = select_for(&router, UNKNOWN_MODEL_ID, Some(&id))
                .expect("a worker for the id")
                .worker()
                .url()
                .to_string();
            let owner = counts
                .iter()
                .position(|(url, _)| *url == owner)
                .expect("one of the four");
            let mut expected = received();
            expected[owner] += 1;

            let body = format!(r#"{{"text":"hello","rid":"{id}"}}"#);
            let request = Request::builder()
                .method(Method::POST)
                .uri("/generate")
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(CONTENT_LENGTH, body.len())
                .body(Body::from(body))
                .unwrap();
            let dispatched = router
                .route_streaming_request(request, "/generate", false)
                .await;
            let Err(handed_back) = dispatched else {
                panic!("{id}: the dispatch sent the body on unread");
            };
            let (parts, body) = handed_back.into_parts();
            let body = to_bytes(body, usize::MAX).await.unwrap();
            let typed: GenerateRequest = serde_json::from_slice(&body).expect("the body, whole");
            let derived = router.routing_derivatives(Some(&parts.headers), &typed);
            assert!(derived.tokens.is_none(), "{id}: a request of text");
            assert!(derived.text.is_none(), "{id}: a text rendered for an id");
            let response = router
                .route_typed_request(
                    Some(&parts.headers),
                    None,
                    typed,
                    "/generate",
                    UNKNOWN_MODEL_ID,
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{id}");
            drop(response);
            assert_eq!(received(), expected, "{id}: the worker of the id");
        }
        assert_eq!(router.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn output_only_load_limit_enforces_max_tokens_on_streamable_http_request_without_retries()
    {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        let (url, count) = fixed_status_upstream(&["/v1/chat/completions"], StatusCode::OK).await;
        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build();
        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let mut router =
            streaming_router_with_registry(Arc::new(policies), 1024 * 1024, vec![worker]);
        router.retry_config.max_retries = 1;

        let doc: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "default": {
                    "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                    "pick": "round-robin"
                }
            },
            "admissions": {
                "cap": {
                    "load_limits": {
                        "single": [{
                            "limit": 1000,
                            "metrics": [
                                { "name": "sent.requests" },
                                { "name": "request.max_output_tokens" }
                            ]
                        }]
                    }
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "default", "admission": "cap" }]
        }))
        .expect("valid output-only spec");
        engine_on(
            &router.policy_registry,
            AppliedSpec::validate(&doc).expect("valid"),
        );

        let plain_headers = headers_with_content_length(Some("64"));
        let mut hinted_headers = plain_headers.clone();
        hinted_headers.insert("x-smg-routing-tokens", HeaderValue::from_static("1,2,3"));
        assert_eq!(
            router.request_body_path(&plain_headers, false),
            BodyPath::Buffer(REASON_POLICY_NEEDS_TEXT)
        );
        assert_eq!(
            router.request_body_path(&hinted_headers, false),
            BodyPath::Buffer(REASON_POLICY_NEEDS_TEXT)
        );

        let body =
            r#"{"model":"mock","messages":[{"role":"user","content":"hi"}],"max_tokens":1000}"#;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        for with_hint in [false, true] {
            let mut req = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
                .header(CONTENT_LENGTH, body.len());
            if with_hint {
                req = req.header("x-smg-routing-tokens", HeaderValue::from_static("1,2,3"));
            }
            let req = req.body(Body::from(body)).unwrap();
            let Err(handed_back) = router
                .route_streaming_request(req, "/v1/chat/completions", false)
                .await
            else {
                panic!("with_hint={with_hint}: output-only load limit must not stream body unread");
            };
            let (parts, raw) = handed_back.into_parts();
            let bytes = to_bytes(raw, usize::MAX).await.unwrap();
            let typed: ChatCompletionRequest =
                serde_json::from_slice(&bytes).expect("valid chat request");
            let resp = router
                .route_chat(
                    Some(&parts.headers),
                    &tenant,
                    Arc::new(typed),
                    UNKNOWN_MODEL_ID,
                )
                .await;
            assert_eq!(
                resp.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "with_hint={with_hint}: oversized max_tokens must shed 503"
            );
        }
        assert_eq!(count.load(AtomicOrdering::SeqCst), 0);

        let small: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100
        }))
        .unwrap();
        let resp = router
            .route_chat(None, &tenant, Arc::new(small), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(count.load(AtomicOrdering::SeqCst), 1);
    }

    pub(super) async fn two_counting_workers(
        model: Option<&str>,
    ) -> (Vec<BasicWorker>, Vec<Arc<AtomicUsize>>) {
        let mut workers = Vec::new();
        let mut counts = Vec::new();
        for _ in 0..2 {
            let (url, count) = fixed_status_upstream(&["/generate"], StatusCode::OK).await;
            let worker = BasicWorkerBuilder::new(&url)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check());
            let worker = match model {
                Some(model) => worker.models(vec![ModelCard::new(model)]),
                None => worker,
            };
            workers.push(worker.build());
            counts.push(count);
        }
        (workers, counts)
    }

    fn answered_by(counts: &[Arc<AtomicUsize>]) -> Vec<usize> {
        let answered = |count: &Arc<AtomicUsize>| count.load(AtomicOrdering::SeqCst);
        counts.iter().map(answered).collect()
    }

    #[tokio::test]
    async fn a_streamed_body_is_asked_under_the_one_model_its_fleet_serves() {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        const BINDS_THE_MODEL: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"model-a"},"profile":"p"}]}"#;
        let under_the_spec = |workers: Vec<BasicWorker>| {
            let policies = PolicyRegistry::for_engine(
                PolicyConfig::RoundRobin,
                RoutingKeyOverrideConfig::default(),
            );
            let router = streaming_router_with_registry(Arc::new(policies), 1024 * 1024, workers);
            let document: PolicySpec =
                serde_json::from_str(BINDS_THE_MODEL).expect("a policy document");
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            engine_on(&router.policy_registry, spec);
            router
        };

        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = under_the_spec(workers);
        let typed: GenerateRequest = serde_json::from_value(json!({ "text": "hello" })).unwrap();
        let response = router
            .route_typed_request(None, None, typed, "/generate", "model-a")
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let streamed = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await;
        let Ok(response) = streamed else {
            panic!("the binding of the fleet's one model did not take the streamed body");
        };
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            answered_by(&counts),
            [1, 1],
            "the streamed body took the turn behind the typed request's"
        );
        assert_eq!(router.policy_registry.classic_made_or_asked(), 0);

        let (workers, counts) = two_counting_workers(None).await;
        let router = under_the_spec(workers);
        let streamed = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await;
        assert!(
            streamed.is_err(),
            "an untagged fleet names the model-less id, which no binding takes"
        );
        assert_eq!(answered_by(&counts), [0, 0]);
    }

    #[tokio::test]
    async fn classic_a_streamed_body_is_placed_by_the_model_less_policy() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = classic_router(workers);
        let policies = &router.policy_registry;
        let of_the_model = policies.on_worker_added("model-a", Some("power_of_two"));
        assert_eq!(of_the_model.name(), "power_of_two");
        assert_eq!(
            policies.get_policy_or_default(UNKNOWN_MODEL_ID).name(),
            "round_robin"
        );
        let busy = router.worker_registry.get_all().swap_remove(0);
        for _ in 0..8 {
            busy.increment_load();
        }

        for _ in 0..4 {
            let streamed = router
                .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
                .await;
            let Ok(response) = streamed else {
                panic!("a classic fleet of one model streams its body");
            };
            assert_eq!(response.status(), StatusCode::OK);
        }
        assert_eq!(answered_by(&counts), [2, 2]);
    }

    async fn typed_of_no_model(router: &Router) -> Response {
        let typed: GenerateRequest = serde_json::from_value(json!({ "text": "hello" })).unwrap();
        router
            .route_typed_request(None, None, typed, "/generate", UNKNOWN_MODEL_ID)
            .await
    }

    fn router_of_spec(text: &str, workers: Vec<BasicWorker>) -> Router {
        use smg_grand_central::document::{AppliedSpec, PolicySpec};

        let policies = PolicyRegistry::for_engine(
            PolicyConfig::RoundRobin,
            RoutingKeyOverrideConfig::default(),
        );
        let router = streaming_router_with_registry(Arc::new(policies), 1024 * 1024, workers);
        let document: PolicySpec = serde_json::from_str(text).expect("a policy document");
        let spec = AppliedSpec::validate(&document).expect("a valid document");
        engine_on(&router.policy_registry, spec);
        router
    }

    fn binding_alone(model: &str, workers: Vec<BasicWorker>) -> Router {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"{model}"}},"profile":"p"}}]}}"#
        );
        router_of_spec(&text, workers)
    }

    #[tokio::test]
    async fn a_typed_request_of_no_model_is_asked_under_the_one_model_its_fleet_serves() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = binding_alone("model-a", workers);
        let named: GenerateRequest = serde_json::from_value(json!({ "text": "hello" })).unwrap();
        let response = router
            .route_typed_request(None, None, named, "/generate", "model-a")
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        assert_eq!(
            answered_by(&counts),
            [1, 1],
            "the turn behind the named one"
        );
        let streamed = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await;
        assert_eq!(
            streamed.map(|response| response.status()).ok(),
            Some(StatusCode::OK)
        );
        assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        assert_eq!(answered_by(&counts), [2, 2], "one rotation for the four");
        assert_eq!(router.policy_registry.classic_made_or_asked(), 0);

        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = binding_alone("model-b", workers);
        let refused = typed_of_no_model(&router).await;
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        let words = String::from_utf8(
            to_bytes(refused.into_body(), usize::MAX)
                .await
                .unwrap()
                .to_vec(),
        );
        let words = words.expect("the refusal's body is text");
        assert!(words.contains(placement::NO_PLAN_BOUND_CODE), "{words}");
        assert!(
            words.contains("for model 'model-a'") && !words.contains(UNKNOWN_MODEL_ID),
            "{words}"
        );
        assert_eq!(answered_by(&counts), [0, 0]);

        let (untagged, _) = two_counting_workers(None).await;
        let router = binding_alone("model-a", untagged);
        let refused = typed_of_no_model(&router).await;
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        let (mut mixed, _) = two_counting_workers(Some("model-a")).await;
        mixed.truncate(1);
        mixed.extend(two_counting_workers(None).await.0.into_iter().take(1));
        let router = binding_alone("model-a", mixed);
        let refused = typed_of_no_model(&router).await;
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
    }

    #[tokio::test]
    async fn a_binding_of_the_model_less_id_takes_no_request_in_a_fleet_of_one_model() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = binding_alone(UNKNOWN_MODEL_ID, workers);
        let refused = typed_of_no_model(&router).await;
        assert_eq!(refused.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(
            extract_error_code_from_response(&refused),
            placement::NO_PLAN_BOUND_CODE
        );
        let words = to_bytes(refused.into_body(), usize::MAX).await.unwrap();
        let words = String::from_utf8_lossy(&words);
        assert!(words.contains("for model 'model-a'"), "{words}");
        assert_eq!(answered_by(&counts), [0, 0]);

        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = binding_alone("*", workers);
        assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        assert_eq!(answered_by(&counts).iter().sum::<usize>(), 1);
    }

    #[tokio::test]
    async fn a_request_of_no_model_is_decided_by_its_models_binding() {
        const BINDS_BOTH: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"first":{"filter":["healthy"],"pick":"passthrough"},
                        "turns":{"filter":["healthy"],"pick":"round-robin"}},
            "bindings":[{"match":{"model":"model-a"},"profile":"first"},
                        {"match":{"model":"*"},"profile":"turns"}]}"#;
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = router_of_spec(BINDS_BOTH, workers);

        let named: GenerateRequest = serde_json::from_value(json!({ "text": "hello" })).unwrap();
        let named = router
            .route_typed_request(None, None, named, "/generate", "model-a")
            .await;
        assert_eq!(named.status(), StatusCode::OK);
        let streamed = router
            .route_streaming_request(streamed_request(&[b"{}"]), "/generate", false)
            .await;
        assert_eq!(
            streamed.map(|response| response.status()).ok(),
            Some(StatusCode::OK)
        );
        for _ in 0..2 {
            assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        }
        let mut shares = answered_by(&counts);
        shares.sort_unstable();
        assert_eq!(shares, [0, 4], "the model's profile sends the four to one");
        assert_eq!(router.policy_registry.classic_made_or_asked(), 0);
    }

    #[tokio::test]
    async fn classic_a_typed_request_of_no_model_is_placed_by_the_model_less_policy() {
        let (workers, counts) = two_counting_workers(Some("model-a")).await;
        let router = classic_router(workers);
        let policies = &router.policy_registry;
        let of_the_model = policies.on_worker_added("model-a", Some("power_of_two"));
        assert_eq!(of_the_model.name(), "power_of_two");
        let busy = router.worker_registry.get_all().swap_remove(0);
        for _ in 0..8 {
            busy.increment_load();
        }

        for _ in 0..4 {
            assert_eq!(typed_of_no_model(&router).await.status(), StatusCode::OK);
        }
        assert_eq!(answered_by(&counts), [2, 2]);
    }

    #[tokio::test]
    async fn a_cut_sized_stream_on_the_plain_path_ends_with_its_error_event_and_no_length() {
        const BODY: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
                            data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n\
                            data: [DONE]\n\n";
        let first = BODY.find("\n\n").unwrap() + 2;
        let url = test_support::spawn_sized_sse_worker_cut_after(BODY, first).await;
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);

        let response = router
            .route_typed_request(
                None,
                None,
                streaming_chat_request(),
                "/v1/chat/completions",
                UNKNOWN_MODEL_ID,
            )
            .await;

        assert_eq!(response.status(), StatusCode::OK);
        assert!(
            !response.headers().contains_key(CONTENT_LENGTH),
            "a cut stream's length is not the upstream's"
        );
        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .expect("the body ends cleanly after the error event")
            .to_bytes();
        let body = std::str::from_utf8(&bytes).unwrap();
        let events = sse_events(body);
        assert_eq!(events.len(), 3, "{body}");
        assert_eq!(events[0], BODY[..first].trim_end());
        let error: Value = serde_json::from_str(events[1].strip_prefix("data: ").unwrap())
            .expect("the error event is a frame of its own");
        assert_eq!(error["error"]["type"], "stream_error", "{body}");
        assert_eq!(events[2], "data: [DONE]");
    }

    #[tokio::test]
    async fn route_responses_lowers_codex_additional_tools_and_agent_message_before_forwarding() {
        let captured = Arc::new(parking_lot::Mutex::new(None::<Value>));
        let seen = Arc::clone(&captured);
        let app = axum::Router::new().route(
            "/v1/responses",
            axum::routing::post(move |Json(payload): Json<Value>| {
                let seen = Arc::clone(&seen);
                async move {
                    *seen.lock() = Some(payload);
                    (
                        StatusCode::OK,
                        [(CONTENT_TYPE, "application/json")],
                        serde_json::json!({
                            "id": "resp_codex_sub",
                            "object": "response",
                            "status": "completed",
                            "output": []
                        })
                        .to_string(),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let url = format!("http://{addr}");
        let router = streaming_router(least_load_policy(), 1024 * 1024, vec![plain_worker(&url)]);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-codex"));
        let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "tool_choice": "auto",
            "store": false,
            "input": [
                {
                    "type": "additional_tools",
                    "id": "at_1",
                    "role": "developer",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "functions",
                            "description": "",
                            "tools": [{
                                "type": "function",
                                "name": "exec_command",
                                "description": "Execute shell command",
                                "parameters": {"type": "object", "properties": {}}
                            }]
                        },
                        {
                            "type": "namespace",
                            "name": "collaboration",
                            "description": "Collab tools",
                            "tools": [{
                                "type": "function",
                                "name": "send_message",
                                "description": "Send message",
                                "parameters": {"type": "object", "properties": {}}
                            }]
                        }
                    ]
                },
                {
                    "type": "message",
                    "id": "msg_dev",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "System policy"}]
                },
                {
                    "type": "agent_message",
                    "id": "am_task",
                    "author": "/root",
                    "recipient": "/root/subagent",
                    "content": [{"type": "input_text", "text": "Compute SHA-256 of hello"}]
                }
            ]
        }))
        .unwrap();

        let response = router
            .route_responses(None, &tenant, req, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);

        let forwarded = captured
            .lock()
            .take()
            .expect("upstream /v1/responses must receive the lowered request");
        let tools = forwarded["tools"].as_array().expect("lifted tools");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["name"], "exec_command");
        assert_eq!(tools[1]["type"], "namespace");
        assert_eq!(tools[1]["name"], "collaboration");

        let input = forwarded["input"].as_array().expect("lowered input");
        assert_eq!(input.len(), 2);
        assert_eq!(input[0]["type"], "message");
        assert_eq!(input[0]["role"], "developer");
        assert_eq!(input[1]["type"], "message");
        assert_eq!(input[1]["role"], "user");
        assert_eq!(input[1]["id"], "am_task");
        let text = input[1]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("Sender: /root"), "{text}");
        assert!(text.contains("Recipient: /root/subagent"), "{text}");
        assert!(text.contains("Compute SHA-256 of hello"), "{text}");

        let encrypted_req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "input": [{
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/subagent",
                "content": [{"type": "encrypted_content", "encrypted_content": "opaque"}]
            }]
        }))
        .unwrap();
        let refused = router
            .route_responses(None, &tenant, encrypted_req, UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert!(
            captured.lock().is_none(),
            "encrypted agent_message must not be forwarded upstream"
        );
    }
}

#[cfg(test)]
mod upstream_span_tests {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };
    use tracing::Instrument;
    use tracing_subscriber::Layer;

    use super::send_with_stale_conn_retry;
    use crate::{observability::logging::test_support::test_subscriber, server::http_client};

    struct EnterCounter(Arc<AtomicUsize>);

    impl<S: tracing::Subscriber> Layer<S> for EnterCounter {
        fn on_enter(
            &self,
            _id: &tracing::span::Id,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn a_connection_created_under_a_request_span_does_not_enter_it_per_chunk() {
        let enters = Arc::new(AtomicUsize::new(0));
        let _subscriber = test_subscriber(EnterCounter(enters.clone()));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("address");
        let chunks = 64usize;
        #[expect(
            clippy::disallowed_methods,
            reason = "test server task; it ends with the connection"
        )]
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut request = [0u8; 4096];
            let _ = socket.read(&mut request).await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .expect("response head");
            for _ in 0..chunks {
                socket
                    .write_all(b"9\r\ndata: x\n\n\r\n")
                    .await
                    .expect("chunk");
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            }
            socket.write_all(b"0\r\n\r\n").await.expect("last chunk");
        });
        let client = http_client();
        let response =
            send_with_stale_conn_retry(client.get(format!("http://{addr}/v1/chat/completions")))
                .instrument(tracing::info_span!("http_request"))
                .await
                .expect("response");
        let before_body = enters.load(Ordering::Relaxed);
        let body = response.bytes().await.expect("body");
        assert_eq!(body.len(), chunks * b"data: x\n\n".len());
        let during_body = enters.load(Ordering::Relaxed) - before_body;
        assert_eq!(
            during_body, 0,
            "the connection task entered the request span {during_body} times while the body streamed"
        );
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/router/copies.rs"]
mod copies;
